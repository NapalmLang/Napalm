//! LLVM top tier for hot native traces.
//!
//! Tiering:
//!
//! ```text
//!   interpreter --(hot_loop/entry_threshold visits)--> Trace IR -> optimizer -> Cranelift
//!   Cranelift trace --(llvm_hot_threshold native visits)--> same optimized Trace IR -> LLVM IR -> O3 -> MCJIT
//! ```
//!
//! The LLVM function is an ABI-identical drop-in replacement for the Cranelift
//! function: `i32 (ptr %activation, ptr %links)`, same side-exit IDs, same
//! snapshot plans, same VM-binding table, same link-table protocol. Installing
//! it only swaps the trace's entry in the dense dispatcher table, so stitched
//! side traces, Rust-side exit handling and the native dispatcher keep working
//! untouched, and Cranelift code stays as the fallback if LLVM fails.
//!
//! Both tiers share one lowering: `lower::trace_lir` turns the optimized
//! Trace IR (one trace, or a trace-tree region whose internal links become
//! direct branches) into LIR. The Cranelift tier replays it; this tier runs
//! the LIR passes and the LIR LLVM backend, with the memory classes, invariant
//! loads, GC-barrier alias scopes and measured branch weights the lowering
//! records. Whole-function code (`LirUnitJob`) uses the same workers.
//!
//! The maximal optimization pipeline is deliberately staged: cheap canonicalization
//! first, LLVM O3 for whole-function/loop work, then a final SSA cleanup.
//! Floating-point reassociation is never enabled implicitly: the runtime requires
//! correct NaN, infinity and signed-zero behavior.

use super::*;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::OnceLock;

use inkwell::context::Context;
use inkwell::execution_engine::ExecutionEngine;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::module::Module;
use inkwell::passes::PassBuilderOptions;
use inkwell::targets::{CodeModel, InitializationConfig, RelocMode, Target, TargetMachine, TargetTriple};
use inkwell::OptimizationLevel;

// =============================================================================
// Host / LLVM process-wide initialization
// =============================================================================

pub(super) struct HostInfo {
    triple: String,
    data_layout: String,
    cpu: String,
    features: String,
}

unsafe extern "C" fn napalm_llvm_memcpy(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    dst
}
unsafe extern "C" fn napalm_llvm_memmove(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    unsafe { std::ptr::copy(src, dst, len) };
    dst
}
unsafe extern "C" fn napalm_llvm_memset(dst: *mut u8, value: i32, len: usize) -> *mut u8 {
    unsafe { std::ptr::write_bytes(dst, value as u8, len) };
    dst
}
extern "C" fn napalm_llvm_floor(value: f64) -> f64 { value.floor() }
extern "C" fn napalm_llvm_ceil(value: f64) -> f64 { value.ceil() }
extern "C" fn napalm_llvm_trunc(value: f64) -> f64 { value.trunc() }
extern "C" fn napalm_llvm_sqrt(value: f64) -> f64 { value.sqrt() }

#[cfg(all(windows, target_env = "msvc"))]
unsafe extern "C" {
    fn __chkstk();
}

fn llvm_symbol_table() -> Vec<(&'static str, usize)> {
    // Trace LIR calls the scalar helpers by name (`FuncTarget::Symbol`).
    let mut symbols: Vec<(&'static str, usize)> =
        scalar_helper_symbols().iter().map(|&(name, address, _)| (name, address)).collect();
    symbols.extend([
        ("napalm_jit_decode_code_point", native_decode_napalm_code_point as usize),
        // Libcalls the code generator may synthesize (loop idioms, legalized
        // rounding without SSE4.1, f64 remainder). MCJIT aborts the process on
        // an unresolved symbol, so every plausible one is mapped explicitly.
        ("memcpy", napalm_llvm_memcpy as usize),
        ("memmove", napalm_llvm_memmove as usize),
        ("memset", napalm_llvm_memset as usize),
        ("fmod", native_frem as usize),
        ("round", native_round as usize),
        ("floor", napalm_llvm_floor as usize),
        ("ceil", napalm_llvm_ceil as usize),
        ("trunc", napalm_llvm_trunc as usize),
        ("sqrt", napalm_llvm_sqrt as usize),
        ("sin", native_sin as usize),
        ("cos", native_cos as usize),
        ("tan", native_tan as usize),
        ("log", native_log as usize),
        ("exp", native_exp as usize),
    ]);
    #[cfg(all(windows, target_env = "msvc"))]
    symbols.push(("__chkstk", __chkstk as usize));
    symbols
}

/// Windows links `LLVM-C.dll` with /DELAYLOAD. Load it explicitly (executable
/// directory/PATH first, then the build-time LLVM prefix) before any LLVM call;
/// once a module named LLVM-C.dll is loaded the delay-load helper reuses it.
#[cfg(windows)]
fn load_llvm_library() -> Result<(), String> {
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
    }
    let wide = |text: &std::ffi::OsStr| {
        use std::os::windows::ffi::OsStrExt;
        text.encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>()
    };
    let mut candidates: Vec<std::ffi::OsString> = Vec::new();
    if let Some(explicit) = std::env::var_os("NAPALM_LLVM_DLL") {
        candidates.push(explicit);
    }
    // A standalone executable (`--compile`) carries the DLL it was built with;
    // it is extracted to the per-user cache the first time the tier starts.
    if let Some(embedded) = crate::napalm_standalone::embedded().and_then(|e| e.llvm_library()) {
        match embedded {
            Ok(path) => candidates.push(path.clone().into_os_string()),
            Err(error) => eprintln!("[napalm-llvm] {error}"),
        }
    }
    // The bundled copy shipped next to napalm.exe always wins over PATH, so a
    // different LLVM install on the user's machine can never be picked up.
    if let Some(bundled) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("LLVM-C.dll")))
        .filter(|path| path.is_file())
    {
        candidates.push(bundled.into_os_string());
    }
    candidates.push("LLVM-C.dll".into());
    if let Some(built) = option_env!("NAPALM_LLVM_DLL") {
        candidates.push(built.into());
    }
    for candidate in &candidates {
        if !unsafe { LoadLibraryW(wide(candidate).as_ptr()) }.is_null() {
            if jit_events_enabled() {
                eprintln!("[napalm-llvm] loaded {}", candidate.to_string_lossy());
            }
            return Ok(());
        }
    }
    Err(format!("LLVM-C.dll not found (tried {candidates:?}); the LLVM tier is disabled"))
}

/// macOS links libLLVM with `-lazy_library` when build.rs can (it then records
/// the library's install name): nothing is loaded until the first LLVM call.
/// Open it here first, so a missing library disables the LLVM tier instead of
/// failing inside that call. dyld reuses the loaded image afterwards.
#[cfg(target_os = "macos")]
fn load_llvm_library() -> Result<(), String> {
    let Some(name) = option_env!("NAPALM_LLVM_DYLIB") else {
        // Linked the ordinary way: dyld loaded it before `main`.
        return Ok(());
    };
    let path = std::ffi::CString::new(name).map_err(|_| format!("invalid LLVM library name {name:?}"))?;
    if unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) }.is_null() {
        return Err(format!("{name} cannot be loaded; the LLVM tier is disabled"));
    }
    if jit_events_enabled() {
        eprintln!("[napalm-llvm] loaded {name}");
    }
    Ok(())
}

#[cfg(not(any(windows, target_os = "macos")))]
fn load_llvm_library() -> Result<(), String> {
    Ok(())
}

/// Napalm's default process-wide LLVM codegen options (tuned with benchmarks).
const DEFAULT_LLVM_FLAGS: &[&str] = &[];

fn initialize_llvm() -> Result<(), String> {
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();
    INIT.get_or_init(|| {
        LLVM_LOADED.store(true, Ordering::Release);
        load_llvm_library()?;
        Target::initialize_native(&InitializationConfig::default())
            .map_err(|error| format!("cannot initialize LLVM native target: {error}"))?;
        for (name, address) in llvm_symbol_table() {
            let name = std::ffi::CString::new(name).expect("symbol name");
            unsafe {
                inkwell::llvm_sys::support::LLVMAddSymbol(name.as_ptr(), address as *mut c_void);
            }
        }
        // SLP is opt-in (`NAPALM_LLVM_SLP=1`). Its cost model ignores loop-carried
        // latency: on trace loops it packs a cheap induction (`i + 1`) with a long
        // accumulator chain into one vector op, serializing the loop behind the
        // divisions (measured 5x slower). PipelineTuningOptions alone did not
        // keep `default<O3>` from scheduling it, so use LLVM's own switch.
        let slp = std::env::var_os("NAPALM_LLVM_SLP").is_some();
        let mut args = vec![
            std::ffi::CString::new("napalm-llvm").unwrap(),
            std::ffi::CString::new(if slp { "-vectorize-slp=true" } else { "-vectorize-slp=false" }).unwrap(),
        ];
        // Process-wide LLVM/codegen options (`NAPALM_LLVM_FLAGS="-a -b=1"`) on
        // top of Napalm's defaults; later flags win.
        let extra = std::env::var("NAPALM_LLVM_FLAGS").unwrap_or_default();
        for flag in DEFAULT_LLVM_FLAGS.iter().copied().chain(extra.split_whitespace()) {
            if let Ok(flag) = std::ffi::CString::new(flag) {
                args.push(flag);
            }
        }
        let argv: Vec<*const std::ffi::c_char> = args.iter().map(|arg| arg.as_ptr()).collect();
        let overview = std::ffi::CString::new("Napalm LLVM trace tier").unwrap();
        unsafe {
            inkwell::llvm_sys::support::LLVMParseCommandLineOptions(
                argv.len() as i32,
                argv.as_ptr(),
                overview.as_ptr(),
            );
        }
        Ok(())
    })
    .clone()
}

fn jit_triple() -> String {
    let default = TargetMachine::get_default_triple();
    let triple = default.as_str().to_string_lossy().into_owned();
    // MCJIT's COFF loader is incomplete; ELF objects on a Windows triple keep the
    // Win64 calling convention while using the mature ELF RuntimeDyld path.
    if cfg!(windows) && !triple.ends_with("-elf") {
        format!("{triple}-elf")
    } else {
        triple
    }
}

fn create_host_target_machine(host: &HostInfo) -> Result<TargetMachine, String> {
    let triple = TargetTriple::create(&host.triple);
    let target = Target::from_triple(&triple).map_err(|error| format!("LLVM target lookup failed: {error}"))?;
    target
        .create_target_machine(
            &triple,
            &host.cpu,
            &host.features,
            OptimizationLevel::Aggressive,
            RelocMode::Default,
            CodeModel::JITDefault,
        )
        .ok_or_else(|| "LLVM could not create a host TargetMachine".to_owned())
}

pub(super) fn host_info() -> Result<&'static HostInfo, String> {
    static HOST: OnceLock<Result<HostInfo, String>> = OnceLock::new();
    HOST.get_or_init(|| {
        let started = std::time::Instant::now();
        initialize_llvm()?;
        if jit_events_enabled() {
            eprintln!("[napalm-llvm] LLVM loaded and initialized in {} us", started.elapsed().as_micros());
        }
        let mut host = HostInfo {
            triple: jit_triple(),
            data_layout: String::new(),
            cpu: TargetMachine::get_host_cpu_name().to_string(),
            features: TargetMachine::get_host_cpu_features().to_string(),
        };
        let machine = create_host_target_machine(&host)?;
        host.data_layout = machine
            .get_target_data()
            .get_data_layout()
            .as_str()
            .to_string_lossy()
            .into_owned();
        Ok(host)
    })
    .as_ref()
    .map_err(Clone::clone)
}

// =============================================================================
// Background compiler service
// =============================================================================

/// Everything a worker needs to lower and compile one trace. The manager only
/// clones data: the interpreter thread never loads LLVM, lowers or optimizes.
pub(super) struct LlvmJob {
    pub(super) trace_id: TraceId,
    pub(super) ticket: u64,
    pub(super) symbol: String,
    pub(super) trace: Trace,
    pub(super) exits: Vec<CompiledExitPlan>,
    pub(super) binding_slots: VmBindingSlots,
    pub(super) native_budget: u32,
    /// Profile gathered by the instrumented Cranelift code (PGO), if enabled.
    pub(super) profile: Option<TraceProfile>,
    pub(super) pipeline: String,
    pub(super) slp_vectorize: bool,
    pub(super) dump: bool,
    /// Trace-tree region: when non-empty, `region[0]` is this job's trace (the
    /// single entry) and the others are reachable through native links. All of
    /// them become one LLVM function whose internal links are direct branches.
    pub(super) region: Vec<RegionMemberJob>,
}

/// One member of a region job: data cloned by the manager.
pub(in crate::napalm_tracing_jit) struct RegionMemberJob {
    pub(in crate::napalm_tracing_jit) trace: Trace,
    pub(in crate::napalm_tracing_jit) exits: Vec<CompiledExitPlan>,
    pub(in crate::napalm_tracing_jit) binding_slots: VmBindingSlots,
    pub(in crate::napalm_tracing_jit) profile: Option<TraceProfile>,
}

/// A compilation unit in LIR (whole-function code): `build` produces its
/// functions on the worker (so lowering never runs on the VM thread); they go
/// into one module and `symbol` is the entry to return.
pub(crate) struct LirUnitJob {
    pub(crate) symbol: String,
    pub(crate) build: Box<dyn FnOnce() -> Vec<crate::napalm_lir::Function> + Send>,
    pub(crate) dump: bool,
    /// Answered here rather than on the trace manager's channel.
    pub(crate) reply: Sender<LirUnitDone>,
    /// Caller's identification of the job (echoed back).
    pub(crate) tag: u64,
}

pub(crate) struct LirUnitDone {
    pub(crate) tag: u64,
    pub(crate) result: Result<LlvmCode, String>,
}

/// Work for an LLVM compiler worker.
pub(super) enum LlvmWork {
    Trace(LlvmJob),
    Unit(LirUnitJob),
}

pub(super) struct LlvmDone {
    pub(super) trace: TraceId,
    pub(super) ticket: u64,
    /// LLVM itself could not be loaded or initialized; stop requesting the tier.
    pub(super) unavailable: bool,
    /// The job was a trace-tree region (several traces in one function).
    pub(super) region: bool,
    pub(super) result: Result<LlvmCode, String>,
}

/// Executables set this before tearing down the VM: compiler workers are then
/// detached instead of joined, and `finish_process` exits without running the
/// LLVM DLL's teardown (so a worker killed mid-compile cannot deadlock it).
static DETACH_WORKERS_ON_DROP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LLVM has been (or is being) loaded into this process.
static LLVM_LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn set_detached_shutdown(detach: bool) {
    DETACH_WORKERS_ON_DROP.store(detach, Ordering::Release);
}

/// Terminate the process immediately once LLVM is loaded, skipping DLL/static
/// teardown (clang itself exits this way). Callers must already have dropped
/// the VM so every user-visible buffer is flushed.
pub(super) fn finish_process(code: u8) -> u8 {
    if !LLVM_LOADED.load(Ordering::Acquire) {
        return code;
    }
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(windows)]
    unsafe {
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn TerminateProcess(process: *mut c_void, code: u32) -> i32;
        }
        TerminateProcess(GetCurrentProcess(), code as u32);
    }
    #[cfg(unix)]
    unsafe {
        unsafe extern "C" {
            fn _exit(code: i32) -> !;
        }
        _exit(code as i32);
    }
    #[allow(unreachable_code)]
    code
}

pub(crate) struct LlvmCode {
    pub(crate) address: usize,
    pub(crate) micros: u64,
    pub(crate) optimized_ir: Option<String>,
}

/// Pool of LLVM compiler workers owned by one TracingJit. Each worker owns its
/// own LLVM context and execution engines (LLVM contexts are single-threaded),
/// so generated code lives exactly as long as this service. Workers are spawned
/// lazily as the queue grows, up to `max_workers`.
pub(crate) struct LlvmService {
    jobs: Option<Sender<LlvmWork>>,
    queue: Arc<Mutex<Receiver<LlvmWork>>>,
    done_tx: Sender<LlvmDone>,
    done: Receiver<LlvmDone>,
    /// Set by a worker after each result; read by the native dispatcher
    /// (`TraceActivation::tier_up_pending`), cleared by the manager.
    ready: Arc<AtomicU32>,
    /// Set on drop: queued jobs are skipped.
    cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Jobs submitted and not yet answered.
    pending: Arc<AtomicUsize>,
    workers: Vec<std::thread::JoinHandle<()>>,
    max_workers: usize,
}

impl LlvmService {
    pub(super) fn spawn() -> Result<Self, String> {
        let (jobs_tx, jobs_rx) = std::sync::mpsc::channel::<LlvmWork>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<LlvmDone>();
        let max_workers = std::env::var("NAPALM_LLVM_THREADS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, |cores| (cores.get() / 2).clamp(1, 4))
            })
            .max(1);
        Ok(Self {
            jobs: Some(jobs_tx),
            queue: Arc::new(Mutex::new(jobs_rx)),
            done_tx,
            done: done_rx,
            ready: Arc::new(AtomicU32::new(0)),
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            pending: Arc::new(AtomicUsize::new(0)),
            workers: Vec::new(),
            max_workers,
        })
    }

    fn spawn_worker(&mut self) -> Result<(), String> {
        let (queue, done, ready, cancel, pending) = (
            self.queue.clone(),
            self.done_tx.clone(),
            self.ready.clone(),
            self.cancel.clone(),
            self.pending.clone(),
        );
        let worker = std::thread::Builder::new()
            .name(format!("napalm-llvm-jit-{}", self.workers.len()))
            .stack_size(16 << 20)
            .spawn(move || llvm_worker_main(queue, done, ready, cancel, pending))
            .map_err(|error| format!("cannot spawn LLVM compiler thread: {error}"))?;
        self.workers.push(worker);
        Ok(())
    }

    pub(super) fn ready_flag(&self) -> *const u32 {
        self.ready.as_ptr() as *const u32
    }

    pub(super) fn clear_ready(&self) {
        self.ready.store(0, Ordering::Release);
    }

    pub(super) fn submit(&mut self, job: LlvmJob) -> Result<(), String> {
        self.send(LlvmWork::Trace(job))
    }

    /// Queue a LIR unit; its result arrives on `job.reply`.
    pub(crate) fn submit_unit(&mut self, job: LirUnitJob) -> Result<(), String> {
        self.send(LlvmWork::Unit(job))
    }

    fn send(&mut self, job: LlvmWork) -> Result<(), String> {
        let outstanding = self.pending.fetch_add(1, Ordering::AcqRel) + 1;
        let sent = self
            .jobs
            .as_ref()
            .ok_or_else(|| "LLVM compiler service stopped".to_owned())
            .and_then(|jobs| jobs.send(job).map_err(|_| "LLVM compiler threads terminated".to_owned()));
        if let Err(error) = sent {
            self.pending.fetch_sub(1, Ordering::AcqRel);
            return Err(error);
        }
        // Grow the pool while every worker already has a job.
        if self.workers.is_empty() || (outstanding > self.workers.len() && self.workers.len() < self.max_workers) {
            if let Err(error) = self.spawn_worker() {
                if self.workers.is_empty() {
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    pub(super) fn try_recv(&self) -> Option<LlvmDone> {
        self.done.try_recv().ok()
    }

    pub(super) fn recv(&self) -> Option<LlvmDone> {
        self.done.recv().ok()
    }
}

impl Drop for LlvmService {
    fn drop(&mut self) {
        // Closing the job channel stops the workers, which then free their
        // engines. The owning TracingJit is being dropped, so no native code can
        // still reference LLVM-generated functions. Libraries/tests join, so a
        // worker is never killed inside LLVM; executables opt into detaching and
        // then leave through `finish_process`, which skips LLVM's teardown.
        self.cancel.store(true, Ordering::Release);
        self.jobs.take();
        let workers = std::mem::take(&mut self.workers);
        if !DETACH_WORKERS_ON_DROP.load(Ordering::Acquire) {
            for worker in workers {
                let _ = worker.join();
            }
        }
    }
}

fn llvm_worker_main(
    queue: Arc<Mutex<Receiver<LlvmWork>>>,
    done: Sender<LlvmDone>,
    ready: Arc<AtomicU32>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    pending: Arc<AtomicUsize>,
) {
    // LLVM is loaded here, never on the interpreter thread.
    // Nothing may call into LLVM when the library could not be loaded, so the
    // context exists only after a successful set-up.
    let setup = host_info().and_then(|host| {
        let machine = create_host_target_machine(host)?;
        let context: &'static Context = Box::leak(Box::new(Context::create()));
        Ok((host, machine, context))
    });
    {
        let mut engines: Vec<(Module<'static>, ExecutionEngine<'static>)> = Vec::new();
        loop {
            let job = queue.lock().recv();
            let Ok(job) = job else { break; };
            if cancel.load(Ordering::Acquire) {
                pending.fetch_sub(1, Ordering::AcqRel);
                break;
            }
            let job = match job {
                LlvmWork::Trace(job) => job,
                LlvmWork::Unit(unit) => {
                    let LirUnitJob { symbol, build, dump, reply, tag } = unit;
                    let result = match &setup {
                        Ok((host, machine, context)) => {
                            compile_lir_unit(context, host, machine, &symbol, build(), dump, &mut engines)
                        }
                        Err(error) => Err(error.clone()),
                    };
                    pending.fetch_sub(1, Ordering::AcqRel);
                    // The requester may be gone (VM dropped); nothing to do.
                    let _ = reply.send(LirUnitDone { tag, result });
                    continue;
                }
            };
            let (result, unavailable) = match &setup {
                Ok((host, machine, context)) => (compile_job(context, host, machine, &job, &mut engines), false),
                Err(error) => (Err(error.clone()), true),
            };
            pending.fetch_sub(1, Ordering::AcqRel);
            if done
                .send(LlvmDone {
                    trace: job.trace_id,
                    ticket: job.ticket,
                    unavailable,
                    region: job.region.len() > 1,
                    result,
                })
                .is_err()
            {
                break;
            }
            ready.store(1, Ordering::Release);
        }
        drop(engines);
    }
    // Every module/engine borrowing the context is gone.
    if let Ok((_, _, context)) = setup {
        unsafe { drop(Box::from_raw(context as *const Context as *mut Context)) };
    }
}

/// Final cleanup after O3 is useful for a trace: a large number of predicted-cold
/// side-exit blocks and scalar-replacement temporaries are exposed by inlining,
/// loop rotation, and unrolling in the default optimizer. Never run O3 twice:
/// the LLVM documentation warns that repeated O3 can grow code excessively.
///
/// A nondefault pipeline is owned by the caller and is left completely intact.
fn effective_optimization_pipeline(requested: &str) -> String {
    if requested != "default<O3>" {
        return requested.to_owned();
    }

    // These are standard new-PM passes (LLVM 19+). The first phase maximizes
    // SROA/CFG folding opportunities before vectorization and loop transforms.
    // After O3, finish with a second scalar cleanup to remove instructions
    // made redundant by loop and CFG transformations.
    "function(sroa,early-cse,instcombine<no-verify-fixpoint>,simplifycfg),default<O3>,function(aggressive-instcombine,gvn,dse,instcombine<no-verify-fixpoint>,simplifycfg)".to_owned()
}

fn compile_job(
    context: &'static Context,
    host: &HostInfo,
    machine: &TargetMachine,
    job: &LlvmJob,
    engines: &mut Vec<(Module<'static>, ExecutionEngine<'static>)>,
) -> Result<LlvmCode, String> {
    compile_trace_through_lir(context, host, machine, job, engines, std::time::Instant::now())
}

/// The host as the LIR LLVM backend's target description.
fn lir_target(host: &HostInfo) -> crate::napalm_lir::llvm::LlvmTarget<'_> {
    crate::napalm_lir::llvm::LlvmTarget {
        data_layout: &host.data_layout,
        triple: &host.triple,
        cpu: &host.cpu,
        features: &host.features,
    }
}

/// A trace (or region) job lowered by `lower::trace_lir` (the lowering the
/// Cranelift tier uses), optimized by the LIR pipeline and emitted by the LIR
/// LLVM backend. The LLVM tier is not instrumented: the profile counters'
/// binding is left out of the lowering, and the measured profile becomes
/// branch weights instead.
fn compile_trace_through_lir(
    context: &'static Context,
    host: &HostInfo,
    machine: &TargetMachine,
    job: &LlvmJob,
    engines: &mut Vec<(Module<'static>, ExecutionEngine<'static>)>,
    started: std::time::Instant,
) -> Result<LlvmCode, String> {
    let _scratch = crate::napalm_arena::StageArena::enter("lir-llvm");
    let uninstrumented = |slots: &VmBindingSlots| {
        let mut slots = slots.clone();
        slots.remove(&VmBindingKey::new(VmBindingKind::ProfileCounters, 0));
        slots
    };
    let members: crate::napalm_arena::ScratchVec<CraneliftFunctionMember<'_>> = if job.region.len() > 1 {
        job.region.iter().map(|member| CraneliftFunctionMember {
            trace: &member.trace,
            exit_plans: &member.exits,
            vm_binding_slots: uninstrumented(&member.binding_slots),
            profile: member.profile.as_ref(),
        }).collect()
    } else {
        crate::scratch_vec![CraneliftFunctionMember {
            trace: &job.trace,
            exit_plans: &job.exits,
            vm_binding_slots: uninstrumented(&job.binding_slots),
            profile: job.profile.as_ref(),
        }]
    };
    let options = TracingJitOptions { native_loop_iteration_budget: job.native_budget, ..TracingJitOptions::default() };
    let mut function = trace_lir(&members, &options, true).map_err(|error| error.to_string())?;
    function.name = job.symbol.as_str().into();
    let function = crate::napalm_lir::optimizing::optimized(function);
    let ir = crate::napalm_lir::llvm::emit_module_scratch(&[&function], &lir_target(host));
    if job.dump {
        eprintln!("[napalm-llvm] generated {} (LIR):\n{ir}", job.symbol);
    }
    compile_ir(context, machine, &job.symbol, &ir, &job.pipeline, job.slp_vectorize, job.dump, engines, started)
}

/// Lower a LIR unit to LLVM IR and compile it like a trace (same pipeline).
fn compile_lir_unit(
    context: &'static Context,
    host: &HostInfo,
    machine: &TargetMachine,
    symbol: &str,
    functions: Vec<crate::napalm_lir::Function>,
    dump: bool,
    engines: &mut Vec<(Module<'static>, ExecutionEngine<'static>)>,
) -> Result<LlvmCode, String> {
    let started = std::time::Instant::now();
    let _scratch = crate::napalm_arena::StageArena::enter("lir-llvm");
    let functions: crate::napalm_arena::ScratchVec<&crate::napalm_lir::Function> = functions.iter().collect();
    let ir = crate::napalm_lir::llvm::emit_module_scratch(&functions, &lir_target(host));
    if dump {
        eprintln!("[napalm-llvm] generated {symbol}:\n{ir}");
    }
    compile_ir(context, machine, symbol, &ir, "default<O3>", false, dump, engines, started)
}

fn compile_ir(
    context: &'static Context,
    machine: &TargetMachine,
    symbol: &str,
    ir: &str,
    pipeline: &str,
    slp_vectorize: bool,
    dump: bool,
    engines: &mut Vec<(Module<'static>, ExecutionEngine<'static>)>,
    started: std::time::Instant,
) -> Result<LlvmCode, String> {
    let lowered = started.elapsed();
    let buffer = MemoryBuffer::create_from_memory_range_copy(ir.as_bytes(), symbol);
    let module = context
        .create_module_from_ir(buffer)
        .map_err(|error| format!("LLVM IR parse error: {error}"))?;
    module.verify().map_err(|error| format!("LLVM IR verification failed: {error}"))?;
    let parsed = started.elapsed();

    let pipeline = effective_optimization_pipeline(pipeline);
    let options = PassBuilderOptions::create();
    options.set_verify_each(cfg!(debug_assertions));
    options.set_loop_interleaving(true);
    options.set_loop_vectorization(true);
    // See initialize_llvm: SLP is additionally gated by `-vectorize-slp`.
    options.set_loop_slp_vectorization(slp_vectorize);
    options.set_loop_unrolling(true);
    options.set_merge_functions(true);
    module
        .run_passes(&pipeline, machine, options)
        .map_err(|error| format!("LLVM pass pipeline `{pipeline}` failed: {error}"))?;
    // Catch invalid IR after the custom passes, before MCJIT code generation.
    if cfg!(debug_assertions) {
        module.verify().map_err(|error| format!("post-optimization LLVM verification failed: {error}"))?;
    }
    let optimized = started.elapsed();

    let optimized_ir = dump.then(|| module.print_to_string().to_string());
    if let Some(text) = &optimized_ir {
        eprintln!("[napalm-llvm] optimized {symbol}:\n{text}");
    }

    let engine = module
        .create_jit_execution_engine(OptimizationLevel::Aggressive)
        .map_err(|error| format!("cannot create LLVM MCJIT engine: {error}"))?;
    let engine_ready = started.elapsed();
    let address = engine
        .get_function_address(symbol)
        .map_err(|error| format!("LLVM did not produce {symbol}: {error}"))?;
    if address == 0 {
        return Err(format!("LLVM produced a null entry for {symbol}"));
    }
    if jit_events_enabled() {
        eprintln!(
            "[napalm-llvm] {symbol} lower {} us, parse+verify {} us, O3 {} us, engine {} us, codegen {} us (ir {} bytes)",
            lowered.as_micros(),
            (parsed - lowered).as_micros(),
            (optimized - parsed).as_micros(),
            (engine_ready - optimized).as_micros(),
            (started.elapsed() - engine_ready).as_micros(),
            ir.len()
        );
    }
    engines.push((module, engine));
    Ok(LlvmCode {
        address,
        micros: started.elapsed().as_micros().min(u64::MAX as u128) as u64,
        optimized_ir,
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Reads two cells, conditionally on an identity test, and stores into one
    /// (a write barrier path).
    fn cell_test_trace() -> Trace {
        use crate::napalm_trace_ir::{ExitReason, TraceAnchor, TraceBuilder, TraceKind, TraceTerminator};
        let anchor = TraceAnchor { kind: TraceKind::Entry, location: TraceLocation::new(FuncId(0), BytecodePc(0)) };
        let mut builder = TraceBuilder::new(TraceId(12345), anchor);
        let a = builder.read_slot(FrameSlot::General(Reg(0)), TraceType::Any, TraceRep::Tagged);
        let b = builder.read_slot(FrameSlot::General(Reg(1)), TraceType::Any, TraceRep::Tagged);
        let exit = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
        let equal = builder.emit1(TraceInst::RefEq { lhs: a, rhs: b }, TraceType::Bool, TraceRep::Bool);
        let when_true = builder.constant(TraceConstant::Bool(true));
        let when_false = builder.constant(TraceConstant::Bool(false));
        let tagged = builder.emit1(
            TraceInst::Select { condition: equal, if_true: when_true, if_false: when_false },
            TraceType::Bool, TraceRep::Tagged,
        );
        builder.emit0(TraceInst::GuardFalsey { value: tagged, exit });
        builder.emit1(TraceInst::HeapLoadCell { cell: a, exit }, TraceType::Any, TraceRep::Tagged);
        builder.emit0(TraceInst::HeapStoreCell { cell: b, value: a, exit });
        builder.emit1(TraceInst::HeapLoadCell { cell: a, exit }, TraceType::Any, TraceRep::Tagged);
        builder.set_terminator(TraceTerminator::Exit(exit));
        builder.finish().expect("cell trace is valid")
    }

    fn compile_text(symbol: &str, ir: &str) -> LlvmCode {
        let host = host_info().expect("LLVM host");
        let machine = create_host_target_machine(host).expect("target machine");
        let context: &'static Context = Box::leak(Box::new(Context::create()));
        let mut engines = Vec::new();
        let code = compile_ir(context, &machine, symbol, ir, crate::napalm_tracing_jit::NAPALM_TRACE_PIPELINE,
            false, false, &mut engines, std::time::Instant::now()).expect("compiles");
        std::mem::forget(engines); // the leaked test context outlives them
        code
    }

    /// The trace job path: shared lowering, LIR passes, LIR LLVM backend.
    #[test]
    fn profiled_trace_lir_carries_memory_classes_scopes_and_pgo_and_compiles() {
        let trace = cell_test_trace();
        let plans = trace.exits.iter().map(|exit| CompiledExitPlan::from_exit(&trace, exit).unwrap()).collect::<Vec<_>>();
        let profile = TraceProfile {
            entries: 1_000,
            iterations: 250_000,
            exit_hits: (0..plans.len()).map(|exit| if exit == 0 { 990 } else { 0 }).collect(),
        };
        let host = host_info().expect("LLVM host");
        let lower = |profile: Option<&TraceProfile>| {
            let member = CraneliftFunctionMember {
                trace: &trace,
                exit_plans: &plans,
                vm_binding_slots: collect_vm_bindings(&trace).2,
                profile,
            };
            let mut function = trace_lir(&[member], &TracingJitOptions::default(), true).expect("lowering");
            function.name = "lir_trace".into();
            let function = crate::napalm_lir::optimizing::optimized(function);
            crate::napalm_lir::llvm::emit_module(&[&function], &lir_target(host))
        };
        let ir = lower(Some(&profile));
        assert!(ir.contains("!tbaa !"), "memory classes: {ir}");
        assert!(ir.contains("!noalias !"), "write-barrier scope: {ir}");
        assert!(ir.contains("!\"function_entry_count\", i64 1000"), "{ir}");
        assert!(ir.contains("!\"ProfileSummary\""), "{ir}");
        assert!(ir.contains("branch_weights\", i32 990"), "measured exit weight: {ir}");
        assert!(ir.contains("dereferenceable("), "activation pointer facts: {ir}");
        assert_ne!(compile_text("lir_trace", &ir).address, 0);
        let plain = lower(None);
        assert!(!plain.contains("function_entry_count") && !plain.contains("ProfileSummary"), "{plain}");
    }

    /// The LLVM tier's LIR for `trace` (before the LIR passes).
    fn trace_function(trace: &Trace, slots: Option<VmBindingSlots>) -> crate::napalm_lir::Function {
        let plans = trace.exits.iter().map(|exit| CompiledExitPlan::from_exit(trace, exit).unwrap()).collect::<Vec<_>>();
        let member = CraneliftFunctionMember {
            trace,
            exit_plans: &plans,
            vm_binding_slots: slots.unwrap_or_else(|| collect_vm_bindings(trace).2),
            profile: None,
        };
        let mut function = trace_lir(&[member], &TracingJitOptions::default(), true).expect("lowering");
        function.name = "proof_trace".into();
        function
    }

    /// The LLVM text of `trace` through the LIR passes; checked to parse and
    /// verify.
    fn trace_text(trace: &Trace, slots: Option<VmBindingSlots>) -> String {
        let function = crate::napalm_lir::optimizing::optimized(trace_function(trace, slots));
        let ir = crate::napalm_lir::llvm::emit_module(&[&function], &lir_target(host_info().expect("LLVM host")));
        let context = Context::create();
        let module = context
            .create_module_from_ir(MemoryBuffer::create_from_memory_range_copy(ir.as_bytes(), "proof"))
            .unwrap_or_else(|error| panic!("{error}\n{ir}"));
        module.verify().unwrap_or_else(|error| panic!("{error}\n{ir}"));
        ir
    }

    /// Loads cell `a`, stores into cell `b`, loads `a` again; optionally
    /// after an executed `a == b` is-false guard.
    fn identity_test_trace(with_guard: bool) -> Trace {
        use crate::napalm_trace_ir::{ExitReason, TraceAnchor, TraceBuilder, TraceKind, TraceTerminator};
        let anchor = TraceAnchor { kind: TraceKind::Entry, location: TraceLocation::new(FuncId(0), BytecodePc(0)) };
        let mut builder = TraceBuilder::new(TraceId(12346), anchor);
        let a = builder.read_slot(FrameSlot::General(Reg(0)), TraceType::Any, TraceRep::Tagged);
        let b = builder.read_slot(FrameSlot::General(Reg(1)), TraceType::Any, TraceRep::Tagged);
        let exit = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
        if with_guard {
            let equal = builder.emit1(TraceInst::RefEq { lhs: a, rhs: b }, TraceType::Bool, TraceRep::Bool);
            let when_true = builder.constant(TraceConstant::Bool(true));
            let when_false = builder.constant(TraceConstant::Bool(false));
            let tagged = builder.emit1(
                TraceInst::Select { condition: equal, if_true: when_true, if_false: when_false },
                TraceType::Bool, TraceRep::Tagged,
            );
            builder.emit0(TraceInst::GuardFalsey { value: tagged, exit });
        }
        builder.emit1(TraceInst::HeapLoadCell { cell: a, exit }, TraceType::Any, TraceRep::Tagged);
        let null = builder.constant(TraceConstant::Null);
        builder.emit0(TraceInst::HeapStoreCell { cell: b, value: null, exit });
        builder.emit1(TraceInst::HeapLoadCell { cell: a, exit }, TraceType::Any, TraceRep::Tagged);
        builder.set_terminator(TraceTerminator::Exit(exit));
        builder.finish().expect("identity trace is valid")
    }

    /// An executed reference-inequality guard puts the accesses of the two
    /// objects in disjoint alias scopes, and the store through `b` no
    /// longer kills the forwarded load of `a`.
    #[test]
    fn reference_inequality_guard_scopes_accesses_and_keeps_forwarding() {
        let guarded = trace_function(&identity_test_trace(true), None);
        assert!(!guarded.access_scopes.is_empty(), "identity scopes");
        // Load a, store b, load a: the second load is forwarded from the first.
        let loads = |function: &crate::napalm_lir::Function, region: u32| function.insts.iter()
            .filter(|node| matches!(node.data, crate::napalm_lir::InstData::Load { flags, .. } if flags.alias_region == Some(region)))
            .count();
        // The cell store is the one storing `null`.
        let cell = |function: &crate::napalm_lir::Function| function.insts.iter().find_map(|node| match node.data {
            crate::napalm_lir::InstData::Store { flags, value, .. } => function.insts.iter()
                .any(|def| def.results.first() == Some(&value)
                    && matches!(def.data, crate::napalm_lir::InstData::Iconst { imm, .. } if imm == TAG_NULL as i64))
                .then_some(flags.alias_region)
                .flatten(),
            _ => None,
        }).expect("cell store");
        assert_eq!(loads(&guarded, cell(&guarded)), 1, "forwarded across the store");
        let ir = trace_text(&identity_test_trace(true), None);
        assert!(ir.contains("napalm lir proof scope"), "{ir}");
        assert!(ir.contains("!alias.scope !") && ir.contains("!noalias !"), "{ir}");
    }

    #[test]
    fn speculative_identity_guard_is_bounded_and_switchable() {
        let ir = trace_text(&identity_test_trace(false), None);
        if std::env::var("NAPALM_LLVM_NOALIAS_GUARDS").ok().as_deref() == Some("0") {
            assert!(!ir.contains("napalm lir proof scope"), "{ir}");
        } else {
            assert!(ir.contains("napalm lir proof scope"), "{ir}");
        }
        // The Cranelift tier never speculates (it has no use for scopes).
        let trace = identity_test_trace(false);
        let plans = trace.exits.iter().map(|exit| CompiledExitPlan::from_exit(&trace, exit).unwrap()).collect::<Vec<_>>();
        let member = CraneliftFunctionMember {
            trace: &trace, exit_plans: &plans, vm_binding_slots: collect_vm_bindings(&trace).2, profile: None,
        };
        let cranelift = trace_lir(&[member], &TracingJitOptions::default(), false).expect("lowering");
        assert!(cranelift.access_scopes.is_empty() && cranelift.alias_scopes.is_empty());
    }

    #[test]
    fn bounds_guard_emits_a_dominated_range_assumption() {
        use crate::napalm_trace_ir::{ExitReason, TraceAnchor, TraceBuilder, TraceKind, TraceTerminator};
        let anchor = TraceAnchor { kind: TraceKind::Entry, location: TraceLocation::new(FuncId(0), BytecodePc(0)) };
        let mut builder = TraceBuilder::new(TraceId(60001), anchor);
        let index = builder.read_slot(FrameSlot::General(Reg(0)), TraceType::Int32, TraceRep::Int32);
        let length = builder.read_slot(FrameSlot::General(Reg(1)), TraceType::Int32, TraceRep::Int32);
        let exit = builder.add_side_exit(ExitReason::GuardBounds, BytecodePc(0));
        builder.emit0(TraceInst::GuardBounds { index, length, exit });
        builder.set_terminator(TraceTerminator::Exit(exit));
        let ir = trace_text(&builder.finish().expect("well-formed guarded trace"), None);
        let assume = ir.find("call void @llvm.assume(i1 %").expect("assumption");
        let guard = ir.find("br i1 ").expect("guard");
        assert!(assume > guard, "the assumption follows its guard: {ir}");
    }

    /// The first shaped load of an epoch-free loop guards the shape once, in
    /// the preheader (with its assumption); the sidecar entry gets its
    /// dereferenceability bundle.
    #[test]
    fn first_shaped_load_hoists_its_shape_guard_to_the_preheader() {
        use crate::napalm_trace_ir::{ExitReason, TraceAnchor, TraceBuilder, TraceKind, TraceTerminator};
        let anchor = TraceAnchor { kind: TraceKind::Entry, location: TraceLocation::new(FuncId(0), BytecodePc(0)) };
        let mut builder = TraceBuilder::new(TraceId(60004), anchor);
        let map = builder.read_slot(FrameSlot::General(Reg(0)), TraceType::Any, TraceRep::Tagged);
        let key = builder.read_slot(FrameSlot::General(Reg(1)), TraceType::Any, TraceRep::Tagged);
        let exit = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
        builder.emit1(
            TraceInst::HeapMapGetShaped { map, key, expected_key: b"x".to_vec(), shape: 17, slot: 0, exit },
            TraceType::Any, TraceRep::Tagged,
        );
        builder.add_native_budget_exit(BytecodePc(0));
        builder.set_terminator(TraceTerminator::LoopBack);
        let trace = builder.finish().expect("well-formed shaped-map loop");
        let mut slots = VmBindingSlots::default();
        slots.insert(VmBindingKey::new(VmBindingKind::ShapeId, 17), 0);
        slots.insert(VmBindingKey::new(VmBindingKind::DenseSlot, 0), 1);
        let function = trace_function(&trace, Some(slots.clone()));
        let assumes: Vec<_> = function.insts.iter()
            .filter(|node| matches!(node.data, crate::napalm_lir::InstData::Assume { .. }))
            .collect();
        assert_eq!(assumes.len(), 1, "the shape is guarded once");
        // Hoisted: the guard's block is on no cycle (not in the loop body).
        let successors = |block: crate::napalm_lir::Block| function.blocks[block.index()].insts.last()
            .map(|&last| function.insts[last.index()].data.edges().iter().map(|edge| edge.block).collect::<Vec<_>>())
            .unwrap_or_default();
        let start = assumes[0].block;
        let mut stack = successors(start);
        let mut seen = vec![false; function.blocks.len()];
        while let Some(block) = stack.pop() {
            assert_ne!(block, start, "shape guard left in the loop body");
            if !std::mem::replace(&mut seen[block.index()], true) { stack.extend(successors(block)); }
        }
        let ir = trace_text(&trace, Some(slots));
        assert!(ir.contains("[ \"dereferenceable\"(ptr"), "{ir}");
    }

    /// `Trace::no_signed_wrap` becomes `add nsw` only on the exact operation
    /// it was proven for.
    #[test]
    fn proven_induction_step_gets_nsw_only_on_its_proven_shape() {
        use crate::napalm_ir::IntBinOp;
        use crate::napalm_trace_ir::{NoSignedWrap, TraceAnchor, TraceBuilder, TraceKind, TraceTerminator};
        let lower = |listed: bool, rewritten_after_proof: bool| {
            let anchor = TraceAnchor { kind: TraceKind::Loop, location: TraceLocation::new(FuncId(0), BytecodePc(0)) };
            let mut builder = TraceBuilder::new(TraceId(60005), anchor);
            let slot = FrameSlot::General(Reg(0));
            let start = builder.read_slot(slot, TraceType::Int32, TraceRep::Int32);
            let phi = builder.add_loop_phi(slot, start, TraceType::Int32, TraceRep::Int32);
            let other = builder.read_slot(FrameSlot::General(Reg(1)), TraceType::Int32, TraceRep::Int32);
            let step = builder.constant(TraceConstant::Int32(3));
            let next = builder.emit1(TraceInst::IntBinary { op: IntBinOp::Add, lhs: phi, rhs: step },
                TraceType::Int32, TraceRep::Int32);
            builder.write_slot(slot, next);
            builder.set_loop_backedge(phi, next).unwrap();
            builder.add_native_budget_exit(BytecodePc(0));
            builder.set_terminator(TraceTerminator::LoopBack);
            let mut trace = builder.finish().expect("well-formed induction loop");
            let add = trace.nodes.iter().position(|node| matches!(node.kind, TraceInst::IntBinary { .. })).unwrap();
            if listed {
                trace.no_signed_wrap.push(NoSignedWrap { node: add, op: IntBinOp::Add, lhs: phi, rhs: step });
            }
            if rewritten_after_proof {
                trace.nodes[add].kind = TraceInst::IntBinary { op: IntBinOp::Add, lhs: phi, rhs: other };
            }
            trace_text(&trace, None)
        };
        let proven = lower(true, false);
        assert!(proven.contains("add nsw i32"), "{proven}");
        let unlisted = lower(false, false);
        assert!(!unlisted.contains(" nsw "), "{unlisted}");
        let reshaped = lower(true, true);
        assert!(!reshaped.contains(" nsw "), "{reshaped}");
    }

    #[test]
    fn custom_llvm_pipeline_is_preserved() {
        assert_eq!(effective_optimization_pipeline("default<O2>"), "default<O2>");
        assert!(effective_optimization_pipeline("default<O3>").contains("default<O3>"));
    }

    #[test]
    fn llvm_compiles_and_runs_a_trace_shaped_function() {
        let host = host_info().expect("LLVM host");
        let symbol = "napalm_llvm_smoke";
        let ir = format!(
            "target datalayout = \"{}\"\ntarget triple = \"{}\"\n\
             define i32 @{symbol}(ptr %act, ptr %links) {{\n\
             entry:\n  %v = load i32, ptr %links, align 4\n  %r = add i32 %v, 40\n  ret i32 %r\n}}\n",
            host.data_layout, host.triple
        );
        let code = compile_text(symbol, &ir);
        let function: NativeTraceFn = unsafe { std::mem::transmute(code.address) };
        let links = [2u32];
        let result = unsafe { function(std::ptr::null_mut(), links.as_ptr()) };
        assert_eq!(result, 42);
    }
}
