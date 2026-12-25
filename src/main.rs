//! Napalm VM executable entry point.
//!
//! Expected layout:
//!
//! ```text
//! src/
//! ├── main.rs
//! ├── napalm_front.rs
//! ├── napalm_builtin.rs
//! ├── napalm_lowerer.rs
//! ├── napalm_ir.rs
//! ├── napalm_bytecode.rs
//! ├── napalm_bytecodecompiler.rs
//! ├── napalm_gc.rs
//! └── napalm_interpreter.rs
//! ```
//!
//! Usage:
//!
//! ```text
//! cargo run -- path/to/program.nap
//! cargo run -- path/to/program.burning
//! cargo run -- --build path/to/program.napalm     # writes program.burning
//! cargo run -- --compile path/to/program.napalm   # also writes program(.exe)
//! ```
//!
//! The pipeline is:
//!
//! ```text
//! entry source
//!   -> static module graph resolution (@lib / @std / relative)
//!   -> tokenizer/parser for every module
//!   -> ASTs
//!   -> one multi-module dynamic HIR program
//!   -> HIR optimization passes
//!   -> register bytecode
//!   -> interpreter / tracing JIT (or .burning artifact with --build)
//! ```

#![allow(warnings)]
// Nightly-only branch-weight and cache hints (`std::hint::{likely, unlikely,
// cold_path, prefetch_read, prefetch_write}`), used by the interpreter hot paths.
#![feature(likely_unlikely)]
#![feature(hint_prefetch)]
#![feature(allocator_api)]
#![feature(btreemap_alloc)]

#![feature(explicit_tail_calls)]
#![feature(rust_preserve_none_cc)]

pub mod napalm_arena;
pub mod napalm_builtin;
pub mod napalm_burning;
pub mod napalm_bytes;
pub mod napalm_collections;
pub mod napalm_bytecode;
pub mod napalm_bytecodecompiler;
pub mod napalm_bytecode_optimizer;
#[cfg(feature = "opcode-profile")]
mod napalm_opcode_profile;
pub mod napalm_front;
pub mod napalm_front_main;
pub mod napalm_mx_front;
pub mod napalm_mx_lowerer;
pub mod napalm_mx_sqlite;
pub mod napalm_mx_schema;
pub mod napalm_mx_ir;
pub mod napalm_mx_ir_optimizer;
pub mod napalm_mx_ir_optimizing;
pub mod napalm_gc;
pub mod napalm_interner;
pub mod napalm_ir;
pub mod napalm_lir;
pub mod napalm_lowerer;
pub mod napalm_modules;
pub mod napalm_trace_ir;
pub mod napalm_trace_ir_optimizer;
pub mod napalm_trace_ir_optimizing;
pub mod napalm_interpreter;
pub mod napalm_tracing_jit;
pub mod napalm_ir_optimizer;
pub mod napalm_ir_optimizing;
pub mod napalm_ir_escape;
pub mod napalm_pipeline;
pub mod napalm_build_pipeline;
pub mod napalm_standalone;

#[cfg(test)]
#[path = "tests/compiler_perf.rs"]
mod compiler_perf;

use std::env;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use mimalloc::MiMalloc;

use crate::napalm_interpreter::{ExecutionResult, Interpreter};
use crate::napalm_ir::Program;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const EXIT_SUCCESS: u8 = 0;
const EXIT_COMPILE_ERROR: u8 = 1;
const EXIT_USAGE_ERROR: u8 = 2;
const EXIT_IO_ERROR: u8 = 3;
const EXIT_RUNTIME_ERROR: u8 = 4;

/// `NAPALM_CRASH_TRACE=1`: report a native crash (exception code, faulting
/// address, thread and a backtrace) on stderr before the process dies.
/// Diagnostics only; symbols need a build with debug line tables.
#[cfg(windows)]
fn install_crash_trace() {
    if std::env::var_os("NAPALM_CRASH_TRACE").is_none() { return; }
    #[repr(C)]
    struct ExceptionRecord {
        code: u32,
        flags: u32,
        record: *mut ExceptionRecord,
        address: *mut std::ffi::c_void,
        parameter_count: u32,
        information: [usize; 15],
    }
    #[repr(C)]
    struct ExceptionPointers { record: *mut ExceptionRecord, context: *mut std::ffi::c_void }
    type Filter = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<Filter>) -> Option<Filter>;
    }
    unsafe extern "system" fn report(info: *mut ExceptionPointers) -> i32 {
        let record = unsafe { &*(*info).record };
        eprintln!("[napalm-crash] exception {:#x} at {:p} (thread {:?}) access={:#x} target={:#x}",
            record.code, record.address, std::thread::current().name(),
            record.information[0], record.information[1]);
        eprintln!("{}", std::backtrace::Backtrace::force_capture());
        0 // EXCEPTION_CONTINUE_SEARCH: the process still terminates.
    }
    unsafe { SetUnhandledExceptionFilter(Some(report)); }
}

#[cfg(not(windows))]
fn install_crash_trace() {}

fn main() -> ExitCode {
    install_crash_trace();
    // Never let process exit wait for (or tear down) background LLVM compilers.
    napalm_tracing_jit::use_fast_process_exit();
    let code = run(); // drops the VM, flushing all program output
    napalm_standalone::finish_pending_extraction();
    ExitCode::from(napalm_tracing_jit::finish_process(code))
}

fn run() -> u8 {
    // A standalone executable (`--compile` output) runs its embedded artifact;
    // every command-line argument belongs to the program.
    match napalm_standalone::init() {
        Ok(true) => return run_embedded(),
        Ok(false) => {}
        Err(error) => {
            eprintln!("invalid standalone executable: {error}");
            return EXIT_COMPILE_ERROR;
        }
    }

    let command_line = match parse_command_line() {
        Ok(options) => options,
        Err(()) => return EXIT_USAGE_ERROR,
    };
    let source_path = command_line.source_path;

    if cfg!(debug_assertions) {
        eprintln!("Debug build: use `cargo run --release -- <file.nap>` for performance measurements.");
    }

    if source_path.extension() == Some(OsStr::new("burning")) {
        if command_line.mode == Mode::Build {
            eprintln!("usage error: --build requires a source file, not a .burning artifact");
            return EXIT_USAGE_ERROR;
        }
        let bytes = match std::fs::read(&source_path) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!("failed to read '{}': {error}", source_path.display());
                return EXIT_IO_ERROR;
            }
        };
        let artifact = match napalm_burning::decode(&bytes) {
            Ok(artifact) => artifact,
            Err(error) => {
                eprintln!("invalid burning artifact '{}': {error}", source_path.display());
                return EXIT_COMPILE_ERROR;
            }
        };
        // `--compile app.burning` embeds an existing, validated artifact as is.
        if command_line.mode == Mode::Compile {
            return write_standalone(&source_path, &bytes);
        }
        return execute_program(
            &artifact.program,
            artifact.bootstrap.entry,
            &artifact.bootstrap.module_name,
            &artifact.bootstrap.builtins,
        );
    }

    // -------------------------------------------------------------------------
    // Module graph: resolve -> parse -> lower every statically named module.
    // -------------------------------------------------------------------------

    // The VM runs from the bytecode alone. The HIR and the parsed module graph
    // live in this block, so they are freed before execution starts instead of
    // staying allocated for the whole run.
    let (bytecode, entry, module_name, builtin_manifest) = {
    let mut hir = Program::new();
    let builtin_manifest = napalm_builtin::install_hir_builtins(&mut hir);
    let modules = match napalm_modules::compile_module_graph(&mut hir, &source_path) {
        Ok(modules) => modules,
        Err(error) => {
            if let Err(render_error) = error.emit() {
                eprintln!("error: failed to render module diagnostics: {render_error}");
                return EXIT_IO_ERROR;
            }
            return match error.kind() {
                napalm_modules::ModuleErrorKind::Io => EXIT_IO_ERROR,
                napalm_modules::ModuleErrorKind::Compile => EXIT_COMPILE_ERROR,
            };
        }
    };

    if let Err(error) = modules.emit_diagnostics() {
        eprintln!("error: failed to render module diagnostics: {error}");
        return EXIT_IO_ERROR;
    }

    let lowered_module = modules.entry;
    let module_name = modules.entry_name.clone();

    // -------------------------------------------------------------------------
    // Compilation pipeline: HIR -> optimizations -> register bytecode
    // -------------------------------------------------------------------------

    let compiled = if command_line.mode == Mode::Run {
        napalm_pipeline::compile_program(&mut hir)
    } else {
        napalm_build_pipeline::compile_program(&mut hir)
    };
    let bytecode = match compiled {
        Ok(program) => program,
        Err(error) => {
            eprintln!("bytecode compilation error: {error}");
            return EXIT_COMPILE_ERROR;
        }
    };
    (bytecode, lowered_module.entry, module_name, builtin_manifest)
    };

    // -------------------------------------------------------------------------
    // Build pipeline output: serialize instead of initializing the VM.
    if command_line.mode != Mode::Run {
        let artifact = match napalm_burning::write_build(
            &source_path,
            &bytecode,
            entry,
            &module_name,
            &builtin_manifest,
        ) {
            Ok(path) => path,
            Err(error) => {
                eprintln!("build output error: {error}");
                return EXIT_IO_ERROR;
            }
        };
        if command_line.mode == Mode::Build {
            return EXIT_SUCCESS;
        }
        let bytes = match std::fs::read(&artifact) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!("failed to read '{}': {error}", artifact.display());
                return EXIT_IO_ERROR;
            }
        };
        return write_standalone(&source_path, &bytes);
    }

    execute_program(&bytecode, entry, &module_name, &builtin_manifest)
}

/// Run the artifact embedded in this executable by `--compile`.
fn run_embedded() -> u8 {
    let embedded = napalm_standalone::embedded().expect("standalone payload detected");
    let bytes = match embedded.read_burning() {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("failed to read the embedded program: {error}");
            return EXIT_IO_ERROR;
        }
    };
    let artifact = match napalm_burning::decode(&bytes) {
        Ok(artifact) => artifact,
        Err(error) => {
            eprintln!("invalid embedded burning artifact: {error}");
            return EXIT_COMPILE_ERROR;
        }
    };
    drop(bytes);
    execute_program(
        &artifact.program,
        artifact.bootstrap.entry,
        &artifact.bootstrap.module_name,
        &artifact.bootstrap.builtins,
    )
}

/// `--compile`: copy this runtime, append the artifact (and the LLVM library),
/// and write it beside the entry file.
fn write_standalone(entry: &Path, burning: &[u8]) -> u8 {
    let output = napalm_standalone::default_output(entry);
    if output == entry {
        eprintln!("compile output error: output would overwrite '{}'", entry.display());
        return EXIT_IO_ERROR;
    }
    match napalm_standalone::write_executable(&output, burning) {
        Ok(report) => {
            if let Some(warning) = report.llvm_warning {
                eprintln!("warning: LLVM was not embedded ({warning}); the executable will look for it at run time");
            }
            EXIT_SUCCESS
        }
        Err(error) => {
            eprintln!("compile output error: {error}");
            EXIT_IO_ERROR
        }
    }
}

/// Source compilation and artifact loading share all VM/JIT initialization,
/// builtin installation, runtime diagnostics and exit-code handling.
fn execute_program(
    bytecode: &napalm_bytecode::BytecodeProgram,
    entry: napalm_ir::FuncId,
    module_name: &str,
    builtin_manifest: &napalm_builtin::BuiltinManifest,
) -> u8 {
    let host = Box::new(napalm_builtin::BuiltinHost::new(builtin_manifest.clone()));
    let mut interpreter = match Interpreter::with_host(bytecode, host) {
        Ok(interpreter) => interpreter,
        Err(error) => {
            eprintln!("VM initialization error: {error}");
            return EXIT_RUNTIME_ERROR;
        }
    };
    napalm_builtin::install_vm_builtins(&mut interpreter, builtin_manifest);

    // Diagnostics useful for comparing the threaded baseline against the tracing
    // tier without recompiling the VM. They are intentionally opt-in so normal
    // execution has no environment lookup in the hot path.
    if cfg!(feature = "opcode-profile") || env::var_os("NAPALM_NO_JIT").is_some() {
        interpreter.set_jit_options(None);
    }

    release_startup_memory();
    let execution = interpreter.run_module(entry);

    if env::var_os("NAPALM_JIT_STATS").is_some() || env::var_os("NAPALM_JIT_STATS").is_some() {
        eprintln!("Napalm JIT stats: {:#?}", interpreter.jit_stats());
        eprintln!("Napalm whole-function JIT stats: {:#?}", interpreter.whole_function_jit_stats());
    }
    if env::var_os("NAPALM_GC_STATS").is_some() || env::var_os("NAPALM_GC_STATS").is_some() {
        eprintln!("Napalm GC stats: {:#?}", interpreter.gc_statistics());
    }

    match execution {
        Ok(ExecutionResult::Returned(_)) => EXIT_SUCCESS,

        Ok(ExecutionResult::Suspended(_)) => {
            eprintln!(
                "runtime error: top-level module '{}' suspended instead of returning",
                module_name
            );
            EXIT_RUNTIME_ERROR
        }

        Err(error) => {
            eprintln!("runtime error: {error}");
            EXIT_RUNTIME_ERROR
        }
    }
}

/// Return the memory freed by compilation and VM preparation to the system.
/// The allocator keeps freed pages committed until later allocations give it
/// a reason to purge them, which a program that allocates little never does:
/// the compiler's peak would otherwise stay in the footprint of the whole run.
fn release_startup_memory() {
    unsafe extern "C" {
        fn mi_collect(force: bool);
    }
    unsafe { mi_collect(true) };
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Execute a source file or `.burning` artifact.
    Run,
    /// `--build`: write the `.burning` artifact.
    Build,
    /// `--compile`: write the `.burning` artifact and a standalone executable.
    Compile,
}

struct CommandLine {
    source_path: PathBuf,
    mode: Mode,
}

fn parse_command_line() -> Result<CommandLine, ()> {
    let mut args = env::args_os();
    let executable = args
        .next()
        .unwrap_or_else(|| OsStr::new("napalm").to_owned());

    let executable = Path::new(&executable)
        .file_name()
        .unwrap_or_else(|| OsStr::new("napalm"))
        .to_string_lossy();

    let Some(mut first) = args.next() else {
        print_usage(&executable);
        return Err(());
    };

    let mode = if first == OsStr::new("--build") {
        Mode::Build
    } else if first == OsStr::new("--compile") {
        Mode::Compile
    } else {
        Mode::Run
    };
    if mode != Mode::Run {
        first = match args.next() {
            Some(path) => path,
            None => {
                print_usage(&executable);
                return Err(());
            }
        };
    }

    if first == OsStr::new("-h") || first == OsStr::new("--help") {
        print_usage(&executable);
        return Err(());
    }

    // Arguments after the entry file are script arguments, exposed by Process.args.
    // Do not interpret or reject them; each script decides what they mean.
    Ok(CommandLine {
        source_path: PathBuf::from(first),
        mode,
    })
}

fn print_usage(executable: &str) {
    eprintln!("Usage: {executable} <file.napalm|file.burning> [program arguments...]");
    eprintln!("       {executable} --build <file.napalm>");
    eprintln!("       {executable} --compile <file.napalm|file.burning>");
}
