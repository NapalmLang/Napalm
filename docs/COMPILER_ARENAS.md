# Compiler scratch arenas

`napalm_arena::StageArena` gives each compiler stage a thread-local Bumpalo
arena. It routes **explicit scratch collections**, not the global allocator.
Nested stages restore the caller's arena when they return, fail or unwind.
Compiler workers have independent arenas. Leaf HIR verification reuses the
caller's arena; standalone verification creates its own.

| Stage | Entry points |
| --- | --- |
| Frontend | `napalm_front_main::parse`, reactive prelude parsing, legacy `napalm_front::{lex, parse}` |
| AST to HIR | `napalm_lowerer::lower_module_with_options` |
| HIR optimizations | `Optimize::{optimize_program, optimize_function}`, node worklists, parallel optimization and standalone escape analysis |
| HIR to bytecode | `compile_program_impl`, standalone register allocation checks |
| Bytecode optimizations | `napalm_bytecode_optimizer::Optimize::optimize_program` |
| Bytecode to Trace IR | `TraceRecorder::record_impl` and its `TraceBuilder` tables |
| Trace optimizations | `napalm_trace_ir_optimizer::Optimize::optimize_trace` |
| Bytecode to WF IR | `napalm_wfjit_ir::{build, build_unoptimized}` |
| WF optimizations | `napalm_wf_ir_optimizer::Optimize::run` |
| Trace IR to LIR | `napalm_tracing_jit::lower::trace_lir` |
| WF IR to LIR | `wf_lir_unit`, `napalm_wfjit_lower::lower_body` |
| LIR optimizations | `napalm_lir_optimizer::Optimize::run` |
| LIR to Cranelift | `napalm_lir::cranelift::emit`, called by both whole-function and trace compilation |
| LIR to LLVM | `emit_module`, or `emit_module_scratch` inside an LLVM compilation job |

Temporary CFGs, dominance/liveness tables, register allocation data, work queues,
edit queues, lowering caches and LLVM text buffers use the scratch collections.
Small maps keep their existing inline SIMD storage and insertion order; their
overflow tables allocate in the stage arena.

## Ownership and reclamation

Declare the stage guard **before** its scratch data:

```rust,ignore
let _scratch = StageArena::enter("my-stage");
let mut work = ScratchVec::new();
let mut facts = ScratchMap::default();
// ...
```

Scratch elements run `Drop` normally. Individual buffer deallocations do not
call the general allocator; the guard reclaims the stage's buffers with one
`Bump::reset()`. `grow`/`shrink` delegate to Bumpalo so a last allocation can
grow without copying. Scratch helpers used outside a stage fall back to the
ordinary allocator.

AST, HIR, bytecode, Trace/WF/LIR functions, diagnostics and installed native-code
metadata are owned outputs. They must survive their producing stage and keep
ordinary owned storage. `ScratchVec::into_vec()` and
`ScratchString::into_string()` move data into owned storage at these boundaries;
buffers destined directly for an output are constructed there instead.
LLVM jobs keep generated text in scratch storage until LLVM has copied it.

Allocators retain an `Rc<Bump>`. A custom pass that saves a scratch collection
cannot create dangling storage: reclamation waits for that collection to drop.
Built-in stage boundaries are tested while their published outputs and reusable
compiler are still alive, to detect unintended arena retention. Scratch
collections are not `Send`/`Sync`; jobs sent to compiler workers contain owned
inputs and results.

This policy covers Napalm's scratch buffers. Owned payloads nested in temporary
containers still execute their own destructors; they are not recursively changed
into arena allocations. Cranelift contexts, regalloc2 and LLVM retain their own
internal allocation policies, as do the runtime heap and persistent caches.

## Steps inside a stage

A stage arena is reclaimed once, when the stage ends. A pipeline that runs
many passes over one function therefore holds the sum of what every pass
allocated: the LIR optimizer reached about 200 MB for a whole-function unit of
1,500 blocks and 16,000 values, and that transient memory was a fifth of the
peak footprint of the LSP parser benchmark with the JITs on.

`StepArena` bounds a stage by its largest step. The driver creates one next to
its stage guard and enters it around each pass; leaving the scope restores the
previous arena and resets the step arena, which keeps its last chunk for the
next pass:

```rust,ignore
let _scratch = StageArena::enter("lir-optimization");
let mut steps = StepArena::new();
for pass in passes {
    let _step = steps.enter();
    pass.run(function, &mut analyses);
}
```

Data that outlives the pass that creates it belongs to the stage arena. The
cached CFG of the LIR and WF optimizers is built under
`napalm_arena::with_arena(home, ...)`, where `home` is the stage arena recorded
by `Analyses::in_stage()`. A step that does leave a scratch collection behind
is still safe: the arena is not reset until that collection is dropped.

The LIR, WF IR, Trace IR and bytecode optimizers and the HIR function pipeline
enter a step per pass. `InterpreterOptimizationBundle::optimize_function`
additionally opens its own stage: program finalizers re-run it on many
functions inside the program's arena, which used to keep all of those runs.

Measured on the development machine (peak footprint, median of three):

| Workload | Before | After |
| --- | ---: | ---: |
| Loading the LSP parser (no execution) | 50.4 MB | 32.4 MB |
| LSP parser benchmark, JITs on | about 805 MB | about 650 MB |

Loading the parser is also 3.5% faster (116.7 ms to 112.6 ms); the benchmark's
run time is unchanged.

Not done: the bytecode compiler still allocates the per-function analyses of a
whole program in one arena (`compile_program_impl`); its results
(`FunctionCompileInfo`) are scratch collections that live until
`finalize_deopts`, so a step per function would not be reclaimed.

## Verification

`cargo test --bin napalm napalm_arena::tests` checks nested destructors, aligned
and zeroed growth, inline-map overflow, error/unwind cleanup, thread isolation,
safe custom-pass retention and published compiler/backend results.

`cargo test --release --bin napalm compiler_workload -- --ignored --nocapture`
runs the existing parser/HIR/bytecode timing workload independently of the VM.

The initial arena migration (`c013793`), compared with `10f81f9` on the
development ARM64 macOS machine (nightly Rust, LLVM 23, release profile), gave
these medians of seven interleaved runs of the workload's five-sample medians:

| Workload phase | Before | Arenas |
| --- | ---: | ---: |
| Parse | 1.320 ms | 1.188 ms |
| AST to HIR | 1.954 ms | 2.026 ms |
| HIR optimization and bytecode | 21.863 ms | 20.361 ms |
| Sum of phase medians | 25.137 ms | 23.575 ms |

The initial aggregate improvement was about 6.2%; AST-to-HIR lowering alone was
about 3.7% slower on this workload. These timings do not measure JIT compilation
or count general-allocator calls.

## HIR lowering follow-up

Lowering keeps temporary analysis data in its stage arena, with these changes
to avoid unnecessary work:

- Function analysis stores parameter counts and borrows method parameters from
  the AST instead of cloning identifier vectors.
- Signature and call-operand buffers are built directly in their final owned
  storage. The HIR builder retains the incoming signature buffer.
- Small closures deduplicate captures against their ordered capture list;
  lists reaching 16 captures create an arena-backed membership table.
- Per-function verification shares the lowering arena. Small-map overflow
  migration stays outside the inline-table insertion path.
- Class declarations and method compilation borrow class plans. Method
  contexts look up their plan by declaration span and retain the class slot,
  avoiding repeated scans of every class in the module.
- Loop-carried binding analysis scans the condition, body and optional
  increment by reference, avoiding a synthetic block that cloned the whole
  body of each C-style `for` loop.

`cargo test --release --bin napalm hir_lowering_workloads -- --ignored --nocapture`
runs three lowering-only workloads: nested closures with loops, classes with
default arguments/accessors, and functions with 96 locals and branch/loop
merges. Parsing and builtin installation stay outside each timer. Each workload
uses seven warmups and 51 measured samples.

A separate comparison harness compiled the historical lowerers and their HIR
builder/verifier variants alongside the updated lowerer in one release binary.
It rotated the three versions per sample, reusing each parsed AST and keeping
builtin installation outside the timer. Seven runs, each with seven warmups and
151 measured samples per version, gave these medians of run medians:

| Lowering workload | Before arenas (`10f81f9`) | Initial arenas (`c013793`) | Updated | Change vs. initial arenas |
| --- | ---: | ---: | ---: | ---: |
| Closures and loops | 1.825 ms | 1.904 ms | 1.801 ms | -5.4% |
| Classes, defaults and accessors | 1.435 ms | 1.547 ms | 1.465 ms | -5.3% |
| Wide SSA merges | 2.048 ms | 2.040 ms | 1.958 ms | -4.0% |

The original closure workload is now 1.3% faster than before arenas; wide SSA
merges are 4.4% faster. The additional class workload retains a 2.1% overhead
relative to the version before arenas.

General-allocator allocations were counted separately, without using those
instrumented runs for timing. These counts exclude reallocations and frees:

| Lowering workload | Before arenas | Initial arenas | Updated |
| --- | ---: | ---: | ---: |
| Closures and loops | 19,573 | 17,183 | 13,085 |
| Classes, defaults and accessors | 18,412 | 13,031 | 10,533 |
| Wide SSA merges | 11,547 | 9,681 | 6,495 |

This reduces allocation calls by 19–33% relative to the initial arena migration.
The harness compared serialized HIR for the closure/class workloads and verified
all generated functions. The unit suite also executes nested closures with
repeated captures below, at and above the membership-table threshold, and
checks that leaf verification shares its caller's arena without retaining it.
