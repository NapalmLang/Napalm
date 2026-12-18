# Compiler scratch arenas

`napalm_arena::StageArena` gives each compiler stage a thread-local Bumpalo
arena. It routes **explicit scratch collections**, not the global allocator.
Nested stages restore the caller's arena when they return, fail or unwind.
Compiler workers have independent arenas.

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

## Verification

`cargo test --bin napalm napalm_arena::tests` checks nested destructors, aligned
and zeroed growth, inline-map overflow, error/unwind cleanup, thread isolation,
safe custom-pass retention and published compiler/backend results.

`cargo test --release --bin napalm compiler_workload -- --ignored --nocapture`
runs the existing parser/HIR/bytecode timing workload independently of the VM.

On the development ARM64 macOS machine (nightly Rust, LLVM 23, release profile),
seven interleaved runs against `HEAD` gave these medians of the workload's
five-sample medians:

| Workload phase | Before | Arenas |
| --- | ---: | ---: |
| Parse | 1.320 ms | 1.188 ms |
| AST to HIR | 1.954 ms | 2.026 ms |
| HIR optimization and bytecode | 21.863 ms | 20.361 ms |
| Sum of phase medians | 25.137 ms | 23.575 ms |

The aggregate improvement is about 6.2%; AST-to-HIR lowering alone is about
3.7% slower on this workload. These timings do not measure JIT compilation or
count general-allocator calls.
