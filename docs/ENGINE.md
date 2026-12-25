# Performance architecture

Napalm's performance does not come from a single optimization. The engine is designed as a pipeline where each layer exposes information to the next one while keeping the baseline interpreter fast enough to be useful before native code is generated.

## 1. Fast frontend and whole-program preparation

- The lexer is implemented with **Logos**.
- Source locations are byte-accurate through the frontend and lowerer.
- Parser recovery reports multiple syntax errors in one pass instead of stopping at the first typo.
- **Ariadne** diagnostics are emitted only on cold error paths.
- The static module graph is resolved before VM execution, eliminating filesystem/package resolution from runtime import hot paths.
- Modules are canonicalized so multiple import spellings of one file share one runtime module object.

These are mostly compile-time engineering choices, but they keep runtime metadata compact and predictable.

## 2. Napalm IR: SSA for a dynamic language

The high-level/mid-level IR (WIR) is SSA-based and keeps Napalm semantics explicit long enough for safe specialization.

Key properties:

- separate `ValueId` SSA for data and `EffectId` SSA for memory/control effects;
- block parameters instead of explicit Phi instructions;
- explicit effect tokens on CFG edges;
- generic dynamic `Invoke` until later devirtualization/speculation;
- fixed instance-field slots;
- explicit cells for captured mutable variables;
- immutable captures passed directly by value;
- internal `Int32`, `F64`, and raw-pointer representations that are not exposed as Napalm source types;
- explicit guards, OSR/resume metadata, and deoptimization snapshots;
- structured exception regions represented as metadata, not normal-path control opcodes.

### Baseline HIR optimization pipeline

The cold-start-oriented optimizer performs bounded passes rather than running expensive analyses to a huge fixed point:

- constant folding;
- local value numbering / common-subexpression elimination;
- local algebraic and peephole simplification;
- copy propagation;
- dead-code elimination;
- dead/redundant memory forwarding where legal;
- CFG cleanup and branch simplification;
- guard cleanup;
- partial escape analysis and scalar replacement.

### Partial escape analysis / SROA

Napalm implements flow-sensitive partial escape analysis over WIR.

Supported virtualizable allocations include instances, cells, lists, ranges, closures, and maps where their state can be represented field-by-field.

The analysis can:

- remove allocations that never escape;
- sink allocations to only the control-flow paths that actually escape;
- replace field/cell/list accesses with SSA values;
- forward stores to later loads across blocks and loops;
- reconnect scalarized fields across merges using new block parameters;
- materialize virtual objects immediately before an escaping use;
- preserve objects that must remain materialized for deoptimization/exception correctness.

This is not merely a local "stack allocation" pass: non-escaping objects can disappear completely.

### Shared constant literals

`SharedConstantLiterals` (`src/shared_constant_literals.rs`) is a whole-program finalizer that runs after `AutoMemoization`, once direct calls are known. It targets map literals whose initializing stores use only constant string keys and scalar constant values, such as the `{left: null, right: null}` leaves of a binary tree.

Each such site receives one bit in an interprocedural may-hold analysis. Bits flow through moves, block parameters, `CallDirect`/`TailCallDirect` arguments and returns, read-only getters and property loads, and the initializing stores of other fresh literals. A site is shared only if every operand that may hold it sits in a read-only position:

- a read-only getter;
- a property or map read;
- a guard;
- a branch;
- a direct call into analyzable code;
- an equality comparison against a constant.

Mutation, list/global storage, unknown calls, non-constant identity comparisons, async returns and module-body returns all reject the site. Any function that returns the object must also be reachable only through direct calls: it has no captures, is bound once by its module body, is never read as a first-class value, is never bound as a method, and is not imported.

Accepted sites become `LoadModuleVar` from a hidden module slot. That slot is initialized at the very beginning of the module body, before any function of the module can exist. `ModuleInfo::hidden_variable_count` records these trailing optimizer-owned slots, and `source_variable_count()` returns the source-visible prefix.

Programs with concurrent functions or `launch` are skipped, because isolated workers do not run module bodies. So are programs that bind methods to non-literal classes, where a Map getter might be user code.

On `scripts/trees.napalm` the pass removes all leaf allocations: one shared leaf replaces half of the nodes. Median release time drops from about 18.4 ms to 12.4 ms.

### Static types as optimization facts

Napalm annotations are enforced contracts: parameters, typed bindings, typed fields, typed lists, structural objects and declared results are validated where values enter them. Every WIR `Value::ty` is therefore a guarantee, never a profile. `StaticTypeSpecialization` (`src/static_type_specialization.rs`) is a whole-program finalizer that runs before `AutoMemoization` and turns those guarantees into code:

- **Class-hierarchy devirtualization.** An `Invoke` on a receiver whose static type is `Instance<C>` becomes `CallDirect` when `C` and every class that may extend it resolve the selector to one target. Trivial accessors become `LoadField`/`StoreField` inside the owning class.
- **Result types.** Declared result contracts (`function f(): T`, checked on every return; `NAPALM-T007` for statically wrong returns) and the join of returned values type every resolved call.
- **Builtin results.** Stock numeric operators over numbers, `List<T>[i]` (`T | null`: out-of-range reads yield null) and the `length`/`count`/`size` getters each builtin class actually registers.
- **Validation elimination.** A scalar `BindInterface` whose operand already satisfies the contract is removed, and so is a structural/typed-list binding of a value that comes straight out of a binding of the identical contract (rebinding an installed contract is a runtime no-op).
- **Allocation-enabling inlining.** A small straight-line direct callee (no control flow, captures, field/module state or deopt metadata) that receives an object allocated by the caller is copied into the caller. The function pipeline then re-runs, so escape analysis can scalar-replace the object. For example, a `{ x, y }` literal passed to `dist(a: Point, b: Point)` disappears with its contract binding and property accesses.

The bytecode compiler publishes the same facts to the native tiers. Each live-register entry carries the static types of its live GPRs (`LiveRegisterEntry::types`, Napalm-visible types only), and `BytecodeFunction::result_type` records the join of all returned values.

### Automatic memoization across `launch` workers

Every VM keeps a private first-level memo table per auto-memoized function. When a VM first launches concurrent work, it creates one program-wide second-level domain (`src/napalm_shared_memo.rs`): a lock-free `papaya` map per memoized function, shared by that VM and all of its workers. An L1 miss consults the shared tier and adopts hits into L1; each new result is published to both tiers, with the first publisher winning.

- Only VM-independent scalar results (null, booleans, numbers and raw `Int32`/`F64` words) are shared. Managed results stay private to the producing heap, so the shared tier needs no GC rooting.
- The launching VM seeds the domain with its warm L1 results, so workers start warm.
- Auto-memoized functions are pure over scalar operators and stock builtin dispatch, and workers install the same builtin manifest. A VM that rebinds builtins after installation leaves the domain permanently, and its later launches use a domain only its workers share.
- The shared tier uses the same entry limits as L1. Unobserved entries are swept at most once per minute, and only when a table is full.

### Aggressive HIR mode

A throughput-oriented pipeline is available for hot/AOT-style use and benchmarks. It additionally pays for global analyses such as dominator-based CSE and repeats cleanup/SROA to a bounded fixed point.

Independent WIR functions can also be optimized concurrently, with one optimizer instance per worker.

## 3. Register bytecode instead of a stack machine

Napalm lowers WIR to a compact register bytecode designed around interpreter throughput.

Destructuring and spread retain dedicated operations through HIR and bytecode:

| Opcode | Operands and behavior |
| --- | --- |
| `ListSpread` (124) | `A = handled`, `B = destination`, `C = source`. Bulk-appends a List and returns true; other iterables return false without mutation and use the normal `iterate` / `iteratorValue` fallback. |
| `MapSpread` (125) | `A = destination`, `B = source`. Copies Map entries; ignores a null source. |
| `DestructureCheck` (126) | `A = result`, `B = source`, `C = array flag`. Validates even empty patterns and preserves the source identity. |
| `DestructureGet` (127) | `A = result`, `B = source`, `C = index/key`. Missing elements/properties return null; object reads use Map keys directly. |
| `DestructureRest` (128) | `A = result`, `B = source`, `C = starting index or excluded-key List`. Allocates a shallow copy of the remainder. |
| `InvokeSpread` (129) | `A = result`, `B = receiver`, `C = argument List`; extension words select the method name/kind and optional lexical home class for `super`. Resolves the signature using the expanded arity, after checking the 16-argument limit. |

Existing opcode numbers are unchanged. The verifier checks registers, pattern flags,
method references and lexical home classes. Mutation effects invalidate cached
collection reads; allocating operations publish GC stack maps, and bulk stores
apply write barriers and update the JIT heap view. The tracing JIT executes these
operations through synchronized runtime boundaries, retaining native execution
around them and preserving exceptions and the native loop watchdog.

### Architectural register model

- **256 frame-local GPRs** (`R0..R255`);
- **16 argument-transfer registers**;
- **2 return-transfer registers**;
- a small special-register bank for `this`, closure, module, Fiber, error/resume values and scratch state.

General registers are raw 64-bit slots and can contain either NaN-boxed Napalm values or internal unboxed representations.

### Encoding

- logical bytecode words are 32 bits;
- the first word uses compact `[opcode, A, B, C]` encoding;
- hot instructions remain one word;
- wide IDs/immediates use extension words only when required;
- call/closure register lists are packed four GPR IDs per word;
- relative branches are measured from the end of the branch instruction.

### Bytecode compiler optimizations

The bytecode compiler performs work specifically to reduce interpreter overhead:

- dead pure SSA nodes are removed before allocation;
- global hole-aware register allocation reuses all 256 GPRs aggressively;
- move, guard and block-parameter affinities bias allocation toward coalescing;
- block parameters become edge parallel copies, never runtime Phi instructions;
- parallel-copy cycles use a special scratch register instead of reserving a GPR globally;
- fallthrough layout removes unnecessary branches;
- critical-edge copies can be emitted in shared out-of-line trampolines;
- constants, guard descriptors and IC descriptors are deduplicated;
- frame-entry parameter/capture moves are encoded in `FrameLayout`, eliminating a bytecode prologue;
- precise physical-liveness GC maps are emitted at every GC-capable PC;
- bytecode carries resume/deopt/source/exception metadata in side tables rather than burdening common opcodes.

The current architecture intentionally has no spill opcodes: functions whose live values truly exceed all 256 GPRs fail compilation rather than imposing spill overhead on every ordinary function.

## 4. Prepared token-threaded interpreter

Bytecode is decoded once when an `Interpreter` is created. Each prepared instruction stores a direct Rust handler pointer and compact decoded operands.

The hot loop therefore avoids:

- a giant opcode `match`/switch on every dispatch;
- variable-width bytecode decoding on every iteration;
- repeated FuncId/ClassId/ModuleId resolution;
- repeated switch-table preparation;
- repeated frame-layout decoding.

### Hot interpreter state

Current frame, registers, function and PC are cached in hot raw pointers/indices and refreshed at frame/Fiber/runtime boundaries. Normal GPR access is effectively a pointer add/load/store.

Frames use a contiguous register stack rather than allocating a fresh register vector for every call. Per-frame argument/return/special banks are retained at the Fiber high-water mark and reused.

### Threaded dispatch with guaranteed tail calls

Handlers do not return to the dispatch loop after each instruction. Every handler ends with `dispatch_next!`, which tail-calls the next instruction's handler with `become` (explicit tail calls). The call/return pair disappears, and each handler ends in its own indirect jump, so the branch predictor learns each instruction's successor separately instead of sharing one loop branch. `become` replaces the frame, so a chain can run for a whole quantum without growing the native stack. In practice `dispatch_loop` is entered once per quantum: the LSP parser benchmark re-enters it once in total.

The chain continues only while one 16-bit `DispatchGate` (the run state plus a `chain` flag) reads "running, chaining". The tail is therefore one compare, one branch and one indirect jump.

`dispatch_loop` sets `chain` for its plain quantum. The shared-mode quantum clears it, because every operation there needs the lock epilogue. Callers that execute exactly one handler and then inspect the VM use `run_handler_once`, which clears the flag around the call; the WFJIT generic-op helper and single trace steps are examples. A handler that delegates to another handler (a quickened site falling back to the generic `Invoke`, a non-nullable `GetFieldClass` running `LoadField`, an entry hook running its baseline handler) does so with `become`, never with a nested call. Test builds enforce this: every chained dispatch checks that the native stack is still at the loop's depth.

**Bounded chains.** The JIT fallbacks that finish a call in the interpreter also chain: the trace tier's call-to-return, the whole-function tier's "complete the callee in baseline" and constructor completion. Each of these loops sets `chain_floor` to the caller's frame depth. Every path that brings the current fiber's stack down to that depth stops the chain before the handler's own `dispatch_next!`: `return_from_frame`, exception unwinding to a handler at or below it, a fiber switch, and receiving a shared value. A sticky `chain_stop` prevents nested restorers from reviving it. Recording (which notes every function a call runs) and shared mode (which steps shared operations one by one) keep single-stepping. Test builds check on every chained dispatch that no instruction runs at or below the floor.

With the JITs on, these loops run most interpreted code: about 55M handler executions in the parser benchmark against 0.2M in `dispatch_loop`. Single-stepping them made the parser 4% slower with the JITs on; bounded chains bring that back to within run-to-run noise. With the JITs off, the LSP parser benchmark runs about 7% faster and numeric code about 3% faster.

### Execution state in registers

A handler receives five arguments: the VM, its prepared op, the current frame's GPR window (`regs`), the handler table to continue in (`handlers`) and the current function's prepared ops (`ops`). Handlers use the `rust-preserve-none` calling convention, which passes all five in registers that survive calls and makes a handler save nothing for its caller.

There are two dispatch tails:

- **`dispatch_next!`** is the checked tail described above. It tests the gate and reloads `hot_pc`, the tables and the GPR window from the VM. Any handler that may have pushed or popped a frame, switched fibers, failed or changed the run state ends in it.
- **`dispatch_fast!`** is for a handler that, on the path taken, only read and wrote registers and heap objects. The state it was entered with is still exact, so it stores the next index in `hot_pc`, loads the next handler from `handlers` and jumps: six instructions on AArch64, with no gate test and no load from the VM. Moves, constant loads, unboxed arithmetic, quickened numeric Invokes, compare-and-branch, field and cell loads, list reads and writes, guards on their success path and scalar `BindInterface` end this way.

`dispatch_fast!` does not test the gate, so single-stepping needs another stop. Callers that want exactly one operation (`run_handler_once`, the shared-mode quantum, trace recording) enter the handler through `Interpreter::call_handler`, which passes the **stop table** as `handlers` whenever the gate does not allow chaining. The stop table is as long as the longest function and every entry is `h_step_stop`, which returns; `hot_pc` already names the next op. A handler that delegates with `become` passes its own three arguments on, so a single step stays a single step.

A taken branch is a plain `dispatch_fast!` when it goes forward, and also when it is an interpreter-only backedge between two collection polls (`branch_dispatch!`). Tiering, cooldown counters and the poll itself continue in `h_branch_slow`.

Rule for hot handlers: a slow path that makes a call lives in its own `#[inline(never)]` handler reached with `become` (`h_branch_slow`, `h_get_field_class_general`, `h_load_field_general`). A call left inside the hot handler makes it build a stack frame on every execution, fast path included. `llvm-objdump --disassemble-symbols` shows it as a `stp x29, x30` at the handler's entry.

### Plain calls and returns

Most calls need nothing but a frame. `PreparedFunction::plain_call` is set at preparation for a function that is synchronous, not concurrent, has no memo table and is not a `computed` getter. `try_enter_plain_call` handles such a callee when the fiber already owns the register, frame and bank storage the frame needs, which is every call once a depth has been reached before. In one pass it publishes the caller's GC map and resume PC, writes the arguments, captures and special registers, appends the `Frame` and installs the hot pointers it already holds (`install_hot_frame`). It skips the async/concurrent/memo dispatch, the growth accounting and the re-derivation of the frame through the fiber. Any other case returns false before changing anything, and the general `enter_bytecode_call` path runs as before, errors included.

`return_from_frame` has the matching fast path: a `plain_return` function (plain, and not a module body) returning to a caller pops its frame, delivers the value and installs the caller. Memo results, module bodies and the end of a fiber take `return_from_frame_general`.

Smaller baseline fast paths added with them:

- **Scalar `BindInterface`.** The handler borrows the contract from the program instead of cloning it on every binding (a deep copy for structural types). A `Top`, `Num`, `Bool`, `Null` or `String` contract installs nothing, so it is only a test of the value followed by `dispatch_fast!`.
- **Integral `%`.** A quickened `Num.%` whose operands are non-negative integers below 2^32 uses the machine remainder, which is the exact result, instead of calling `fmod`. A negative or `-0.0` dividend keeps `fmod`'s sign rules.
- **Memo keys.** `MemoKey` hashes its words with `write_u64` and skips the unused ones. The derived hash fed 32 bytes and a length prefix through the hasher's byte path on every memoized call.

Measured on an M3 Max against the state before this work (CPU cycles, median of 5 runs). JITs off: plain calls 0.73, method calls with allocation 0.53, closures 0.69, typed method calls 0.69, numeric loops 0.87, list loops 0.86, the reactive benchmark 0.86, the LSP parser 0.82; geometric mean over 13 programs 0.79. With the JITs on the same programs average 0.92.

### Superinstructions

During preparation, common safe instruction pairs are fused when the second instruction is not a control-flow/deopt/resume target. Existing combinations include:

- compare + conditional branch;
- `Move` + `Move`;
- `Move` + `Return`;
- `Move` + `Jump`;
- constant/load + `Return` variants;
- field/static/module/cell load + `Return` variants;
- redundant explicit write-barrier removal after mutation handlers that already perform the StickyImmix barrier.

This reduces dispatch count without changing the persistent bytecode format.

### Adaptive switches

Prepared switch tables choose among:

- linear search for very small case counts;
- dense jump tables for compact ranges;
- sorted/binary lookup for sparse larger switches.

### NaN-boxed values

Source-visible values use a 64-bit NaN-box representation. Numbers remain ordinary IEEE-754 doubles; special tags represent null, booleans and heap handles. NaNs are canonicalized so they cannot collide with tag space.

Internal numeric bytecodes may use raw unboxed `i32`/`f64` register representations and box only at semantic boundaries.

## 5. Quickening and inline caches

The baseline interpreter is adaptive even before the tracing JIT takes over.

### Numeric quickening

Repeated generic numeric invokes can be rewritten to direct numeric handlers for:

- arithmetic;
- comparisons;
- bitwise operations;
- shifts;
- unary numeric operations.

This removes repeated generic Napalm method lookup on stable numeric sites.

The whole-function JIT lowers every quickened numeric site natively:

- **Bitwise operators** are `NumBitwise`, over F64 operands with the same total wrapping u32 coercion as traces.
- **`%`** is `FloatBin::Rem`, through the f64 remainder helper.

Both used to stay runtime calls. That also blocked native self-recursion through them.

### Host primitive and native calls

The full primitive dispatcher (`execute_primitive_full`, ~140 arms) and the full native dispatcher (`invoke_native_builtin_full`) have stack frames of 6–8 KB. On Windows, any frame over one page pays `__chkstk` page probing on every call. Two small entries sit in front of them, and both keep frames under 300 B:

- **`execute_primitive`:** answers only the common cases of the measured-hot primitives (`StringEq`/`Ne`, List iteration, `codePointAt`, subscripts, `count`, `push`, `!`, identity `==`). It never builds a `RuntimeError`. Anything else, every error and every slow path included, goes to the full dispatcher, which computes the same result from scratch.
- **`invoke_native_builtin`:** routes `Bytes` natives and Map property reads and writes straight to their implementations.

On the LSP parser (interpreter) that is ~40 M primitive calls; the parser runs 4–7% faster. `should_redirect_string_right_add` runs on every 1-argument builtin Invoke. It checks cheapest first: arity, then the argument's tag, then the interned `+` symbol, and only then the two heap lookups.

**Quick primitive handlers.** Even with the small entry, a monomorphic Invoke of a primitive walked `h_invoke_mono` → `invoke_target` (target match, `+` redirect check) → argument staging → GC poll → `dyn Host::call_primitive` → manifest lookup → `execute_primitive`. The quickened site now skips all of that:

- **Certification:** at quickening the host certifies the binding with `Host::quick_primitive` (`QuickPrimitive`: the same hot set as above). Semantics depend on the implementation alone; the arity must match `op.c`, and one-argument `+` sites are excluded so the right-String concatenation redirect still applies.
- **Handler:** the site gets `h_invoke_quick_primitive::<Q>`, one monomorphized handler per primitive. It does the class guard and then runs `HostContext::quick_primitive` inline. That is the same function `execute_primitive` uses, so there is one copy of the semantics.
- **GC:** only primitives that can grow the heap (`push`, one-character `String[]`) keep the GC poll.
- **Bytes natives:** `[]`/`iteratorValue`, `iterate` and `length` get `h_invoke_quick_bytes::<K>` the same way. `Interpreter::quick_bytes` answers only what `byte_index` + `at` would.
- **Fallback:** on a None answer (other types, slow paths, every error) the handler makes the ordinary call, which recomputes the result. A class miss deopts the site as usual.
- **Visible to the JITs:** the handlers are in `is_unfused_monomorphic_invoke_handler`, so the WFJIT generic-Invoke helper and trace recording reuse them.

Interpreter-only execution also checks `whole_function_jit.is_none()` inline in `try_direct_call`/`try_run_pushed_call`, so bytecode calls no longer pay an out-of-line call to find there is no native tier. Together: the LSP parser runs another 7–11% faster in the interpreter (2–3% with the JITs on); numeric code is unaffected.

### Method dispatch caches

Generic method invokes use compact polymorphic inline caches (PICs):

- up to four receiver-class/target pairs are kept inline;
- probes are manually unrolled;
- sites fall back to a megamorphic path instead of endlessly patching/depatching;
- method-table epochs invalidate speculative assumptions when required.

Dense `MethodSymbol`-indexed class method tables avoid hashing on cache misses.

### Map shapes and Map PICs

String-key Maps can use a shape/slot representation and their own four-entry PIC. A hit can resolve shape + slot without rehashing the key. Maps can fall back to the general dictionary representation when shape assumptions no longer fit.

This makes repeated object-like Map access substantially cheaper while preserving Napalm Map semantics.

## 6. Precise moving StickyImmix GC

The current runtime integrates a **StickyImmix** collector with precise roots and generational barriers.

Important design choices:

- per-PC reference maps identify exactly which VM registers contain managed references;
- VM roots, Fiber state, globals, async state and event-loop payloads participate in root discovery;
- a stable handle table lets a compact NaN-boxed `Value` survive object movement without rewriting every Napalm value;
- the table's chunk directory is a static (`HANDLE_CHUNKS`), so resolving a handle starts from a link-time address: chunk pointer, entry, object. It used to load the table and then its directory first;
- moving object addresses are reloaded after safepoints;
- object descriptors precisely trace Lists, Maps, Cells, closures, instances, Fibers/async state and other managed object layouts;
- object-remembering write barriers support generational collection;
- native/JIT stores can elide the barrier when the stored value is statically known not to be a heap reference;
- external Rust/native buffers are accounted separately so large backing stores can contribute to GC pressure;
- root providers expose VM/JIT stack-map roots to the collector;
- GC workers can process tracing/copy work in parallel according to collector configuration;
- `System.gc()` requests an explicit full collection.

### Handle-log sweeping

Every managed object owns a stable handle and needs cleanup when it dies: the handle is released and generation-bumped, contracts and the JIT sidecar view are cleared, and native resources are dropped. Rather than registering each new object in a per-object tracked list, which was a measurable share of allocation-heavy code, managed descriptors are marked `id_swept`:

- `Heap` pulls handles from the global table in batches and appends them to the mutator's per-thread handle log. Allocation only advances a cursor in that log, so the consumed prefix is exactly the set of handles allocated since the last collection, at no per-object registration cost.
- At the stop-the-world rendezvous the consumed prefix is moved to the collector; unconsumed cached handles stay with the mutator, and `Heap` returns them to the free list on drop.
- During weak processing the collector resolves each handle through the handle table. Handle slots are traced, so a live object's entry already holds its post-copy address and is reachable; a dead object's entry still holds its old, unmarked address and is cleaned up, including external-byte accounting. Address 0 means "allocated but not published yet" and is carried over to the next collection.
- Survivors move to a mature handle list that only full collections sweep, mirroring the nursery/mature split of the tracked list. The tracked list remains for finalizers and non-handle native owners.
- The per-object cleanup only drops the payload. `resolve` tags an object whose entry proves it owns no native storage (`ID_SWEEP_TRIVIAL`: an owner-relative `data` word, i.e. an inline Instance or shaped Map), and such dead objects are reclaimed without reading their memory at all.
- Dead handles are released in chunks of `ID_RELEASE_CHUNK` while their entries are still cached. Each entry is cleared, including the remembered-set tag in `next_free`, and the chunk is pushed onto the global free-ID stack (`HandleTable::free_ids`) under one lock. The stack is a contiguous array rather than a list linked through the entries, so the mutator's batch refill touches no entry. Recycling a handle bumps its generation with a plain load+store, since the pop already gives the mutator exclusive ownership.
- Large id lists are swept in parallel (`Config::sweep_threads`, default `min(cores, 4)`, `NAPALM_GC_SWEEP_THREADS`): per-object sweeping dominates nursery pauses when most objects die, and the parts are independent. Cleanups can then run concurrently on different objects; this is safe because payloads only share atomically counted state (`Arc`, string buffers). `NAPALM_GC_STATS` reports `id_sweep_ns`, the share of `pause_ns` spent sweeping rather than tracing.
- There is no per-allocation live counter: a shared atomic updated by every allocation serialized it behind its cache-missing stores. `heap_live_objects` counts published entries on demand.
- Handle pressure: a large heap can hold more small objects than there are handle IDs (16M). Once no recycled ID is left and fresh IDs come within `HANDLE_PRESSURE_HEADROOM` of the end, allocation paths that cannot safepoint (JIT helpers, factory probes, TLAB refills without safepoint) fail, and their callers fall back to the VM. The next allocation that may safepoint then collects first. A collection that frees nothing disables this until IDs are recycled again.

Current collector tuning is configurable through environment variables such as heap size, worker count and external-memory threshold in the GC integration.

### Memory footprint

Three things kept memory committed that no program used. All figures are peak footprint on macOS (Apple Silicon), JITs off.

- **No second zeroing of fresh mappings (macOS).** MMTk's macOS backend zeroed every range right after `mmap`. Anonymous mappings are already zero-filled, and writing zeros commits every page of the range: about 33 MB of side metadata and heap at start-up. `dzmmap` and `dzmmap_preferred` now only map. A trivial script went from 47.7 MB to 14.2 MB.
- **Uniform slabs in the chunk-state table.** MMTk quarantines the side-metadata address range of the whole address space (about 20 TiB) and recorded it chunk by chunk: 641 slabs of 8 KiB, allocated and filled at start-up and never read again. `TwoLevelStateStorage` now keeps one default state per slab that has not been created (`slab_defaults`). A bulk transition that covers such a slab entirely changes that byte, and the slab is created, filled with its default, when a narrower write needs it. That is another 4.6 MB and about 20% of the instructions of a trivial run.
- **Compiler data freed before execution.** `main` kept the HIR and the parsed module graph alive for the whole run, and the allocator keeps freed pages committed until later allocations make it purge. The compile stage now lives in its own block, and `release_startup_memory` (`mi_collect(true)`) runs once before the entry module. The LSP parser, loaded and idle, went from 47 MB to 21 MB.

- **Compiler scratch reclaimed per pass.** Optimizer pipelines held the scratch data of every pass until the end of their stage (see `docs/COMPILER_ARENAS.md`, "Steps inside a stage"). Loading the LSP parser went from 50 MB to 32 MB, and its benchmark with the JITs on from about 805 MB to about 650 MB.

A trivial script now peaks at about 7 MB (9 MB before libLLVM was loaded on demand, see "Process start").

### Heap sizing

The heap used to be a fixed 256 MB whose nursery could fill it. A program that allocates a lot of short-lived data reached several hundred MB before its first collection, and one with more than about three million live small objects ran out of heap.

Collecting earlier is only free when the nursery is mostly dead. A collection that finds it mostly alive costs time the fixed heap never spent: tracing an object costs about a fifth of creating it, copying it four times that, and every object that survives becomes mature, so later stores into it take the barrier's slow path. A first version that grew the heap from 32 MB took 45% longer to build two million live objects. `GrowingHeap` (`napalm_gc.rs`, MMTk's `Delegated` trigger) therefore collects early only while that costs nothing, and otherwise behaves like the fixed heap:

- **Probe.** The first collection comes after 4 MB and marks in place instead of copying. What it finds decides the mode.
- **Small.** While less than 1/16 of the young objects survive, the nursery stays small: it doubles from the probe size up to `NAPALM_GC_MIN_HEAP_MB` (32), and the heap limit is what survived plus that nursery. A full collection is due when the surviving heap reaches a threshold, which each full collection resets to about twice what it left alive.
- **Settled.** As soon as more survives, the limit becomes 256 MB and nothing is collected until it is full, as before. The limit grows, to twice the live size, only when a full collection leaves the heap more than three quarters live: where the fixed heap ran out. A collection that finds less than 1/64 alive returns to the small mode, twice at most.
- **Maximum.** `NAPALM_GC_HEAP_MB` (2048). The heap only holds fixed-size object cells and the handle table addresses 16M of them, so 2 GiB covers every program that has handles left.

Survival is counted on the handle log: the objects allocated since the previous collection and how many of them it found alive.

Three changes support it:

- **MMTk fork.** `GCTriggerPolicy::next_gc_full_heap` lets the policy decide whether the next collection is a full one, and `nursery_copy` whether a nursery collection copies its survivors. StickyImmix calls `on_gc_end` before taking the first decision: decided against the old limit, a heap that had just been grown still asked for another full collection.
- **Remembered values are roots of nursery collections only.** `RememberedHandles` used to offer them to every collection. A full collection, the VM's final one included, then kept alive and copied every value ever stored into a mature object, whatever had happened to its owner. With one earlier collection, that was 40 ms at exit for two million objects.
- **Owner logging.** A store of a young value into a mature object used to always remember the value: no rescan of the owner, but a cost on every store, and the value survives the next nursery collection even if it is overwritten. The owner is now logged instead when rescanning it is cheap (`Heap::logs_owner`): it has at most 1024 slots, or the heap is settled and collections are a full heap apart. Later stores into a logged owner cost nothing, and an overwritten value dies. `scripts/gc.napalm` keeps 256 lists alive out of 500,000: remembered values made 38% of each nursery survive, and with logging it runs in the small mode.

Measured against the fixed heap with the JITs on (peak footprint; time is the wall-clock median of 10 or more runs):

| Program | Time | Peak before | Peak after |
| --- | --- | --- | --- |
| Method calls, garbage only | 0.91 | 378 MB | 132 MB |
| `scripts/gc.napalm` | 0.95 | 134 MB | 79 MB |
| Strings and maps | 0.99 | 198 MB | 202 MB |
| LSP parser | 1.005 | 758 MB | 760 MB |
| Building 2M live objects | 1.005 | 462 MB | 456 MB |
| Building 6M live objects | ran out of heap | | 1.36 GB in 0.5 s |

Programs whose first megabytes survive (the parser, the string benchmark) settle at once and behave as before; the ones that produce garbage from the start run in a third of the memory, slightly faster because the nursery stays in cache.

`NAPALM_GC_MIN_HEAP_MB=0` restores a fixed heap of `NAPALM_GC_HEAP_MB`; with `NAPALM_GC_HEAP_MB=256` that is the previous behavior. `NAPALM_GC_NURSERY_MB=n` additionally starts a collection after `n` MB of allocation whatever the mode.

Measured and rejected:

- **Growing from a small heap in every case** (limit twice the live size, nursery doubling with survival): parser 759 MB to 610 MB, but 3.5% slower; `scripts/gc.napalm` 10 to 18% slower; building two million live objects 45% slower.
- **A non-moving nursery** (MMTk's `sticky_immix_non_moving_nursery`): pauses drop by a third, but survivors pin their blocks and peak memory rises (strings and maps 109 MB to 189 MB with the JITs off).

### Virtual memory layout

MMTk's 64-bit default puts space `i` at the fixed range `[i << 41, (i + 1) << 41)`, starting at 2 TiB, which is where mimalloc (the global allocator) begins its randomized hints for aligned OS reservations. A mimalloc segment placed there before the collector starts made the Immix reservation fail at startup. Napalm therefore passes its own layout: the smallest space extent `2^E` that is at least four times the heap (and 8 GiB) and keeps the whole heap range `[2^E, 17 * 2^E)` below 2 TiB, after checking that the range is free (it tries the next extent otherwise, and keeps MMTk's default if none is).

### Process start

A script that prints one line used to take 55 ms on macOS (Apple Silicon); it takes 9 ms. The program itself was never more than 7 ms of that.

- **The side-metadata reservation costs nothing (macOS).** MMTk reserves the side-metadata range of the whole address space, about 20 TiB, with `mmap(PROT_NONE)`. The macOS kernel walks such a range when the mapping is created and again when the process exits: 30 to 35 ms per process, in kernel time. The macOS backend now reserves quarantines with `mach_vm_map` and a *maximum* protection of none. Such an entry can never be accessed, so the kernel has nothing to walk, and both steps take microseconds. The parts MMTk uses are mapped later with `MAP_FIXED`, which replaces the reservation piece by piece as before. The kernel also aligns the range itself, so there is no padding to trim.
- **libLLVM is loaded when the LLVM tier first compiles (macOS).** macOS loads every linked library before `main`, and libLLVM is 170 MB with thousands of static constructors: 12 to 14 ms and 2.2 MB of every start. Windows already delay-loads `LLVM-C.dll`; `build.rs` now links libLLVM with `-lazy_library` on macOS, and the first LLVM worker opens it explicitly (`load_llvm_library`), so a library that cannot be found disables the LLVM tier instead of preventing the start. A worker creates its LLVM context only after that succeeded.

The linker honours `-lazy_library` only for a deployment target of macOS 27 or later. `build.rs` reads the minimum system version of the libLLVM it links and raises the target only that far, which does not narrow where the executable runs: it cannot run on a system older than its libraries. With an older libLLVM and an older target, or with `NAPALM_EAGER_LLVM=1` at build time, libLLVM is loaded at start as before.

Wall-clock medians, macOS, before and after both changes (measured through `/usr/bin/time`, which adds about 1.5 ms to each):

| Program | JITs off | JITs on | Peak, JITs on |
| --- | --- | --- | --- |
| One `print` | 57 to 11 ms | 58 to 11 ms | 9.0 to 6.7 MB |
| `scripts/trees.napalm` | 69 to 19 ms | 63 to 15 ms | 15.2 to 11.4 MB |
| `scripts/jit_entries.napalm` | 137 to 88 ms | 65 to 16 ms | 19.2 to 10.2 MB |
| `scripts/gc.napalm` | 116 to 67 ms | 96 to 45 ms | 77 to 78 MB |
| `scripts/jit.napalm` | 1992 to 1882 ms | 340 to 286 ms | 34.8 to 36.3 MB |
| `scripts/reactive_bench.napalm` | 1373 to 1309 ms | 545 to 492 ms | 80 to 87 MB |
| LSP parser | 1424 to 1376 ms | 1398 to 1337 ms | 653 to 658 MB |

Loading on demand has a memory cost for the programs that do reach the LLVM tier. dyld fixes up a library loaded at start page by page as it is touched, but one loaded later all at once: 1 to 2 MB more than before. And the load now takes the first 13 ms of the first LLVM worker instead of 13 ms before `main`: optimized code is ready no later than before, but the requests that arrive meanwhile find the worker busy and start more workers, up to `NAPALM_LLVM_THREADS` (half the cores, at most 4). `reactive_bench` runs four workers where it ran two, which is most of its 7 MB. `NAPALM_LLVM_THREADS=2` brings it back to 81 MB at the same speed.

## 7. Tracing JIT with Cranelift

Hot execution can leave the baseline interpreter and enter native Cranelift code.

The JIT is deliberately split into four layers:

1. the interpreter exposes a small `TraceRuntime` interface;
2. the recorder observes original, **unfused** bytecode and builds Trace SSA;
3. Trace IR optimizations specialize the recorded path;
4. Cranelift lowers optimized traces to native code.

### Native loop state stays native

A compiled trace receives one compact activation structure containing pointers to architectural register banks and side-exit storage.

Loop values such as induction variables and accumulators can remain in native registers for the entire native loop. Napalm architectural registers do **not** need to be written back on every iteration.

### Sparse side exits

Each guard/exit knows exactly which architectural values must be reconstructed. Cold side-exit blocks materialize only that sparse snapshot before returning to Rust/baseline execution.

### Root, entry and side traces

The tier supports hot loop traces and hot acyclic entry traces. Repeated side exits may grow child side traces. Eligible edges can be **stitched native-to-native**, avoiding a manager/interpreter round-trip after the child is installed.

Side-trace depth is bounded to prevent uncontrolled trace-tree growth.

### Whole-function tier coordination

Direct synchronous bytecode calls also consider whole-function compilation before
the callee's tracing entry hook. Its hotness threshold matches the configured
entry threshold, with a minimum of 64 calls; an entry threshold of zero disables
both entry tiers. This avoids compiling a short-lived entry trace immediately
before eligible recursive functions switch to whole-function native code.
Rejected functions and functions awaiting sufficient runtime profiles retain
their normal tracing entry and loop paths.

### Whole-function tier: typed SSA

The whole-function tier compiles a typed-SSA IR (the first, register-bank code
generator was removed once this one covered all it did). `NAPALM_JIT_EVENTS=1`
reports, for each function, whether it compiled (with a summary: return type,
parameter types, native self-calls, helpers, allocations, back edges, inlined
calls) or why it declined. Diagnostics: `NAPALM_WFJIT_DUMP=1` prints the IR,
`NAPALM_WFJIT_BAILOUTS=1` each bailout, `NAPALM_WFJIT_HELPERS=1` a histogram
of helper calls, `NAPALM_WFJIT_OPT=0` skips the IR optimizer and
`NAPALM_WFJIT_SPECULATE=0` compiles everything without speculation.

- **Background compilation.** When a function becomes hot, its IR is built
  on the VM thread, the only phase that reads live profiles and quickening
  state. Everything code generation needs is captured with it: frame layout,
  GC maps and allocation sites. Lowering and Cranelift then run on a pool of
  worker threads (`napalm-wfjit-N`, up to 3 leaving a core to the
  interpreter; `NAPALM_WFJIT_WORKERS` overrides), each with a `JITModule` of
  its own, taking jobs from one queue. Meanwhile the
  function keeps running in the interpreter or the tracer, and the entry is
  installed at the next call that finds the result ready. A code generation
  failure leaves the function to the interpreter and the tracer.
  `NAPALM_WFJIT_SYNC=1` (and unit tests) wait for each compilation, for
  deterministic tiering.
- **IR** (`src/napalm_wfjit_ir.rs`). A backend-neutral IR with blocks, typed block
  parameters (`Tagged`, `F64`, `Bool`), one value per instruction and explicit
  deoptimization states. Basic blocks are translated in reverse postorder, with
  backward liveness iterated to a fixpoint. `src/napalm_wfjit_lower.rs` lowers
  it to LIR (below), once, for both native tiers.
- **LIR and the two native tiers** (`src/napalm_lir.rs`). LIR is the low-level SSA IR shared by the JIT tiers, at Cranelift's level:
  - **Contents.** Blocks with typed parameters, about 40 instructions, Cranelift-style variables, stack slots, and external functions given by name, signature and address.
  - **Builder.** It mirrors Cranelift's `FunctionBuilder` API, so lowerings read the same against either.
  - **Optimization** (`napalm_lir_optimizer.rs` holds the pass manager and the analyses: CFG, dominators and post-dominators with control dependences, natural loops and preheaders, memory locations and aliasing, known bits, demanded bits, sparse value ranges; `napalm_lir_optimizing.rs` holds the passes). Only what is decidable from loads, stores, calls, alias regions and cold blocks runs at this level, for every tier at once. Language-level optimization stays in the front-end IRs; vectorization stays in LLVM. Passes that overlap are kept on purpose: each catches cases the others miss.
    - **Setup (once):** `StackScalarReplacement` turns non-escaping stack slots into variables, `SsaConstruction` turns variables into block parameters (Cytron), `AddressCanonicalization` folds constant address arithmetic into access offsets.
    - **Scalar phase (up to 4 rounds, until stable):**
      - `Sccp`: sparse conditional constant propagation (constants through block parameters, never-taken edges dropped).
      - `InstCombine`: folding, identities, immediate forms, and `unbox(box(x))` and boolean re-test round trips.
      - `SelectSimplification`: zero tests and negations folded into `select`/`brif` conditions, nested selects, boolean selects.
      - `Reassociation`: associative chains regrouped, constants folded, loop-invariant operands first.
      - `KnownBitsSimplification`, `DemandedBitsSimplification`: masks, extensions and comparisons decided by the bits a value can hold or its users observe.
      - `AddressCanonicalization`, `GlobalValueNumbering`.
      - `PartialRedundancyElimination`: an expression some predecessors of a join already computed becomes a block parameter.
      - `MemoryForwarding` (dominator paths, dead stores inside a block) and `GlobalMemoryForwarding` (across joins with block parameters, and loops for locations the loop never writes). Both use alias regions; the VM register bank has one region per GPR.
      - `GlobalDeadStoreElimination`: stores overwritten on every path before any possible read.
      - `GuardFolding` (truth of dominating conditions) and `SparseValueRangePropagation` (integer ranges from definitions and every dominating or edge condition, widened at loop parameters): repeated guards, implied conditions, bounds checks.
      - `SimplifyCfg`, `DeadCode`, `AggressiveDeadCode` (Cytron's ADCE: branches nothing depends on, dead parameter cycles).
    - **Loop phase (once):** `LoopInvariantCodeMotion` (to preheaders, innermost first; trusted loads only when the loop never writes them), `LoopScalarPromotion` (memory a loop writes through an invariant `writable` address, a fixed VM slot, becomes SSA with a preheader load and stores on the exits; LLVM cannot do this because it cannot prove no other thread sees the memory), `InductionVariableSimplification` (duplicate induction variables merged; narrow ones whose increments provably never wrap widened to I64), `LoopStrengthReduction` (`iv * c` and `base + iv << k` become induction variables). If it changed anything, the scalar phase runs 2 more rounds.
    - **Finally:** `ColdPropagation` and compaction.
    - **Validation.** `NAPALM_LIR_OPT=0` skips the pipeline. `NAPALM_LIR_VERIFY=1` checks structure and SSA dominance after every pass, as debug builds do, and aborts on a failure instead of falling back to the unoptimized LIR. `NAPALM_JIT_PASS_EVENTS=1` times each pass. `NAPALM_LIR_DUMP=1` prints every function before and after optimization.
    - **Measured** (2026-11-30, all passes against `NAPALM_LIR_OPT=0`, interleaved medians):
      - Steady state, default tiers: walk -11.5%, everything else within ±2% (tree, lit, fib, collatz, maps, lists, methods, strings, LSP parser, reactive bench). LLVM already does most of this work for the bodies that tier up.
      - Steady state, Cranelift only (`NAPALM_NO_LLVM=1`, which is where helper-heavy bodies stay): walk -35%, lit -6%, fib -4%, tree -3%.
      - Cold start: `parser_selfhost` 267 → 338 ms. The passes cost ~350 ms of background CPU there, which delays tier-up in short programs; other scripts are unchanged.
      - What fires on real code (LSP parser, reactive, WF benchmarks): DCE, GVN, SimplifyCfg, guard folding and both memory forwardings on most functions; SCCP, SVRP, select simplification and address canonicalization on many; PRE, ADCE and LICM on a few. Global DSE, demanded bits, induction variables and LSR find nothing in WF code today (its loop counters are F64, and helper calls keep stores live). They target the integer loops traces will bring.
    - **Cost discipline.** Every pass must stay linear in practice: a quadratic dead-code pass once cost 626 ms on one parser function; SCCP's edge propagation and SVRP's per-predecessor lookups were each quadratic on blocks with hundreds of predecessors (the shared deoptimization exit) until edge arguments got their own users and predecessor positions were precomputed.
  - **Cranelift backend** (`napalm_lir/cranelift.rs`). It replays LIR 1:1 in reverse postorder, giving the same code a direct lowering built.
  - **LLVM backend** (`napalm_lir/llvm.rs`). It emits textual IR:
    - Block params become phis, with split edges where a `brif` targets one block twice.
    - Variables and stack slots become prologue `alloca`s for mem2reg.
    - Cold blocks become unlikely branch weights, and alias regions become TBAA.
    - Every call is `nounwind` (Rust helpers abort on a panic crossing `extern "C"`). Pure helpers are also `willreturn nofree nosync memory(none)`. The ones LLVM resolves by name (`FuncTarget::Symbol`, the trace math helpers) are declared, so they are also `speculatable`, which a call site cannot be.
    - Internal functions use the System V convention on x86-64, also on Windows: Win64 `fastcc` passes only four arguments in registers and reserves shadow space on each call, which made recursion 5% slower.
  - **LLVM tier for whole functions.** Cranelift compiles first. Bodies without generic helpers (`RuntimeOp`, `CallExplicit`) then carry an entry counter. When it crosses `NAPALM_WFJIT_LLVM_THRESHOLD` (default 5000; `0` right after Cranelift) the body reports itself through a cold call (`napalm_wfjit_llvm_due`). The next interpreter entry queues the same LIR, built without the counter on the worker, on the trace tier's LLVM workers (`LirUnitJob`): one LLVM setup for every tier. The new entry is installed when the result arrives.
    - **Helper-heavy bodies stay on Cranelift.** Their work runs inside opaque calls that LLVM cannot improve. Measured on the LSP parser they ran ~10% slower; the counter alone cost ~6% there.
    - **Native bodies gain.** fib -6 to -15%, inlined methods (`walk`) about -30%.
    - **Deferred requests.** While a trace runs, the tracer holds its JIT outside the VM, so the request is deferred until it is back.
  - **Service lifetime.** Resetting the trace JIT (method rebinding) hands its LLVM workers to the new one, together with the ticket counter: their engines own whole-function code that outlives the reset.
  - **Traces use the same LIR.** One lowering serves both trace tiers; see "One trace lowering for both tiers" in section 7. LIR carries everything the old trace-specific LLVM emitter produced:
    - memory classes (alias regions → TBAA) and invariant loads;
    - PGO entry counts and branch weights;
    - scopes for memory a call never touches;
    - pointer-parameter facts;
    - `Assume` facts (`llvm.assume`, with dereferenceability as an operand bundle);
    - no-signed-wrap marks (`nsw`), which a pass that rewrites the operation drops;
    - alias scopes per access (`!alias.scope`/`!noalias`);
    - `inbounds` GEPs for trusted accesses into objects;
    - opt-in FMA contraction.

    The LLVM backend also turns `base + index` address sums into GEPs from the base, so alias analysis sees the arithmetic.
- **Object allocation and sinking.**
  - **`NewObject` from SSA operands.** Small literals (`NewObjectWithProperties`, `NewObjectEmpty`, `NewObjectShape`, `NewInterfaceOrTypeObject` without a contract) and `new C()` allocate through `WfInst::NewObject`, using the layout the VM described when the IR was built.
  - **Constructors are inlined.** Stores into a fresh object of the same build are not effects for the replay rule (an op replay simply allocates again). This lets constructors run inside natively recursive functions too. A constructor frame is never rebuilt, because the interpreter cannot re-enter it through its `new C()` op, so inlining declines when that would be needed. If the constructor cannot be inlined, the root runs the whole op through the generic call path.
  - **No safepoint.** The helper bumps the TLAB, refills it from the space with MMTk's `at_safepoint: false` option, and deoptimizes (replaying the op) only when a collection is needed.
  - **`AllocationSinking` pass.** It removes a `NewObject` whose uses all follow it in its block and are field reads, stores into its own fields or class guards that hold by construction. Reads become the tracked field values. Temporaries of inlined calls such as `a.add(b).add(c).dot(a)` qualify.
  - **Not handled yet.** An object named by a deoptimization state stays allocated: materializing it on deopt is not implemented.
  - `NAPALM_WFJIT_NEW_OBJECT=0` disables native allocation (A/B measurements).
- **Dispatch profile from inline caches.** An `Invoke` that was never quickened (for example run by a trace first) uses its runtime inline cache when that cache saw exactly one bytecode target. It is then inlined behind the usual class and method-epoch guards, instead of dispatching at run time.
- **No register bank.** Napalm GPRs are SSA values. Numbers stay unboxed `f64`,
  `true`/`false` stay unboxed Booleans. NaN is canonicalized only when a value
  becomes a tagged word again.
- **When registers reach memory.** The live GPRs are stored only when the
  interpreter or the GC can observe them: a deoptimization, a host helper call
  (`RuntimeOp`, top frame only), an allocation, or a native self-call of an
  allocating recursion.
- **Coverage.** Natively: moves, constants, module loads, branches, loops,
  numeric quickening, identity, Map PICs, class fields (reference stores run the
  generational post-barrier; with reactivity enabled stores go through the
  runtime so they notify), small literals and typed
  arrays (inline TLAB path), self-calls, inlining. Calls run through helpers that
  let the callee tier up: `CallDirect` (direct call), profiled monomorphic
  `Invoke` and resolved `InvokeMethodDirect` (receiver class guarded natively),
  and everything else (polymorphic `Invoke`, `InvokeSuper`, `CallClosure`,
  `CallPrimitive`, `new`) through the interpreter's generic call path, run to
  completion. Any other synchronous op, plus `throw`, executes through its own
  handler; its operands are not modelled, so it reads every GPR and every GPR
  live afterwards is reloaded from the bank.
- **Deoptimization.** A failed guard (type, shape, class, epoch) materializes the
  live GPRs into the interpreter-owned top frame and resumes at the guarded op.
  Nested native frames unwind and the top frame replays its outermost self-call,
  so native recursion needs a replay-safe body (no stores, no host helpers;
  allocation is fine). Otherwise calls to itself go through the direct-call
  helper, which gives every level a real interpreter frame.
- **Native self-call ABI.** The body uses Cranelift's `tail` convention,
  `(vm, frame, depth, args...[, this])`; methods recurse through a static
  `CallDirect` or a dispatched call guarded on the receiver class. A parameter
  becomes an unboxed `F64` when every self-call passes a Number. When every
  return is a Number (or a Boolean) the body returns raw `f64` bits (or 0/1) and
  self-call results stay unboxed. The host-ABI entry trampoline checks the method
  epoch, unboxes the specialized parameters (with guards) and boxes the result.
- **Allocating recursion.** With allocation in a natively recursive body, nested
  frames get a register bank on the native stack, linked as a GC shadow frame;
  before each self-call a frame publishes its live registers and root map.
- **Loops.** Loop headers carry every live GPR as a block parameter, typed as on
  entry until a back edge disagrees (then rebuilt as `Tagged`). Each back edge
  counts iterations: after 1000 (once per loop), whenever a loop trace exists for
  the header, or when the heap goes shared, the body deopts to the header so the
  interpreter, the loop tracer or the shared-mode quantum takes over.
- **Exception handlers and closures.** With handlers, every GPR is treated as
  live (handlers are reached by edges liveness does not see) and after each
  helper the interpreter must stand at the op's successor; otherwise a handler of
  this frame caught an exception and the body leaves. Closure captures are read
  from their registers at entry; hot closures enter the tier through the closure
  call path. `MakeClosure` runs through its handler with precise operands (the
  captured registers in, the closure out).
- **Deopt policy.** Each failed speculative guard reports its op (inlined
  bodies report the root call op; the entry trampoline reports its parameter
  checks). When failures pile up (8 or more, at least one per 64 entries; depth
  limit bailouts do not count), the code is dropped and the function recompiles
  once hot again: the failed sites run through their helpers (an inlined call
  is no longer inlined, failed parameter checks disable the native self-call
  specialization) and everything else speculates anew on the current profiles.
  After 3 such recompilations the function is left to the interpreter and the
  tracer. A body that bails out on most entries for other reasons is rejected
  too.
- **Inliner.** Callees are translated into the caller's IR (call-site arguments
  become the callee's SSA registers; returns join at a block parameter). Three
  kinds of call can be inlined:
  - static `CallDirect`;
  - `InvokeMethodDirect`, whose method descriptor resolves to a class slot;
  - VM-profiled monomorphic `Invoke`, which gets a `GuardClass` on the receiver.

  The callee bodies are collected up front: a breadth-first search, 3 levels
  deep, of at most 24 callees. Limits: depth 3, 96 ops per callee and 480
  inlined ops per root. Before any effect, a guard that fails inside an inlined
  body deoptimizes to the caller's call op, so the interpreter replays the whole
  call. After an effect (a store) replaying is wrong, so the deopt rebuilds the
  inlined frames instead. The runtime enters each inlined call as the
  interpreter would, fills the callee registers and resumes the innermost frame
  at the failed op.

  An inlined body may itself make calls: `CallExplicit` enters the target with
  explicit arguments, as if the root frame were executing its outermost call
  op. The target is either statically known (`CallDirect`, profiled or
  resolved method calls) or, for a polymorphic `Invoke`, dispatched at run time
  through that op's own inline cache (`napalm_wfjit_invoke_explicit`: any target
  kind, bytecode or host method, invoked as the interpreter would; a missing
  method or the `instance + String` fallback declines, and the interpreter
  replays the op). At most 8 dispatched calls are inlined per root: each costs a
  call sequence plus frame-rebuilding deopts for the guards after it, for the
  saving of one callee frame. The root's live GPRs are in its bank. Every
  inlined frame is published as a GC shadow frame (native stack bank whose GC
  map reference slots are filled or nulled, callee GC map at the current op)
  for the duration of the call. The result lands in the
  root op's destination register, which stays dead until the inlined call
  returns. An exception unwinds from the root's call site (inlined bodies have
  no handlers). Async and concurrent targets are declined before any effect;
  the body then deoptimizes with rebuilt frames and the interpreter makes the
  call. A call is an effect, so later guards rebuild frames too.

  Inlined bodies may also allocate and store:
  - **Allocation** (small Map literals, objects with a profiled shape) and
    **String concatenation** are safepoints. The root frame stands at its
    outermost call op (live GPRs published, that op's GC map and PC), the
    inlined frames are published as shadow frames, the allocation reads its
    operands from the innermost bank, and the published roots are reloaded on
    both edges. A failure (contract, non-String operand) deoptimizes with
    rebuilt frames. Other object factories need the interpreter's own
    registers and still decline.
  - **Class field stores with a type contract** (anywhere, not only inlined)
    run in a non-allocating leaf helper that validates the value (field type,
    generic field), applies the write barrier and stores. A rejected value
    deoptimizes before the store, and the interpreter reports the error. With
    reactivity enabled the op runs through its handler instead (it notifies).

  Declines:
  - recursive inlining (a callee already being translated);
  - stores, allocations, or calls from inlined bodies, when the root recurses
    natively (nested frames replay the outermost self-call);
  - other helpers (generic ops, structural bindings), the remaining
    allocation kinds and loops inside an inlined body; dispatched calls past
    the budget;
  - memoized callees that make calls.

  A declined site stays a `RuntimeOp`. `NAPALM_JIT_EVENTS=1` prints each
  `v2 inlined` and `v2 inline declined` decision.

### Bounded language-call inlining

The recorder can inline bounded Napalm calls when it can prove the call target and safely reproduce the call/return path. Method-table epoch guards protect inlined dynamic dispatch assumptions.

Every inlined guard exits to the caller's call instruction and replays it, so no exit may follow a callee effect. Within that rule:

- **Receiver field stores** are buffered and emitted at the inlined `Return`, after every guard. A receiver class guard fixes the field layout first, so the stores' own checks cannot fail. Later loads of a stored slot are forwarded, and any load that could alias the receiver aborts inlining. Reactive VMs keep the baseline store path.
- **Structural property loads** of parameter objects use the same shaped/PIC native loads as root traces.
- **A structural binding** of a parameter whose proven type is exactly the bound contract is skipped.
- A callee already compiled by the whole-function tier may complete inside the recorded call step; the recorder accepts the caller continuation.

### Static type facts in traces

The recorder seeds trace values from the bytecode's static register types. Trace-entry values and loop phis take the types at the anchor. Values reloaded after a runtime boundary take the types at the boundary's resume PC, and statically bound calls also contribute their callee's `result_type`. The builder clears the boundary facts at every boundary, so a stale fact can never cross into a later epoch. These facts remove type, class and not-null guards on values that come from outside the recorded path.

The stock `list.length` and `list[i]` Invokes run natively (`HeapListLen`, `GuardInt32` + `GuardBounds` + `HeapListGet`). A statically typed `List<T>` receiver proves the element type `T` for in-bounds reads. Negative, out-of-range, fractional and range indices replay the original Invoke.

`NAPALM_JIT_DUMP=1` prints each compiled trace's live nodes and loop phis, to audit which guards survive.

### Trace IR optimizations

The current Trace optimizer includes a broad set of loop/speculation passes, including:

- canonicalization and copy cleanup;
- box/guard cancellation;
- loop representation promotion (`f64`, signed `i32`, unsigned `u32` loop phis). A Num counter used by bitwise operators also unboxes: `GuardUInt32` becomes `F64ToUInt32` (the check without the tag test). Integer induction speculation then counts that use as integer evidence, so `i` becomes an `i32` phi and `F64ToUInt32(Int32ToF64(i))` folds to `Int32ToUInt32(i)` (exit if negative). `numeric` (`(i % 7) * 0.5 - (i & 3)`): 85 → 31 ms;
- bitwise operands follow what was recorded. An exact u32 keeps `GuardUInt32` (its value *is* the operand, which phi promotion and range facts build on). Anything else takes `F64ToUInt32Wrap`: Napalm's total coercion (`num_to_u32`, truncate and wrap mod 2^32), inline in [-2^63, 2^63), with an exact pure helper on a cold path for NaN, infinities and huge values. It has no exit, so nothing speculates against the recorded value. The inliner always uses it, because a failed guard there replays the whole outer call. `F64ToUInt32Wrap(Int32ToF64(i))` folds to a `Reinterpret` of `i`, so a counter starting at -300 used as `i | 1` runs one guard-free trace (before: 4 identical, always-failing side traces);
- sparse conditional constant propagation (SCCP);
- induction-variable simplification;
- class/type propagation;
- dominator-tree GVN/CSE;
- loop-invariant code motion (LICM);
- partial redundancy elimination (PRE);
- strength reduction;
- range analysis;
- load/store PRE;
- loop-invariant guard hoisting;
- loop unswitching;
- dead box/copy cleanup;
- module variables in loop phis (`AbsoluteSlotPromotion`, below).

The optimizer is careful not to move assumptions across full runtime synchronization boundaries where heap/register state may have changed.

**Module variables in loop phis.** A loop that reads and writes a module or static variable (an absolute VM slot) keeps it in a loop phi, as it keeps registers:

- one load in the preheader;
- its stores become the phi's backedge, and its loads read the current value;
- every exit of the body writes the value current at that exit back to the slot (`SideExit::absolute_writes`, stored by the native exit code, the native links and region links).

The final representation promotion then unboxes the phi like any Num loop variable. Top-level scripts thus run their loops like functions: `objects` 8.1 → 3.3 ms and `numeric` 92 → 85 ms, the same as their versions with a local variable; `lists` 64 → 53 ms.

Conditions:

- a loop-back trace with no runtime call (one may read or write module state);
- no store to the slot in the preheader;
- one value of the slot per exit (an exit shared by guards on both sides of a store has two);
- no exit taken before the loop starts also serves the body.

### Trace allocation and allocation sinking

The object-creating super-instructions (`NewObjectWithProperties`, `NewObjectEmpty`, `NewObjectShape`, `NewInterfaceOrTypeObject` without a structural contract) and the `NewClassInstance` shell are recorded as `TraceInst::NewObject`. Literals and `new C()` inside inlined bodies are recorded the same way; their constructor is inlined against the fresh instance. There is no runtime boundary, so surrounding SSA values and loop phis survive. The supported objects are shaped Maps and class instances with at most 4 inline slots.

Native code allocates through the non-safepointing `TraceActivation::new_object` helper. It bumps the TLAB and refills it from the space without a safepoint. Only when the heap needs a collection (or handle IDs run out) does the node's side exit replay the allocating bytecode in the interpreter.

`AllocationSinking` (escape analysis plus scalar replacement over the linear trace body) removes every `NewObject` whose uses are limited to:

- proofs that hold by construction: `GuardHeapObject`, `GuardClass`, `GuardNotNull`, `GuardNoContract` and write barriers;
- field reads and writes: `HeapLoadField`/`HeapStoreField`, `HeapMapGetShaped`/`HeapMapGetPic`/`HeapMapSetShaped` with constant keys;
- side-exit snapshots;
- the backedge of one loop phi (see below).

Reads become the current SSA value of the field and writes only update the tracked state.

Exits that still need a sunk object list it in `SideExit::virtuals`, with its field values at that point. The native exit stores those words in a manager-owned buffer (`TraceActivation::exit_virtual_words`) and returns to Rust. Rust allocates the objects after every other frame write, with the field words pinned as GC roots, and writes them to their registers. Such exits are never linked natively.

A loop-carried instance (`acc = acc.add(v)`) becomes one phi per field. The initial field values are loaded once in the preheader, after a class guard on the entry object. This requires that the body writes no other instance fields and makes no runtime calls. A flag phi marks the first iteration, and exits taken during it hand back the entry object itself instead of a copy, so identity is preserved.

Module variables work too:

- `AbsoluteSlotPromotion` runs first and turns a module variable into a loop phi.
- An object carried in a module variable is then sunk like one carried in a register.
- Exits materialize it into the variable's slot (`SideExit::absolute_writes` may hold a `Virtual`, stored by Rust after allocation).
- Unread phis that also carry the object (a scratch register the recorder made loop-carried) are removed with it.
- Return registers (`RET0/RET1`) are pruned from exit snapshots unless the resume point is a `MoveFromRet` that reads them. No GC map marks them live, so their value never survives past the instructions right after the call.

Measured: top-level `acc = acc.add(u)` (`methods`) 169 → 13 ms (Node 22 ms); `acc = new V(...)` (`alloc_only`) 167 → 12 ms.

Not sunk yet: objects stored into other objects, and nested sunk objects.

`NAPALM_TRACE_ALLOC=0` disables trace allocation (A/B measurements). `NAPALM_JIT_STATS` reports `sunk_allocations` and `materialized_objects`.

### Direct native heap fast paths

Selected hot heap operations lower directly to Cranelift instead of invoking the Rust opcode handler, including fast paths for operations such as:

- instance-field load/store;
- captured-cell load/store;
- List length/get/set;
- `list.push`: the helper receives the List's sidecar entry and object address, already proven by the kind guard. It pushes, applies the young-value barrier and updates the sidecar's `data`/`len` without any handle lookup. Only a List with contracts takes the checked path. Push loops: 50 → 28 ms (Node 20 ms). A fully native push would need a `#[repr(C)]` element buffer instead of `Vec<Value>`.
- Map length;
- String length;
- read/write barrier interactions where legal.

Generated code uses a small JIT-visible heap sidecar rather than depending on the private Rust `HeapObject` enum layout.

### Runtime leaf calls

Some uncommon non-GC operations can use synchronized **leaf** runtime helpers. These commit the required architectural state but preserve unrelated SSA/native values. A small per-trace leaf budget prevents mixed traces from turning into native-to-Rust trampoline loops.

Full GC/frame-changing runtime calls remain hard synchronization epochs.

### One trace lowering for both tiers

`napalm_tracing_jit/lower.rs` (`trace_lir`) lowers a trace, or a trace-tree region, to one LIR function.

**Cranelift tier.** It replays that LIR without the LIR passes. Trace IR optimization and Cranelift's egraph already cover straight-line traces, and the passes made short scripts 50-60% slower to start. `NAPALM_LIR_TRACE_OPT=1` runs them.

**LLVM tier.** It runs the full LIR pipeline and the LIR LLVM backend. Its lowering (`for_llvm`) adds what only LLVM uses:

- **Assumptions.** After shape, constant-index, list-index and bounds guards, plus dereferenceability of every sidecar entry.
- **Speculative identity guards.** When two invariant heap objects are both accessed in one access family (same kind and slot), with a write involved and at least three accesses in all, a guard checks that they differ. The access's own side exit is taken if they are the same object. The guard proves them distinct; at most 8 per epoch; `NAPALM_LLVM_NOALIAS_GUARDS=0` disables them.
- **FMA contraction.** `NAPALM_LLVM_ALLOW_FMA=1` enables it.

**Shared by both tiers:**

- **Identity proofs.** An executed reference-inequality guard proves two objects distinct, as does a speculative guard. The proof puts later accesses through each object in disjoint alias scopes, and lets a store through one keep the forwarded loads of the other. Proofs are dropped at every runtime/GC epoch, and never made in regions (members re-enter with new entry values).
- **Forwarded heap loads.** A store kills only the locations it may overlap: same kind and physical slot, through an object not proven distinct.
- **Shape guard hoisting.** In an epoch-free loop, the shape guard of a shaped-Map load that opens the body moves to the preheader.
- **PIC loads with one slot.** When every shape of a polymorphic Map load uses the same slot, the load uses that slot's alias region and forwarding.
- **`nsw` marks.** Trace IR's proven no-signed-wrap operations carry them.
- **Exit stubs never seed the value cache.** A stub ends in a return or a jump to another member, so it dominates nothing after it. Values first lowered while materializing one are dropped from the cache afterwards. So "cached" means "dominates this point", and a typed region link uses exactly that. It passes one of the member's own guarded entries for an unwritten slot only if that guard already ran, and never the guard the exit belongs to: that guard failed. Lowering such a value inside the stub re-ran its guard, and the guard's failure jumped back into the same shared stub. The result was a native cycle with no progress and no link-budget check (it hung a loop counting up from a negative `i` and using `i | 1`). Before this, the stub's value leaked into the hot path: invalid SSA that the Cranelift verifier rejects, and that crashed the egraph pass without the verifier (sync compilation).

**Not ported:** the old emitter's lifetime markers. LIR keeps loop state in SSA values instead of stack slots, so there is nothing to mark.

### Cranelift configuration and verification

The native tier supports Cranelift speed optimization, optional verifier checks, IR/VCode diagnostics, trace verification, configurable hotness thresholds, watchdog exits and detailed JIT statistics.

## 8. Async scheduler and event loop

Async functions reuse the VM's explicit frame/register state rather than native OS stacks.

Current scheduling is cooperative and keeps:

- a FIFO queue of ready async executions;
- suspended awaiters attached to Promises;
- a dedicated microtask queue;
- a deadline heap for timers;
- Promise forwarding/adoption edges;
- cancellation producers for events/tasks/promises.

When the VM has no runnable work, it can park until the next timer deadline instead of polling at fixed intervals.

Promise settlement and cancellation enqueue continuation work as microtasks instead of recursively resuming Fibers from inside settlement code.

This subsystem is intentionally the foundation that the later Napalm runtime can evolve into a larger N:M scheduler without changing Promise/`await` semantics again.

## 9. Structured errors without normal-path tax

Napalm's `try`/`catch` implementation uses protected ranges and handler metadata. There are no normal-path enter/leave-try dispatches.

- catch blocks are cold handler entries;
- exact error state is materialized at the catch safepoint;
- call frames retain enough call-site information to unwind across Napalm calls;
- hot code inside a protected region remains traceable/JIT-able;
- an actual exceptional edge returns to the baseline interpreter when required;
- escape/SROA conservatively preserves objects whose exceptional state must remain observable.

`defer`, `errdefer`, `finally`, `return`, `break`, and `continue` are lowered so required cleanup runs exactly once in lexical LIFO order.

## 10. Verification and differential testing

The engine contains verifier/test infrastructure for:

- WIR structural invariants;
- bytecode instruction boundaries and register ranges;
- precise GC maps;
- deoptimization/resume metadata;
- exception handler ranges;
- trace SSA and side-exit state;
- interpreter/JIT differential execution;
- original Napalm checksum compatibility for core benchmark kernels.

For the existing `jit.Napalm`, the test suite already checks known Napalm-compatible results for `integratePi`, `xorshift` and Mandelbrot with the JIT both disabled and enabled.

---

