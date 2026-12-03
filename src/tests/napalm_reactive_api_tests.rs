// Standalone reactivity: Context / Source / Computed / Effect, the reactive
// prelude injected into modules that use `Context` (napalm_reactive_vm.rs).

/// Run `source` in the interpreter and with an eager JIT; both must produce
/// `expected` (the formatted module variable `result`).
fn reactive_api_both(source: &str, expected: &str) {
    let (program, entry, manifest) = compile_typescript_module(source);
    for jit in [false, true] {
        let mut vm = reactive_vm(&program, &manifest, jit);
        vm.run_module(entry).unwrap_or_else(|error| panic!("jit={jit}: {error:?}"));
        let result = last_source_variable(&vm);
        assert_eq!(HostContext { heap: &mut vm.heap }.format_value(result), expected, "jit={jit}");
        assert!(vm.reactive_pending_effects.is_empty(), "jit={jit}");
        assert!(!vm.reactive_draining && vm.reactive_batch_depth == 0, "jit={jit}");
        assert!(vm.fiber(0).reactive_stack.is_empty(), "jit={jit}");
    }
}

#[test]
fn reactive_prelude_parses_cleanly() {
    let parsed = crate::napalm_front_main::parse("prelude", crate::napalm_front_main::REACTIVE_PRELUDE);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
}

#[test]
fn reactive_api_sources_computeds_effects_batch_and_dispose() {
    reactive_api_both(r#"
        const log = [];
        const context = new Context();
        const costPerHour = context.source(100);
        const hours = context.source(24);
        const base = context.computed(() => costPerHour.get() * hours.get());
        const taxes = context.source(2);
        const total = context.computed(() => base.get() * taxes.get());
        const effect = context.effect(() => { log.push(total.get()); });   // runs now
        costPerHour.set(200);                       // runs before set() returns
        log.push(-1);
        context.batch(() => {                       // one run for both writes
            costPerHour.set(250);
            hours.set(72);
            log.push(-2);
        });
        costPerHour.set(250);                       // equal value: nothing runs
        effect.dispose();
        costPerHour.set(1);                         // disposed: nothing runs
        log.push(total.get());
        log.push(effect.disposed);
        var result = log;
    "#, "[4800, 9600, -1, -2, 36000, 144, true]");
}

#[test]
fn reactive_api_effects_cascade_settle_and_do_not_retrigger_themselves() {
    reactive_api_both(r#"
        const log = [];
        const context = new Context();
        const input = context.source(1);
        const doubled = context.source(0);
        const parity = context.computed(() => input.get() % 2);
        // Writes another source: the second effect runs in the same drain.
        context.effect(() => { doubled.set(input.get() * 2); });
        context.effect(() => { log.push("d" + doubled.get()); });
        // Reads parity only: equal recomputed values do not run it again.
        context.effect(() => { log.push("p" + parity.get()); });
        // Writes what it read: no self-retrigger.
        const counter = context.source(0);
        context.effect(() => { counter.set(counter.get() + 1); });
        input.set(3);
        input.set(4);
        log.push("c" + counter.get());
        var result = log;
    "#, "[d2, p1, d6, p0, d8, c1]");
}

#[test]
fn reactive_api_nested_batches_and_dynamic_dependencies() {
    reactive_api_both(r#"
        const log = [];
        const context = new Context();
        const useA = context.source(true);
        const a = context.source("a1");
        const b = context.source("b1");
        context.effect(() => { log.push(useA.get() ? a.get() : b.get()); });
        b.set("b2");                     // not read by the last run
        context.batch(() => {
            context.batch(() => { a.set("a2"); });
            log.push("inner done");      // the inner batch end does not drain
            a.set("a3");
        });
        useA.set(false);                 // switches to b
        a.set("a4");                     // no longer an edge
        b.set("b3");
        var result = log;
    "#, "[a1, inner done, a3, b2, b3]");
}

#[test]
fn reactive_api_effects_track_class_fields_and_computed_properties() {
    // Effects observe any reactive read. A plain field write is not followed
    // by a drain: the effect runs from the flush microtask.
    let (program, entry, manifest) = compile_typescript_module(r#"
        class Cart {
            items = 1; price = 10;
            computed total() { return this.items * this.price; }
        }
        const cart = new Cart();
        const context = new Context();
        const log = [];
        const discount = context.source(0);
        context.effect(() => { log.push(cart.total - discount.get()); });
        async function main() {
            discount.set(5);                       // synchronous
            cart.items = 3;                        // ordinary field: microtask
            log.push("before flush");
            await Timer.microtask(() => null);
            await Timer.microtask(() => null);
            log.push("after flush");
        }
        main();
        var result = log;
    "#);
    for jit in [false, true] {
        let mut vm = reactive_vm(&program, &manifest, jit);
        vm.run_module(entry).unwrap_or_else(|error| panic!("jit={jit}: {error:?}"));
        let log = last_source_variable(&vm);
        assert_eq!(
            HostContext { heap: &mut vm.heap }.format_value(log),
            "[10, 5, before flush, 25, after flush]",
            "jit={jit}",
        );
    }
}

#[test]
fn reactive_api_exceptions_dispose_inside_a_run_and_context_dispose() {
    reactive_api_both(r#"
        const log = [];
        const context = new Context();
        const s = context.source(0);
        context.effect(() => {
            const v = s.get();
            if (v == 1) { throw "boom"; }
            log.push("e" + v);
        });
        try { s.set(1); } catch (error) { log.push("caught " + error); }
        s.set(2);                                  // the drain state recovered
        const once = context.source(0);
        let self = null;
        self = context.effect(() => {
            log.push("once" + once.get());
            if (once.get() > 0) { self.dispose(); }
        });
        once.set(1);
        once.set(2);                               // disposed during its run
        context.dispose();
        s.set(3);                                  // every effect is gone
        log.push("end");
        var result = log;
    "#, "[e0, caught boom, e2, once0, once1, end]");
}

#[test]
fn reactive_api_divergent_effects_report_an_error() {
    let (program, entry, manifest) = compile_typescript_module(r#"
        const context = new Context();
        const a = context.source(0);
        const b = context.source(0);
        context.effect(() => { b.set(a.get() + 1); });
        context.effect(() => { a.set(b.get() + 1); });
        var result = a.get();
    "#);
    let mut vm = reactive_vm(&program, &manifest, false);
    let error = vm.run_module(entry).expect_err("ping-pong effects never settle");
    assert!(error.message.contains("did not settle"), "{error:?}");
}

#[test]
fn reactive_api_hot_loops_match_the_interpreter() {
    // Sources, computeds and effects in traced loops: computed bodies (with
    // their closures) recomputed natively, effects run by the drain.
    reactive_api_both(r#"
        const context = new Context();
        const a = context.source(1);
        const b = context.source(2);
        const sum = context.computed(() => a.get() + b.get());
        const scaled = context.computed(() => sum.get() * 3);
        const parity = context.computed(() => scaled.get() % 2);
        let effectRuns = 0;
        let seen = 0;
        context.effect(() => { effectRuns = effectRuns + 1; seen = parity.get(); });
        let total = 0;
        for (let i = 0; i < 3000; i++) {
            a.set(i);
            total = total + scaled.get();
            if (i % 7 == 0) { context.batch(() => { a.set(i + 1); b.set(i); }); }
            total = total + sum.get() + parity.get();
        }
        var result = [total, effectRuns, seen];
    "#, "[35945186, 2573, 1]");
}

#[test]
fn reactive_api_is_not_injected_over_user_declarations() {
    // A module with its own `Effect` keeps it, and the parser still treats
    // `computed(...)` / `watch(...)` as ordinary method names.
    run_napalm(r#"
        class Effect { constructor(n) { this.n = n; } }
        class Context {
            computed(fn) { return fn() + 1; }
            watch() { return "w"; }
        }
        const c = new Context();
        const result = [new Effect(3).n, c.computed(() => 41), c.watch()];
    "#, "[3, 42, w]");
}
