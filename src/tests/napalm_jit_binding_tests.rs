#[test]
fn napalm_jit_xorshift_merges_numeric_diamonds_without_side_traces() {
    let definitions = include_str!("../../scripts/jit.napalm")
        .split("let pi = JitBench.integratePi(1000000)").next().unwrap();
    let source = format!("{definitions}\nconst result = JitBench.xorshift(10000);");
    let (program, entry, manifest) = compile_typescript_module(&source);
    for optimized in [false, true] {
        let mut vm = source_vm(&program, &manifest);
        vm.set_jit_options(Some(TracingJitOptions { optimize_trace_ir: optimized, ..Default::default() }));
        vm.run_module(entry).unwrap();
        assert_eq!(source_result(&vm), 695495781.0);
        if optimized {
            let stats = vm.jit_stats().unwrap();
            assert_eq!(stats.side_traces_compiled, 0, "{stats:?}");
            assert!(stats.native_iterations > 9900, "{stats:?}");
            assert!(stats.promoted_f64_loop_phis >= 2, "{stats:?}");
        }
    }
}

#[test]
fn napalm_jit_numeric_diamonds_preserve_untaken_arms_and_effects() {
    for source in [
        r#"
            class Test {
                static run(n) {
                    let a = 0.125;
                    let b = -0.75;
                    let i = 0;
                    while (i < n) {
                        if ((i & 1) == 0) {
                            a = b * 2;
                            b = a + i;
                        } else {
                            b = a / 2;
                            a = b - i;
                        }
                        i += 1;
                    }
                    return a + b;
                }
            }
            const result = Test.run(500);
        "#,
        r#"
            class Test {
                static run(n, bad) {
                    let total = 0;
                    let i = 0;
                    while (i < n) {
                        if (i < n) { total = total + i; }
                        else { total = bad * 2; }
                        i += 1;
                    }
                    return total;
                }
            }
            const result = Test.run(500, "not a number");
        "#,
        r#"
            class Test {
                static run(n) {
                    let total = 0;
                    const calls = [];
                    let i = 0;
                    while (i < n) {
                        if ((i & 7) < 4) {
                            calls.add(i);
                            total = total + i * 3;
                        } else {
                            total = total - i % 17;
                        }
                        i += 1;
                    }
                    return total + calls.count;
                }
            }
            const result = Test.run(500);
        "#,
    ] {
        let (program, entry, manifest) = compile_typescript_module(source);
        let mut baseline = source_vm(&program, &manifest);
        baseline.set_jit_options(None);
        baseline.run_module(entry).unwrap();
        let mut vm = source_vm(&program, &manifest);
        vm.run_module(entry).unwrap();
        assert_eq!(source_result(&vm), source_result(&baseline));
    }
}

#[test]
fn napalm_jit_inlines_typed_numeric_entry_kernel() {
    let definitions = include_str!("../../scripts/jit_entries.napalm")
        .split("EntryBench.run(1000)").next().unwrap();
    let source = format!("{definitions}\nconst result = EntryBench.run(2000);");
    let (program, entry, manifest) = compile_typescript_module(&source);
    let mut baseline = source_vm(&program, &manifest);
    baseline.set_jit_options(None);
    baseline.run_module(entry).unwrap();
    let mut vm = source_vm(&program, &manifest);
    vm.run_module(entry).unwrap();
    assert_eq!(source_result(&vm), source_result(&baseline));
    let stats = vm.jit_stats().unwrap();
    assert!(stats.inlined_calls > 0, "{stats:?}");
    assert_eq!(stats.invoke_direct_calls, 0, "{stats:?}");
    assert!(stats.native_iterations > 1800, "{stats:?}");
}

#[test]
fn napalm_jit_inlined_primitive_bindings_replay_type_errors() {
    for (ty, valid, invalid) in [("number", "1", "'bad'"), ("boolean", "true", "1"), ("null", "null", "false")] {
        let source = format!(r#"
            class Test {{
                static check(x) {{
                    let value: {ty} = x;
                    return value;
                }}
                static run() {{
                    const items = [{valid}, {invalid}];
                    let result = {valid};
                    let i = 0;
                    while (i < 500) {{
                        result = this.check(items[i < 400 ? 0 : 1]);
                        i += 1;
                    }}
                    return result;
                }}
            }}
            const result = Test.run();
        "#);
        let (program, entry, manifest) = compile_typescript_module(&source);
        for native in [false, true] {
            let mut vm = source_vm(&program, &manifest);
            if !native { vm.set_jit_options(None); }
            let error = vm.run_module(entry).expect_err("inlined binding must still fail");
            assert!(error.message.contains("Structural type error:"), "{ty}: {error}");
            if native {
                let stats = vm.jit_stats().unwrap();
                assert!(stats.native_entries > 0, "{ty}: {stats:?}");
                assert!(stats.inlined_calls > 0, "{ty}: {stats:?}");
            }
        }
    }
}

#[test]
fn napalm_jit_numeric_bindings_stay_native_in_mandelbrot() {
    let definitions = include_str!("../../scripts/jit.napalm")
        .split("let pi = JitBench.integratePi(1000000)").next().unwrap();
    let source = format!("{definitions}\nconst result = JitBench.mandelbrot(80, 60, 100);");
    let (program, entry, manifest) = compile_typescript_module(&source);
    let mut vm = source_vm(&program, &manifest);
    vm.run_module(entry).unwrap();
    assert_eq!(source_result(&vm), 196065774.0);
    let jit = vm.jit.as_ref().unwrap();
    assert!(jit.stats().traces_compiled > 0);
    assert!(jit.stats().promoted_f64_loop_phis > 0, "{:?}", jit.stats());
    let mut doubled = false;
    for function in &vm.prepared.functions {
        for (index, &cached) in function.jit_trace_headers.iter().enumerate() {
            if cached == NO_INDEX { continue; }
            let trace = jit.trace(TraceId(cached)).unwrap();
            doubled |= trace.nodes.iter().any(|node| matches!(node.kind,
                crate::napalm_trace_ir::TraceInst::F64Binary { op: crate::napalm_ir::F64BinOp::Add, lhs, rhs } if lhs == rhs
            ));
            assert_eq!(trace.anchor.location, TraceLocation::new(function.id, BytecodePc(function.raw_pcs[index])));
            assert!(!trace.nodes.iter().any(|node| matches!(node.kind,
                crate::napalm_trace_ir::TraceInst::Runtime { .. }
                | crate::napalm_trace_ir::TraceInst::RuntimeCall { .. }
            )), "numeric loops must not redispatch primitive bindings");
        }
    }
    assert!(doubled, "the loop must retain the hoisted 2.0 literal and reduce multiplication to addition");
}

#[test]
fn napalm_jit_primitive_bindings_replay_type_errors_after_warmup() {
    for (ty, valid, invalid) in [("number", "1", "'bad'"), ("boolean", "true", "1"), ("null", "null", "false")] {
        let source = format!(r#"
            const items = [{valid}, {invalid}];
            function run() {{
                let value: {ty} = {valid};
                let i = 0;
                while (i < 500) {{
                    value = items[i < 400 ? 0 : 1];
                    i += 1;
                }}
                return value;
            }}
            const result = run();
        "#);
        let (program, entry, manifest) = compile_typescript_module(&source);
        for native in [false, true] {
            let mut vm = source_vm(&program, &manifest);
            if !native { vm.set_jit_options(None); }
            let error = vm.run_module(entry).expect_err("invalid primitive must still fail");
            assert!(error.message.contains("Structural type error:"), "{ty}: {error}");
            if native { assert!(vm.jit_stats().unwrap().native_entries > 0, "{ty}"); }
        }
    }
}


/// Module variables a loop reads and writes live in loop phis
/// (`AbsoluteSlotPromotion`); every way out of the loop (a side exit
/// mid-iteration, a `break`, the end) must leave their slots exactly as the
/// interpreter would.
#[test]
fn napalm_jit_module_variables_in_loop_phis_match_the_interpreter() {
    for (source, promoted) in [
        // A branch taken once mid-loop leaves through a side exit after `s`
        // was updated in that iteration.
        ("let s = 0; let t = 0;
          for (let i = 0; i < 20000; i++) { s += i * 0.5; if (i == 15000) { t = s; } }
          const result = s + t * 3;", true),
        // `break` leaves with the value just stored.
        ("let s = 1; let n = 0;
          while (true) { s = s * 1.0001 + 1; n++; if (s > 5000) { break; } }
          const result = s + n;", true),
        // Two variables feeding each other: one's new value is the other's
        // value at the top of the iteration.
        ("let a = 1; let b = 2;
          for (let i = 0; i < 10000; i++) { const t = a; a = b; b = t + (i & 3); }
          const result = a * 3 + b;", true),
        // A call in the body may read the variable: nothing is promoted.
        ("let s = 0;
          function peek() { return s; }
          for (let i = 0; i < 5000; i++) { s += 1; if (peek() < 0) { s = 0; } }
          const result = s;", false),
    ] {
        let (program, entry, manifest) = compile_typescript_module(source);
        let mut baseline = source_vm(&program, &manifest);
        baseline.set_jit_options(None);
        baseline.run_module(entry).unwrap();
        let expected = source_result(&baseline);
        let mut vm = source_vm(&program, &manifest);
        vm.run_module(entry).unwrap();
        assert_eq!(source_result(&vm), expected, "{source}");
        let stats = vm.jit_stats().unwrap();
        assert!(stats.native_iterations > 1000, "{source}\n{stats:?}");
        if promoted {
            assert!(stats.promoted_absolute_slots >= 1, "{source}\n{stats:?}");
        }
    }
}

/// Loop variables that feed each other (`t = a; a = b; b = t + ...`): one
/// phi's backedge is the other phi, so that phi must stay a tagged word. Once
/// failed with "trace verification failed: invalid loop phi backedge".
#[test]
fn napalm_jit_loop_variables_feeding_each_other_keep_tagged_backedges() {
    let source = "function swap() {
                      let a = 1; let b = 2;
                      for (let i = 0; i < 10000; i++) { const t = a; a = b; b = t + (i & 3); }
                      return a * 3 + b;
                  }
                  const result = swap();";
    let (program, entry, manifest) = compile_typescript_module(source);
    let mut baseline = source_vm(&program, &manifest);
    baseline.set_jit_options(None);
    baseline.run_module(entry).unwrap();
    let mut vm = source_vm(&program, &manifest);
    vm.run_module(entry).unwrap();
    assert_eq!(source_result(&vm), source_result(&baseline));
    assert!(vm.jit_stats().unwrap().native_iterations > 1000, "{:?}", vm.jit_stats());
}

/// Native `list.push` (resolved sidecar entry and object, no handle lookups):
/// growth, heap values under collection pressure (young-value barrier), and
/// a List with a contract (checked path, same error as the interpreter).
#[test]
fn napalm_jit_native_list_push_matches_the_interpreter() {
    for source in [
        "function build() { const xs = []; for (let i = 0; i < 30000; i++) { xs.push(i * 2); }
                            let s = 0; for (const x of xs) { s += x; } return s + xs.length; }
         const result = build();",
        "class P { constructor(v) { this.v = v; } }
         const keep = [];
         function build() { for (let i = 0; i < 40000; i++) { keep.push(new P(i)); keep.push('s' + (i % 7)); }
                            let s = 0; for (let i = 0; i < keep.length; i += 2) { s += keep[i].v; } return s + keep.length; }
         const result = build();",
    ] {
        let (program, entry, manifest) = compile_typescript_module(source);
        let mut baseline = source_vm(&program, &manifest);
        baseline.set_jit_options(None);
        baseline.run_module(entry).unwrap();
        let mut vm = source_vm(&program, &manifest);
        vm.run_module(entry).unwrap();
        assert_eq!(source_result(&vm), source_result(&baseline), "{source}");
        assert!(vm.jit_stats().unwrap().native_iterations > 1000, "{source}");
    }
    let contracted = "const xs: number[] = [];
                      function fill(bad) { for (let i = 0; i < 5000; i++) { xs.push(i < 4000 ? i : bad); } return xs.length; }
                      const result = fill('not a number');";
    let (program, entry, manifest) = compile_typescript_module(contracted);
    let mut baseline = source_vm(&program, &manifest);
    baseline.set_jit_options(None);
    let expected = baseline.run_module(entry).expect_err("the contract rejects the string");
    let mut vm = source_vm(&program, &manifest);
    let error = vm.run_module(entry).expect_err("the contract rejects the string natively too");
    assert_eq!(error.message, expected.message);
}

/// An object carried in a module variable (`acc = new V(...)`, `acc =
/// acc.add(u)` at top level) is scalar-replaced like a register's: exits
/// mid-iteration materialize it into the variable, the first iteration hands
/// back the very object the loop was entered with, and code after the loop
/// sees an ordinary object.
#[test]
fn napalm_jit_objects_carried_in_module_variables_match_the_interpreter() {
    for source in [
        "class V { constructor(x, y) { this.x = x; this.y = y; } add(o) { return new V(this.x + o.x, this.y + o.y); } }
         let acc = new V(0, 0); const u = new V(1, 2);
         for (let i = 0; i < 20000; i++) { acc = acc.add(u); }
         const result = acc.x * 1000 + acc.y;",
        // A branch taken once leaves mid-iteration, after the new object.
        "class V { constructor(x, y) { this.x = x; this.y = y; } }
         let acc = new V(0, 0); let seen = null;
         for (let i = 0; i < 20000; i++) { acc = new V(acc.x + 1, i); if (i == 15000) { seen = acc; } }
         const result = acc.x + seen.y * 2;",
        // Identity of the entry object survives a first-iteration exit.
        "class V { constructor(x) { this.x = x; } }
         const start = new V(5); let acc = start; let same = 0;
         for (let r = 0; r < 300; r++) {
             acc = start;
             for (let i = 0; i < 50; i++) { if (i == 0 && acc === start) { same++; } acc = new V(acc.x + 1); }
         }
         const result = acc.x + same;",
    ] {
        let (program, entry, manifest) = compile_typescript_module(source);
        let mut baseline = source_vm(&program, &manifest);
        baseline.set_jit_options(None);
        baseline.run_module(entry).unwrap();
        let mut vm = source_vm(&program, &manifest);
        vm.run_module(entry).unwrap();
        assert_eq!(source_result(&vm), source_result(&baseline), "{source}");
        let stats = vm.jit_stats().unwrap();
        assert!(stats.native_iterations > 1000, "{source}\n{stats:?}");
    }
}

/// A Num loop counter used by bitwise operators and `%` becomes an Int32
/// induction variable (`F64ToUInt32` / `Int32ToUInt32`, or, for a counter
/// recorded negative, the wrapping view: a reinterpret of its bits). `%`
/// keeps its f64 sign rules (-0).
#[test]
fn napalm_jit_integer_counters_with_bitwise_and_remainder_match_the_interpreter() {
    // (source, negative counter, side traces allowed)
    for (source, negative, side_traces) in [
        ("function run() { let s = 0; for (let i = 0; i < 20000; i++) { s += (i % 7) * 0.5 - (i & 3); } return s; }
         const result = run();", false, 0),
        ("let s = 0; for (let i = 0; i < 20000; i++) { s += (i % 7) * 0.5 - (i & 3); }
         const result = s;", false, 0),
        // Starts negative: one trace covers both signs.
        ("function run() { let s = 0; for (let i = -300; i < 6000; i++) { s += (i | 1) + (i & 6) + (i % 5); } return s; }
         const result = run();", true, 0),
        // -7 % 7 is -0: 1 / (-0) is -Infinity. Always negative (the one side
        // trace is the `r == 0` arm).
        ("function run() { let s = 0; for (let i = -6000; i < 0; i++) { const r = i % 7; s += (1 / (r == 0 ? r : 1)) > 0 ? 1 : 2; s += i & 1; } return s; }
         const result = run();", true, 1),
    ] {
        let (program, entry, manifest) = compile_typescript_module(source);
        let mut baseline = source_vm(&program, &manifest);
        baseline.set_jit_options(None);
        baseline.run_module(entry).unwrap();
        let mut vm = source_vm(&program, &manifest);
        vm.run_module(entry).unwrap();
        assert_eq!(source_result(&vm), source_result(&baseline), "{source}");
        let stats = vm.jit_stats().unwrap();
        assert!(stats.native_iterations > 150, "{source}\n{stats:?}");
        // Negative operands no longer leave the trace: they used to fail the
        // UInt32 guard every iteration and spawn identical, always-failing
        // side traces.
        assert!(stats.side_traces_compiled <= side_traces, "{source}\n{stats:?}");
        if negative {
            assert!(stats.side_exits < 100, "{source}\n{stats:?}");
        }
    }
}

/// Napalm's bitwise coercion (truncate toward zero, wrap modulo 2^32) runs
/// natively for every Num operand: negative, fractional and beyond-u32
/// values inline, and NaN, infinities and |x| >= 2^63 through the exact cold
/// helper, in recorded operators, `~`, shifts and inlined callees. Loops
/// without branches (`straight`) have nothing that can fail: no side traces.
/// Every tier matches the interpreter bit for bit.
#[test]
fn napalm_jit_bitwise_operators_wrap_like_the_interpreter() {
    let sources = [
        // Every operator on a negative counter and a negative constant.
        ("function run() { let s = 0; for (let i = -5000; i < 5000; i++) { s += (i | 1) + (i & 6) + (i ^ -3) + (i << 3) + (i >> 2) + ~i; } return s; }
          const result = run();", true),
        // Fractions and values beyond u32, positive and negative.
        ("const xs = [-1.5, 2.75, -0.5, 4294967301, -4294967301.25, 1000000000000003, -1000000000000000.5, 3000000000];
          function run() { let s = 0; for (let i = 0; i < 16000; i++) { const x = xs[i % 8] - i; s += (x | 0) + (x & 255) + (x >> 1) + (x << 2) + (~x); } return s; }
          const result = run();", true),
        // The cold helper now and then: NaN, infinities, 1e19, -1e300.
        ("const odd = [0 / 0, 1 / 0, -1 / 0, 10000000000000000000, -1e300];
          function run() { let s = 0; for (let i = -8000; i < 8000; i++) { const x = i % 97 == 0 ? odd[(i + 8000) % 5] : i * 0.75; s += (x | 0) ^ (x & 65535); } return s; }
          const result = run();", false),
        // An inlined callee: no observation there, the wrapping form always.
        ("function mix(a, b) { return ((a ^ b) & 1023) + (a | 0) + (b >> 3); }
          function run() { let s = 0; for (let i = -6000; i < 6000; i++) { s += mix(i, -i * 3 - 0.5); } return s; }
          const result = run();", false),
        // NaN and +-Infinity every iteration, beside ordinary values.
        ("function run() { let s = 0; for (let i = -6000; i < 6000; i++) { s += ((i / 0) | 7) + ((0 / 0) & i) + ((i * 1e300 * 1e300) ^ i); } return s; }
          const result = run();", true),
    ];
    let mut tiers: Vec<(&str, Option<TracingJitOptions>)> = vec![
        ("default", Some(TracingJitOptions::default())),
        ("cranelift", Some(TracingJitOptions { llvm_hot_threshold: 0, cranelift_background_compile: false, ..Default::default() })),
    ];
    if cfg!(feature = "llvm-jit") {
        tiers.push(("llvm", Some(TracingJitOptions {
            llvm_hot_threshold: 1,
            llvm_background_compile: false,
            cranelift_background_compile: false,
            ..Default::default()
        })));
    }
    for (source, straight) in sources {
        let (program, entry, manifest) = compile_typescript_module(source);
        let mut baseline = source_vm(&program, &manifest);
        baseline.set_jit_options(None);
        baseline.run_module(entry).unwrap();
        let expected = source_result(&baseline);
        for (tier, options) in &tiers {
            let mut vm = source_vm(&program, &manifest);
            vm.set_jit_options(options.clone());
            vm.run_module(entry).unwrap();
            let result = source_result(&vm);
            let stats = vm.jit_stats().unwrap();
            assert_eq!(result.to_bits(), expected.to_bits(), "[{tier}] {result} != {expected}\n{source}\n{stats:?}");
            assert!(stats.native_iterations > 1000, "[{tier}] {source}\n{stats:?}");
            if straight {
                assert_eq!(stats.side_traces_compiled, 0, "[{tier}] {source}\n{stats:?}");
                assert!(stats.side_exits < 100, "[{tier}] {source}\n{stats:?}");
            }
        }
    }
}