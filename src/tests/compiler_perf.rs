//! Manual compiler-only workload; no VM/JIT execution enters the timings.
//! Run with `cargo test --release compiler_workload -- --ignored --nocapture`.

use std::{hint::black_box, time::Instant};

fn closure_workload_source() -> String {
    let mut source = String::new();
    for index in 0..256 {
        source.push_str(&format!(r#"
            function function_{index}(x: number) {{
                const inner = (y: number) => x + y;
                let sum = 0;
                for (let j = 0; j < 8; j++) {{ sum += inner(j); }}
                return sum;
            }}
        "#));
    }
    source
}

#[test]
#[ignore = "manual compiler timing workload"]
fn compiler_workload() {
    let source = closure_workload_source();
    let mut timings = [Vec::new(), Vec::new(), Vec::new()];
    for iteration in 0..6 {
        let start = Instant::now();
        let parsed = crate::napalm_front_main::parse("compiler-workload.napalm", &source);
        let parse_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);

        let mut hir = crate::napalm_ir::Program::new();
        crate::napalm_builtin::install_hir_builtins(&mut hir);
        let start = Instant::now();
        let lowered = crate::napalm_lowerer::lower_module(
            &mut hir, "compiler-workload.napalm", &source, "workload", &parsed.module,
        );
        let lower_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert!(!lowered.has_errors(), "{:?}", lowered.diagnostics);

        let start = Instant::now();
        let bytecode = crate::napalm_pipeline::compile_program(&mut hir).unwrap();
        let compile_ms = start.elapsed().as_secs_f64() * 1000.0;
        black_box(&bytecode);
        if iteration != 0 {
            for (samples, value) in timings.iter_mut().zip([parse_ms, lower_ms, compile_ms]) {
                samples.push(value);
            }
        }
    }
    for (name, samples) in ["parse", "lower", "optimize+bytecode"].into_iter().zip(&mut timings) {
        samples.sort_by(f64::total_cmp);
        eprintln!("compiler_workload {name}: median {:.3} ms (5 samples)", samples[2]);
    }
}

fn class_workload_source() -> String {
    let mut source = String::new();
    for index in 0..64 {
        source.push_str(&format!(r#"
            class Counter_{index} {{
                value: number;
                constructor(value: number = 1) {{ this.value = value; }}
                step(delta: number = 1) {{ this.value += delta; return this.value; }}
                get current() {{ return this.value; }}
                set current(value) {{ this.value = value; }}
            }}
            function use_{index}(value: number) {{
                const counter = new Counter_{index}(value);
                let total = 0;
                for (let j = 0; j < 8; j++) {{ total += counter.step(j); }}
                return total;
            }}
        "#));
    }
    source
}

fn wide_workload_source() -> String {
    let mut source = String::new();
    for function in 0..8 {
        source.push_str(&format!("function wide_{function}(x: number) {{\n"));
        for index in 0..96 { source.push_str(&format!("let v{index} = x + {index};\n")); }
        source.push_str("for (let j = 0; j < 8; j++) { if (j < 4) {\n");
        for index in 0..96 { source.push_str(&format!("v{index} += j;\n")); }
        source.push_str("} else {\n");
        for index in 0..96 { source.push_str(&format!("v{index} -= j;\n")); }
        source.push_str("} } return ");
        source.push_str(&(0..96).map(|i| format!("v{i}")).collect::<Vec<_>>().join(" + "));
        source.push_str("; }\n");
    }
    source
}

/// Isolate lowering from parsing, builtin installation, HIR optimization and
/// bytecode emission. Each sample still creates and returns a fresh HIR program.
#[test]
#[ignore = "manual HIR lowering timing workloads"]
fn hir_lowering_workloads() {
    for (name, source) in [
        ("closures", closure_workload_source()),
        ("classes", class_workload_source()),
        ("wide", wide_workload_source()),
    ] {
        let parsed = crate::napalm_front_main::parse("hir-bench.napalm", &source);
        assert!(!parsed.has_errors(), "{name}: {:?}", parsed.diagnostics);
        let mut timings = Vec::with_capacity(51);
        for iteration in 0..58 {
            let mut hir = crate::napalm_ir::Program::new();
            crate::napalm_builtin::install_hir_builtins(&mut hir);
            let start = Instant::now();
            let lowered = crate::napalm_lowerer::lower_module(
                &mut hir, "hir-bench.napalm", &source, "workload", &parsed.module,
            );
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            assert!(!lowered.has_errors(), "{name}: {:?}", lowered.diagnostics);
            black_box(&hir);
            if iteration >= 7 { timings.push(elapsed); }
        }
        timings.sort_by(f64::total_cmp);
        eprintln!("hir_lowering_workloads {name}: median {:.3} ms (51 samples)", timings[25]);
    }
}
