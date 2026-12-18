#[test]
fn napalm_strings_search_positions_and_overlapping_matches() {
    run_napalm(r#"
        const text = 'aé😀aé😀';
        const result = [text.includes('é😀'), text.contains('é😀'), text.includes(''),
            text.includes('missing'), text.indexOf('é'), text.indexOf('é', 2),
            text.indexOf('é', -9), text.indexOf('é', 99), text.indexOf('', 99),
            text.lastIndexOf('é'), text.lastIndexOf('é', 3), text.lastIndexOf('é', -1),
            text.lastIndexOf('', 99), text.lastIndexOf('missing'),
            'aaa'.lastIndexOf('aa'), 'aaaa'.lastIndexOf('aa', 1),
            'ééé'.lastIndexOf('éé', 1), '😀😀😀'.lastIndexOf('😀😀', 0),
            'a😀é'.lastIndexOf('é', 0), ''.lastIndexOf(''), ''.indexOf('x')];
    "#, "[true, true, true, false, 1, 4, 1, -1, 6, 4, 1, -1, 6, -1, 1, 1, 1, 0, -1, 0, -1]");
}

#[test]
fn napalm_strings_hash_code_matches_java() {
    // Java: "polygenelubricants".hashCode() == Integer.MIN_VALUE (wraps).
    run_napalm(r#"
        let built = 'ab';
        built = built + 'c';
        const result = [''.hashCode(), 'abc'.hashCode(), built.hashCode(),
            'hello'.hashCode(), 'é'.hashCode(), '😀'.hashCode(),
            'polygenelubricants'.hashCode()];
    "#, "[0, 96354, 96354, 99162322, 233, 1772899, -2147483648]");
}

#[test]
fn napalm_strings_concatenation_shares_buffers_safely() {
    // Appends into the newest String's buffer must never disturb older views
    // sharing it, nor branches grown from the same prefix.
    run_napalm(r#"
        let s = 'x'.repeat(70);
        const a = s + 'A';
        const b = s + 'B';
        const c = a + 'C';
        const d = a + 'D';
        System.gc();
        let grow = '';
        const snaps = [];
        for (let i = 0; i < 40; i++) { grow = grow + i; if (i % 13 == 0) { snaps.add(grow); } }
        const result = [a.length, b[70], c[71], d[71], s.length, c == s + 'AC', snaps, grow.length];
    "#, "[71, B, C, D, 70, true, [0, 012345678910111213, 01234567891011121314151617181920212223242526, 0123456789101112131415161718192021222324252627282930313233343536373839], 70]");
}

#[test]
fn napalm_strings_subscripts_use_scalar_indices() {
    run_napalm(r#"
        const text: string = 'aé😀';
        const dynamic: any = text;
        const result = [text[0], text[1], text[2], text[-1], text[-3],
            text[3], text[-4], ''[0], dynamic[2], text[1 + 1], text];
    "#, "[a, é, 😀, 😀, a, null, null, null, 😀, 😀, aé😀]");
}

#[test]
fn napalm_strings_padding_and_repeat() {
    run_napalm(r#"
        const text = 'é😀';
        const result = [text.padStart(5, 'ab'), text.padEnd(5, '😀é'),
            'x'.padStart(3), 'x'.padEnd(3), text.padStart(1), text.padEnd(-1),
            text.padStart(9, ''), ''.padEnd(3, 'é😀'),
            text.repeat(3), text.repeat(0).length, ''.repeat(9007199254740991).length,
            text.repeat(1), text];
    "#, "[abaé😀, é😀😀é😀,   x, x  , é😀, é😀, é😀, é😀é, é😀é😀é😀, 0, 0, é😀, é😀]");
}

#[test]
fn napalm_strings_split_empty_separator_limits_and_gc() {
    run_napalm(r#"
        const text = ',a,,é😀,';
        const parts = text.split(',');
        System.gc();
        const result = [parts, text.split(',', 3), text.split(',', 0).length,
            'é😀'.split(''), 'é😀'.split('', 1), ''.split('').length,
            ''.split(',').length, ''.split().length, 'abc'.split(),
            'abc'.split('x'), 'a--b--'.split('--'), 'aaa'.split('aa'),
            'a.b'.split('.'), 'a\0b'.split('\0'), text];
    "#, "[[, a, , é😀, ], [, a, ], 0, [é, 😀], [é], 0, 1, 1, [abc], [abc], [a, b, ], [, a], [a, b], [a, b], ,a,,é😀,]");
}

#[test]
fn napalm_strings_replace_literal_first_all_and_empty_search() {
    run_napalm(r#"
        const text = 'é😀é😀';
        const result = [text.replace('é', 'x'), text.replaceAll('é', 'x'),
            text.replace('absent', 'x'), text.replaceAll('😀', ''),
            'aaaaa'.replaceAll('aa', 'x'), 'a.b.'.replaceAll('.', '$&'),
            'é😀'.replace('', '-'), 'é😀'.replaceAll('', '-'),
            ''.replace('', 'x'), ''.replaceAll('', 'x'),
            'a'.replaceAll('a', 'aa'), 'x'.replace('x', '$1$$'), text];
    "#, "[x😀é😀, x😀x😀, é😀é😀, éé, xxa, a$&b$&, -é😀, -é-😀-, x, x, aa, $1$$, é😀é😀]");
}

#[test]
fn napalm_strings_invalid_arguments_are_catchable() {
    run_napalm(r#"
        let errors = 0;
        try { 'a'.includes(1); } catch (e) { errors++; }
        try { 'a'.indexOf('a', 0.5); } catch (e) { errors++; }
        try { 'a'.lastIndexOf('a', Num.nan); } catch (e) { errors++; }
        try { 'a'[false]; } catch (e) { errors++; }
        try { 'a'[0.5]; } catch (e) { errors++; }
        try { 'a'.padStart(2.5); } catch (e) { errors++; }
        try { 'a'.padEnd(Num.infinity); } catch (e) { errors++; }
        try { 'a'.padStart(3, 1); } catch (e) { errors++; }
        try { 'a'.repeat(-1); } catch (e) { errors++; }
        try { 'a'.repeat(0.5); } catch (e) { errors++; }
        try { 'a'.repeat(Num.infinity); } catch (e) { errors++; }
        try { 'a'.repeat('2'); } catch (e) { errors++; }
        try { 'a'.split(1); } catch (e) { errors++; }
        try { 'a'.split('', -1); } catch (e) { errors++; }
        try { 'a'.split('', 1.5); } catch (e) { errors++; }
        try { 'a'.replace(1, 'b'); } catch (e) { errors++; }
        try { 'a'.replaceAll('a', null); } catch (e) { errors++; }
        try { 'abcd'.repeat(1e30); } catch (e) { errors++; }
        try { 'a'.padEnd(1e30, '😀'); } catch (e) { errors++; }
        const result = errors;
    "#, "19");
}

#[test]
fn napalm_strings_hot_dispatch_and_gc() {
    run_napalm_checked(r#"
        let total = 0;
        let parts = [];
        for (let i = 0; i < 100; i++) {
            const text = 'é😀'.repeat(2).padStart(5, '-').padEnd(6, '!');
            parts = text.replace('é', 'a').replaceAll('😀', 'b').split('b');
            if (text.includes('é') && text[2] == '😀') {
                total += text.indexOf('é', 2) + text.lastIndexOf('😀', 3) + parts.length;
            }
            if (i % 10 == 0) System.gc();
        }
        System.gc();
        const result = [total, parts];
    "#, "[800, [-a, é, !]]", true);
}

#[test]
fn napalm_strings_long_unicode_text_indexes_by_code_point() {
    // Long multi-byte text built by appends (one shared buffer): sequential,
    // reverse and random codePointAt (the code-point index's cursor and
    // crumbs), slices, subscripts, searches and positioned prefix checks, in
    // the interpreter and in traces. Expected values come from Node running
    // the same program (BMP-only, so UTF-16 and code-point indices agree).
    run_napalm(r#"
        const unit = 'añb€c中dé';
        let text = '';
        for (let i = 0; i < 400; i++) { text = text + unit; }
        let sum = 0;
        for (let i = 0; i < text.length; i++) { sum = sum + text.codePointAt(i) * (i % 7 + 1); }
        let back = 0;
        for (let i = text.length - 1; i >= 0; i = i - 1) { back = back + text.codePointAt(i) % 97; }
        let jumps = 0;
        for (let k = 0; k < 500; k++) { const i = (k * 7919) % text.length; jumps = jumps + text.codePointAt(i) + i; }
        let slices = 0;
        for (let i = 0; i + 3 < text.length; i = i + 37) { const piece = text.slice(i, i + 3); slices = slices + piece.codePointAt(2) + piece.length; }
        let chars = 0;
        for (let i = 0; i < text.length; i = i + 11) { if (text[i] == '中') { chars = chars + i; } }
        const result = [text.length, sum, back, jumps, slices, chars, text.indexOf('中dé', 2000), text.lastIndexOf('b€', 1500),
            text.substring(3199, 3197), text.startsWith('c中', 3196), text.endsWith('añ', 3194), text.slice(1601, 1604)];
    "#, "[3200, 46830855, 58000, 2631283, 301943, 58212, 2005, 1498, 中d, true, true, ñb€]");
}

#[test]
fn napalm_strings_ascii_characters_compare_against_literals_in_traces() {
    // `s[i] == 'o'`: a subscript character against a one-character literal
    // (and the literal on the left) compares code points natively; other
    // right-hand sides (longer, empty, non-ASCII) must keep exact semantics.
    run_napalm_checked(r#"
        const text = 'the quick brown fox jumps over the lazy dog '.repeat(20);
        const others = ['o', 'oo', '', 'ó', 'x'];
        let hits = 0;
        let mixed = 0;
        for (let i = 0; i < text.length; i++) {
            if (text[i] == 'o') { hits = hits + 1; }
            if ('e' != text[i]) { hits = hits + 0; } else { hits = hits + 100; }
            if (text[i] == others[i % 5]) { mixed = mixed + 1; }
        }
        const result = [hits, mixed];
    "#, "[6080, 20]", true);
}

/// Compiles `source` with the same front end and pipeline as `run_napalm`.
fn string_test_program(source: &str) -> (BytecodeProgram, FuncId, BuiltinManifest) {
    let parsed = crate::napalm_front_main::parse("strings.napalm", source);
    assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
    let mut hir = Program::new();
    let manifest = napalm_builtin::install_hir_builtins(&mut hir);
    let lowered = lower_module(&mut hir, "strings.napalm", source, "test", &parsed.module);
    assert!(!lowered.has_errors(), "{:?}", lowered.diagnostics);
    let entry = lowered.lowered.unwrap().entry;
    (compile_program(&mut hir).unwrap(), entry, manifest)
}

#[test]
fn napalm_string_appends_account_external_memory_once() {
    // Views appended in place share one buffer. Each String reports to the GC
    // only the native memory it allocated itself, so the reports of a whole
    // `s = s + x` chain add up to roughly what was really allocated. Reporting
    // every view's full length summed to O(n^2) (for 300000 appends of 8 bytes
    // ~3.6e11 bytes), which forced a full collection every few appends.
    let piece = NapalmString::new("abcdefgh");
    let mut current = NapalmString::new("");
    let mut reported = 0usize;
    for _ in 0..20_000 {
        current = NapalmString::concat(&current, &piece);
        reported += current.external_bytes();
    }
    let length = current.len();
    assert_eq!(length, 160_000);
    // Geometric growth (x1.5): the capacities sum to ~3x the last one, which
    // is at most 1.5x the final length. Per-view reporting gave ~1.6e9 here.
    assert!(reported <= 5 * length, "reported {reported} bytes for a {length}-byte String");

    // And the loop itself, interpreted and in traces.
    let (program, entry, manifest) = string_test_program(r#"
        let s = '';
        for (let i = 0; i < 300000; i++) { s = s + 'abcdefgh'; }
        const result = s.length;
    "#);
    for jit in [false, true] {
        let mut vm = source_vm(&program, &manifest);
        if !jit { vm.set_jit_options(None); }
        vm.run_module(entry).unwrap();
        assert_eq!(source_result(&vm), 2_400_000.0, "jit={jit}");
    }
}

#[test]
fn napalm_invalid_utf8_strings_never_take_valid_text_fast_paths() {
    let (program, _entry, manifest) = string_test_program("const result = 0;");
    let mut vm = source_vm(&program, &manifest);
    // A stray byte counts as one code point, so code points == bytes, yet the
    // text is not valid: the valid-text views (and the code-point index) never
    // serve it. ASCII bytes keep their byte-wise answers; the stray byte
    // defers to the general path, which reports the UTF-8 error.
    // Rust locals are not GC roots. Retain both handles across allocations and
    // force collection here instead of depending on another test to trigger it.
    let invalid = vm.heap.alloc(HeapObject::String(NapalmString::new(&b"ab\xFFc"[..])));
    let _invalid_root = HostContext { heap: &mut vm.heap }.root(invalid);
    vm.collect_garbage();
    let valid = vm.heap.alloc(HeapObject::String(NapalmString::new("añb")));
    let _valid_root = HostContext { heap: &mut vm.heap }.root(valid);
    vm.collect_garbage();
    let context = HostContext { heap: &mut vm.heap };
    assert_eq!(context.string_bytes(invalid), Some(&b"ab\xFFc"[..]));
    assert!(context.string_text(invalid).is_none());
    assert!(context.string_utf8(invalid).is_none());
    assert!(context.string_buffer(invalid).is_none());
    assert_eq!(context.string_code_point_fast(invalid, 0).and_then(|v| v.as_num()), Some(97.0));
    assert_eq!(context.string_code_point_fast(invalid, 2).map(Value::raw_bits), None);
    assert_eq!(context.string_code_point_fast(valid, 1).and_then(|v| v.as_num()), Some('ñ' as u32 as f64));
    assert_eq!(context.string_text(valid).map(|t| (t.char_len(), t.byte_of(2), t.char_of(3))), Some((3, 3, 2)));

    // Validity composes across appends, except at a seam that splits (and
    // here repairs) a multi-byte sequence.
    let head = NapalmString::new(&b"x\xC3"[..]);
    let tail = NapalmString::new(&b"\xA9y"[..]);
    assert!(!head.is_valid_utf8() && !tail.is_valid_utf8());
    let joined = NapalmString::concat(&head, &tail);
    assert!(joined.is_valid_utf8());
    assert_eq!((joined.code_points, joined.utf8()), (3, Some("xéy")));
    let broken = NapalmString::concat(&NapalmString::new("ok"), &tail);
    assert!(!broken.is_valid_utf8());
}
