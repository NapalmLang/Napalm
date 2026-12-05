// Production frontend -> HIR -> optimizer -> bytecode -> interpreter/JIT.
#[test]
fn napalm_bitwise_assignments_values_precedence_and_captures() {
    run_napalm(r#"
        let bits = 0;
        const values = [bits |= 5, bits &= 3, bits ^= 2, bits <<= 2, bits >>= 1];
        let left = 1;
        let right = 2;
        const chained = (left |= right <<= 1 + 1);
        let shifted = 3;
        shifted <<= 1 + 1;
        shifted >>= 1;
        let mixed = 1;
        mixed |= 2 & 6;
        let negative = -1;
        negative >>= 1;
        let wrapped = 1;
        wrapped <<= 33;
        let fractional = 7.9;
        fractional &= 3;
        function captured() { bits ^= 3; return bits; }
        const capturedValue = captured();
        const result = [values, bits, chained, left, right, shifted, mixed,
                        negative, wrapped, fractional, capturedValue];
    "#, "[[5, 1, 3, 12, 6], 5, 9, 9, 8, 6, 3, 2147483647, 2, 3, 5]");
}

#[test]
fn napalm_bitwise_assignments_evaluate_destinations_once_in_order() {
    run_napalm(r#"
        let log = '';
        class Box {
            value = 5;
            get bits() { log += 'g'; return this.value; }
            set bits(value) { log += 's'; this.value = value; }
        }
        const box = new Box();
        function receiver() { log += 'r'; return box; }
        function rhs(value) { log += 'v'; return value; }
        const values = [receiver().bits |= rhs(2), receiver().bits &= rhs(6),
                        receiver().bits ^= rhs(3), receiver().bits <<= rhs(1),
                        receiver().bits >>= rhs(1)];
        const items = [5];
        function list() { log += 'l'; return items; }
        function key() { log += 'k'; return 0; }
        list()[key()] |= rhs(2);
        list()[key()] &= rhs(6);
        list()[key()] ^= rhs(3);
        list()[key()] <<= rhs(1);
        list()[key()] >>= rhs(1);
        const object = {bits: 1};
        object.bits |= 2;
        object['bits'] <<= 1;
        let current = 1;
        function change() { current = 8; return 2; }
        current |= change();
        const result = [values, box.value, items[0], object.bits, current, log];
    "#, "[[7, 6, 5, 10, 5], 5, 5, 6, 3, rgvsrgvsrgvsrgvsrgvslkvlkvlkvlkvlkv]");
}

#[test]
fn napalm_bitwise_assignments_in_native_loops() {
    run_napalm_checked(r#"
        let bits = 0;
        for (let i = 0; i < 100; i++) {
            bits |= 5;
            bits &= 7;
            bits ^= 2;
            bits <<= 1;
            bits >>= 1;
        }
        const result = bits;
    "#, "5", true);
}

#[test]
fn napalm_bitwise_assignments_reject_invalid_destinations() {
    for op in ["|=", "&=", "^=", "<<=", ">>="] {
        for (source, message) in [
            (format!("const bits = 1; bits {op} 2;"), "immutable binding"),
            (format!("const bits = 1; function change() {{ bits {op} 2; }}"), "immutable binding"),
            (format!("(1 + 2) {op} 3;"), "invalid assignment target"),
            (format!("let bits = 1; [bits] {op} 2;"), "invalid assignment target"),
        ] {
            let parsed = crate::napalm_front_main::parse("test.napalm", &source);
            assert!(parsed.has_errors(), "accepted {source}");
            assert!(parsed.diagnostics.iter().any(|d| d.message.contains(message)),
                "{source}: {:?}", parsed.diagnostics);
        }
    }
}

#[test]
fn napalm_uncaught_throw_displays_value_and_source_location() {
    for (source, expected) in [
        (r#"function expect(ok, message) { if (!ok) throw message; }
            expect(false, "script argument count");"#, "script argument count"),
        ("throw 42;", "42"),
        (r#"Fiber.abort("explicit abort");"#, "explicit abort"),
        (r#"Fiber.new(() => { throw "child error"; }).call();"#, "child error"),
    ] {
        let (program, entry, manifest) = compile_typescript_module(source);
        for jit in [false, true] {
            let mut vm = source_vm(&program, &manifest);
            if !jit { vm.set_jit_options(None); }
            let error = vm.run_module(entry).unwrap_err();
            assert_eq!(error.message, format!("fiber aborted: {expected}"), "jit={jit}");
            assert_eq!(error.source_file.as_deref(), Some("typed_runtime_test.napalm"));
            assert!(error.source_line.is_some() && error.source_column.is_some());
        }
    }
}

#[test]
fn napalm_uncaught_throw_in_transferred_fiber_displays_value() {
    let (program, entry, manifest) = compile_typescript_module(
        r#"Fiber.new(() => { throw "detached error"; }).transfer();"#,
    );
    let mut vm = source_vm(&program, &manifest);
    let error = vm.run_module(entry).unwrap_err();
    assert_eq!(error.message, "unhandled fiber error: detached error");
}

#[test]
fn napalm_destructuring_assignments_parameters_and_captures() {
    run_napalm(r#"
        function swap(pair) { let [a, b] = pair; [a, b] = [b, a]; return [a, b]; }
        const arrow = ({x: [first, ...rest]}, [other = 3]) => [first, rest, other];
        class Box {
            value;
            constructor({value}) { this.value = value; }
            add([a, b]) { return this.value + a + b; }
        }
        let a = 0; let rest: any = null; let x = 0;
        function change() { [a, ...rest] = [7, 8, 9]; ({missing: x = 10} = {}); }
        change();
        const object = {};
        const returned = ([object.value, x] = [11, 12]);
        let sum = 0;
        for (const [left, {right = 2}] of [[1, {}], [3, {right: 4}]]) sum += left + right;
        const result = [swap([1, 2]), arrow({x: [4, 5, 6]}, []), new Box({value: 1}).add([2, 3]), a, rest, object.value, x, returned, sum];
    "#, "[[2, 1], [4, [5, 6], 3], 6, 7, [8, 9], 11, 12, [11, 12], 10]");
}

#[test]
fn napalm_default_parameters_in_functions_and_closures() {
    run_napalm(r#"
        function peek(distance = 0) { return distance; }
        function greet(name: string = "world", punct: string = "!") { return name + punct; }
        // Defaults run on every call, left to right, and may read earlier parameters.
        function chain(a: number, b: number = a * 2, c = a + b) { return [a, b, c]; }
        let calls = 0;
        function counted(x = ++calls) { return x; }
        counted(); counted(); counted(10);
        // An explicit null also selects the default (omitted arguments are null).
        function explicit(x: string = "d") { return x; }
        // The parameter is an ordinary mutable binding.
        function bump(x = 1) { x = x + 1; return x; }
        const arrow = (x = 4) => x * x;
        const block = (x: number = 2) => { return x + 1; };
        const anonymous = function (x = "f") { return x; };
        function* gen(limit = 3) { for (let i = 0; i < limit; i++) yield i; }
        const generated = [];
        for (const value of gen()) generated.push(value);
        interface Pair { a: number; b: number; }
        function product({ a, b }: Pair = { a: 3, b: 4 }) { return a * b; }
        function sum({ a, b } = { a: 1, b: 2 }) { return a + b; }
        const result = [
            peek(), peek(3), greet(), greet("ana"), greet("bob", "?"),
            chain(1), chain(1, 5), chain(1, 5, 0), calls, explicit(null),
            bump(), bump(5), arrow(), arrow(3), block(), anonymous(), generated,
            product(), product({ a: 2, b: 5 }), sum(), sum({ a: 10, b: 20 }),
        ];
    "#, "[0, 3, world!, ana!, bob?, [1, 2, 3], [1, 5, 6], [1, 5, 0], 2, d, 2, 6, 16, 9, 3, f, [0, 1, 2], 12, 10, 3, 30]");
}

#[test]
fn napalm_default_parameters_in_methods_and_constructors() {
    run_napalm(r#"
        class Lexer {
            constructor(public source: string = "", public pos: number = 0) {}
            peek(distance = 0) { return this.pos + distance; }
            static make(n: number = 5) { return n * 2; }
        }
        class A { peek(d = 0) { return d; } }
        // `super.peek()` reaches A's own implementation, not this override.
        class B extends A { peek(d = 10) { return super.peek() + d; } }
        class P { constructor(public x: number, public y: number = x + 1) {} }
        class Q extends P { tag = "q"; constructor(x = 3) { super(x); } }
        class R extends P {}
        // An explicitly declared shorter arity wins over the default adapter.
        class S { m(a = 1) { return "full " + a; } m() { return "explicit"; } }
        const lexer = new Lexer();
        const q = new Q();
        const b = new B();
        const result = [
            lexer.source === "", lexer.pos, lexer.peek(), lexer.peek(2), new Lexer("x", 5).pos,
            Lexer.make(), Lexer.make(1), b.peek(), b.peek(1),
            q.x, q.y, q.tag, new P(1).y, new P(1, 9).y, new R(4).y,
            new S().m(), new S().m(2),
        ];
    "#, "[true, 0, 0, 2, 5, 10, 2, 10, 1, 3, 4, q, 2, 9, 5, explicit, full 2]");
}

#[test]
fn napalm_unless_and_until_negate_if_and_while() {
    run_napalm(r#"
        const events = [];
        function classify(n) {
            unless (n > 0) return "non-positive";
            unless (n % 2 == 0) {
                return "odd";
            } else unless (n > 10) {
                return "small even";
            } else {
                return "big even";
            }
        }
        let n = 0;
        until (n >= 3) n++;
        let countdown = 3;
        until (countdown == 0) {
            events.add(countdown);
            countdown--;
        }
        let once = 0;
        do { once++; } until (true);
        let loops = 0;
        do {
            loops++;
        }
        until (loops >= 4)
        unless (null) events.add("falsy");
        const result = [classify(-1), classify(3), classify(4), classify(12), n, events, once, loops];
    "#, "[non-positive, odd, small even, big even, 3, [3, 2, 1, falsy], 1, 4]");
}

#[test]
fn napalm_unless_and_until_require_parenthesized_conditions() {
    for source in ["unless x { }", "until x { }", "do { } until x;", "do { } until"] {
        let parsed = crate::napalm_front_main::parse("bad.nap", source);
        assert!(parsed.has_errors(), "accepted invalid syntax: {source}");
    }
}

#[test]
fn napalm_destructuring_rejects_invalid_patterns_and_const_writes() {
    for source in [
        "const [...rest, last] = [1, 2];",
        "const [...rest,] = [];",
        "let rest; [...rest,] = [];",
        "let rest; ({...rest,} = {});",
        "const {...rest, x} = {};",
        "const [a = ] = [];",
        "const x = 1; [x] = [2];",
        "const x = 1; const f = () => { ({x} = {x: 2}); };",
        "let x; [x] += [1];",
        "let x; [0] = [1];",
        "let x; const object = {x = 1};",
        "function f([x], {x}) {}",
    ] {
        let parsed = crate::napalm_front_main::parse("bad.nap", source);
        assert!(parsed.has_errors(), "accepted invalid pattern: {source}");
    }
}

#[test]
fn napalm_decorators_apply_bottom_up_and_run_initializers() {
    run_napalm(
        r#"
        const events = []
        function mark(tag) {
            return function (value, context) {
                events.add(tag + ":" + context.kind + ":" + context.name)
                context.addInitializer(() => events.add("init:" + tag + ":" + context.name))
                return function (name) { return value(name) + "[" + tag + "]" }
            }
        }
        @mark("top")
        @mark("bottom")
        function greet(name) { return "hi " + name }
        const result = [greet("napalm"), events]
    "#,
        "[hi napalm[bottom][top], [bottom:function:greet, top:function:greet, init:bottom:greet, init:top:greet]]",
    );
}

#[test]
fn napalm_decorators_support_class_replacement_and_null_passthrough() {
    run_napalm(
        r#"
        const events = []
        class Wrapped {
            value;
            constructor() { this.value = "Sample:wrapped"; }
        }
        function keep(value, context) {
            events.add("keep:" + context.kind + ":" + context.name)
            context.addInitializer(() => events.add("init:" + context.name))
            return null
        }
        function replace(value, context) {
            return Wrapped
        }
        @keep
        @replace
        class Sample {
            value;
            constructor() { this.value = "original"; }
        }
        const instance = new Sample()
        const result = [instance.value, events]
    "#,
        "[Sample:wrapped, [keep:class:Sample, init:Sample]]",
    );
}

#[test]
fn napalm_decorators_report_runtime_contract_errors() {
    run_napalm(
        r#"
        let messages = []
        function badResult(value, context) { return 1 }
        let callback = () => null
        function delayed(value, context) {
            callback = context.addInitializer
            return null
        }
        try {
            @badResult
            function nope() { return 1 }
        } catch (e) {
            messages.add(e)
        }
        @delayed
        function ok() { return 2 }
        try {
            callback(() => 1)
        } catch (e) {
            messages.add(e)
        }
        const result = messages.count
    "#,
        "2",
    );
}

#[test]
fn napalm_decorators_example_covers_members_and_gc() {
    run_napalm_checked(include_str!("..\\..\\scripts\\decorators.napalm"), "decorators-ok", true);
}

#[test]
fn native_decorators_executable_example() {
    run_napalm(include_str!("..\\..\\scripts\\native_decorators.napalm"), "native-decorators-ok");
}

#[test]
fn shared_concurrent_executable_example() {
    // Shared Map/Set promotion, lock-free Papaya inserts, per-object
    // VmAdaptativeMutex contention and cross-worker shapes (doubles as benchmark).
    run_napalm(include_str!("..\\..\\scripts\\shared_concurrent.napalm"), "shared-concurrent-ok");
}

#[test]
fn native_decorators_cache_null_errors_and_full_argument_keys() {
    run_napalm(r#"
        let calls = 0;
        @memoize
        function empty(value) { calls++; return null; }
        empty(1); empty(1);
        @memoize
        function pair(a, b) { calls++; return a + b; }
        const values = [pair(1, 2), pair(2, 1), pair(1, 2), pair(0, -0), pair(-0, 0)];
        let failures = 0;
        @memoize
        function retry(value) {
            failures++;
            if (failures === 1) throw "retry";
            return value;
        }
        try { retry(5); } catch (error) {}
        const retried = [retry(5), retry(5)];
        const result = [calls, values, failures, retried];
    "#, "[4, [3, 3, 3, 0, 0], 2, [5, 5]]");
}

#[test]
fn native_decorators_cache_managed_arguments_results_and_recursive_calls() {
    run_napalm(r#"
        let calls = 0;
        @memoize
        function fib(value) {
            calls++;
            if (value < 2) return value;
            return fib(value - 1) + fib(value - 2);
        }
        const answer = fib(20);
        let objects = 0;
        @memoize
        function make(key) { objects++; return {key, values: [objects]}; }
        let key: any = {name: "alive"};
        const cached = make(key);
        System.gc();
        const again = make(key);
        again.values.add(2);
        key = null;
        System.gc();
        const result = [answer, calls, objects, cached.key.name, cached.values];
    "#, "[6765, 21, 1, alive, [1, 2]]");
}

#[test]
fn native_decorators_validate_durations_options_and_targets() {
    run_napalm(r#"
        let errors = 0;
        try { @delay(-1) function bad() {} } catch (error) { errors++; }
        try { @delay(0 / 0) function bad() {} } catch (error) { errors++; }
        try { @debounce("slow") function bad() {} } catch (error) { errors++; }
        try { @debounce(1, {leading: 1}) function bad() {} } catch (error) { errors++; }
        try { @debounce(1, {trailing: "yes"}) function bad() {} } catch (error) { errors++; }
        try { @debounce(1, {maxWait: -1}) function bad() {} } catch (error) { errors++; }
        try { @throttle(1, {leading: false, trailing: false}) function bad() {} } catch (error) { errors++; }
        try { @memoizeExpiring(-1) function bad() {} } catch (error) { errors++; }
        try { @memoize class Bad {} } catch (error) { errors++; }
        try { class Bad { @once value = 1; } } catch (error) { errors++; }
        const result = errors;
    "#, "10");
}

#[test]
fn native_decorators_debounce_throttle_edges_and_async_adoption() {
    // Bursts must fit inside each window even on a loaded machine (timers may
    // fire late, never early), so windows are 100 ms and waits 250 ms.
    run_napalm(r#"
        let calls = 0;
        @debounce(100, {leading: true, trailing: true})
        function single(value) { calls++; return value; }
        const first = single(1);
        await first;
        await Timer.delay(250);
        const singleCalls = calls;
        const next = [single(2), single(3), single(4)];
        const both = await Promise.all(next);
        await Timer.delay(250);
        @throttle(100, {leading: false})
        async function trailing(value) {
            await Timer.delay(1);
            return value * 2;
        }
        const pending = [trailing(2), trailing(4)];
        const adopted = await Promise.all(pending);
        let errors = 0;
        @debounce(1)
        function fail() { throw "failure"; }
        try { await fail(); } catch (error) { errors++; }
        const result = [singleCalls, calls, both, adopted, errors];
    "#, "[1, 3, [2, 4, 4], [8, 8], 1]");
}

#[test]
fn native_decorators_expiry_is_per_key_and_does_not_refresh_on_hit() {
    // Timers may fire late (loaded machine, parallel tests) but never early.
    // Each wait (250 ms) stays below the expiry (400 ms) while both together
    // (>= 500 ms) always exceed it, as long as neither wait is ~150 ms late. A
    // loaded test run can be later than that, so the scenario measures its own
    // waits and, when one broke that premise, runs again with fresh keys
    // instead of asserting on an impossible schedule.
    run_napalm(r#"
        let calls = 0;
        @memoizeExpiring(400)
        function value(key) { calls++; return calls; }
        let result = null;
        for (let attempt = 0; attempt < 8 && result == null; attempt++) {
            const a = "a" + attempt;
            const b = "b" + attempt;
            const start = calls;
            const t0 = System.clock;
            const first = value(a) - start;
            await Timer.delay(250);
            const t1 = System.clock;
            const second = value(a) - start;
            const other = value(b) - start;
            await Timer.delay(250);
            const t2 = System.clock;
            const expired = value(a) - start;
            const stillLive = value(b) - start;
            if (t1 - t0 < 0.38 && t2 - t1 < 0.38) {
                result = [first, second, other, expired, stillLive, calls - start];
            }
        }
    "#, "[1, 1, 2, 3, 2, 3]");
}

#[test]
fn native_decorators_preserve_arity_stacking_and_rejected_promises() {
    run_napalm(r#"
        let calls = 0;
        @memoize
        function wide(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p) {
            calls++;
            return a + p;
        }
        const values = [wide(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16),
            wide(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)];
        let delayedCalls = 0;
        @once
        @delay(1)
        function initialized(value) {
            delayedCalls++;
            return value;
        }
        const delayed = await Promise.all([initialized(4), initialized(9)]);
        let rejectedCalls = 0;
        @memoize
        async function rejected(value) {
            rejectedCalls++;
            throw value;
        }
        let errors = 0;
        try { await rejected("error"); } catch (error) { errors++; }
        try { await rejected("error"); } catch (error) { errors++; }
        const result = [wide.arity, calls, values, delayed, delayedCalls, rejectedCalls, errors];
    "#, "[16, 1, [17, 17], [4, 4], 1, 1, 2]");
}

#[test]
fn native_decorators_scheduled_arguments_remain_rooted_without_the_wrapper() {
    run_napalm(r#"
        let pending: any = null;
        {
            @delay(10)
            function temporary(object) {
                System.gc();
                return object.value;
            }
            pending = temporary({value: ["retained", 42]});
        }
        System.gc();
        const result = await pending;
    "#, "[retained, 42]");
}

#[test]
fn native_decorators_zero_ttl_null_once_and_primitive_key_types() {
    run_napalm(r#"
        let nullCalls = 0;
        @once
        function empty() { nullCalls++; return null; }
        empty(); empty();
        let ttlCalls = 0;
        @memoizeExpiring(0)
        function fresh() { ttlCalls++; return ttlCalls; }
        const freshValues = [fresh(), fresh()];
        let keyCalls = 0;
        @memoize
        function identify(value) { keyCalls++; return keyCalls; }
        const values = [identify(1), identify("1"), identify(true), identify(null),
            identify(1), identify("1"), identify(true), identify(null)];
        const result = [nullCalls, ttlCalls, freshValues, keyCalls, values];
    "#, "[1, 2, [1, 2], 4, [1, 2, 3, 4, 1, 2, 3, 4]]");
}

#[test]
fn napalm_decorators_static_accessors_overloads_and_super() {
    run_napalm(r#"
        function method(value, context) {
            return (receiver, amount) => value(receiver, amount) + 10;
        }
        function getter(value, context) { return (receiver) => value(receiver) + 1; }
        function setter(value, context) { return (receiver, amount) => value(receiver, amount * 2); }
        function keep(value, context) { return null; }
        class Base {
            @method
            compute(amount) { return amount + 1; }
        }
        class Child extends Base {
            @method
            compute(amount) { return super.compute(amount) + 1; }
        }
        class Statics {
            static amount = 3;
            @getter
            static get value() { return Statics.amount; }
            @setter
            static set value(amount) { Statics.amount = amount; }
            @keep
            empty;
            @keep
            static missing;
            @keep
            compute() { return 7; }
            @method
            compute(amount) { return amount; }
        }
        const first = Statics.value;
        Statics.value = 5;
        const object = new Statics();
        const result = [new Child().compute(1), first, Statics.value,
            object.empty, Statics.missing, object.compute(), object.compute(2)];
    "#, "[23, 4, 11, null, null, 7, 12]");
}

#[test]
fn napalm_decorators_member_errors_and_initializer_lifetime() {
    run_napalm(r#"
        function bad(value, context) { return 42; }
        function badInitializer(value, context) { context.addInitializer(() => null); }
        let delayed = (callback) => null;
        function capture(value, context) {
            delayed = context.addInitializer;
            return null;
        }
        let errors = 0;
        try { class Bad { @bad method() {} } } catch (e) { errors++; }
        try { class Bad { @bad field = 1; } } catch (e) { errors++; }
        try { class Bad { @badInitializer get field() { return 1; } } } catch (e) { errors++; }
        class Valid { @capture field = 2; }
        try { delayed((receiver) => null); } catch (e) { errors++; }
        const first = new Valid();
        const second = new Valid();
        const result = [errors, first.field, second.field];
    "#, "[4, 2, 2]");
}

#[test]
fn napalm_decorators_local_factories_and_async_methods() {
    run_napalm(r#"
        let object: any = null;
        {
            const offset = 10;
            const namespace = {
                decorate: (value, context) => (receiver, amount) => value(receiver, amount) + offset
            };
            class Local {
                @namespace.decorate
                compute(amount) { return amount + 1; }
            }
            object = new Local();
        }
        function asyncDecorator(value, context) {
            return async (receiver, amount) => (await value(receiver, amount)) + 1;
        }
        class AsyncExample {
            amount = 5;
            @asyncDecorator
            async compute(amount) {
                await Timer.delay(0);
                return this.amount + amount;
            }
        }
        const result = [object.compute(2), await new AsyncExample().compute(3)];
    "#, "[13, 9]");
}

#[test]
fn napalm_decorators_throwing_decorator_closes_initializer_registration() {
    run_napalm(r#"
        let delayed = (callback) => null;
        let runs = 0;
        function fail(value, context) {
            delayed = context.addInitializer;
            context.addInitializer((receiver) => runs++);
            throw "failed decorator";
        }
        let errors = 0;
        try { class Invalid { @fail field; } } catch (e) { errors++; }
        try { delayed((receiver) => runs++); } catch (e) { errors++; }
        const result = [errors, runs];
    "#, "[2, 0]");
}

#[test]
fn napalm_decorators_exports_preserve_public_names() {
    let parsed = crate::napalm_front_main::parse("exports.napalm", r#"
        function keep(value, context) { return null; }
        @keep
        export default function () { return 1; }
        @keep
        export class Example {
            @keep
            value = 1;
        }
    "#);
    assert!(!parsed.has_errors(), "{:#?}", parsed.diagnostics);
    let exports = parsed.module.exports.unwrap();
    let public: Vec<_> = exports.iter().map(|(_, name)| name.value.as_str()).collect();
    assert_eq!(public, ["default", "Example"]);
}

#[test]
fn napalm_decorators_reject_unsupported_member_targets() {
    for source in [
        "class Bad { @dec constructor() {} }",
        "class Bad { @dec static {} }",
        "class Bad { @dec abstract method(); }",
        "class Bad { @dec declare field; }",
        "class Bad { @dec foreign method(); }",
        "class Bad { @dec computed value() { return 1; } }",
        "class Bad { @dec watch value() {} }",
        "class Bad { @dec operator +(value) { return value; } }",
    ] {
        let parsed = crate::napalm_front_main::parse("invalid-decorator.napalm", source);
        assert!(parsed.has_errors(), "accepted unsupported decorator target: {source}");
    }
}

#[test]
fn napalm_spread_and_destructuring_use_dedicated_bytecode() {
    use crate::napalm_bytecode::{Decoder, Opcode};
    let source = "const [a, ...rest] = [1, ...[2, 3]]; const {x, ...other} = {...{x: 4, y: 5}}; const f = (x) => x; const result = f(...[a]);";
    let parsed = crate::napalm_front_main::parse("ops.nap", source);
    assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
    let mut hir = Program::new();
    napalm_builtin::install_hir_builtins(&mut hir);
    let lowered = lower_module(&mut hir, "ops.nap", source, "ops", &parsed.module);
    assert!(!lowered.has_errors(), "{:?}", lowered.diagnostics);
    let mut program = compile_program(&mut hir).unwrap();
    let opcodes: crate::napalm_collections::HashSet<_> = program.functions.iter()
        .flat_map(|function| Decoder::new(&function.chunk.code).map(|op| op.unwrap().opcode)).collect();
    for opcode in [Opcode::ListSpread, Opcode::MapSpread, Opcode::DestructureCheck,
        Opcode::DestructureGet, Opcode::DestructureRest, Opcode::InvokeSpread] {
        assert!(opcodes.contains(&opcode), "missing {opcode:?}");
    }
    assert!(crate::napalm_bytecode::BytecodeVerifier::verify_program(&program).is_ok());
    // Corrupt a dynamic dispatch operand: the verifier must reject it before VM preparation.
    let function = program.functions.iter_mut().find(|f| Decoder::new(&f.chunk.code)
        .any(|op| op.unwrap().opcode == Opcode::InvokeSpread)).unwrap();
    let pc = Decoder::new(&function.chunk.code).find_map(|op| {
        let op = op.unwrap(); (op.opcode == Opcode::InvokeSpread).then_some(op.pc)
    }).unwrap();
    function.chunk.code[pc.word_index() + 1].0 = u32::MAX;
    assert!(crate::napalm_bytecode::BytecodeVerifier::verify_program(&program).is_err());
}

#[test]
fn napalm_destructuring_nested_defaults_rest_and_computed_keys() {
    run_napalm(r#"
        let calls = 0;
        function source() { calls++; return [{x: [1, 2, 3]}, 4, 5]; }
        const [{x: [first, , ...tail]}, second, ...rest] = source();
        let keys = 0;
        function key() { keys++; return 'x'; }
        const {[key()]: renamed, missing = ++calls, ...others} = {x: 7, y: 8};
        const [absent = 9, falseValue = 10] = [null, false];
        rest.add(6);
        const result = [first, tail, second, rest, renamed, missing, others.y, calls, keys, absent, falseValue];
    "#, "[1, [3], 4, [5, 6], 7, 2, 8, 2, 1, 9, false]");
}

#[test]
fn napalm_spread_collections_and_iterators() {
    run_napalm(r#"
        const original = [1, 2];
        const copied = [0, ...original, ...[], ...new Range(3, 5), ...'ab'];
        const base = {x: 1, y: [2]};
        const merged = {x: 0, ...base, ...null, x: 3};
        merged.y.add(4);
        original[0] = 9;
        const result = [copied, merged.x, base.x, base.y];
    "#, "[[0, 1, 2, 3, 4, a, b], 3, 1, [2, 4]]");
}

#[test]
fn napalm_spread_calls_methods_constructors_and_super() {
    run_napalm(r#"
        const sum = (a, b, c) => a + b + c;
        class Base { value; constructor(a, b) { this.value = a + b; } add(a, b) { return this.value + a + b; } }
        class Derived extends Base {
            constructor(xs) { super(...xs); }
            add(xs) { return super.add(...xs); }
        }
        const item = new Derived(...[[2, 3]]);
        const object = {sum};
        let skipped = 0;
        const missing = null;
        const ignored = missing?.(...[++skipped]);
        const result = [sum(1, ...[2, 3]), object.sum(...[4, 5, 6]), item.add([7, 8]), skipped, ignored];
    "#, "[6, 15, 20, 0, null]");
}

#[test]
fn napalm_destructuring_and_spread_report_catchable_errors() {
    run_napalm(r#"
        let errors = 0;
        try { const [] = null; } catch (e) { errors++; }
        try { const {} = null; } catch (e) { errors++; }
        try { const value = [...1]; } catch (e) { errors++; }
        try { const value = {...1}; } catch (e) { errors++; }
        try { const f = () => 1; f(...[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]); } catch (e) { errors++; }
        const result = errors;
    "#, "5");
}

#[test]
fn napalm_aot_passes_preserve_semantics() {
    // Inlined throws inside try/catch, folded recursion, -0.0 and NaN, branchy
    // helpers in loops and a contract check fed by a constant.
    run_napalm(r#"
        function clamp(x: number, lo: number, hi: number): number {
            if (x < lo) { return lo; }
            if (x > hi) { return hi; }
            return x;
        }
        function fact(n: number): number { if (n <= 1) { return 1; } return n * fact(n - 1); }
        function sum(n: number, acc: number): number { if (n == 0) { return acc; } return sum(n - 1, acc + n); }
        function risky(x: number): number { if (x > 5) { throw "big"; } return x * 2; }
        function inverse(x: number): number { return 1 / x; }
        function isNan(x: number): number { if (x != x) { return 1; } return 2; }
        let counter = 0;
        function bump(): number { counter = counter + 1; return counter; }
        let total = 0;
        for (let i = 0; i < 10; i++) { total = total + clamp(i, 2, 7); }
        let caught = 0;
        for (let i = 3; i < 8; i++) { try { total = total + risky(i); } catch (e) { caught++; } }
        const twice = bump() + bump();
        const result = [total, fact(10), sum(100, 0), caught, inverse(-0.0) < 0, isNan(0 / 0), isNan(1), twice, counter];
    "#, "[69, 3628800, 5050, 2, true, 1, 2, 3, 2]");
}

fn run_napalm(source: &str, expected: &str) {
    run_napalm_checked(source, expected, false);
}

/// Every program also runs through the `--build` pipeline (AOT HIR passes to a
/// fixed point) and must produce the same result as normal compilation.
fn run_napalm_checked(source: &str, expected: &str, require_native: bool) {
    for build in [false, true] {
        run_napalm_pipeline(source, expected, require_native && !build, build);
    }
}

fn run_napalm_pipeline(source: &str, expected: &str, require_native: bool, build: bool) {
    let parsed = crate::napalm_front_main::parse("test.nap", source);
    assert!(!parsed.has_errors(), "{:#?}", parsed.diagnostics);
    let mut hir = Program::new();
    let manifest = napalm_builtin::install_hir_builtins(&mut hir);
    let output = lower_module(&mut hir, "test.nap", source, "test", &parsed.module);
    assert!(!output.has_errors(), "{:#?}", output.diagnostics);
    let entry = output.lowered.unwrap().entry;
    let program = if build {
        crate::napalm_build_pipeline::compile_program(&mut hir).unwrap()
    } else {
        compile_program(&mut hir).unwrap()
    };
    for enabled in [false, true] {
        let mut vm = source_vm(&program, &manifest);
        vm.set_jit_options(enabled.then(|| TracingJitOptions {
            hot_loop_threshold: 2,
            native_loop_iteration_budget: if require_native { 7 } else { 10_000 },
            ..Default::default()
        }));
        let result = vm.run_module(entry).unwrap_or_else(|e| {
            panic!(
                "{e:?}\nMethods: {:?}",
                program
                    .metadata
                    .methods
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (i, program.metadata.string(s.name), s.kind))
                    .collect::<Vec<_>>()
            )
        });
        let value = last_source_variable(&vm);
        if enabled && require_native {
            assert!(vm.jit_stats().unwrap().native_entries > 0, "new collection opcodes never reached native code: {:?}", vm.jit_stats());
            assert!(vm.jit_stats().unwrap().native_budget_exits > 0, "collection loops must honor the native watchdog");
        }
        let context = HostContext { heap: &mut vm.heap };
        assert_eq!(
            context.format_value(value),
            expected,
            "build={build}, jit={enabled}, {result:?}"
        );
    }
}

/// Paths (up to `limit`) where two JSON values differ.
fn json_differences(a: &serde_json::Value, b: &serde_json::Value, path: String, out: &mut Vec<String>, limit: usize) {
    use serde_json::Value;
    if out.len() >= limit || a == b { return; }
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for (key, left) in x {
                match y.get(key) {
                    Some(right) => json_differences(left, right, format!("{path}.{key}"), out, limit),
                    None => out.push(format!("{path}.{key}: missing on the right")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (index, (left, right)) in x.iter().zip(y).enumerate() {
                json_differences(left, right, format!("{path}[{index}]"), out, limit);
            }
        }
        _ => {
            let show = |value: &Value| { let text = value.to_string(); text.chars().take(160).collect::<String>() };
            out.push(format!("{path}: {} != {}", show(a), show(b)));
        }
    }
}

/// Compiling the same source twice yields the same program (normal and
/// `--build` pipelines), so `.burning` artifacts are reproducible. Hash
/// containers are seeded per instance: any id assigned while iterating one
/// differs between compilations.
#[test]
fn napalm_compilation_is_deterministic() {
    let source = r#"
        class Shape { constructor(name) { this.name = name; } area() { return 0; } describe() { return this.name + this.area(); } }
        class Circle extends Shape { constructor(r) { super('circle'); this.r = r; } area() { return 3 * this.r * this.r; } }
        class Square extends Shape { constructor(s) { super('square'); this.s = s; } area() { return this.s * this.s; } get side() { return this.s; } }
        const shapes = [new Circle(2), new Square(3)];
        const m = { alpha: 1, beta: 2, gamma: 3 };
        let text = '';
        for (const s of shapes) { text += s.describe(); }
        for (const k of m) { text += k; }
        const result = text + shapes[1].side + [1, 2, 3].map(x => x * 2).filter(x => x > 2).length;
    "#;
    let compile = |build: bool| {
        let parsed = crate::napalm_front_main::parse("test.nap", source);
        assert!(!parsed.has_errors(), "{:#?}", parsed.diagnostics);
        let mut hir = Program::new();
        let _manifest = napalm_builtin::install_hir_builtins(&mut hir);
        let output = lower_module(&mut hir, "test.nap", source, "test", &parsed.module);
        assert!(!output.has_errors(), "{:#?}", output.diagnostics);
        let program = if build {
            crate::napalm_build_pipeline::compile_program(&mut hir).unwrap()
        } else {
            compile_program(&mut hir).unwrap()
        };
        serde_json::to_value(&program).unwrap()
    };
    for build in [false, true] {
        let (first, second) = (compile(build), compile(build));
        let mut differences = Vec::new();
        json_differences(&first, &second, String::new(), &mut differences, 12);
        assert!(differences.is_empty(), "build={build}: two compilations differ:\n{}", differences.join("\n"));
    }

    // The CLI path: module graph (imports, prelude) plus the bootstrap manifest.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for file in ["scripts/reactive_bench.napalm", "lsp/scripts/parser_selfhost.napalm"] {
        let compile = || {
            let mut hir = Program::new();
            let manifest = napalm_builtin::install_hir_builtins(&mut hir);
            crate::napalm_modules::compile_module_graph(&mut hir, &root.join(file))
                .unwrap_or_else(|_| panic!("{file} compiles"));
            let program = crate::napalm_build_pipeline::compile_program(&mut hir).unwrap();
            (serde_json::to_value(&program).unwrap(), serde_json::to_value(&manifest).unwrap())
        };
        let (first, second) = (compile(), compile());
        let mut differences = Vec::new();
        json_differences(&first.0, &second.0, "program".into(), &mut differences, 12);
        json_differences(&first.1, &second.1, "manifest".into(), &mut differences, 12);
        assert!(differences.is_empty(), "{file}: two compilations differ:\n{}", differences.join("\n"));
    }
}

#[test]
fn napalm_spread_and_destructuring_in_native_loops_with_gc() {
    run_napalm_checked(r#"
        function add(a, b) { return a + b; }
        let total = 0;
        for (let i = 0; i < 100; i++) {
            const [first, ...tail] = [i, ...[1, 2]];
            const {x, ...rest} = {...{x: first, y: tail}};
            total += add(...[x, rest.y[0]]);
        }
        let source: any = {};
        for (let i = 0; i < 40; i++) source[`key${i}`] = [i];
        const copied = {...source};
        const {key0, ...rest} = copied;
        source = null;
        System.gc();
        const [a, ...tail] = [rest.key39, key0, rest.key1];
        System.gc();
        const result = [total, a, tail];
    "#, "[5050, [39], [[0], [1]]]", true);
}

#[test]
fn napalm_spread_preserves_custom_iteration_and_evaluation_order() {
    run_napalm(r#"
        let log = '';
        class Sequence {
            iterate(state) { log += 'i'; return state == null ? 0 : (state < 1 ? state + 1 : false); }
            iteratorValue(state) { log += 'v'; System.gc(); return state + 1; }
        }
        function part(n) { log += n; return n; }
        const f = (a, b, c, d) => [a, b, c, d];
        const items = f(part('a'), ...new Sequence(), part('b'));
        const result = [items, log];
    "#, "[[a, 1, 2, b], aivivib]");
}

#[test]
fn napalm_destructuring_defaults_merge_local_state_and_only_export_bindings() {
    run_napalm("function f() { let n = 0; const [a = ++n, b = ++n] = []; return [a, b, n]; } const result = f();", "[1, 2, 2]");
    run_napalm("function f() { let n = 0; let a: any = null; let b: any = null; [a = ++n, b = ++n] = []; return [a, b, n]; } const result = f();", "[1, 2, 2]");
    run_napalm(r#"
        function values() {
            let n = 0;
            const [a = ++n, b = ++n] = [];
            let c: any = null; let d: any = null;
            [c = ++n, d = ++n] = [];
            let sum = 0;
            for (let i = 0; i < 4; i++) [sum] = [sum + i];
            return [a, b, c, d, n, sum];
        }
        const result = values();
    "#, "[1, 2, 3, 4, 4, 6]");
    let parsed = crate::napalm_front_main::parse("exports.nap",
        "export const {a, nested: [b], ...rest} = {a: 1, nested: [2], c: 3};");
    assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
    let names: Vec<_> = parsed.module.exports.unwrap().into_iter().map(|(_, public)| public.value).collect();
    assert_eq!(names, ["a", "b", "rest"]);
}

#[test]
fn napalm_functions_types_closures_and_templates() {
    run_napalm(
        r#"
        type Numbers = Array<number>;
        interface Pair { left: number; right: number; }
        function twice(value: number): number { return value * 2; }
        const add: (a: number, b: number) => number = (a: number, b: number): number => a + b;
        let captured = 1;
        const next = () => ++captured;
        const values: Numbers = [next(), next(), add(2, 3), twice(4)];
        let result = `${values}: ${`nested ${twice(5)}`}: 50%`;
    "#,
        "[2, 3, 5, 8]: nested 10: 50%",
    );
}

#[test]
fn napalm_constructor_properties_are_public_and_reactive() {
    run_napalm(r#"
        let evaluations = 0;
        class Counter {
            constructor(value) { this.hot = value; this.hot = value + 1; }
            computed doubled() { evaluations++; return this.hot * 2; }
            computed total() { return this.doubled + this.hot; }
            increment() { this.hot++; }
        }
        function exercise() {
            const counter = new Counter(1);
            const other = new Counter(9);
            const first = counter.total;
            const cached = counter.total;
            let sum = 0;
            for (let i = 0; i < 100; i++) {
                counter.hot = i;
                sum += counter.total;
            }
            counter.increment();
            return [first, cached, sum, counter.hot, counter.total, other.hot, evaluations];
        }
        const result = exercise();
    "#, "[6, 6, 14850, 100, 300, 10, 102]");
}

#[test]
fn napalm_constructor_properties_preserve_explicit_members_and_inheritance() {
    run_napalm(r#"
        class Parent {
            constructor(value) { this.value = value; }
            read() { return this.value; }
        }
        class Child extends Parent {
            constructor(value) { super(value); this.extra = 3; }
            total() { return this.value + this.extra; }
        }
        class Explicit {
            constructor(public parameter: number) {
                this.parameter = 2;
                this.typed = 4;
                this.scaled = 5;
            }
            typed: number;
            storage = 0;
            get scaled() { return this.storage; }
            set scaled(value) { this.storage = value * 10; }
        }
        const child = new Child(7);
        child.value = 8;
        child.extra = 4;
        const explicit = new Explicit(1);
        explicit.scaled = 6;
        const result = [child.read(), child.total(), explicit.parameter, explicit.typed, explicit.scaled];
    "#, "[8, 12, 2, 4, 60]");
}

#[test]
fn napalm_constructor_properties_follow_lexical_this_and_assignment_targets() {
    run_napalm(r#"
        class Example {
            constructor(enabled) {
                if (enabled) { this.optional = 1; }
                for (let i = 0; i < 2; i++) { this.loopValue = i; }
                this.fallback ??= 3;
                [this.left, this.right] = [4, 5];
                ({value: this.objectValue} = {value: 6});
                const initialize = () => { this.captured = 7; };
                initialize();
                const text = `${this.interpolated = 8}`;
                (this).grouped = 9;
                class Nested { constructor() { this.nestedOnly = 10; } }
                this.afterNested = 10;
                try { throw 11; } catch (error) { this.caught = error; }
                finally { this.finalized = 12; }
            }
        }
        const example = new Example(false);
        example.optional = 2;
        let missing = false;
        try { const value = example.nestedOnly; } catch (error) { missing = true; }
        const result = [example.optional, new Example(false).optional, example.loopValue,
            example.fallback, example.left, example.right, example.objectValue,
            example.captured, example.interpolated, example.grouped, example.afterNested,
            example.caught, example.finalized, missing];
    "#, "[2, null, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, true]");
}

#[test]
fn napalm_constructor_properties_do_not_publish_other_method_writes_or_reads() {
    run_napalm(r#"
        class Example {
            static make() { this.staticOnly = 1; }
            constructor(other) {
                other.foreign = 2;
                if (false) { const ignored = this.readOnly; }
                this.own = 3;
            }
            initialize() { this.methodOnly = 4; }
        }
        const example = new Example({});
        example.initialize();
        let missing = 0;
        try { const value = example.staticOnly; } catch (error) { missing++; }
        try { const value = example.foreign; } catch (error) { missing++; }
        try { const value = example.readOnly; } catch (error) { missing++; }
        try { const value = example.methodOnly; } catch (error) { missing++; }
        const result = [example.own, missing];
    "#, "[3, 4]");
}

#[test]
fn napalm_classes_constructor_inheritance_fields_accessors() {
    run_napalm(
        r#"
        const offset = 2;
        class Parent {
            value: number = 1;
            constructor(value: number) { this.value = value; }
            add(n: number): number { return this.value + n + offset; }
        }
        class Child extends Parent {
            extra = 3;
            static total: number = 10;
            constructor(value: number) { super(value); Child.total++; }
            get doubled(): number { return this.value * 2; }
            set doubled(n: number) { this.value = n / 2; }
            add(n: number) { return super.add(n) + this.extra; }
            callback() { return () => this.value; }
        }
        const item = new Child(4);
        item.doubled = 12;
        let result = [item.add(1), item.doubled, Child.total, item.callback()(), item instanceof Parent];
    "#,
        "[12, 12, 11, 6, true]",
    );
}

#[test]
fn napalm_for_continue_break_updates_and_capture() {
    run_napalm(
        r#"
        let sum = 0;
        for (let i = 0; i < 20; i++) {
            if (i === 2) continue;
            if (i === 10) break;
            sum += i;
        }
        for (const value of [1, 2, 3]) sum += value;
        let i = 1;
        let result = [sum, i++, ++i, i];
    "#,
        "[49, 1, 3, 3]",
    );
}

#[test]
fn napalm_assignment_evaluates_location_once_before_rhs() {
    run_napalm(
        r#"
        let order = '';
        const items = [10];
        function container() { order += 'a'; return items; }
        function index() { order += 'b'; return 0; }
        function value() { order += 'c'; return 2; }
        container()[index()] += value();
        const old = container()[index()]++;
        container()[index()] = value();
        const result = [order, old, items[0]];
    "#,
        "[abcababc, 12, 2]",
    );
}

#[test]
fn napalm_objects_and_hot_loop() {
    run_napalm(
        r#"
        const name = 'Napalm';
        const object = {name, score: 0, double: (x: number) => x * 2};
        for (let i = 0; i < 100; i++) object.score += object.double(i);
        let result = [object.name, object.score, object['score']];
    "#,
        "[Napalm, 9900, 9900]",
    );
}

#[test]
fn napalm_async_exceptions_and_cleanup() {
    run_napalm(
        r#"
        let log = '';
        async function compute(value: number): Promise<number> {
            defer { log += 'd'; }
            try { await Timer.delay(0); throw 'x'; }
            catch (error) { log += error; }
            finally { log += 'f'; }
            return value * 2;
        }
        const value = await compute(21);
        const task = async (n: number) => await Promise.resolve(n + 1);
        let result = [value, await task(1), log];
    "#,
        "[42, 2, xfd]",
    );
}

#[test]
fn napalm_const_shadowing_is_lexical() {
    run_napalm(
        "const x = 1; { let x = 2; x++; } const list = [1]; list[0]++; let result = [x, list];",
        "[1, [2]]",
    );
    for source in [
        "const x;",
        "const x = 1; x = 2;",
        "const x = 1; const f = () => x++;",
        "let x = 1; let x = 2;",
        "export { missing };",
        "let x: = 1;",
        "class Old { construct new() {} }",
        "for (x in [1]) {}",
        "let x = {|n| n};",
    ] {
        let parsed = crate::napalm_front_main::parse("bad.nap", source);
        assert!(parsed.has_errors(), "accepted invalid source: {source}");
    }
}

#[test]
fn napalm_newlines_and_block_return_semantics() {
    run_napalm(
        r#"
        function empty() { 42; }
        function line() { return
            42;
        }
        const f = (x: number) => (
            x +
            2
        );
        const result = [empty(), line(), f(3), '50%', "a\u{1f600}"];
    "#,
        "[null, null, 5, 50%, a😀]",
    );
}

#[test]
fn napalm_nested_recursion_and_ranges() {
    run_napalm(
        r#"
        function outer() {
            function factorial(n: number): number { return n < 2 ? 1 : n * factorial(n - 1); }
            return factorial(6);
        }
        let sum = 0;
        for (const i of new Range(1, 5, true)) sum += i;
        const result = [outer(), sum, [0,1,2,3][new Range(1,3)]];
    "#,
        "[720, 15, [1, 2]]",
    );
}

#[test]
fn napalm_field_initializers_are_per_instance_and_function_bodies_are_statements() {
    run_napalm(
        r#"
        class Bag { items = []; callback = (n: number) => n + 1; }
        const first = new Bag();
        const second = new Bag();
        first.items.add(1);
        const result = [first.items, second.items, (first.callback)(41)];
    "#,
        "[[1], [], 42]",
    );
}

#[test]
fn napalm_const_imports_and_type_syntax_rejections() {
    for source in [
        "import { value } from './dep'; value++;",
        "const value = 1; function change() { value += 1; }",
        "let value = 1; export { value, value };",
        "const f = (a: number, a: number) => a;",
        "class A { constructor() {} constructor() {} }",
        "let x = 1; x + 2 = 3;",
        "let x = `unterminated ${1`",
    ] {
        let parsed = crate::napalm_front_main::parse("bad.nap", source);
        assert!(parsed.has_errors(), "accepted invalid source: {source}");
    }
    let source = "type Matrix = Array<Array<number>>; interface A { f: (n: number) => number; } const matrix: Matrix = [[1]];";
    assert!(!crate::napalm_front_main::parse("types.nap", source).has_errors());
}

#[test]
fn napalm_object_property_stores_survive_gc_and_shape_changes() {
    run_napalm(
        r#"
        const object = {};
        System.gc();
        object.items = [1, 2, 3];
        object.text = 'retained';
        for (let i = 0; i < 80; i++) object[`key${i}`] = [i];
        System.gc();
        for (let i = 0; i < 30; i++) {
            object.items = [i, i + 1];
            System.gc();
        }
        const result = [object.items, object.text, object['key79']];
    "#,
        "[[29, 30], retained, [79]]",
    );
}


#[test]
fn napalm_interfaces_valid_aliases_nested_lists_and_gc() {
    run_napalm(r#"
        interface Child { value: number; }
        interface Base { name: string; }
        interface Item extends Base { child: Child; values: number[]; label?: string; readonly id: number; }
        const child = {value: 1};
        const values = [2, 3];
        const raw: any = {name: 'item', child, values, id: 7, extra: true};
        let item: Item = raw;
        child.value = 4;
        values.add(5);
        item.label = 'ok';
        raw.name = 'changed';
        System.gc();
        function local() {
            const p: Child = {value: 9};
            p.value++;
            return p.value + p['value'];
        }
        const copy = {...item};
        copy.name = 123;
        const result = [item.name, item.child.value, item.values, item.label, copy.name, local()];
    "#, "[changed, 4, [2, 3, 5], ok, 123, 20]");
}

fn interface_error(source: &str, require_native: bool) {
    let parsed = crate::napalm_front_main::parse("interface.nap", source);
    assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
    let mut hir = Program::new();
    let manifest = napalm_builtin::install_hir_builtins(&mut hir);
    let lowered = lower_module(&mut hir, "interface.nap", source, "interface", &parsed.module);
    if lowered.has_errors() {
        // A statically proven bad write is already rejected before any catch can
        // run. Tests explicitly requiring native execution must still reach the VM.
        assert!(!require_native, "native test rejected during lowering: {:?}", lowered.diagnostics);
        assert!(lowered.diagnostics.iter().all(|diagnostic| matches!(diagnostic.code, "NAPALM-T001" | "NAPALM-T003")),
            "unexpected compilation failure: {:?}", lowered.diagnostics);
        return;
    }
    assert!(!lowered.has_errors(), "{:?}", lowered.diagnostics);
    let entry = lowered.lowered.unwrap().entry;
    let program = compile_program(&mut hir).unwrap();
    for enabled in [false, true] {
        let mut vm = source_vm(&program, &manifest);
        vm.set_jit_options(enabled.then(|| TracingJitOptions {
            hot_loop_threshold: 2, ..Default::default()
        }));
        let error = vm.run_module(entry).expect_err("interface violation did not terminate execution");
        assert!(error.message.starts_with(interfaces::TYPE_ERROR), "jit={enabled}: {error:?}");
        if require_native && enabled {
            assert!(vm.jit_stats().unwrap().native_entries > 0, "test did not reach native code");
        }
    }
}

#[test]
fn napalm_classes_without_constructor_inherit_superclass_constructors() {
    run_napalm(r#"
        class Empty {}
        class CallsEmptySuper extends Empty { constructor() { super(); this.ok = true; } }
        class Base { constructor(x) { this.v = x; } }
        class Middle extends Base {}
        class Leaf extends Middle { constructor(x) { super(x + 1); } }
        class Initialized { v: number = 1; }
        class InheritsFields extends Initialized {}
        class Typed { v: number = 1; constructor(x: number) { this.v = x; } }
        class WithExtra extends Typed { extra = 3; }
        class Two { constructor(a, b) { this.s = a + b; } }
        class OneLevel extends Two { t = 10; }
        class TwoLevels extends OneLevel { u = 100; }
        class First { constructor() { this.log = "A"; } }
        class Second extends First { tag = "B"; }
        class Third extends Second { constructor() { super(); this.log = this.log + this.tag + "C"; } }
        const extra = new WithExtra(4);
        const levels = new TwoLevels(1, 2);
        const result = [
            new CallsEmptySuper().ok, new Middle(4).v, new Middle().v, new Leaf(5).v,
            new InheritsFields().v, extra.v, extra.extra, levels.s, levels.t, levels.u, new Third().log,
        ];
    "#, "[true, 4, null, 6, 1, 4, 3, 3, 10, 100, ABC]");
}

#[test]
fn napalm_interfaces_reject_all_mutation_routes_and_cannot_be_caught() {
    let prefix = r#"
        interface Child { value: number; }
        interface Item { name: string; child: Child; values: number[]; optional?: boolean; readonly id: number; }
        const nested: any = {value: 1};
        const list: any = [1, 2];
        const raw: any = {name: 'ok', child: nested, values: list, id: 3};
        let item: Item = raw;
    "#;
    for mutation in [
        "item.name = 1;", "raw['name'] = false;", "raw[42] = true; raw.name = false;",
        "nested.value = 'bad';", "item.child = {value: 'bad'};",
        "list[0] = 'bad';", "list.add('bad');", "list.insert(0, 'bad');",
        "item.values = [1, 'bad'];", "raw.remove('name');", "raw.clear();",
        "item.optional = 'bad';", "item.id = 4;",
        "function bad(x) { x.name = 1; } bad(raw);",
        "item = {name: 'ok'};",
        "const replacement = {value: 5}; item.child = replacement; replacement.value = 'bad';",
        "const replacement = [5]; item.values = replacement; replacement.add('bad');",
        "const fiber = new Fiber(() => { raw.name = 1; }); fiber.try();",
        "async function bad() { raw.name = 1; } await bad();",
    ] {
        interface_error(&format!("{prefix} try {{ {mutation} }} catch (e) {{ }} const result = 1;"), false);
    }
}

#[test]
fn napalm_interfaces_reject_initial_shape_and_dynamic_rebinding() {
    for source in [
        "interface P { x: number; } const p: P = {};",
        "interface P { x: number; } const p: P = {x: 'bad'};",
        "interface P { x: number; } function f() { return 'bad'; } const p: P = f();",
        "interface P { x: number; } function f() { let p: P = {x: 1}; const g = () => { p = {x: 'bad'}; }; g(); } f();",
    ] { interface_error(source, false); }
}

#[test]
fn napalm_interfaces_jit_preexisting_alias_and_late_failure() {
    // Compile writes while untyped, then attach a contract through another alias.
    interface_error(r#"
        interface P { x: number; }
        function write(p, value) { for (let i = 0; i < 100; i++) p.x = value; }
        const raw: any = {x: 1};
        write(raw, 'warmup');
        raw.x = 1;
        const typed: P = raw;
        write(raw, 'bad');
    "#, true);
    interface_error(r#"
        interface P { xs: number[]; }
        function write(xs, value) { for (let i = 0; i < 100; i++) xs[0] = value; }
        const xs: any = [1];
        write(xs, 'warmup');
        xs[0] = 1;
        const typed: P = {xs};
        write(xs, 'bad');
    "#, true);
}

#[test]
fn napalm_interfaces_ir_retains_contract_and_typed_reads() {
    // The bound value comes from an untyped parameter: a literal initializer
    // would let the optimizer prove the contract statically and drop the bind.
    let source = "interface P { x: number; } function f(o) { const p: P = o; return p.x; } const result = f({x: 1});";
    let parsed = crate::napalm_front_main::parse("typed.nap", source);
    let mut hir = Program::new();
    napalm_builtin::install_hir_builtins(&mut hir);
    let lowered = lower_module(&mut hir, "typed.nap", source, "typed", &parsed.module);
    assert!(!lowered.has_errors(), "{:?}", lowered.diagnostics);
    let mut program = compile_program(&mut hir).unwrap();
    use crate::napalm_bytecode::{Decoder, Opcode};
    // Generic or specialized (super-instruction) structural binding.
    let is_bind = |opcode: Opcode| matches!(opcode, Opcode::BindInterface | Opcode::ImplementInterfaceOrType);
    assert!(program.functions.iter().any(|f| Decoder::new(&f.chunk.code)
        .any(|op| is_bind(op.unwrap().opcode))));
    assert!(hir.functions.iter().any(|f| f.nodes.iter().any(|node| {
        // Typed reads are a MapGet or, with a known structural layout, a
        // fixed-slot LoadProperty; either way the result is typed Num.
        matches!(node.kind, crate::napalm_ir::Inst::MapGet { .. } | crate::napalm_ir::Inst::LoadProperty { .. })
            && f.value(node.results[0]).unwrap().ty == Type::Num
    })));
    // A corrupted descriptor must fail verification before VM preparation.
    let function = program.functions.iter_mut().find(|f| Decoder::new(&f.chunk.code)
        .any(|op| is_bind(op.unwrap().opcode))).unwrap();
    let pc = Decoder::new(&function.chunk.code).find_map(|op| {
        let op = op.unwrap(); is_bind(op.opcode).then_some(op.pc)
    }).unwrap();
    function.chunk.code[pc.word_index() + 1].0 = u32::MAX;
    assert!(crate::napalm_bytecode::BytecodeVerifier::verify_program(&program).is_err());
}


#[test]
fn napalm_interfaces_unions_optional_removal_and_multiple_contracts() {
    run_napalm(r#"
        interface P { x: number | string; optional?: boolean; }
        let p: P | null = {x: 1};
        p.x = 'ok'; p.optional = true; p.remove('optional');
        const rows: P[] = [{x: 2}, {x: 'three'}];
        rows.add({x: 4});
        interface Q { child: { value: number; }; rows: { name: string; }[]; }
        const q: Q = {child: {value: 7}, rows: [{name: 'row'}]};
        const result = [p.x, p.optional, rows[2].x, q.child.value, q.rows[0].name];
    "#, "[ok, null, 4, 7, row]");
    interface_error("interface A { x: number; } interface B { x: number | string; } const raw = {x: 1}; const a: A = raw; const b: B = raw; b.x = 'bad';", false);
    interface_error("interface P { x: number; } const rows: P[] = [{x: 1}]; rows.add({x: 'bad'});", false);
    interface_error("interface Q { child: { value: number; }; } const q: Q = {child: {value: 1}}; q.child.value = 'bad';", false);
}

#[test]
fn napalm_interfaces_typed_mutations_remain_jittable() {
    run_napalm_checked(r#"
        interface P { x: number; values: number[]; }
        const p: P = {x: 0, values: [0]};
        for (let i = 0; i < 200; i++) { p.x++; p.values[0] = i; }
        System.gc();
        const result = [p.x, p.values[0]];
    "#, "[200, 199]", true);
}

#[test]
fn napalm_interfaces_jit_does_not_erase_a_failing_overwritten_store() {
    interface_error(r#"
        interface P { x: number; }
        function write(p) { for (let i = 0; i < 100; i++) { p.x = 'bad'; p.x = 1; } }
        const raw: any = {x: 1}; write(raw);
        const typed: P = raw; write(raw);
    "#, true);
}

#[test]
fn napalm_interfaces_preserve_map_builtin_precedence() {
    run_napalm(r#"
        interface P { count: string; }
        function f() { const p: P = {count: 'field'}; return [p.count, p['count']]; }
        const p: P = {count: 'global'};
        const result = [f(), p.count, p['count']];
    "#, "[[1, field], 1, global]");
}

#[test]
fn napalm_interfaces_reject_unresolved_and_conflicting_schemas() {
    for source in [
        "interface P { x: Unknown; }",
        "interface P { next: P; }",
        "interface P extends Missing { x: number; }",
        "interface A { x: number; } interface B extends A { x: string; }",
        "interface P { x: {nested: Unknown;}; }",
    ] {
        let parsed = crate::napalm_front_main::parse("invalid.nap", source);
        assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
        let mut hir = Program::new();
        napalm_builtin::install_hir_builtins(&mut hir);
        let lowered = lower_module(&mut hir, "invalid.nap", source, "invalid", &parsed.module);
        assert!(lowered.has_errors(), "accepted {source}");
    }
}
