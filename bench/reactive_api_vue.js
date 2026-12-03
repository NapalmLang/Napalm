// reactive_api_vue.js
//
// Vue 3 standalone reactivity (ref / computed / effect) counterpart of
// scripts/reactive_api_bench.napalm. Same workloads, same checksums.
//
// Run: node bench/reactive_api_vue.js   (needs @vue/reactivity)
//
// Vue exposes no public batch API: the batch workload gives its effect a
// scheduler that only marks it dirty and runs it once after the four writes,
// which is what Napalm's `context.batch` does.

import { computed, effect, ref } from "@vue/reactivity";
import { performance } from "node:perf_hooks";

const CHAIN_ROUNDS = 200_000;
const FANOUT_ROUNDS = 100_000;
const EFFECT_ROUNDS = 100_000;
const BATCH_ROUNDS = 100_000;

function printResult(name, elapsedMs, checksum) {
    console.log(name);
    console.log("Time (ms):");
    console.log(elapsedMs);
    console.log("Checksum:");
    console.log(checksum);
    console.log("");
}

function chainBenchmark() {
    const seed = ref(1);
    let node = computed(() => seed.value + 1);
    for (let level = 1; level < 16; level++) {
        const previous = node;
        const offset = level + 1;
        node = computed(() => previous.value + offset);
    }
    const last = node;
    let checksum = 0;
    const start = performance.now();
    for (let i = 0; i < CHAIN_ROUNDS; i++) {
        seed.value = i;
        checksum += last.value;
    }
    return [performance.now() - start, checksum];
}

function fanoutBenchmark() {
    const hot = ref(1);
    const nodes = [];
    for (let k = 0; k < 16; k++) {
        const factor = k + 1;
        nodes.push(computed(() => hot.value * factor + factor));
    }
    let checksum = 0;
    const start = performance.now();
    for (let i = 0; i < FANOUT_ROUNDS; i++) {
        hot.value = i;
        for (let k = 0; k < 16; k++) {
            checksum += nodes[k].value;
        }
    }
    return [performance.now() - start, checksum];
}

let effectSink = 0;

function effectBenchmark() {
    const input = ref(0);
    const doubled = computed(() => input.value * 2);
    for (let k = 0; k < 10; k++) {
        const weight = k + 1;
        effect(() => { effectSink += doubled.value * weight; });
    }
    const start = performance.now();
    for (let i = 1; i <= EFFECT_ROUNDS; i++) {
        input.value = i;
    }
    return [performance.now() - start, effectSink];
}

let batchSink = 0;

function batchBenchmark() {
    const a = ref(0), b = ref(0), c = ref(0), d = ref(0);
    const sum = computed(() => a.value + b.value + c.value + d.value);
    let dirty = false;
    const runner = effect(() => { batchSink += sum.value; }, { scheduler: () => { dirty = true; } });
    const start = performance.now();
    for (let i = 1; i <= BATCH_ROUNDS; i++) {
        a.value = i;
        b.value = i * 2;
        c.value = i * 3;
        d.value = i * 4;
        if (dirty) { dirty = false; runner(); }
    }
    return [performance.now() - start, batchSink];
}

console.log("========================================");
console.log("Vue standalone reactivity benchmark");
console.log("========================================");
console.log("");

const chain = chainBenchmark();
printResult("Deep chain", chain[0], chain[1]);
const fanout = fanoutBenchmark();
printResult("Fan-out", fanout[0], fanout[1]);
const effects = effectBenchmark();
printResult("Effects", effects[0], effects[1]);
const batches = batchBenchmark();
printResult("Batches", batches[0], batches[1]);

console.log("========================================");
console.log("Measured reactive work (ms):");
console.log(chain[0] + fanout[0] + effects[0] + batches[0]);
console.log("Final checksum:");
console.log(chain[1] + fanout[1] + effects[1] + batches[1]);
console.log("========================================");
