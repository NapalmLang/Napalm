//! Runtime side of the standalone reactivity API (`Context`, `Source`,
//! `Computed`, `Effect`).
//!
//! The four classes are Napalm code: the reactive prelude
//! (`napalm_front_main::REACTIVE_PRELUDE`), injected into modules that use
//! `Context`. `Source` values are plain instance fields and `Computed.value` is
//! an ordinary `computed` getter, so both use the class reactivity engine
//! unchanged (including native recomputation in traces).
//!
//! Effects need what that engine has no notion of: synchronous scheduling. An
//! effect is an observer record of kind `Effect`, owned by its Effect instance.
//! Like a watcher it subscribes to what its last run read. A change does not
//! queue a microtask task per effect; it queues the record into
//! `reactive_pending_effects`, which the prelude's drain loop empties right
//! after `Source.set` (or at the end of the outermost `Context.batch`), running
//! each effect between `EffectBegin` and `EffectEnd`. A write that no drain
//! follows (an ordinary field the effect read) falls back to one microtask that
//! runs the drain as a task.
use super::*;

/// Internal `__Reactive` entry points used by the reactive prelude.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReactiveNative {
    /// `(drain, refresh)`: register the prelude's drain function (microtask
    /// fallback) and its computed refresher (see `EffectNext`).
    Install,
    /// `(effect, fn) -> id`: a new effect record owned by `effect`, running `fn`.
    EffectCreate,
    /// `(effect, id)`: start the effect's first run (collect its dependencies);
    /// the caller runs it and ends the run with `EffectEnd`.
    EffectStart,
    /// `()`: the innermost effect run ended; subscribe to what it read.
    EffectEnd,
    /// `(effect, id) -> bool`: forget the record (no further runs).
    EffectDispose,
    /// `() -> fn | null`: start the next queued effect that must run and
    /// answer its function; the caller runs it, then `EffectEnd`. Queued
    /// effects whose inputs show what their last run saw are dropped. When the
    /// next one read a computed that must be refreshed first to know, answer
    /// the refresher instead (it calls `EffectRefresh`; its `EffectEnd` ends
    /// nothing). `null`: nothing left.
    EffectNext,
    /// `()`: refresh one stale computed the next queued effect read, by
    /// calling its getter.
    EffectRefresh,
    /// `() -> bool`: start a drain, unless one runs or a batch is open.
    DrainBegin,
    DrainEnd,
    BatchBegin,
    /// `() -> bool`: true when the outermost batch ended.
    BatchEnd,
}

impl ReactiveNative {
    /// The zero-argument entry points native traces call as leaves
    /// (`TraceInst::ReactiveNative`): no Napalm code, no GC, and an error
    /// leaves nothing changed.
    const LEAVES: [ReactiveNative; 6] = [
        ReactiveNative::EffectNext,
        ReactiveNative::EffectEnd,
        ReactiveNative::DrainBegin,
        ReactiveNative::DrainEnd,
        ReactiveNative::BatchBegin,
        ReactiveNative::BatchEnd,
    ];

    pub(super) fn leaf_code(self) -> Option<u8> {
        Self::LEAVES.iter().position(|&leaf| leaf == self).map(|code| code as u8)
    }

    pub(super) fn from_leaf_code(code: u8) -> Option<Self> {
        Self::LEAVES.get(code as usize).copied()
    }
}

/// Effect runs one drain may perform before the effects are considered
/// divergent (effects that keep changing what other effects read).
const REACTIVE_DRAIN_BUDGET: u32 = 100_000;

impl Interpreter<'_> {
    /// A change reached effect `reference`: queue it once. An effect does not
    /// re-trigger itself while it runs (it saw its own writes).
    pub(super) fn reactive_schedule_effect(&mut self, reference: ReactiveObserverRef) {
        let Some(effect) = self.reactive_observer_mut(reference) else { return; };
        if effect.flags & (REACTIVE_SCHEDULED | REACTIVE_EVALUATING) != 0 {
            return;
        }
        effect.flags |= REACTIVE_SCHEDULED;
        let owner = Value::from_heap(effect.owner.handle);
        self.reactive_pending_effects.push_back((owner, reference));
        if !self.reactive_drain_blocked() {
            self.reactive_request_flush();
        }
    }

    /// A drain must not start now: one runs, a batch is open, or an effect is
    /// running (its writes are drained once it is over).
    fn reactive_drain_blocked(&self) -> bool {
        self.reactive_draining || self.reactive_batch_depth != 0 || self.reactive_effect_depth != 0
    }

    fn reactive_request_flush(&mut self) {
        if self.reactive_effect_drainer.is_some() && !self.reactive_flush_scheduled {
            self.reactive_flush_scheduled = true;
            self.event_loop.enqueue_microtask(RuntimeEvent::ReactiveFlush);
        }
    }

    /// The flush microtask: effects queued with no drain to follow run in a
    /// task that executes the prelude's drain.
    pub(super) fn reactive_spawn_effect_drain(&mut self) {
        if self.reactive_pending_effects.is_empty() || self.reactive_drain_blocked() {
            return;
        }
        let Some(drainer) = self.reactive_effect_drainer else { return; };
        let Some(HeapObject::Closure { function_index, .. }) = self.heap.get(drainer) else { return; };
        let function = *function_index;
        if let Err(error) = self.spawn_async_task(function, None, &[], Some(drainer), None) {
            self.fail(error);
        }
    }

    /// The live Effect record `id` owned by `effect`.
    fn reactive_effect_record(&self, effect: Value, id: Value) -> Result<u32, RuntimeError> {
        let invalid = || RuntimeError::new("invalid or disposed effect");
        let index = id.as_num().filter(|n| *n >= 0.0 && n.fract() == 0.0).ok_or_else(invalid)? as u32;
        let observer = self.reactive_observers.get(index as usize).ok_or_else(invalid)?;
        let owner = self.heap.identity(effect).ok_or_else(invalid)?;
        (observer.kind == ReactiveObserverKind::Effect && observer.owner == owner)
            .then_some(index)
            .ok_or_else(invalid)
    }

    fn reactive_effect_start(&mut self, effect: Value, id: Value) -> Result<Value, RuntimeError> {
        let index = self.reactive_effect_record(effect, id)?;
        if self.reactive_observers[index as usize].flags & REACTIVE_EVALUATING != 0 {
            return Err(RuntimeError::new("effect is already running"));
        }
        self.reactive_effect_begin(index);
        Ok(Value::NULL)
    }

    fn reactive_effect_begin(&mut self, index: u32) {
        let current = self.current_fiber;
        let frame_depth = self.fiber(current).frames.len() as u32;
        let epoch = self.reactive_epoch;
        let collections = self.heap.collection_count();
        let observer = &mut self.reactive_observers[index as usize];
        observer.flags = (observer.flags | REACTIVE_EVALUATING | REACTIVE_KEEP_PREVIOUS) & !REACTIVE_SCHEDULED;
        observer.fiber = current;
        // The run starts from the previous edges and patches the
        // subscriptions against them when it ends.
        observer.confirmed = 0;
        observer.previous = None;
        let generation = observer.generation;
        // `NO_INDEX`: the collector belongs to the prelude's run, which always
        // ends it (`try`/`finally`), not to one call frame.
        self.fiber_mut(current).reactive_stack.push(ReactiveFrame {
            observer: index,
            generation,
            frame_depth,
            function: NO_INDEX,
            epoch,
            collections,
            invalidated: false,
        });
        self.reactive_sync_collector();
        self.reactive_effect_depth += 1;
    }

    /// End the innermost effect run (the prelude always pairs it with a start).
    fn reactive_effect_end(&mut self) -> Result<Value, RuntimeError> {
        // The refresher ran: no effect run to end.
        if std::mem::take(&mut self.reactive_refreshing) {
            return Ok(Value::NULL);
        }
        let current = self.current_fiber;
        self.reactive_effect_depth = self.reactive_effect_depth.saturating_sub(1);
        // Collectors above this run's were left by an exception in its body.
        let frame = loop {
            let Some(top) = self.fiber_mut(current).reactive_stack.pop() else { break None; };
            if top.function == NO_INDEX {
                break Some(top);
            }
            self.reactive_abandon_run(top);
        };
        self.reactive_sync_collector();
        // Normally a drain follows (the prelude's); after an exception the
        // effects this run queued still run, from the flush microtask.
        if !self.reactive_drain_blocked() && !self.reactive_pending_effects.is_empty() {
            self.reactive_request_flush();
        }
        let Some(frame) = frame else { return Ok(Value::NULL); };
        let reference = ReactiveObserverRef { index: frame.observer, generation: frame.generation };
        // Disposed during its own run: the record (and its subscriptions) are gone.
        let Some(observer) = self.reactive_observer_mut(reference) else { return Ok(Value::NULL); };
        if observer.kind != ReactiveObserverKind::Effect {
            return Ok(Value::NULL);
        }
        observer.flags = (observer.flags | REACTIVE_EVALUATED) & !REACTIVE_EVALUATING;
        observer.collections = frame.collections;
        self.reactive_settle_edges(reference.index, true);
        Ok(Value::NULL)
    }

    fn reactive_effect_next(&mut self) -> Result<Value, RuntimeError> {
        while let Some(&(_, reference)) = self.reactive_pending_effects.front() {
            let queued = self.reactive_observer(reference).is_some_and(|observer| {
                observer.kind == ReactiveObserverKind::Effect && observer.flags & REACTIVE_SCHEDULED != 0
            });
            if !queued {
                self.reactive_pending_effects.pop_front();
                continue;
            }
            match self.reactive_effect_state(reference.index) {
                0 => {
                    self.reactive_pending_effects.pop_front();
                }
                // Stays first in the queue until its computed are refreshed.
                2 => {
                    let Some(refresher) = self.reactive_effect_refresher else {
                        return Err(RuntimeError::new("reactive prelude is not installed"));
                    };
                    self.reactive_count_drain_step()?;
                    self.reactive_refreshing = true;
                    return Ok(refresher);
                }
                _ => {
                    // Errors first: a native trace replays the call on error.
                    if self.reactive_observers[reference.index as usize].flags & REACTIVE_EVALUATING != 0 {
                        return Err(RuntimeError::new("effect is already running"));
                    }
                    self.reactive_count_drain_step()?;
                    self.reactive_pending_effects.pop_front();
                    self.reactive_effect_begin(reference.index);
                    return Ok(self.reactive_effect_callbacks.get(&reference.index).copied().unwrap_or(Value::NULL));
                }
            }
        }
        Ok(Value::NULL)
    }

    /// Effect runs and computed refreshes one drain performs are bounded.
    fn reactive_count_drain_step(&mut self) -> Result<(), RuntimeError> {
        self.reactive_drain_runs += 1;
        if self.reactive_drain_runs > REACTIVE_DRAIN_BUDGET {
            return Err(RuntimeError::new(format!(
                "reactive effects did not settle after {REACTIVE_DRAIN_BUDGET} steps: effects keep changing what they read"
            )));
        }
        Ok(())
    }

    /// The first computed the effect read whose body must run before its
    /// value (hence whether the effect must run) is known, with its getter.
    fn reactive_effect_stale_computed(&mut self, index: u32) -> Option<(ReactiveObserverRef, u32)> {
        // Edges are read one at a time (validation stamps other records only).
        for position in 0..self.reactive_observers[index as usize].dependencies.len() {
            let dependency = self.reactive_observers[index as usize].dependencies[position];
            if dependency.kind != ReactiveSourceKind::Computed {
                continue;
            }
            let upstream = ReactiveObserverRef::of(&dependency);
            let function = self.reactive_observer(upstream)?.function;
            if self.reactive_needs_run(upstream.index, 0) {
                return Some((upstream, function));
            }
        }
        None
    }

    fn reactive_effect_state(&mut self, index: u32) -> u32 {
        let observer = &self.reactive_observers[index as usize];
        if observer.flags & REACTIVE_SCHEDULED == 0 {
            return 0;
        }
        let collected = observer.collections != self.heap.collection_count();
        let count = observer.dependencies.len();
        let mut refresh = false;
        // Edges are read one at a time (validation stamps other records only).
        for position in 0..count {
            let dependency = self.reactive_observers[index as usize].dependencies[position];
            if dependency.kind != ReactiveSourceKind::Computed {
                if !self.reactive_field_edge_current(&dependency, collected) {
                    return 1;
                }
                continue;
            }
            let upstream = ReactiveObserverRef::of(&dependency);
            let Some(function) = self.reactive_observer(upstream).map(|record| record.function) else { return 1; };
            if self.reactive_needs_run(upstream.index, 0) {
                // A getter no baseline read named yet: just run the effect.
                if function == NO_INDEX {
                    return 1;
                }
                refresh = true;
            } else if self.reactive_observers[upstream.index as usize].value_version != dependency.seen {
                return 1;
            }
        }
        if refresh {
            return 2;
        }
        // Everything it read shows what its last run saw.
        self.reactive_observers[index as usize].flags &= !REACTIVE_SCHEDULED;
        0
    }

    /// `EffectRefresh`: call the getter of one stale computed the next queued
    /// effect read (its value lands in the destination register when it
    /// returns), or answer null when none is left.
    fn reactive_effect_refresh(&mut self, op: &PreparedOp) {
        if let Err(error) = self.reactive_count_drain_step() {
            return self.fail_at(op, error.message);
        }
        let head = self.reactive_pending_effects.front().map(|&(_, reference)| reference)
            .filter(|&reference| self.reactive_observer(reference).is_some());
        match head.and_then(|reference| self.reactive_effect_stale_computed(reference.index)) {
            Some((upstream, function)) if function != NO_INDEX => {
                let owner = self.reactive_observers[upstream.index as usize].owner;
                if self.heap.identity_matches(owner) {
                    let receiver = Value::from_heap(owner.handle);
                    return self.enter_bytecode_call(op, function, Some(receiver.word()), &[], None);
                }
            }
            _ => {}
        }
        unsafe {
            self.set_reg(op.a, Value::NULL.word());
            self.advance(op);
        }
    }

    pub(super) fn reactive_native(&mut self, native: ReactiveNative, first: Value, second: Value) -> Result<Value, RuntimeError> {
        use ReactiveNative::*;
        match native {
            Install => {
                let closure = |value| matches!(self.heap.get(value), Some(HeapObject::Closure { .. }));
                if !closure(first) || !closure(second) {
                    return Err(RuntimeError::new("reactive drain and refresher must be functions"));
                }
                self.reactive_effect_drainer = Some(first);
                self.reactive_effect_refresher = Some(second);
                Ok(Value::NULL)
            }
            EffectCreate => {
                let owner = self.heap.identity(first).ok_or_else(|| RuntimeError::new("effect owner is not an object"))?;
                if !matches!(self.heap.get(second), Some(HeapObject::Closure { .. })) {
                    return Err(RuntimeError::new("an effect needs a function"));
                }
                self.enable_reactivity();
                let index = self.reactive_allocate_observer(ReactiveObserverKind::Effect, owner, 0);
                self.reactive_effect_callbacks.insert(index, second);
                Ok(Value::from_num(index as f64))
            }
            EffectStart => self.reactive_effect_start(first, second),
            EffectEnd => self.reactive_effect_end(),
            EffectDispose => match self.reactive_effect_record(first, second) {
                Ok(index) => {
                    self.reactive_free_observer(index);
                    Ok(Value::TRUE)
                }
                Err(_) => Ok(Value::FALSE),
            },
            EffectNext => self.reactive_effect_next(),
            EffectRefresh => unreachable!("EffectRefresh enters bytecode itself"),
            DrainBegin => {
                if self.reactive_drain_blocked() {
                    return Ok(Value::FALSE);
                }
                self.reactive_draining = true;
                self.reactive_drain_runs = 0;
                Ok(Value::TRUE)
            }
            DrainEnd => {
                self.reactive_draining = false;
                // Left behind by an exception in an effect: run them later.
                if !self.reactive_pending_effects.is_empty() {
                    self.reactive_request_flush();
                }
                Ok(Value::NULL)
            }
            BatchBegin => {
                self.reactive_batch_depth += 1;
                Ok(Value::NULL)
            }
            BatchEnd => {
                self.reactive_batch_depth = self.reactive_batch_depth.saturating_sub(1);
                Ok(Value::from_bool(self.reactive_batch_depth == 0))
            }
        }
    }

    pub(super) fn execute_reactive_native(&mut self, op: &PreparedOp, native: ReactiveNative, args: &[RegisterWord]) {
        let arg = |index: usize| args.get(index).copied().map(Value::from_word).unwrap_or(Value::NULL);
        if native == ReactiveNative::EffectRefresh {
            return self.reactive_effect_refresh(op);
        }
        match self.reactive_native(native, arg(0), arg(1)) {
            Ok(value) => unsafe {
                self.set_reg(op.a, value.word());
                self.advance(op);
            },
            Err(error) => self.fail_at(op, error.message),
        }
    }
}
