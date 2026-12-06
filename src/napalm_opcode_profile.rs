use std::collections::HashMap;

use crate::napalm_bytecode::Opcode;

#[derive(Default)]
pub(crate) struct OpcodeProfile {
    counts: [HashMap<u32, u64>; 4],
    previous: Option<(u32, usize, u32, usize)>,
    history: u32,
    history_len: usize,
}

impl OpcodeProfile {
    #[cfg(test)]
    pub(crate) fn count(&self, sequence: &[Opcode]) -> u64 {
        assert!((1..=4).contains(&sequence.len()));
        let key = sequence.iter().fold(0u32, |key, opcode| (key << 8) | *opcode as u32);
        self.counts[sequence.len() - 1].get(&key).copied().unwrap_or(0)
    }

    pub(crate) fn record(&mut self, fiber: u32, frame: usize, function: u32, pc: usize, opcode: Opcode) {
        if !matches!(self.previous, Some((f, frame_id, fun, previous_pc))
            if f == fiber && frame_id == frame && fun == function && previous_pc.checked_add(1) == Some(pc))
        {
            self.history = 0;
            self.history_len = 0;
        }
        self.previous = Some((fiber, frame, function, pc));
        self.history = (self.history << 8) | opcode as u32;
        self.history_len = (self.history_len + 1).min(4);
        for len in 1..=self.history_len {
            let mask = u32::MAX >> (32 - 8 * len);
            *self.counts[len - 1].entry(self.history & mask).or_default() += 1;
        }
    }

    pub(crate) fn report(&self) {
        if self.counts[0].is_empty() {
            return;
        }
        eprintln!("Napalm interpreter opcode profile (contiguous executed instructions; per VM):");
        for len in 1..=4 {
            let mut rows: Vec<_> = self.counts[len - 1].iter().collect();
            rows.sort_unstable_by(|(left_ops, left_count), (right_ops, right_count)|
                right_count.cmp(left_count).then_with(|| left_ops.cmp(right_ops)));
            eprintln!("  {len}-opcode sequences:");
            for (ops, count) in rows.into_iter().take(30) {
                let names: Vec<_> = (0..len).rev().map(|index| {
                    Opcode::from_u8((ops >> (index * 8)) as u8).expect("recorded opcode").name()
                }).collect();
                eprintln!("    {count:>12} {}", names.join(" -> "));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_only_contiguous_instructions_in_the_same_frame_and_fiber() {
        let mut profile = OpcodeProfile::default();
        profile.record(0, 10, 0, 0, Opcode::Move);
        profile.record(0, 10, 0, 1, Opcode::LoadNull);
        profile.record(0, 10, 0, 2, Opcode::Return);
        profile.record(0, 10, 0, 0, Opcode::Move);
        profile.record(1, 10, 0, 1, Opcode::LoadNull);
        profile.record(1, 20, 0, 2, Opcode::Return);
        let pair = ((Opcode::Move as u32) << 8) | Opcode::LoadNull as u32;
        let triple = (pair << 8) | Opcode::Return as u32;
        let other_pair = ((Opcode::LoadNull as u32) << 8) | Opcode::Return as u32;
        assert_eq!(profile.counts[1][&pair], 1);
        assert_eq!(profile.counts[2][&triple], 1);
        assert_eq!(profile.counts[1][&other_pair], 1);
    }
}
