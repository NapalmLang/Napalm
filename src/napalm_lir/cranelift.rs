//! LIR -> Cranelift backend: replays a LIR function onto a Cranelift
//! `FunctionBuilder`, instruction by instruction in creation order, so the
//! result is the same CLIF a direct Cranelift lowering would have built
//! (variables go through Cranelift's own SSA construction).

use super::{
    Block, CallConv, ConvOp, DivOp, ExtFuncData, FloatBinOp, FloatCC, FloatUnOp, FuncRef, Function, InstData, IntBinOp,
    IntCC, MemFlagsData, OverflowOp, Signature, Type, Value, types,
};
use cranelift::codegen::ir::{self as clir, BlockArg as ClBlockArg};
use cranelift::frontend::{FunctionBuilder as ClBuilder, Variable as ClVariable};
use cranelift::prelude::{AbiParam, InstBuilder, Value as ClValue};
use crate::napalm_arena::ScratchMap as HashMap;
use crate::napalm_arena::ScratchVec as Vec;

pub fn cl_type(ty: Type) -> cranelift::prelude::Type {
    match ty {
        types::I8 => cranelift::prelude::types::I8,
        types::I16 => cranelift::prelude::types::I16,
        types::I32 => cranelift::prelude::types::I32,
        types::I64 => cranelift::prelude::types::I64,
        _ => cranelift::prelude::types::F64,
    }
}

/// Cranelift signature of a LIR signature; `host` is the platform's default
/// calling convention (the module's `make_signature()`).
pub fn cl_signature(signature: &Signature, host: cranelift::codegen::isa::CallConv) -> clir::Signature {
    let call_conv = match signature.call_conv {
        CallConv::Host => host,
        CallConv::Tail => cranelift::codegen::isa::CallConv::Tail,
    };
    let mut result = clir::Signature::new(call_conv);
    result.params.extend(signature.params.iter().map(|&ty| AbiParam::new(cl_type(ty))));
    result.returns.extend(signature.returns.iter().map(|&ty| AbiParam::new(cl_type(ty))));
    result
}

fn int_cc(cc: IntCC) -> cranelift::prelude::IntCC {
    use cranelift::prelude::IntCC as C;
    match cc {
        IntCC::Equal => C::Equal,
        IntCC::NotEqual => C::NotEqual,
        IntCC::SignedLessThan => C::SignedLessThan,
        IntCC::SignedLessThanOrEqual => C::SignedLessThanOrEqual,
        IntCC::SignedGreaterThan => C::SignedGreaterThan,
        IntCC::SignedGreaterThanOrEqual => C::SignedGreaterThanOrEqual,
        IntCC::UnsignedLessThan => C::UnsignedLessThan,
        IntCC::UnsignedLessThanOrEqual => C::UnsignedLessThanOrEqual,
        IntCC::UnsignedGreaterThan => C::UnsignedGreaterThan,
        IntCC::UnsignedGreaterThanOrEqual => C::UnsignedGreaterThanOrEqual,
    }
}

fn float_cc(cc: FloatCC) -> cranelift::prelude::FloatCC {
    use cranelift::prelude::FloatCC as C;
    match cc {
        FloatCC::Equal => C::Equal,
        FloatCC::NotEqual => C::NotEqual,
        FloatCC::LessThan => C::LessThan,
        FloatCC::LessThanOrEqual => C::LessThanOrEqual,
        FloatCC::GreaterThan => C::GreaterThan,
        FloatCC::GreaterThanOrEqual => C::GreaterThanOrEqual,
        FloatCC::Unordered => C::Unordered,
        FloatCC::Ordered => C::Ordered,
    }
}

struct Replay<'a, 'b, R> {
    lir: &'a Function,
    b: &'a mut ClBuilder<'b>,
    resolve: R,
    values: Vec<Option<ClValue>>,
    blocks: Vec<clir::Block>,
    variables: Vec<ClVariable>,
    slots: Vec<clir::StackSlot>,
    funcs: Vec<Option<clir::FuncRef>>,
    sigs: Vec<Option<clir::SigRef>>,
    regions: HashMap<u32, clir::AliasRegion>,
    /// The module's default calling convention (`CallConv::Host`).
    host: cranelift::codegen::isa::CallConv,
}

impl<R: FnMut(FuncRef, &ExtFuncData, &mut ClBuilder<'_>) -> clir::FuncRef> Replay<'_, '_, R> {
    fn v(&self, value: Value) -> ClValue {
        self.values[value.index()].unwrap_or_else(|| panic!("LIR {value} used before its definition"))
    }

    fn flags(&mut self, flags: MemFlagsData) -> cranelift::prelude::MemFlagsData {
        let base = if flags.trusted {
            cranelift::prelude::MemFlagsData::trusted()
        } else {
            cranelift::prelude::MemFlagsData::new()
        };
        // Cranelift's regions are flat: a region's outermost ancestor is
        // disjoint from every other root.
        let Some(region) = flags.alias_region.map(|region| self.lir.alias_root(region)) else { return base };
        let b = &mut *self.b;
        let handle = *self.regions.entry(region).or_insert_with(|| {
            b.func.dfg.alias_regions.insert(clir::AliasRegionData {
                user_id: region,
                description: std::borrow::Cow::Borrowed("napalm lir region"),
            })
        });
        base.with_alias_region(Some(handle))
    }

    fn func(&mut self, func: FuncRef) -> clir::FuncRef {
        if let Some(existing) = self.funcs[func.index()] {
            return existing;
        }
        let data = &self.lir.ext_funcs[func.index()];
        let resolved = (self.resolve)(func, data, self.b);
        self.funcs[func.index()] = Some(resolved);
        resolved
    }

    fn sig(&mut self, sig: super::SigRef) -> clir::SigRef {
        if let Some(existing) = self.sigs[sig.index()] {
            return existing;
        }
        let signature = cl_signature(&self.lir.signatures[sig.index()], self.host);
        let imported = self.b.import_signature(signature);
        self.sigs[sig.index()] = Some(imported);
        imported
    }

    fn block_args(&self, args: &[Value]) -> Vec<ClBlockArg> {
        args.iter().map(|&arg| ClBlockArg::Value(self.v(arg))).collect()
    }

    fn emit(&mut self, data: &InstData, results: &[Value]) {
        let define = |replay: &mut Self, value: ClValue| replay.values[results[0].index()] = Some(value);
        match data {
            InstData::Iconst { ty, imm } => {
                let value = self.b.ins().iconst(cl_type(*ty), *imm);
                define(self, value);
            }
            InstData::F64const { bits } => {
                let value = self.b.ins().f64const(f64::from_bits(*bits));
                define(self, value);
            }
            InstData::IntBin { op, lhs, rhs } => {
                let (lhs, rhs) = (self.v(*lhs), self.v(*rhs));
                let ins = self.b.ins();
                let value = match op {
                    IntBinOp::Iadd => ins.iadd(lhs, rhs),
                    IntBinOp::Isub => ins.isub(lhs, rhs),
                    IntBinOp::Imul => ins.imul(lhs, rhs),
                    IntBinOp::Band => ins.band(lhs, rhs),
                    IntBinOp::Bor => ins.bor(lhs, rhs),
                    IntBinOp::Bxor => ins.bxor(lhs, rhs),
                    IntBinOp::Ishl => ins.ishl(lhs, rhs),
                    IntBinOp::Ushr => ins.ushr(lhs, rhs),
                    IntBinOp::Sshr => ins.sshr(lhs, rhs),
                };
                define(self, value);
            }
            InstData::IntBinImm { op, lhs, imm } => {
                let lhs = self.v(*lhs);
                let imm = *imm;
                let ins = self.b.ins();
                let value = match op {
                    IntBinOp::Iadd => ins.iadd_imm(lhs, imm),
                    IntBinOp::Isub => ins.iadd_imm(lhs, imm.wrapping_neg()),
                    IntBinOp::Imul => ins.imul_imm(lhs, imm),
                    IntBinOp::Band => ins.band_imm(lhs, imm),
                    IntBinOp::Bor => ins.bor_imm(lhs, imm),
                    IntBinOp::Bxor => ins.bxor_imm(lhs, imm),
                    IntBinOp::Ishl => ins.ishl_imm(lhs, imm),
                    IntBinOp::Ushr => ins.ushr_imm_u(lhs, imm),
                    IntBinOp::Sshr => ins.sshr_imm(lhs, imm),
                };
                define(self, value);
            }
            InstData::Ineg { arg } => {
                let arg = self.v(*arg);
                let value = self.b.ins().ineg(arg);
                define(self, value);
            }
            InstData::Icmp { cc, lhs, rhs } => {
                let (lhs, rhs) = (self.v(*lhs), self.v(*rhs));
                let value = self.b.ins().icmp(int_cc(*cc), lhs, rhs);
                define(self, value);
            }
            InstData::IcmpImm { cc, lhs, imm } => {
                let lhs = self.v(*lhs);
                let value = self.b.ins().icmp_imm(int_cc(*cc), lhs, *imm);
                define(self, value);
            }
            InstData::FloatBin { op, lhs, rhs } => {
                let (lhs, rhs) = (self.v(*lhs), self.v(*rhs));
                let ins = self.b.ins();
                let value = match op {
                    FloatBinOp::Fadd => ins.fadd(lhs, rhs),
                    FloatBinOp::Fsub => ins.fsub(lhs, rhs),
                    FloatBinOp::Fmul => ins.fmul(lhs, rhs),
                    FloatBinOp::Fdiv => ins.fdiv(lhs, rhs),
                    FloatBinOp::Fmin => ins.fmin(lhs, rhs),
                    FloatBinOp::Fmax => ins.fmax(lhs, rhs),
                    FloatBinOp::Fcopysign => ins.fcopysign(lhs, rhs),
                };
                define(self, value);
            }
            InstData::IntOverflow { op, lhs, rhs } => {
                let (lhs, rhs) = (self.v(*lhs), self.v(*rhs));
                let ins = self.b.ins();
                let (value, overflow) = match op {
                    OverflowOp::Sadd => ins.sadd_overflow(lhs, rhs),
                    OverflowOp::Ssub => ins.ssub_overflow(lhs, rhs),
                    OverflowOp::Smul => ins.smul_overflow(lhs, rhs),
                };
                self.values[results[0].index()] = Some(value);
                self.values[results[1].index()] = Some(overflow);
            }
            InstData::IntDiv { op, lhs, rhs } => {
                let (lhs, rhs) = (self.v(*lhs), self.v(*rhs));
                let ins = self.b.ins();
                let value = match op {
                    DivOp::Sdiv => ins.sdiv(lhs, rhs),
                    DivOp::Udiv => ins.udiv(lhs, rhs),
                    DivOp::Srem => ins.srem(lhs, rhs),
                    DivOp::Urem => ins.urem(lhs, rhs),
                };
                define(self, value);
            }
            InstData::FloatUn { op, arg } => {
                let arg = self.v(*arg);
                let ins = self.b.ins();
                let value = match op {
                    FloatUnOp::Fneg => ins.fneg(arg),
                    FloatUnOp::Fabs => ins.fabs(arg),
                    FloatUnOp::Floor => ins.floor(arg),
                    FloatUnOp::Ceil => ins.ceil(arg),
                    FloatUnOp::Trunc => ins.trunc(arg),
                    FloatUnOp::Nearest => ins.nearest(arg),
                    FloatUnOp::Sqrt => ins.sqrt(arg),
                };
                define(self, value);
            }
            InstData::Fcmp { cc, lhs, rhs } => {
                let (lhs, rhs) = (self.v(*lhs), self.v(*rhs));
                let value = self.b.ins().fcmp(float_cc(*cc), lhs, rhs);
                define(self, value);
            }
            InstData::Select { condition, if_true, if_false } => {
                let (condition, if_true, if_false) = (self.v(*condition), self.v(*if_true), self.v(*if_false));
                let value = self.b.ins().select(condition, if_true, if_false);
                define(self, value);
            }
            InstData::Conv { op, ty, arg } => {
                let arg = self.v(*arg);
                let ty = cl_type(*ty);
                let ins = self.b.ins();
                let value = match op {
                    ConvOp::Uextend => ins.uextend(ty, arg),
                    ConvOp::Sextend => ins.sextend(ty, arg),
                    ConvOp::Ireduce => ins.ireduce(ty, arg),
                    ConvOp::Bitcast => ins.bitcast(ty, cranelift::prelude::MemFlagsData::new(), arg),
                    ConvOp::FcvtFromSint => ins.fcvt_from_sint(ty, arg),
                    ConvOp::FcvtFromUint => ins.fcvt_from_uint(ty, arg),
                    ConvOp::FcvtToSintSat => ins.fcvt_to_sint_sat(ty, arg),
                    ConvOp::FcvtToSint => ins.fcvt_to_sint(ty, arg),
                    ConvOp::FcvtToUint => ins.fcvt_to_uint(ty, arg),
                };
                define(self, value);
            }
            InstData::Load { ty, flags, addr, offset } => {
                let flags = self.flags(*flags);
                let addr = self.v(*addr);
                let value = self.b.ins().load(cl_type(*ty), flags, addr, *offset);
                define(self, value);
            }
            InstData::Store { flags, value, addr, offset } => {
                let flags = self.flags(*flags);
                let (value, addr) = (self.v(*value), self.v(*addr));
                self.b.ins().store(flags, value, addr, *offset);
            }
            InstData::StackAddr { slot, offset } => {
                let slot = self.slots[slot.index()];
                let value = self.b.ins().stack_addr(cranelift::prelude::types::I64, slot, *offset);
                define(self, value);
            }
            InstData::Call { func, args } => {
                let func = self.func(*func);
                let args: Vec<ClValue> = args.iter().map(|&arg| self.v(arg)).collect();
                let call = self.b.ins().call(func, &args);
                let returned: Vec<ClValue> = Vec::from(self.b.inst_results(call));
                for (&result, value) in results.iter().zip(returned) {
                    self.values[result.index()] = Some(value);
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                let sig = self.sig(*sig);
                let callee = self.v(*callee);
                let args: Vec<ClValue> = args.iter().map(|&arg| self.v(arg)).collect();
                let call = self.b.ins().call_indirect(sig, callee, &args);
                let returned: Vec<ClValue> = Vec::from(self.b.inst_results(call));
                for (&result, value) in results.iter().zip(returned) {
                    self.values[result.index()] = Some(value);
                }
            }
            // Facts for optimizers; Cranelift has no use for them.
            InstData::Assume { .. } | InstData::AssumeDereferenceable { .. } => {}
            InstData::UseVar { var } => {
                let value = self.b.use_var(self.variables[var.index()]);
                define(self, value);
            }
            InstData::DefVar { var, value } => {
                let value = self.v(*value);
                self.b.def_var(self.variables[var.index()], value);
            }
            InstData::Jump { dest } => {
                let args = self.block_args(&dest.args);
                self.b.ins().jump(self.blocks[dest.block.index()], &args);
            }
            InstData::Brif { condition, then, otherwise } => {
                let condition = self.v(*condition);
                let then_args = self.block_args(&then.args);
                let otherwise_args = self.block_args(&otherwise.args);
                self.b.ins().brif(condition, self.blocks[then.block.index()], &then_args,
                    self.blocks[otherwise.block.index()], &otherwise_args);
            }
            InstData::Return { values } => {
                let values: Vec<ClValue> = values.iter().map(|&value| self.v(value)).collect();
                self.b.ins().return_(&values);
            }
        }
    }
}

/// Emit `lir` into `b`, whose function signature must already match the
/// LIR signature (see `cl_signature`). `resolve` maps each external function
/// the first time it is called (declare it in the module and the function);
/// `host` is the module's default calling convention. Seals every block; the
/// caller finalizes.
pub fn emit(
    lir: &Function,
    b: &mut ClBuilder<'_>,
    host: cranelift::codegen::isa::CallConv,
    resolve: impl FnMut(FuncRef, &ExtFuncData, &mut ClBuilder<'_>) -> clir::FuncRef,
) {
    let _scratch = crate::napalm_arena::StageArena::enter("lir-cranelift");
    debug_assert!(lir.verify().is_ok(), "invalid LIR: {:?}", lir.verify());
    let mut replay = Replay {
        lir,
        values: crate::scratch_vec![None; lir.value_types.len()],
        blocks: Vec::with_capacity(lir.blocks.len()),
        variables: Vec::with_capacity(lir.variables.len()),
        slots: Vec::with_capacity(lir.stack_slots.len()),
        funcs: crate::scratch_vec![None; lir.ext_funcs.len()],
        sigs: crate::scratch_vec![None; lir.signatures.len()],
        regions: HashMap::default(),
        host,
        resolve,
        b,
    };
    for (index, data) in lir.blocks.iter().enumerate() {
        let block = replay.b.create_block();
        if data.cold {
            replay.b.set_cold_block(block);
        }
        if lir.entry == Some(Block(index as u32)) {
            replay.b.append_block_params_for_function_params(block);
            let params: Vec<ClValue> = Vec::from(replay.b.block_params(block));
            for (&param, value) in data.params.iter().zip(params) {
                replay.values[param.index()] = Some(value);
            }
        } else {
            for &param in &data.params {
                let value = replay.b.append_block_param(block, cl_type(lir.value_type(param)));
                replay.values[param.index()] = Some(value);
            }
        }
        replay.blocks.push(block);
    }
    for &ty in &lir.variables {
        let variable = replay.b.declare_var(cl_type(ty));
        replay.variables.push(variable);
    }
    for slot in &lir.stack_slots {
        let handle = replay.b.create_sized_stack_slot(clir::StackSlotData::new(
            clir::StackSlotKind::ExplicitSlot, slot.size, slot.align_shift));
        replay.slots.push(handle);
    }
    // Reverse postorder of the reachable blocks, instructions in block order:
    // definitions dominate their uses (edge arguments are defined in or above
    // the branching block), so every operand is emitted before its user even
    // after optimization passes moved or inserted instructions.
    let cfg = super::optimizer::Cfg::new(lir);
    for &block in &cfg.rpo {
        replay.b.switch_to_block(replay.blocks[block.index()]);
        for &inst in &lir.blocks[block.index()].insts {
            let node = &lir.insts[inst.index()];
            replay.emit(&node.data, &node.results);
        }
    }
    replay.b.seal_all_blocks();
}
