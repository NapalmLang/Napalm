//! LIR -> LLVM backend: textual LLVM IR for one compilation unit (several
//! LIR functions that may call each other), compiled by the LLVM tier's
//! workers (`napalm_tracing_jit::llvm`).
//!
//! Mapping:
//! - Block parameters become `phi`s. A `brif` whose two edges reach the same
//!   block goes through split edge blocks (a phi has one entry per
//!   predecessor).
//! - Variables and stack slots become `alloca`s in a prologue block; LLVM's
//!   SROA/mem2reg turns the variables back into SSA.
//! - LIR's `I8` comparison results are `zext`ed `i1`s; branch and select
//!   conditions test for non-zero. Shift amounts are masked as Cranelift does.
//! - Pointers are `I64` in LIR: memory accesses `inttoptr` the base and use
//!   an `i8` GEP for the offset. Alias regions become disjoint TBAA types.
//! - Branches into cold blocks carry unlikely branch weights.
//! - `Host` functions use the C convention (callable from Rust); `Tail`
//!   functions are internal `fastcc`.

use super::{
    Block, CallConv, ConvOp, FloatBinOp, FloatCC, FloatUnOp, FuncTarget, Function, InstData, IntBinOp, IntCC,
    MemFlagsData, Type, Value, types,
};
use std::collections::BTreeSet;
use std::fmt::Write as _;

fn ty(ty: Type) -> &'static str {
    match ty {
        types::I8 => "i8",
        types::I16 => "i16",
        types::I32 => "i32",
        types::I64 => "i64",
        _ => "double",
    }
}

fn ret_ty(returns: &[Type]) -> &'static str {
    match returns {
        [] => "void",
        [single] => ty(*single),
        _ => panic!("LIR functions return at most one value"),
    }
}

/// Internal functions use the System V convention on x86-64 even on Windows:
/// six integer and eight vector argument registers, no shadow space and no
/// callee-saved vector registers (Win64's `fastcc` is still Win64: 4 register
/// arguments plus 32 bytes of shadow space per call, measured 5% slower on
/// native recursion). It matches Cranelift's `tail` convention closely.
fn call_conv(conv: CallConv) -> &'static str {
    match conv {
        CallConv::Host => "",
        CallConv::Tail if cfg!(target_arch = "x86_64") => "x86_64_sysvcc ",
        CallConv::Tail => "fastcc ",
    }
}

/// An integer immediate as an LLVM literal of `ty` (sign-normalized to the
/// type's width, as the parser requires).
fn int_literal(value_ty: Type, imm: i64) -> String {
    let bits = value_ty.bits();
    if bits >= 64 {
        return imm.to_string();
    }
    let shift = 64 - bits;
    ((imm << shift) >> shift).to_string()
}

fn f64_literal(bits: u64) -> String { format!("0x{bits:016X}") }

const MD_COLD_THEN: u32 = 1;
const MD_COLD_ELSE: u32 = 2;
const MD_TBAA_ROOT: u32 = 3;
/// TBAA metadata of alias region `r` uses ids from here (type node, then tag).
const MD_TBAA_BASE: u32 = 100;

struct Emitter<'a> {
    func: &'a Function,
    out: String,
    /// Operand text of each value: `%vN`, or an inline literal for constants.
    operands: Vec<Option<String>>,
    next_temp: u32,
    intrinsics: &'a mut BTreeSet<&'static str>,
    regions: &'a mut BTreeSet<u32>,
}

impl Emitter<'_> {
    fn op(&self, value: Value) -> String {
        self.operands[value.index()].clone().unwrap_or_else(|| format!("%v{}", value.0))
    }

    fn typed(&self, value: Value) -> String { format!("{} {}", ty(self.func.value_type(value)), self.op(value)) }

    fn temp(&mut self) -> String {
        self.next_temp += 1;
        format!("%t{}", self.next_temp)
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.out.push_str("  ");
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    /// `i1` that is true when the integer `value` is non-zero.
    fn truth(&mut self, value: Value) -> String {
        let temp = self.temp();
        let line = format!("{temp} = icmp ne {}, 0", self.typed(value));
        self.line(line);
        temp
    }

    fn address(&mut self, addr: Value, offset: i32) -> String {
        let pointer = self.temp();
        let line = format!("{pointer} = inttoptr i64 {} to ptr", self.op(addr));
        self.line(line);
        if offset == 0 {
            return pointer;
        }
        let element = self.temp();
        self.line(format!("{element} = getelementptr i8, ptr {pointer}, i64 {offset}"));
        element
    }

    fn mem_suffix(&mut self, flags: MemFlagsData, access: Type) -> String {
        let align = if flags.trusted { access.bytes() } else { 1 };
        let mut suffix = format!(", align {align}");
        if let Some(region) = flags.alias_region {
            self.regions.insert(region);
            let _ = write!(suffix, ", !tbaa !{}", MD_TBAA_BASE + region * 2 + 1);
        }
        suffix
    }

    fn label(block: Block) -> String { format!("b{}", block.0) }

    fn result(&self, results: &[Value]) -> String { format!("%v{}", results[0].0) }

    /// Emit `data`. `edge_label` maps a (source block, successor index) edge
    /// to the label the branch must target (a split edge block or the block).
    fn inst(&mut self, data: &InstData, results: &[Value], edge_label: &dyn Fn(usize) -> String, cold: &dyn Fn(Block) -> bool) {
        match data {
            InstData::Iconst { ty: value_ty, imm } => {
                self.operands[results[0].index()] = Some(int_literal(*value_ty, *imm));
            }
            InstData::F64const { bits } => {
                self.operands[results[0].index()] = Some(f64_literal(*bits));
            }
            InstData::IntBin { op, lhs, rhs } => {
                let value_ty = self.func.value_type(*lhs);
                let mask = value_ty.bits() as i64 - 1;
                let rhs_op = if matches!(op, IntBinOp::Ishl | IntBinOp::Ushr | IntBinOp::Sshr) {
                    let masked = self.temp();
                    let line = format!("{masked} = and {}, {mask}", self.typed(*rhs));
                    self.line(line);
                    masked
                } else {
                    self.op(*rhs)
                };
                let name = int_op_name(*op);
                let line = format!("{} = {name} {}, {rhs_op}", self.result(results), self.typed(*lhs));
                self.line(line);
            }
            InstData::IntBinImm { op, lhs, imm } => {
                let value_ty = self.func.value_type(*lhs);
                let imm = if matches!(op, IntBinOp::Ishl | IntBinOp::Ushr | IntBinOp::Sshr) {
                    imm & (value_ty.bits() as i64 - 1)
                } else {
                    *imm
                };
                let name = int_op_name(*op);
                let line = format!("{} = {name} {}, {}", self.result(results), self.typed(*lhs), int_literal(value_ty, imm));
                self.line(line);
            }
            InstData::Ineg { arg } => {
                let line = format!("{} = sub {} 0, {}", self.result(results), ty(self.func.value_type(*arg)), self.op(*arg));
                self.line(line);
            }
            InstData::Icmp { cc, lhs, rhs } => {
                let bit = self.temp();
                let line = format!("{bit} = icmp {} {}, {}", int_cc(*cc), self.typed(*lhs), self.op(*rhs));
                self.line(line);
                let line = format!("{} = zext i1 {bit} to i8", self.result(results));
                self.line(line);
            }
            InstData::IcmpImm { cc, lhs, imm } => {
                let bit = self.temp();
                let literal = int_literal(self.func.value_type(*lhs), *imm);
                let line = format!("{bit} = icmp {} {}, {literal}", int_cc(*cc), self.typed(*lhs));
                self.line(line);
                let line = format!("{} = zext i1 {bit} to i8", self.result(results));
                self.line(line);
            }
            InstData::FloatBin { op, lhs, rhs } => {
                let line = match op {
                    FloatBinOp::Fadd | FloatBinOp::Fsub | FloatBinOp::Fmul | FloatBinOp::Fdiv => {
                        let name = match op {
                            FloatBinOp::Fadd => "fadd",
                            FloatBinOp::Fsub => "fsub",
                            FloatBinOp::Fmul => "fmul",
                            _ => "fdiv",
                        };
                        format!("{} = {name} double {}, {}", self.result(results), self.op(*lhs), self.op(*rhs))
                    }
                    // Cranelift's fmin/fmax propagate NaN and order -0 < +0.
                    FloatBinOp::Fmin | FloatBinOp::Fmax => {
                        let name = if *op == FloatBinOp::Fmin { "llvm.minimum.f64" } else { "llvm.maximum.f64" };
                        self.intrinsics.insert(name);
                        format!("{} = call double @{name}(double {}, double {})", self.result(results), self.op(*lhs), self.op(*rhs))
                    }
                };
                self.line(line);
            }
            InstData::FloatUn { op, arg } => {
                let line = if *op == FloatUnOp::Fneg {
                    format!("{} = fneg double {}", self.result(results), self.op(*arg))
                } else {
                    let name = match op {
                        FloatUnOp::Fabs => "llvm.fabs.f64",
                        FloatUnOp::Floor => "llvm.floor.f64",
                        FloatUnOp::Ceil => "llvm.ceil.f64",
                        FloatUnOp::Trunc => "llvm.trunc.f64",
                        FloatUnOp::Nearest => "llvm.roundeven.f64",
                        _ => "llvm.sqrt.f64",
                    };
                    self.intrinsics.insert(name);
                    format!("{} = call double @{name}(double {})", self.result(results), self.op(*arg))
                };
                self.line(line);
            }
            InstData::Fcmp { cc, lhs, rhs } => {
                let bit = self.temp();
                let line = format!("{bit} = fcmp {} double {}, {}", float_cc(*cc), self.op(*lhs), self.op(*rhs));
                self.line(line);
                let line = format!("{} = zext i1 {bit} to i8", self.result(results));
                self.line(line);
            }
            InstData::Select { condition, if_true, if_false } => {
                let bit = self.truth(*condition);
                let line = format!("{} = select i1 {bit}, {}, {}", self.result(results), self.typed(*if_true), self.typed(*if_false));
                self.line(line);
            }
            InstData::Conv { op, ty: target, arg } => {
                let from = self.func.value_type(*arg);
                let line = match op {
                    ConvOp::FcvtToSintSat => {
                        let name = if *target == types::I32 { "llvm.fptosi.sat.i32.f64" } else { "llvm.fptosi.sat.i64.f64" };
                        self.intrinsics.insert(name);
                        format!("{} = call {} @{name}(double {})", self.result(results), ty(*target), self.op(*arg))
                    }
                    _ => {
                        let name = match op {
                            ConvOp::Uextend => "zext",
                            ConvOp::Sextend => "sext",
                            ConvOp::Ireduce => "trunc",
                            ConvOp::Bitcast => "bitcast",
                            ConvOp::FcvtFromSint => "sitofp",
                            ConvOp::FcvtFromUint => "uitofp",
                            ConvOp::FcvtToSintSat => unreachable!(),
                        };
                        format!("{} = {name} {} {} to {}", self.result(results), ty(from), self.op(*arg), ty(*target))
                    }
                };
                self.line(line);
            }
            InstData::Load { ty: access, flags, addr, offset } => {
                let pointer = self.address(*addr, *offset);
                let suffix = self.mem_suffix(*flags, *access);
                let line = format!("{} = load {}, ptr {pointer}{suffix}", self.result(results), ty(*access));
                self.line(line);
            }
            InstData::Store { flags, value, addr, offset } => {
                let pointer = self.address(*addr, *offset);
                let access = self.func.value_type(*value);
                let suffix = self.mem_suffix(*flags, access);
                let line = format!("store {}, ptr {pointer}{suffix}", self.typed(*value));
                self.line(line);
            }
            InstData::StackAddr { slot, offset } => {
                let base = self.temp();
                self.line(format!("{base} = ptrtoint ptr %ss{} to i64", slot.0));
                let line = format!("{} = add i64 {base}, {offset}", self.result(results));
                self.line(line);
            }
            InstData::Call { func, args } => {
                let ext = &self.func.ext_funcs[func.index()];
                let callee = match &ext.target {
                    FuncTarget::Address(address) => format!("inttoptr (i64 {address} to ptr)"),
                    FuncTarget::Local(name) => format!("@{name}"),
                };
                let arguments = args.iter().map(|&arg| self.typed(arg)).collect::<Vec<_>>().join(", ");
                let returns = ret_ty(&ext.signature.returns);
                let prefix = if results.is_empty() { String::new() } else { format!("{} = ", self.result(results)) };
                let attributes = if ext.pure { " #1" } else { "" };
                let line = format!("{prefix}call {}{returns} {callee}({arguments}){attributes}",
                    call_conv(ext.signature.call_conv));
                self.line(line);
            }
            InstData::UseVar { var } => {
                let line = format!("{} = load {}, ptr %var{}", self.result(results), ty(self.func.variables[var.index()]), var.0);
                self.line(line);
            }
            InstData::DefVar { var, value } => {
                let line = format!("store {}, ptr %var{}", self.typed(*value), var.0);
                self.line(line);
            }
            InstData::Jump { .. } => {
                let target = edge_label(0);
                self.line(format!("br label %{target}"));
            }
            InstData::Brif { condition, then, otherwise } => {
                let bit = self.truth(*condition);
                let weights = match (cold(then.block), cold(otherwise.block)) {
                    (true, false) => format!(", !prof !{MD_COLD_THEN}"),
                    (false, true) => format!(", !prof !{MD_COLD_ELSE}"),
                    _ => String::new(),
                };
                let (then_label, else_label) = (edge_label(0), edge_label(1));
                self.line(format!("br i1 {bit}, label %{then_label}, label %{else_label}{weights}"));
            }
            InstData::Return { values } => {
                let line = match values.as_slice() {
                    [] => "ret void".to_owned(),
                    [value] => format!("ret {}", self.typed(*value)),
                    _ => panic!("LIR functions return at most one value"),
                };
                self.line(line);
            }
        }
    }
}

fn int_op_name(op: IntBinOp) -> &'static str {
    match op {
        IntBinOp::Iadd => "add",
        IntBinOp::Isub => "sub",
        IntBinOp::Imul => "mul",
        IntBinOp::Band => "and",
        IntBinOp::Bor => "or",
        IntBinOp::Bxor => "xor",
        IntBinOp::Ishl => "shl",
        IntBinOp::Ushr => "lshr",
        IntBinOp::Sshr => "ashr",
    }
}

fn int_cc(cc: IntCC) -> &'static str {
    match cc {
        IntCC::Equal => "eq",
        IntCC::NotEqual => "ne",
        IntCC::SignedLessThan => "slt",
        IntCC::SignedLessThanOrEqual => "sle",
        IntCC::SignedGreaterThan => "sgt",
        IntCC::SignedGreaterThanOrEqual => "sge",
        IntCC::UnsignedLessThan => "ult",
        IntCC::UnsignedLessThanOrEqual => "ule",
        IntCC::UnsignedGreaterThan => "ugt",
        IntCC::UnsignedGreaterThanOrEqual => "uge",
    }
}

fn float_cc(cc: FloatCC) -> &'static str {
    match cc {
        FloatCC::Equal => "oeq",
        FloatCC::NotEqual => "une",
        FloatCC::LessThan => "olt",
        FloatCC::LessThanOrEqual => "ole",
        FloatCC::GreaterThan => "ogt",
        FloatCC::GreaterThanOrEqual => "oge",
        FloatCC::Unordered => "uno",
        FloatCC::Ordered => "ord",
    }
}

/// Incoming edges of every block: (predecessor label, argument values).
struct Edges {
    incoming: Vec<Vec<(String, Vec<Value>)>>,
    /// Per instruction with successors, the label each successor edge targets.
    labels: std::collections::HashMap<u32, Vec<String>>,
    /// Split edge blocks to emit: (label, target block).
    splits: Vec<(String, Block)>,
}

fn collect_edges(func: &Function, entry: Block) -> Edges {
    let mut edges = Edges {
        incoming: vec![Vec::new(); func.blocks.len()],
        labels: Default::default(),
        splits: Vec::new(),
    };
    // The prologue enters the LIR entry block with the function arguments.
    edges.incoming[entry.index()].push(("prologue".to_owned(), func.blocks[entry.index()].params.clone()));
    for (index, block) in func.blocks.iter().enumerate() {
        let Some(&last) = block.insts.last() else { continue };
        let data = &func.insts[last.index()].data;
        let successors = data.edges();
        let duplicate = successors.len() == 2 && successors[0].block == successors[1].block;
        let mut labels = Vec::with_capacity(successors.len());
        for (slot, edge) in successors.iter().enumerate() {
            let source = format!("b{index}");
            if duplicate {
                let split = format!("b{index}_e{slot}");
                edges.incoming[edge.block.index()].push((split.clone(), edge.args.clone()));
                edges.splits.push((split.clone(), edge.block));
                labels.push(split);
            } else {
                edges.incoming[edge.block.index()].push((source, edge.args.clone()));
                labels.push(format!("b{}", edge.block.0));
            }
        }
        edges.labels.insert(last.0, labels);
    }
    edges
}

fn emit_function(
    out: &mut String,
    func: &Function,
    intrinsics: &mut BTreeSet<&'static str>,
    regions: &mut BTreeSet<u32>,
) {
    let entry = func.entry.unwrap_or(Block(0));
    let params = func.signature.params.iter().enumerate()
        .map(|(index, &param)| format!("{} %p{index}", ty(param)))
        .collect::<Vec<_>>()
        .join(", ");
    let linkage = match func.signature.call_conv {
        CallConv::Host => "",
        CallConv::Tail => "internal ",
    };
    let _ = writeln!(out, "define {linkage}{}{} @{}({params}) #0 {{", call_conv(func.signature.call_conv),
        ret_ty(&func.signature.returns), func.name);

    let mut emitter = Emitter {
        func,
        out: String::new(),
        operands: vec![None; func.value_types.len()],
        next_temp: 0,
        intrinsics,
        regions,
    };
    // Constants are inline literals; record them first, since a phi may name
    // one defined in a block emitted later.
    for node in &func.insts {
        match node.data {
            InstData::Iconst { ty: value_ty, imm } => emitter.operands[node.results[0].index()] = Some(int_literal(value_ty, imm)),
            InstData::F64const { bits } => emitter.operands[node.results[0].index()] = Some(f64_literal(bits)),
            _ => {}
        }
    }
    // Function arguments feed the entry block's parameters through the
    // prologue edge.
    let edges = collect_edges(func, entry);

    emitter.out.push_str("prologue:\n");
    for (index, &var_ty) in func.variables.iter().enumerate() {
        emitter.line(format!("%var{index} = alloca {}", ty(var_ty)));
    }
    for (index, slot) in func.stack_slots.iter().enumerate() {
        emitter.line(format!("%ss{index} = alloca [{} x i8], align {}", slot.size.max(1), 1u32 << slot.align_shift));
    }
    emitter.line(format!("br label %b{}", entry.0));

    for (index, block) in func.blocks.iter().enumerate() {
        let _ = writeln!(emitter.out, "b{index}:");
        let incoming = &edges.incoming[index];
        for (position, &param) in block.params.iter().enumerate() {
            let param_ty = ty(func.value_type(param));
            if incoming.is_empty() {
                // Unreachable block: no predecessor to take a value from.
                emitter.line(format!("%v{} = freeze {param_ty} poison", param.0));
                continue;
            }
            let entries = incoming.iter().map(|(label, args)| {
                let value = if label == "prologue" {
                    format!("%p{position}")
                } else {
                    emitter.op(args[position])
                };
                format!("[ {value}, %{label} ]")
            }).collect::<Vec<_>>().join(", ");
            emitter.line(format!("%v{} = phi {param_ty} {entries}", param.0));
        }
        for &inst in &block.insts {
            let node = &func.insts[inst.index()];
            let labels = edges.labels.get(&inst.0).cloned().unwrap_or_default();
            let edge_label = move |slot: usize| labels[slot].clone();
            let cold = |block: Block| func.blocks[block.index()].cold;
            emitter.inst(&node.data, &node.results, &edge_label, &cold);
        }
    }
    for (label, target) in &edges.splits {
        let _ = writeln!(emitter.out, "{label}:");
        emitter.line(format!("br label %b{}", target.0));
    }
    out.push_str(&emitter.out);
    out.push_str("}\n\n");
}

/// The LLVM module text of a unit of LIR functions. `data_layout` and
/// `triple` describe the host (the LLVM tier's `HostInfo`).
pub fn emit_module(functions: &[&Function], data_layout: &str, triple: &str) -> String {
    let mut body = String::new();
    let mut intrinsics = BTreeSet::new();
    let mut regions = BTreeSet::new();
    for function in functions {
        emit_function(&mut body, function, &mut intrinsics, &mut regions);
    }
    let mut out = String::new();
    let _ = writeln!(out, "target datalayout = \"{data_layout}\"");
    let _ = writeln!(out, "target triple = \"{triple}\"\n");
    out.push_str(&body);
    for name in &intrinsics {
        let declaration = match *name {
            "llvm.minimum.f64" | "llvm.maximum.f64" => format!("declare double @{name}(double, double)"),
            "llvm.fptosi.sat.i32.f64" => format!("declare i32 @{name}(double)"),
            "llvm.fptosi.sat.i64.f64" => format!("declare i64 @{name}(double)"),
            _ => format!("declare double @{name}(double)"),
        };
        let _ = writeln!(out, "{declaration}");
    }
    // Helpers never unwind into generated code (Rust aborts on a panic that
    // would cross an `extern "C"` boundary).
    let _ = writeln!(out, "\nattributes #0 = {{ nounwind }}");
    let _ = writeln!(out, "attributes #1 = {{ nounwind memory(none) }}");
    let _ = writeln!(out, "!{MD_COLD_THEN} = !{{!\"branch_weights\", i32 1, i32 2000000}}");
    let _ = writeln!(out, "!{MD_COLD_ELSE} = !{{!\"branch_weights\", i32 2000000, i32 1}}");
    let _ = writeln!(out, "!{MD_TBAA_ROOT} = !{{!\"napalm lir regions\"}}");
    for region in &regions {
        let type_node = MD_TBAA_BASE + region * 2;
        let _ = writeln!(out, "!{type_node} = !{{!\"region {region}\", !{MD_TBAA_ROOT}, i64 0}}");
        let _ = writeln!(out, "!{} = !{{!{type_node}, !{type_node}, i64 0}}", type_node + 1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::*;

    #[test]
    fn emits_phis_split_edges_allocas_and_tbaa() {
        let mut func = Function::new("f", Signature::new(&[types::I64], &[types::I64], CallConv::Host));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let join = b.create_block();
        let joined = b.append_block_param(join, types::I64);
        let var = b.declare_var(types::I64);
        let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 3));
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        b.def_var(var, x);
        let addr = b.ins().stack_addr(types::I64, slot, 0);
        b.ins().store(MemFlagsData::trusted().with_alias_region(Some(3)), x, addr, 8);
        let zero = b.ins().icmp_imm(IntCC::Equal, x, 0);
        let one = b.ins().iconst(types::I64, 1);
        b.ins().brif(zero, join, &[BlockArg::Value(one)], join, &[BlockArg::Value(x)]);
        b.switch_to_block(join);
        let read = b.use_var(var);
        let sum = b.ins().iadd(joined, read);
        b.ins().return_(&[sum]);
        let text = super::emit_module(&[&func], "e", "x86_64-unknown-unknown");
        assert!(text.contains("phi i64 [ 1, %b0_e0 ], [ %p0, %b0_e1 ]") || text.contains("phi i64 [ 1, %b0_e0 ], [ %v0, %b0_e1 ]"), "{text}");
        assert!(text.contains("%var0 = alloca i64"), "{text}");
        assert!(text.contains("%ss0 = alloca [16 x i8], align 8"), "{text}");
        assert!(text.contains("!tbaa !107"), "{text}");
        assert!(text.contains("b0_e0:\n  br label %b1"), "{text}");
    }
}
