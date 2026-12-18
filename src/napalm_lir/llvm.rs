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
//! - Pointers are `I64` in LIR: memory accesses `inttoptr` the base (a sum
//!   `base + index` becomes an `i8` GEP from the base) and use an `i8` GEP for
//!   the offset (`inbounds` for trusted accesses into an object). Alias
//!   regions become TBAA types nested as their parents; invariant loads carry
//!   `!invariant.load`; the function's alias scopes (`access_scopes`) become
//!   `!alias.scope`/`!noalias`.
//! - `Assume` facts become `llvm.assume` (dereferenceability as an operand
//!   bundle); no-signed-wrap marks become `nsw`; `allow_fp_contract` adds
//!   `contract` to floating-point arithmetic.
//! - Branches into cold blocks carry unlikely branch weights.
//! - `Host` functions use the C convention (callable from Rust); `Tail`
//!   functions are internal `fastcc`.

use super::{
    Block, CallConv, ConvOp, DivOp, FloatBinOp, FloatCC, FloatUnOp, FuncTarget, Function, Inst, InstData, IntBinOp, IntCC,
    MemFlagsData, OverflowOp, Signature, Type, Value, ValueList, types,
};
use compact_str::{CompactString, format_compact};
use crate::napalm_arena::{ScratchBTreeMap as BTreeMap, ScratchVec as Vec, ScratchString as String};
use crate::{scratch_format as format};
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
        return format!("{imm}");
    }
    let shift = 64 - bits;
    format!("{}", (imm << shift) >> shift)
}

fn f64_literal(bits: u64) -> String { format!("0x{bits:016X}") }

const MD_COLD_THEN: u32 = 1;
const MD_COLD_ELSE: u32 = 2;
const MD_TBAA_ROOT: u32 = 3;
/// TBAA metadata of alias region `r` uses ids from here (type node, then tag).
const MD_TBAA_BASE: u32 = 100;
const MD_EMPTY: u32 = 4;
/// Profile metadata (entry counts, then branch weights) uses ids from here.
const MD_PROFILE_BASE: u32 = 900_000;
/// Alias-scope metadata uses ids from here.
const MD_SCOPE_BASE: u32 = 800_000;

struct Emitter<'a> {
    func: &'a Function,
    out: String,
    /// Operand text of each value: `%vN`, or an inline literal for constants.
    operands: Vec<Option<String>>,
    next_temp: u32,
    /// Intrinsics used: name -> declaration.
    intrinsics: &'a mut BTreeMap<String, String>,
    /// Index of this function in the unit (TBAA nodes are per function).
    index: usize,
    tbaa: &'a mut Tbaa,
    /// `branch_weights` metadata ids, by (then, else) counts.
    weights: &'a mut BTreeMap<(u32, u32), u32>,
    /// Entry parameter values of pointer parameters -> parameter index.
    pointer_values: crate::napalm_arena::ScratchMap<Value, usize>,
    /// Each distinct set of regions some calls leave untouched, and its scope.
    call_scopes: Vec<(Vec<u32>, u32)>,
    scopes: &'a mut Scopes,
    /// Metadata id of each of the function's own alias scopes.
    scope_ids: Vec<u32>,
    /// Defining instruction of each value (`None` for block parameters).
    defs: Vec<Option<Inst>>,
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

    /// Declare intrinsic `name` (`declaration` is its full `declare` line).
    fn intrinsic(&mut self, name: &str, declaration: impl FnOnce() -> String) {
        if !self.intrinsics.contains_key(name) {
            self.intrinsics.insert(String::from(name), declaration());
        }
    }

    /// `i1` that is true when the integer `value` is non-zero.
    fn truth(&mut self, value: Value) -> String {
        let temp = self.temp();
        let line = format!("{temp} = icmp ne {}, 0", self.typed(value));
        self.line(line);
        temp
    }

    /// `value` as a pointer: a known pointer parameter, or `inttoptr`.
    fn pointer(&mut self, value: Value) -> String {
        if let Some(&index) = self.pointer_values.get(&value) {
            return format!("%a{index}");
        }
        let pointer = self.temp();
        let line = format!("{pointer} = inttoptr i64 {} to ptr", self.op(value));
        self.line(line);
        pointer
    }

    /// The value points at the start of (or into) an object: a pointer
    /// parameter, a stack slot or a pointer loaded from memory.
    fn object_pointer(&self, value: Value) -> bool {
        if self.pointer_values.contains_key(&value) { return true; }
        let Some(def) = self.defs[value.index()] else { return false };
        matches!(self.func.insts[def.index()].data, InstData::Load { ty: types::I64, .. } | InstData::StackAddr { .. })
    }

    /// `addr` = `base + index` with `base` the operand that is an object
    /// pointer (else the left one).
    fn split_address(&self, addr: Value) -> Option<(Value, Value)> {
        let def = self.defs[addr.index()]?;
        let InstData::IntBin { op: IntBinOp::Iadd, lhs, rhs } = self.func.insts[def.index()].data else { return None };
        if self.func.value_type(addr) != types::I64 { return None; }
        Some(if !self.object_pointer(lhs) && self.object_pointer(rhs) { (rhs, lhs) } else { (lhs, rhs) })
    }

    /// The address `addr + offset`. A sum `base + index` becomes a GEP from
    /// the base, so LLVM's alias analysis sees the pointer arithmetic.
    /// Trusted accesses at a non-negative constant offset from an object
    /// pointer get `inbounds` (the accessed bytes are inside the object).
    fn address(&mut self, addr: Value, offset: i32, trusted: bool) -> String {
        let (pointer, from_object) = if let Some((base, index)) = self.split_address(addr) {
            let base_pointer = self.pointer(base);
            let element = self.temp();
            let line = format!("{element} = getelementptr i8, ptr {base_pointer}, i64 {}", self.op(index));
            self.line(line);
            (element, false)
        } else {
            (self.pointer(addr), self.object_pointer(addr))
        };
        if offset == 0 {
            return pointer;
        }
        let inbounds = if trusted && from_object && offset > 0 { "inbounds " } else { "" };
        let element = self.temp();
        self.line(format!("{element} = getelementptr {inbounds}i8, ptr {pointer}, i64 {offset}"));
        element
    }

    fn mem_suffix(&mut self, inst: Inst, flags: MemFlagsData, access: Type, load: bool) -> String {
        let align = if flags.trusted { access.bytes() } else { 1 };
        let mut suffix = format!(", align {align}");
        let (mut within, disjoint) = match self.func.access_scopes.get(&inst) {
            Some((within, disjoint)) => (
                within.iter().map(|&scope| self.scope_ids[scope as usize]).collect::<Vec<u32>>(),
                disjoint.iter().map(|&scope| self.scope_ids[scope as usize]).collect::<Vec<u32>>(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        if let Some(region) = flags.alias_region {
            let tag = self.tbaa.tag(self.func, self.index, region);
            let _ = write!(suffix, ", !tbaa !{tag}");
            // A read of memory some calls never touch may move across them.
            // Stores keep their order relative to every call.
            if load {
                within.extend(self.call_scopes.iter()
                    .filter(|(regions, _)| regions.iter().any(|&outer| region_within(self.func, region, outer)))
                    .map(|&(_, scope)| scope));
            }
        }
        if !within.is_empty() {
            let _ = write!(suffix, ", !alias.scope !{}", self.scopes.list(within));
        }
        if !disjoint.is_empty() {
            let _ = write!(suffix, ", !noalias !{}", self.scopes.list(disjoint));
        }
        if flags.invariant {
            let _ = write!(suffix, ", !invariant.load !{MD_EMPTY}");
        }
        suffix
    }

    /// `!noalias` of a call that leaves some regions untouched.
    fn call_noalias(&mut self, inst: Inst) -> String {
        let Some(regions) = self.func.call_untouched.get(&inst) else { return String::new() };
        let mut regions = Vec::from(regions.as_slice());
        regions.sort_unstable();
        regions.dedup();
        let Some(&(_, scope)) = self.call_scopes.iter().find(|(set, _)| *set == regions) else { return String::new() };
        format!(", !noalias !{}", self.scopes.list(crate::scratch_vec![scope]))
    }

    /// ` nsw` on an `add`/`sub`/`mul` the front end proved never to wrap.
    fn nsw(&self, op: IntBinOp, results: &[Value]) -> &'static str {
        let arithmetic = matches!(op, IntBinOp::Iadd | IntBinOp::Isub | IntBinOp::Imul);
        if arithmetic && self.func.no_signed_wrap.contains(&results[0]) { " nsw" } else { "" }
    }

    fn label(block: Block) -> String { format!("b{}", block.0) }

    fn result(&self, results: &[Value]) -> String { format!("%v{}", results[0].0) }

    /// Emit `data`. `edge_label` maps a (source block, successor index) edge
    /// to the label the branch must target (a split edge block or the block).
    fn inst(&mut self, inst: Inst, data: &InstData, results: &[Value], edge_label: &dyn Fn(usize) -> CompactString, cold: &dyn Fn(Block) -> bool) {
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
                let nsw = self.nsw(*op, results);
                let line = format!("{} = {name}{nsw} {}, {rhs_op}", self.result(results), self.typed(*lhs));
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
                let nsw = self.nsw(*op, results);
                let line = format!("{} = {name}{nsw} {}, {}", self.result(results), self.typed(*lhs), int_literal(value_ty, imm));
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
                        // `contract` (opt-in) allows fused multiply-add; unlike
                        // `fast` it keeps NaN, infinity and signed-zero rules.
                        let contract = if self.func.allow_fp_contract && *op != FloatBinOp::Fdiv { " contract" } else { "" };
                        format!("{} = {name}{contract} double {}, {}", self.result(results), self.op(*lhs), self.op(*rhs))
                    }
                    // Cranelift's fmin/fmax propagate NaN and order -0 < +0.
                    FloatBinOp::Fmin | FloatBinOp::Fmax | FloatBinOp::Fcopysign => {
                        let name = match op {
                            FloatBinOp::Fmin => "llvm.minimum.f64",
                            FloatBinOp::Fmax => "llvm.maximum.f64",
                            _ => "llvm.copysign.f64",
                        };
                        self.intrinsic(name, || format!("declare double @{name}(double, double)"));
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
                    self.intrinsic(name, || format!("declare double @{name}(double)"));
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
                        let target_ty = ty(*target);
                        let name = format!("llvm.fptosi.sat.{target_ty}.f64");
                        self.intrinsic(&name, || format!("declare {target_ty} @{name}(double)"));
                        format!("{} = call {target_ty} @{name}(double {})", self.result(results), self.op(*arg))
                    }
                    _ => {
                        let name = match op {
                            ConvOp::Uextend => "zext",
                            ConvOp::Sextend => "sext",
                            ConvOp::Ireduce => "trunc",
                            ConvOp::Bitcast => "bitcast",
                            ConvOp::FcvtFromSint => "sitofp",
                            ConvOp::FcvtFromUint => "uitofp",
                            ConvOp::FcvtToSint => "fptosi",
                            ConvOp::FcvtToUint => "fptoui",
                            ConvOp::FcvtToSintSat => unreachable!(),
                        };
                        format!("{} = {name} {} {} to {}", self.result(results), ty(from), self.op(*arg), ty(*target))
                    }
                };
                self.line(line);
            }
            InstData::IntOverflow { op, lhs, rhs } => {
                let value_ty = ty(self.func.value_type(*lhs));
                let base = match op { OverflowOp::Sadd => "sadd", OverflowOp::Ssub => "ssub", OverflowOp::Smul => "smul" };
                let name = format!("llvm.{base}.with.overflow.{value_ty}");
                self.intrinsic(&name, || format!("declare {{{value_ty}, i1}} @{name}({value_ty}, {value_ty})"));
                let pair = self.temp();
                let line = format!("{pair} = call {{{value_ty}, i1}} @{name}({}, {})", self.typed(*lhs), self.typed(*rhs));
                self.line(line);
                self.line(format!("%v{} = extractvalue {{{value_ty}, i1}} {pair}, 0", results[0].0));
                let flag = self.temp();
                self.line(format!("{flag} = extractvalue {{{value_ty}, i1}} {pair}, 1"));
                self.line(format!("%v{} = zext i1 {flag} to i8", results[1].0));
            }
            InstData::IntDiv { op, lhs, rhs } => {
                let name = match op { DivOp::Sdiv => "sdiv", DivOp::Udiv => "udiv", DivOp::Srem => "srem", DivOp::Urem => "urem" };
                let line = format!("{} = {name} {}, {}", self.result(results), self.typed(*lhs), self.op(*rhs));
                self.line(line);
            }
            InstData::Load { ty: access, flags, addr, offset } => {
                let pointer = self.address(*addr, *offset, flags.trusted);
                let suffix = self.mem_suffix(inst, *flags, *access, true);
                let line = format!("{} = load {}, ptr {pointer}{suffix}", self.result(results), ty(*access));
                self.line(line);
            }
            InstData::Store { flags, value, addr, offset } => {
                let pointer = self.address(*addr, *offset, flags.trusted);
                let access = self.func.value_type(*value);
                let suffix = self.mem_suffix(inst, *flags, access, false);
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
                let returns = ret_ty(&ext.signature.returns);
                let callee = match &ext.target {
                    FuncTarget::Address(address) => format!("inttoptr (i64 {address} to ptr)"),
                    FuncTarget::Local(name) => format!("@{name}"),
                    FuncTarget::Symbol(_) => {
                        // A declaration carries what a call site cannot
                        // (`speculatable`).
                        let params = ext.signature.params.iter().map(|&param| ty(param)).collect::<Vec<_>>().join(", ");
                        let attributes = if ext.pure { " #4" } else { " #3" };
                        let declaration = format!("declare {}{returns} @{}({params}){attributes}", call_conv(ext.signature.call_conv), ext.name);
                        self.intrinsic(&ext.name, || declaration);
                        format!("@{}", ext.name)
                    }
                };
                let arguments = args.iter().map(|&arg| self.typed(arg)).collect::<Vec<_>>().join(", ");
                let prefix = if results.is_empty() { String::new() } else { format!("{} = ", self.result(results)) };
                // Host helpers never unwind (Rust aborts on a panic crossing
                // `extern "C"`); pure ones also always return and never
                // synchronize or free.
                let attributes = if ext.pure { " #1" } else { " #3" };
                let noalias = self.call_noalias(inst);
                let line = format!("{prefix}call {}{returns} {callee}({arguments}){attributes}{noalias}",
                    call_conv(ext.signature.call_conv));
                self.line(line);
            }
            InstData::CallIndirect { sig, callee, args } => {
                let signature: &Signature = &self.func.signatures[sig.index()];
                let (conv, returns) = (call_conv(signature.call_conv), ret_ty(&signature.returns));
                let pointer = self.temp();
                let line = format!("{pointer} = inttoptr i64 {} to ptr", self.op(*callee));
                self.line(line);
                let arguments = args.iter().map(|&arg| self.typed(arg)).collect::<Vec<_>>().join(", ");
                let prefix = if results.is_empty() { String::new() } else { format!("{} = ", self.result(results)) };
                let noalias = self.call_noalias(inst);
                self.line(format!("{prefix}call {conv}{returns} {pointer}({arguments}) #3{noalias}"));
            }
            InstData::Assume { condition } => {
                let bit = self.truth(*condition);
                self.intrinsic("llvm.assume", || String::from("declare void @llvm.assume(i1 noundef)"));
                self.line(format!("call void @llvm.assume(i1 {bit})"));
            }
            InstData::AssumeDereferenceable { addr, bytes, align } => {
                let pointer = self.pointer(*addr);
                self.intrinsic("llvm.assume", || String::from("declare void @llvm.assume(i1 noundef)"));
                self.line(format!(
                    "call void @llvm.assume(i1 true) [ \"dereferenceable\"(ptr {pointer}, i64 {bytes}), \"align\"(ptr {pointer}, i64 {align}) ]"
                ));
            }
            InstData::UseVar { var } => {
                let line = format!("{} = load {}, ptr %var{}",self.result(results), ty(self.func.variables[var.index()]), var.0);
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
                let weights = if let Some(&counts) = self.func.branch_weights.get(&inst) {
                    let next = MD_PROFILE_BASE + 1 + self.weights.len() as u32;
                    format!(", !prof !{}", *self.weights.entry(counts).or_insert(next))
                } else {
                    match (cold(then.block), cold(otherwise.block)) {
                        (true, false) => format!(", !prof !{MD_COLD_THEN}"),
                        (false, true) => format!(", !prof !{MD_COLD_ELSE}"),
                        _ => String::new(),
                    }
                };
                let (then_label, else_label) = (edge_label(0), edge_label(1));
                self.line(format!("br i1 {bit}, label %{then_label}, label %{else_label}{weights}"));
            }
            InstData::Return { values } => {
                let line = match values.as_slice() {
                    [] => String::from("ret void"),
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
    incoming: Vec<Vec<(CompactString, ValueList)>>,
    /// Per instruction with successors, the label each successor edge targets.
    labels: crate::napalm_arena::ScratchMap<u32, smallvec::SmallVec<[CompactString; 2]>>,
    /// Split edge blocks to emit: (label, target block).
    splits: Vec<(CompactString, Block)>,
}

fn collect_edges(func: &Function, entry: Block) -> Edges {
    let mut edges = Edges {
        incoming: crate::scratch_vec![Vec::new(); func.blocks.len()],
        labels: Default::default(),
        splits: Vec::new(),
    };
    // The prologue enters the LIR entry block with the function arguments.
    edges.incoming[entry.index()].push((CompactString::const_new("prologue"), func.blocks[entry.index()].params.clone()));
    for (index, block) in func.blocks.iter().enumerate() {
        let Some(&last) = block.insts.last() else { continue };
        let data = &func.insts[last.index()].data;
        let successors = data.edges();
        let duplicate = successors.len() == 2 && successors[0].block == successors[1].block;
        let mut labels = smallvec::SmallVec::new();
        for (slot, edge) in successors.iter().enumerate() {
            let source = format_compact!("b{index}");
            if duplicate {
                let split = format_compact!("b{index}_e{slot}");
                edges.incoming[edge.block.index()].push((split.clone(), edge.args.clone()));
                edges.splits.push((split.clone(), edge.block));
                labels.push(split);
            } else {
                edges.incoming[edge.block.index()].push((source, edge.args.clone()));
                labels.push(format_compact!("b{}", edge.block.0));
            }
        }
        edges.labels.insert(last.0, labels);
    }
    edges
}

fn emit_function(
    out: &mut String,
    func: &Function,
    intrinsics: &mut BTreeMap<String, String>,
    index: usize,
    tbaa: &mut Tbaa,
    weights: &mut BTreeMap<(u32, u32), u32>,
    scopes: &mut Scopes,
) {
    let entry = func.entry.unwrap_or(Block(0));
    // Known pointer parameters arrive as `ptr` with their facts; the body
    // uses their address (`%pN`), and accesses straight through them keep
    // the pointer (`%aN`), so LLVM can rely on dereferenceability.
    let pointer = |index: usize| func.pointer_params.iter().find(|param| param.index == index);
    let params = func.signature.params.iter().enumerate()
        .map(|(index, &param)| match pointer(index) {
            Some(info) => format!("ptr noundef nonnull align {} dereferenceable({}) %a{index}", info.align, info.dereferenceable),
            None => format!("{} %p{index}", ty(param)),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let linkage = match func.signature.call_conv {
        CallConv::Host => "",
        CallConv::Tail => "internal ",
    };
    // Profile entry count (function_entry_count metadata, one per function).
    let entry_prof = func.entry_count.map_or(String::new(), |_| format!(" !prof !{}", MD_PROFILE_BASE - 1 - index as u32));
    let attributes = if func.hot { "#2" } else { "#0" };
    let _ = writeln!(out, "define {linkage}{}{} @{}({params}) {attributes}{entry_prof} {{", call_conv(func.signature.call_conv),
        ret_ty(&func.signature.returns), func.name);

    // The entry block's parameter values of pointer parameters, when the
    // prologue is its only way in.
    let entry_only = func.blocks.iter().filter_map(|block| block.insts.last())
        .all(|last| func.insts[last.index()].data.edges().iter().all(|edge| edge.block != entry));
    let pointer_values = func.pointer_params.iter()
        .filter(|_| entry_only)
        .filter_map(|param| func.blocks[entry.index()].params.get(param.index).map(|&value| (value, param.index)))
        .collect();
    let mut emitter = Emitter {
        func,
        out: String::new(),
        operands: crate::scratch_vec![None; func.value_types.len()],
        next_temp: 0,
        intrinsics,
        index,
        tbaa,
        weights,
        pointer_values,
        call_scopes: Vec::new(),
        scopes,
        scope_ids: Vec::new(),
        defs: crate::scratch_vec![None; func.value_types.len()],
    };
    for block in &func.blocks {
        for &inst in &block.insts {
            for &result in &func.insts[inst.index()].results {
                emitter.defs[result.index()] = Some(inst);
            }
        }
    }
    let domains: Vec<u32> = (0..func.alias_scope_domains).map(|_| emitter.scopes.domain("napalm lir proof domain")).collect();
    emitter.scope_ids = func.alias_scopes.iter()
        .map(|&domain| emitter.scopes.scope(domains[domain as usize], "napalm lir proof scope"))
        .collect();
    let mut sets: Vec<Vec<u32>> = func.call_untouched.values().map(|regions| {
        let mut regions = Vec::from(regions.as_slice());
        regions.sort_unstable();
        regions.dedup();
        regions
    }).collect();
    sets.sort();
    sets.dedup();
    if !sets.is_empty() {
        let domain = emitter.scopes.domain("napalm lir call domain");
        emitter.call_scopes = sets.into_iter().map(|set| (set, emitter.scopes.scope(domain, "untouched by calls"))).collect();
    }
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
    for param in &func.pointer_params {
        emitter.line(format!("%p{0} = ptrtoint ptr %a{0} to i64", param.index));
    }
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
            emitter.inst(inst, &node.data, &node.results, &edge_label, &cold);
        }
    }
    for (label, target) in &edges.splits {
        let _ = writeln!(emitter.out, "{label}:");
        emitter.line(format!("br label %b{}", target.0));
    }
    out.push_str(&emitter.out);
    out.push_str("}\n\n");
}

/// The host a unit is compiled for (the LLVM tier's `HostInfo`); an empty
/// `cpu` leaves the target attributes out.
pub struct LlvmTarget<'a> {
    pub data_layout: &'a str,
    pub triple: &'a str,
    pub cpu: &'a str,
    pub features: &'a str,
}

/// The LLVM module text of a unit of LIR functions.
pub fn emit_module(functions: &[&Function], target: &LlvmTarget<'_>) -> std::string::String {
    let _scratch = crate::napalm_arena::StageArena::enter("lir-llvm");
    emit_module_scratch(functions, target).into_string()
}

/// Keep generated text in the caller's LLVM compilation arena until LLVM has
/// parsed it. The owned facade above is for dumps and callers retaining the text.
pub(crate) fn emit_module_scratch(functions: &[&Function], target: &LlvmTarget<'_>) -> String {
    let mut body = String::new();
    let mut intrinsics = BTreeMap::new();
    let mut tbaa = Tbaa::default();
    let mut weights = BTreeMap::new();
    let mut scopes = Scopes::default();
    for (index, function) in functions.iter().enumerate() {
        emit_function(&mut body, function, &mut intrinsics, index, &mut tbaa, &mut weights, &mut scopes);
    }
    let mut out = String::new();
    let _ = writeln!(out, "target datalayout = \"{}\"", target.data_layout);
    let _ = writeln!(out, "target triple = \"{}\"\n", target.triple);
    out.push_str(&body);
    for declaration in intrinsics.values() {
        let _ = writeln!(out, "{declaration}");
    }
    // Helpers never unwind into generated code (Rust aborts on a panic that
    // would cross an `extern "C"` boundary).
    let escape = |text: &str| text.replace('\\', "\\5C").replace('"', "\\22");
    let machine = if target.cpu.is_empty() { String::new() } else {
        format!(" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\"", escape(target.cpu), escape(target.features))
    };
    let _ = writeln!(out, "\nattributes #0 = {{ nounwind{machine} }}");
    let _ = writeln!(out, "attributes #1 = {{ nounwind willreturn nofree nosync memory(none) }}");
    let _ = writeln!(out, "attributes #2 = {{ nounwind hot \"frame-pointer\"=\"none\"{machine} }}");
    let _ = writeln!(out, "attributes #3 = {{ nounwind }}");
    let _ = writeln!(out, "attributes #4 = {{ nounwind willreturn nofree nosync speculatable memory(none) }}");
    let _ = writeln!(out, "!{MD_COLD_THEN} = !{{!\"branch_weights\", i32 1, i32 2000000}}");
    let _ = writeln!(out, "!{MD_COLD_ELSE} = !{{!\"branch_weights\", i32 2000000, i32 1}}");
    let _ = writeln!(out, "!{MD_TBAA_ROOT} = !{{!\"napalm lir regions\"}}");
    let _ = writeln!(out, "!{MD_EMPTY} = !{{}}");
    scopes.write(&mut out);
    for (index, function) in functions.iter().enumerate() {
        if let Some(count) = function.entry_count {
            let _ = writeln!(out, "!{} = !{{!\"function_entry_count\", i64 {count}}}", MD_PROFILE_BASE - 1 - index as u32);
        }
    }
    for (&(then_count, else_count), id) in &weights {
        let _ = writeln!(out, "!{id} = !{{!\"branch_weights\", i32 {then_count}, i32 {else_count}}}");
    }
    // A profiled unit gets an InstrProf ProfileSummary, so LLVM's
    // ProfileSummaryInfo classifies hot loop bodies and cold exits (block
    // placement, size/speed trade-offs, unrolling and vectorizer costs).
    let entries: Vec<u64> = functions.iter().filter_map(|function| function.entry_count).collect();
    if !entries.is_empty() {
        let counts: Vec<u64> = entries.iter().copied()
            .chain(weights.keys().flat_map(|&(then_count, else_count)| [u64::from(then_count), u64::from(else_count)]))
            .collect();
        let max_count = counts.iter().copied().max().unwrap_or(1).max(1);
        let total: u64 = counts.iter().fold(0u64, |sum, &count| sum.saturating_add(count));
        let max_function = entries.iter().copied().max().unwrap_or(1);
        let (hot_min, cold_min) = ((max_count / 100).max(1), (max_count / 100_000).max(1));
        let s = MD_PROFILE_BASE + 500_000;
        let _ = writeln!(out, "!llvm.module.flags = !{{!{s}}}");
        let _ = writeln!(out, "!{s} = !{{i32 1, !\"ProfileSummary\", !{}}}", s + 1);
        let _ = writeln!(out, "!{} = !{{!{}, !{}, !{}, !{}, !{}, !{}, !{}, !{}, !{}, !{}}}",
            s + 1, s + 2, s + 3, s + 4, s + 5, s + 6, s + 7, s + 8, s + 9, s + 10, s + 11);
        let _ = writeln!(out, "!{} = !{{!\"ProfileFormat\", !\"InstrProf\"}}", s + 2);
        let _ = writeln!(out, "!{} = !{{!\"TotalCount\", i64 {total}}}", s + 3);
        let _ = writeln!(out, "!{} = !{{!\"MaxCount\", i64 {max_count}}}", s + 4);
        let _ = writeln!(out, "!{} = !{{!\"MaxInternalCount\", i64 {max_count}}}", s + 5);
        let _ = writeln!(out, "!{} = !{{!\"MaxFunctionCount\", i64 {max_function}}}", s + 6);
        let _ = writeln!(out, "!{} = !{{!\"NumCounts\", i64 {}}}", s + 7, counts.len());
        let _ = writeln!(out, "!{} = !{{!\"NumFunctions\", i64 {}}}", s + 8, entries.len());
        let _ = writeln!(out, "!{} = !{{!\"IsPartialProfile\", i64 0}}", s + 9);
        let _ = writeln!(out, "!{} = !{{!\"PartialProfileRatio\", double 0.000000e+00}}", s + 10);
        let _ = writeln!(out, "!{} = !{{!\"DetailedSummary\", !{}}}", s + 11, s + 12);
        let _ = writeln!(out, "!{} = !{{!{}, !{}, !{}}}", s + 12, s + 13, s + 14, s + 15);
        let _ = writeln!(out, "!{} = !{{i32 10000, i64 {max_count}, i32 1}}", s + 13);
        let at_least = |min: u64| counts.iter().filter(|&&count| count >= min).count();
        let _ = writeln!(out, "!{} = !{{i32 990000, i64 {hot_min}, i32 {}}}", s + 14, at_least(hot_min));
        let _ = writeln!(out, "!{} = !{{i32 999999, i64 {cold_min}, i32 {}}}", s + 15, at_least(cold_min));
    }
    for (&(function, region), &(tag, parent)) in &tbaa.nodes {
        let type_node = tag - 1;
        let parent_node = parent.map_or(MD_TBAA_ROOT, |parent| tbaa.nodes[&(function, parent)].0 - 1);
        let _ = writeln!(out, "!{type_node} = !{{!\"f{function} region {region}\", !{parent_node}, i64 0}}");
        let _ = writeln!(out, "!{tag} = !{{!{type_node}, !{type_node}, i64 0}}");
    }
    out
}

/// `region` is `outer` or one of its descendants.
fn region_within(func: &Function, mut region: u32, outer: u32) -> bool {
    loop {
        if region == outer { return true; }
        match func.alias_parent(region) {
            Some(parent) => region = parent,
            None => return false,
        }
    }
}

/// Alias-scope metadata of a unit: per function a domain, a scope per set
/// of regions some calls leave untouched (the calls get `!noalias`, reads of
/// those regions `!alias.scope`), and scope lists.
struct Scopes {
    next: u32,
    domains: Vec<(u32, &'static str)>,
    scopes: Vec<(u32, u32, &'static str)>,
    lists: BTreeMap<Vec<u32>, u32>,
}

impl Default for Scopes {
    fn default() -> Self { Self { next: MD_SCOPE_BASE, domains: Vec::new(), scopes: Vec::new(), lists: BTreeMap::new() } }
}

impl Scopes {
    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    fn domain(&mut self, name: &'static str) -> u32 {
        let id = self.fresh();
        self.domains.push((id, name));
        id
    }

    fn scope(&mut self, domain: u32, name: &'static str) -> u32 {
        let id = self.fresh();
        self.scopes.push((id, domain, name));
        id
    }

    fn list(&mut self, mut scopes: Vec<u32>) -> u32 {
        scopes.sort_unstable();
        scopes.dedup();
        if let Some(&id) = self.lists.get(&scopes) { return id; }
        let id = self.fresh();
        self.lists.insert(scopes, id);
        id
    }

    fn write(&self, out: &mut String) {
        for (domain, name) in &self.domains {
            let _ = writeln!(out, "!{domain} = distinct !{{!{domain}, !\"{name}\"}}");
        }
        for (scope, domain, name) in &self.scopes {
            let _ = writeln!(out, "!{scope} = distinct !{{!{scope}, !{domain}, !\"{name}\"}}");
        }
        for (scopes, id) in &self.lists {
            let members = scopes.iter().map(|scope| format!("!{scope}")).collect::<Vec<_>>().join(", ");
            let _ = writeln!(out, "!{id} = !{{{members}}}");
        }
    }
}

/// TBAA nodes of a unit: every (function, alias region) used, with its
/// ancestors, gets a type node (id `tag - 1`) under its parent's.
#[derive(Default)]
struct Tbaa {
    /// (function index, region) -> (access tag id, parent region).
    nodes: BTreeMap<(usize, u32), (u32, Option<u32>)>,
    next: u32,
}

impl Tbaa {
    fn tag(&mut self, func: &Function, function: usize, region: u32) -> u32 {
        if let Some(&(tag, _)) = self.nodes.get(&(function, region)) {
            return tag;
        }
        let parent = func.alias_parent(region);
        if let Some(parent) = parent { self.tag(func, function, parent); }
        let tag = MD_TBAA_BASE + self.next * 2 + 1;
        self.next += 1;
        self.nodes.insert((function, region), (tag, parent));
        tag
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;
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
        let text = super::emit_module(&[&func], &super::LlvmTarget { data_layout: "e", triple: "x86_64-unknown-unknown", cpu: "", features: "" });
        assert!(text.contains("phi i64 [ 1, %b0_e0 ], [ %p0, %b0_e1 ]") || text.contains("phi i64 [ 1, %b0_e0 ], [ %v0, %b0_e1 ]"), "{text}");
        assert!(text.contains("%var0 = alloca i64"), "{text}");
        assert!(text.contains("%ss0 = alloca [16 x i8], align 8"), "{text}");
        assert!(text.contains("!tbaa !101"), "{text}");
        assert!(text.contains("b0_e0:\n  br label %b1"), "{text}");
    }

    #[test]
    fn emits_overflow_arithmetic_division_and_indirect_calls() {
        let mut func = Function::new("f", Signature::new(&[types::I32, types::I32, types::I64], &[types::I32], CallConv::Host));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let params = b.block_params(entry).to_vec();
        let (sum, overflow) = b.ins().sadd_overflow(params[0], params[1]);
        let quotient = b.ins().sdiv(sum, params[1]);
        let sig = b.import_signature(Signature::new(&[types::I32], &[types::I32], CallConv::Host));
        let call = b.ins().call_indirect(sig, params[2], &[quotient]);
        let returned = b.inst_results(call)[0];
        let flag = b.ins().uextend(types::I32, overflow);
        let total = b.ins().iadd(returned, flag);
        b.ins().return_(&[total]);
        func.verify().unwrap();
        let text = super::emit_module(&[&func], &super::LlvmTarget { data_layout: "e", triple: "x86_64-unknown-unknown", cpu: "", features: "" });
        assert!(text.contains("call {i32, i1} @llvm.sadd.with.overflow.i32(i32 %v0, i32 %v1)"), "{text}");
        assert!(text.contains("declare {i32, i1} @llvm.sadd.with.overflow.i32(i32, i32)"), "{text}");
        assert!(text.contains(&format!("%v{} = sdiv i32 %v{}, %v1", quotient.0, sum.0)), "{text}");
        assert!(text.contains("= inttoptr i64 %v2 to ptr"), "{text}");
        assert!(text.contains(&format!("%v{} = call i32 %t", returned.0)), "{text}");
    }

    /// Pure helpers resolved by name are declared `speculatable`; every call
    /// is `nounwind`, pure calls also `willreturn nofree nosync memory(none)`.
    #[test]
    fn helper_calls_carry_their_effects() {
        let mut func = Function::new("f", Signature::new(&[types::F64, types::I64], &[types::F64], CallConv::Host));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let params = b.block_params(entry).to_vec();
        let math = Signature::new(&[types::F64], &[types::F64], CallConv::Host);
        let sin = b.import_function(super::super::ExtFuncData {
            name: "napalm_jit_sin".into(), signature: math.clone(), target: FuncTarget::Symbol(0x1000), pure: true,
        });
        let effect = b.import_function(super::super::ExtFuncData {
            name: "effect".into(), signature: math, target: FuncTarget::Address(0x2000), pure: false,
        });
        let call = b.ins().call(sin, &[params[0]]);
        let sine = b.inst_results(call)[0];
        let call = b.ins().call(effect, &[sine]);
        let result = b.inst_results(call)[0];
        b.ins().return_(&[result]);
        func.verify().unwrap();
        let text = super::emit_module(&[&func], &super::LlvmTarget { data_layout: "e", triple: "x86_64-unknown-unknown", cpu: "", features: "" });
        assert!(text.contains("declare double @napalm_jit_sin(double) #4"), "{text}");
        assert!(text.contains("call double @napalm_jit_sin(double %v0) #1"), "{text}");
        assert!(text.contains("call double inttoptr (i64 8192 to ptr)") && text.contains(") #3"), "{text}");
        assert!(text.contains("attributes #4 = { nounwind willreturn nofree nosync speculatable memory(none) }"), "{text}");
    }
}
