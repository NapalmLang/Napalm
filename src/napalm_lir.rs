//! Napalm LIR: the low-level SSA IR shared by the JIT tiers.
//!
//! Every Napalm JIT front end (whole-function v2, traces) lowers its own
//! language-level IR to LIR, and every native backend consumes LIR:
//!
//! ```text
//!   WF IR    --\                 /--> Cranelift (napalm_lir/cranelift.rs)
//!               >-- LIR (here) --<
//!   Trace IR --/                 \--> LLVM      (napalm_lir/llvm.rs)
//! ```
//!
//! LIR deliberately sits at Cranelift's level: blocks with typed parameters,
//! integer/float/memory instructions, calls to symbolic external functions,
//! stack slots and Cranelift-style variables (`declare_var`/`def_var`/
//! `use_var`). Its builder mirrors Cranelift's `FunctionBuilder` API (same
//! method names and argument order), so a Cranelift lowering ports to LIR by
//! switching imports. Language-level optimizations stay in the front-end
//! IRs; machine-level ones that every backend benefits from (constant and
//! range propagation, memory forwarding, dead stores, loop code motion...)
//! run on LIR itself (`optimizing`, with the analyses in `optimizer`) before
//! Cranelift's egraph or LLVM's pipeline see it.
//!
//! Semantics follow Cranelift's: integer comparisons produce an `I8` 0/1,
//! `brif`/`select` test an integer for non-zero, `F64` comparisons are IEEE
//! (`NotEqual` is unordered-or-not-equal), and memory accesses are explicit
//! `base + offset` with `MemFlagsData`.

use std::fmt;

/// An inline-first list of values: operands, results, edge arguments and
/// block parameters rarely exceed four, so most need no heap allocation.
pub type ValueList = smallvec::SmallVec<[Value; 4]>;

// Every instruction, edge and block embeds value lists: one that outgrew a
// Vec (smallvec without its `union` feature) bloats all LIR memory.
const _: () = assert!(std::mem::size_of::<ValueList>() == std::mem::size_of::<Vec<Value>>());

/// An inline-first list of values: operands, results, edge arguments and
/// block parameters rarely exceed four, so most need no heap allocation. type ValueList = smallvec::SmallVec<[Value; 4]>; use smallvec::smallvec as value_list;

pub mod cranelift;
pub mod llvm;
/// CFG/dominator analyses and verified pass scheduling.
#[path = "napalm_lir_optimizer.rs"]
pub mod optimizer;
/// Optimization passes over finished LIR (`optimizing::optimize`).
#[path = "napalm_lir_optimizing.rs"]
pub mod optimizing;

// ============================================================================
// Types and entities
// ============================================================================

/// A value type. Pointers are `I64` (64-bit hosts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Type(u8);

pub mod types {
    use super::Type;
    pub const I8: Type = Type(0);
    pub const I16: Type = Type(1);
    pub const I32: Type = Type(2);
    pub const I64: Type = Type(3);
    pub const F64: Type = Type(4);
}

impl Type {
    pub fn bits(self) -> u32 {
        match self.0 {
            0 => 8,
            1 => 16,
            2 => 32,
            _ => 64,
        }
    }
    pub fn bytes(self) -> u32 { self.bits() / 8 }
    pub fn is_float(self) -> bool { self == types::F64 }
    pub fn is_int(self) -> bool { !self.is_float() }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self.0 {
            0 => "i8",
            1 => "i16",
            2 => "i32",
            3 => "i64",
            _ => "f64",
        })
    }
}

macro_rules! entity {
    ($name:ident, $prefix:literal) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);
        impl $name {
            #[inline]
            pub fn index(self) -> usize { self.0 as usize }
            #[inline]
            pub fn as_u32(self) -> u32 { self.0 }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, concat!($prefix, "{}"), self.0) }
        }
    };
}

entity!(Value, "v");
entity!(Block, "block");
entity!(Inst, "inst");
entity!(Variable, "var");
entity!(StackSlot, "ss");
entity!(FuncRef, "fn");
entity!(SigRef, "sig");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntCC {
    Equal,
    NotEqual,
    SignedLessThan,
    SignedLessThanOrEqual,
    SignedGreaterThan,
    SignedGreaterThanOrEqual,
    UnsignedLessThan,
    UnsignedLessThanOrEqual,
    UnsignedGreaterThan,
    UnsignedGreaterThanOrEqual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatCC {
    Equal,
    /// Unordered or not equal (IEEE `!=`).
    NotEqual,
    LessThan,
    LessThanOrEqual,
    GreaterThan,
    GreaterThanOrEqual,
    Unordered,
    Ordered,
}

/// Memory access flags. `trusted` accesses are naturally aligned and never
/// trap. An alias region (`with_alias_region`) promises that the address is
/// only ever accessed with that region, one of its ancestors (see
/// `Function::alias_parents`) or untagged accesses (which alias everything):
/// backends may treat regions where neither contains the other as disjoint.
/// An `invariant` load reads memory that never changes while the function
/// runs. A `writable` access is to memory that may be read and written
/// wherever its address value is available, and that nothing observes while
/// the function runs except the calls it makes (a fixed VM slot of the single
/// mutator thread): optimizers may move its loads and stores, and store back
/// a value it holds, anywhere between those calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct MemFlagsData {
    pub trusted: bool,
    pub alias_region: Option<u32>,
    pub invariant: bool,
    pub writable: bool,
}

impl MemFlagsData {
    pub fn new() -> Self { Self::default() }
    pub fn trusted() -> Self { Self { trusted: true, ..Self::default() } }
    pub fn with_alias_region(mut self, region: Option<u32>) -> Self {
        self.alias_region = region;
        self
    }
    pub fn with_invariant(mut self, invariant: bool) -> Self {
        self.invariant = invariant;
        self
    }
    pub fn with_writable(mut self, writable: bool) -> Self {
        self.writable = writable;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackSlotKind {
    ExplicitSlot,
}

/// A stack allocation of `size` bytes aligned to `1 << align_shift`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackSlotData {
    pub kind: StackSlotKind,
    pub size: u32,
    pub align_shift: u8,
}

impl StackSlotData {
    pub fn new(kind: StackSlotKind, size: u32, align_shift: u8) -> Self { Self { kind, size, align_shift } }
}

/// Calling conventions LIR functions use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallConv {
    /// The host's C ABI (helpers, entry trampolines).
    Host,
    /// Internal convention between generated functions (Cranelift `tail`,
    /// LLVM `fastcc`): never called from Rust.
    Tail,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Signature {
    pub params: Vec<Type>,
    pub returns: Vec<Type>,
    pub call_conv: CallConv,
}

impl Signature {
    pub fn new(params: &[Type], returns: &[Type], call_conv: CallConv) -> Self {
        Self { params: params.to_vec(), returns: returns.to_vec(), call_conv }
    }
}

/// Parameter `index` is a non-null pointer aligned to `align` bytes whose
/// first `dereferenceable` bytes can always be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerParam {
    pub index: usize,
    pub align: u32,
    pub dereferenceable: u32,
}

/// What a `FuncRef` calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuncTarget {
    /// A host function at a fixed address (runtime helper).
    Address(usize),
    /// A host function at a fixed address that the LLVM tier also resolves
    /// by the function's `name` (registered with `LLVMAddSymbol`): LLVM sees
    /// a declaration, so function attributes (`speculatable`) apply.
    Symbol(usize),
    /// Another function of the same compilation unit, by name.
    Local(String),
}

/// An external function referenced by a LIR function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtFuncData {
    /// Symbol name (diagnostics, and the import name for Cranelift).
    pub name: compact_str::CompactString,
    pub signature: Signature,
    pub target: FuncTarget,
    /// Reads no memory the caller can observe, has no side effects, is
    /// defined for every argument and always returns (backends may CSE,
    /// hoist or speculate calls to it). Pure math helpers.
    pub pure: bool,
}

/// One argument of a branch edge (Cranelift's `BlockArg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockArg {
    Value(Value),
}

impl From<Value> for BlockArg {
    fn from(value: Value) -> Self { BlockArg::Value(value) }
}

impl BlockArg {
    pub fn value(self) -> Value {
        match self {
            BlockArg::Value(value) => value,
        }
    }
}

// ============================================================================
// Instructions
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntBinOp {
    Iadd,
    Isub,
    Imul,
    Band,
    Bor,
    Bxor,
    Ishl,
    Ushr,
    Sshr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatBinOp {
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fmin,
    Fmax,
    /// The magnitude of `lhs` with the sign of `rhs`.
    Fcopysign,
}

/// Signed arithmetic that also reports overflow: results `(value, I8 flag)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OverflowOp {
    Sadd,
    Ssub,
    Smul,
}

/// Integer division and remainder. A zero divisor (and `MIN / -1` for the
/// signed forms) is undefined behavior: front ends guard it first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DivOp {
    Sdiv,
    Udiv,
    Srem,
    Urem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatUnOp {
    Fneg,
    Fabs,
    Floor,
    Ceil,
    Trunc,
    Nearest,
    Sqrt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConvOp {
    /// Zero-extend an integer to a wider type.
    Uextend,
    /// Sign-extend an integer to a wider type.
    Sextend,
    /// Truncate an integer to a narrower type.
    Ireduce,
    /// Reinterpret the bits (I64 <-> F64).
    Bitcast,
    /// Signed integer to F64.
    FcvtFromSint,
    /// Unsigned integer to F64.
    FcvtFromUint,
    /// F64 to signed integer, saturating (NaN becomes 0).
    FcvtToSintSat,
    /// F64 to signed integer; undefined for NaN or out-of-range values
    /// (front ends range-check first).
    FcvtToSint,
    /// F64 to unsigned integer; undefined for NaN or out-of-range values.
    FcvtToUint,
}

impl ConvOp {
    /// Undefined on some inputs: must not run speculatively.
    pub fn may_be_undefined(self) -> bool { matches!(self, ConvOp::FcvtToSint | ConvOp::FcvtToUint) }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Edge {
    pub block: Block,
    pub args: ValueList,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum InstData {
    Iconst { ty: Type, imm: i64 },
    F64const { bits: u64 },
    IntBin { op: IntBinOp, lhs: Value, rhs: Value },
    /// `op` with an immediate right operand (Cranelift's `*_imm`).
    IntBinImm { op: IntBinOp, lhs: Value, imm: i64 },
    Ineg { arg: Value },
    Icmp { cc: IntCC, lhs: Value, rhs: Value },
    IcmpImm { cc: IntCC, lhs: Value, imm: i64 },
    FloatBin { op: FloatBinOp, lhs: Value, rhs: Value },
    FloatUn { op: FloatUnOp, arg: Value },
    Fcmp { cc: FloatCC, lhs: Value, rhs: Value },
    Select { condition: Value, if_true: Value, if_false: Value },
    Conv { op: ConvOp, ty: Type, arg: Value },
    /// Results: the wrapped value and an `I8` overflow flag.
    IntOverflow { op: OverflowOp, lhs: Value, rhs: Value },
    IntDiv { op: DivOp, lhs: Value, rhs: Value },
    Load { ty: Type, flags: MemFlagsData, addr: Value, offset: i32 },
    Store { flags: MemFlagsData, value: Value, addr: Value, offset: i32 },
    StackAddr { slot: StackSlot, offset: i32 },
    Call { func: FuncRef, args: ValueList },
    /// Call the code at address `callee` with signature `sig`; never pure.
    CallIndirect { sig: SigRef, callee: Value, args: ValueList },
    /// `condition` is non-zero here (the front end proved it, e.g. on the
    /// passing side of a guard). Optimizers may rely on it; no code.
    Assume { condition: Value },
    /// The `bytes` bytes at `addr` are readable and `addr` is aligned to
    /// `align` from here on (loads through it may run speculatively).
    AssumeDereferenceable { addr: Value, bytes: u32, align: u32 },
    /// Read a variable (resolved to SSA by the backends).
    UseVar { var: Variable },
    /// Write a variable.
    DefVar { var: Variable, value: Value },
    Jump { dest: Edge },
    Brif { condition: Value, then: Edge, otherwise: Edge },
    Return { values: ValueList },
}

impl InstData {
    pub fn is_terminator(&self) -> bool {
        matches!(self, InstData::Jump { .. } | InstData::Brif { .. } | InstData::Return { .. })
    }

    /// Value operands, in order.
    pub fn args(&self) -> ValueList {
        match self {
            InstData::Iconst { .. } | InstData::F64const { .. } | InstData::StackAddr { .. } | InstData::UseVar { .. } => smallvec::smallvec![],
            InstData::IntBin { lhs, rhs, .. } | InstData::Icmp { lhs, rhs, .. }
            | InstData::FloatBin { lhs, rhs, .. } | InstData::Fcmp { lhs, rhs, .. }
            | InstData::IntOverflow { lhs, rhs, .. } | InstData::IntDiv { lhs, rhs, .. } => smallvec::smallvec![*lhs, *rhs],
            InstData::IntBinImm { lhs, .. } | InstData::IcmpImm { lhs, .. } => smallvec::smallvec![*lhs],
            InstData::Ineg { arg } | InstData::FloatUn { arg, .. } | InstData::Conv { arg, .. } => smallvec::smallvec![*arg],
            InstData::Select { condition, if_true, if_false } => smallvec::smallvec![*condition, *if_true, *if_false],
            InstData::Load { addr, .. } => smallvec::smallvec![*addr],
            InstData::Store { value, addr, .. } => smallvec::smallvec![*value, *addr],
            InstData::Call { args, .. } => args.clone(),
            InstData::CallIndirect { callee, args, .. } => {
                let mut all: ValueList = smallvec::smallvec![*callee];
                all.extend_from_slice(args);
                all
            }
            InstData::Assume { condition } => smallvec::smallvec![*condition],
            InstData::AssumeDereferenceable { addr, .. } => smallvec::smallvec![*addr],
            InstData::DefVar { value, .. } => smallvec::smallvec![*value],
            InstData::Jump { dest } => dest.args.clone(),
            InstData::Brif { condition, then, otherwise } => {
                let mut args: ValueList = smallvec::smallvec![*condition];
                args.extend_from_slice(&then.args);
                args.extend_from_slice(&otherwise.args);
                args
            }
            InstData::Return { values } => values.clone(),
        }
    }

    /// Successor edges of a terminator.
    pub fn edges(&self) -> smallvec::SmallVec<[&Edge; 2]> {
        match self {
            InstData::Jump { dest } => smallvec::smallvec![dest],
            InstData::Brif { then, otherwise, .. } => smallvec::smallvec![then, otherwise],
            _ => smallvec::smallvec![],
        }
    }

    pub fn edges_mut(&mut self) -> smallvec::SmallVec<[&mut Edge; 2]> {
        match self {
            InstData::Jump { dest } => smallvec::smallvec![dest],
            InstData::Brif { then, otherwise, .. } => smallvec::smallvec![then, otherwise],
            _ => smallvec::smallvec![],
        }
    }

    /// Visit every value operand (edge arguments included) mutably.
    pub fn for_each_value_mut(&mut self, mut visit: impl FnMut(&mut Value)) {
        match self {
            InstData::Iconst { .. } | InstData::F64const { .. } | InstData::StackAddr { .. } | InstData::UseVar { .. } => {}
            InstData::IntBin { lhs, rhs, .. } | InstData::Icmp { lhs, rhs, .. }
            | InstData::FloatBin { lhs, rhs, .. } | InstData::Fcmp { lhs, rhs, .. }
            | InstData::IntOverflow { lhs, rhs, .. } | InstData::IntDiv { lhs, rhs, .. } => { visit(lhs); visit(rhs); }
            InstData::IntBinImm { lhs, .. } | InstData::IcmpImm { lhs, .. } => visit(lhs),
            InstData::Ineg { arg } | InstData::FloatUn { arg, .. } | InstData::Conv { arg, .. } => visit(arg),
            InstData::Select { condition, if_true, if_false } => { visit(condition); visit(if_true); visit(if_false); }
            InstData::Load { addr, .. } => visit(addr),
            InstData::Store { value, addr, .. } => { visit(value); visit(addr); }
            InstData::Call { args, .. } => args.iter_mut().for_each(visit),
            InstData::CallIndirect { callee, args, .. } => {
                visit(callee);
                args.iter_mut().for_each(visit);
            }
            InstData::Assume { condition } => visit(condition),
            InstData::AssumeDereferenceable { addr, .. } => visit(addr),
            InstData::DefVar { value, .. } => visit(value),
            InstData::Jump { dest } => dest.args.iter_mut().for_each(visit),
            InstData::Brif { condition, then, otherwise } => {
                visit(condition);
                then.args.iter_mut().for_each(&mut visit);
                otherwise.args.iter_mut().for_each(visit);
            }
            InstData::Return { values } => values.iter_mut().for_each(visit),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BlockData {
    pub params: ValueList,
    pub insts: Vec<Inst>,
    /// Rarely executed (deoptimization paths): backends lay it out of line
    /// and weight branches into it as unlikely.
    pub cold: bool,
}

#[derive(Clone, Debug)]
pub struct InstNode {
    pub data: InstData,
    pub results: ValueList,
    pub block: Block,
}

/// One LIR function.
#[derive(Clone, Debug)]
pub struct Function {
    pub name: compact_str::CompactString,
    pub signature: Signature,
    pub blocks: Vec<BlockData>,
    pub insts: Vec<InstNode>,
    pub value_types: Vec<Type>,
    pub variables: Vec<Type>,
    pub stack_slots: Vec<StackSlotData>,
    pub ext_funcs: Vec<ExtFuncData>,
    /// Signatures of indirect calls.
    pub signatures: Vec<Signature>,
    /// Parent of each alias region declared with `declare_alias_region` (a
    /// region beyond the table, or with no parent, is a root).
    pub alias_parents: Vec<Option<u32>>,
    /// Measured (then, else) counts of some `brif`s (profile-guided layout
    /// and loop estimates); others are weighted by their cold successors.
    pub branch_weights: crate::napalm_collections::HashMap<Inst, (u32, u32)>,
    /// Measured number of calls, when profiled.
    pub entry_count: Option<u64>,
    /// Alias regions (with their descendants) some calls never read or
    /// write, by call instruction (e.g. a GC write barrier and the VM's own
    /// buffers).
    pub call_untouched: crate::napalm_collections::HashMap<Inst, Vec<u32>>,
    /// Integer `+`, `-`, `*` results the front end proved never to overflow
    /// as signed values. A pass that rewrites such an instruction into
    /// anything but the same operation drops the mark.
    pub no_signed_wrap: crate::napalm_collections::HashSet<Value>,
    /// Alias scopes: the domain of each scope (`declare_alias_scope`).
    pub alias_scopes: Vec<u32>,
    /// Number of alias-scope domains (`declare_alias_scope_domain`).
    pub alias_scope_domains: u32,
    /// Memory accesses in some scopes and disjoint from others, by access:
    /// (scopes the access is in, scopes it never aliases).
    pub access_scopes: crate::napalm_collections::HashMap<Inst, (Vec<u32>, Vec<u32>)>,
    /// Floating-point `a * b + c` may contract into a fused multiply-add
    /// (different rounding: opt-in).
    pub allow_fp_contract: bool,
    /// Optimize for speed over size (a hot path such as a trace).
    pub hot: bool,
    /// Parameters known to be valid, aligned pointers: loads through them may
    /// run speculatively.
    pub pointer_params: Vec<PointerParam>,
    /// The entry block (the first block that received the function params).
    pub entry: Option<Block>,
}

impl Function {
    pub fn new(name: impl Into<compact_str::CompactString>, signature: Signature) -> Self {
        Self {
            name: name.into(),
            signature,
            blocks: Vec::new(),
            insts: Vec::new(),
            value_types: Vec::new(),
            variables: Vec::new(),
            stack_slots: Vec::new(),
            ext_funcs: Vec::new(),
            signatures: Vec::new(),
            alias_parents: Vec::new(),
            branch_weights: Default::default(),
            entry_count: None,
            call_untouched: Default::default(),
            no_signed_wrap: Default::default(),
            alias_scopes: Vec::new(),
            alias_scope_domains: 0,
            access_scopes: Default::default(),
            allow_fp_contract: false,
            hot: false,
            pointer_params: Vec::new(),
            entry: None,
        }
    }

    /// Record measured counts of the `brif` `inst` (scaled into 32 bits).
    pub fn set_branch_weights(&mut self, inst: Inst, then_count: u64, else_count: u64) {
        let scale = (then_count.max(else_count) >> 31) + 1;
        self.branch_weights.insert(inst, ((then_count / scale) as u32, (else_count / scale) as u32));
    }

    /// A new alias region nested in `parent` (accesses of the parent may
    /// alias it; sibling regions are disjoint).
    pub fn declare_alias_region(&mut self, parent: Option<u32>) -> u32 {
        self.alias_parents.push(parent);
        self.alias_parents.len() as u32 - 1
    }

    pub fn alias_parent(&self, region: u32) -> Option<u32> {
        self.alias_parents.get(region as usize).copied().flatten()
    }

    /// The outermost ancestor of `region` (itself when it has no parent).
    pub fn alias_root(&self, mut region: u32) -> u32 {
        while let Some(parent) = self.alias_parent(region) { region = parent; }
        region
    }

    /// A new alias-scope domain (scopes of one domain describe one proof).
    pub fn declare_alias_scope_domain(&mut self) -> u32 {
        self.alias_scope_domains += 1;
        self.alias_scope_domains - 1
    }

    /// A new alias scope in `domain`.
    pub fn declare_alias_scope(&mut self, domain: u32) -> u32 {
        self.alias_scopes.push(domain);
        self.alias_scopes.len() as u32 - 1
    }

    /// The call `inst` never touches memory in `region` (it is inside one of
    /// the call's untouched regions).
    pub fn call_leaves_region(&self, inst: Inst, region: Option<u32>) -> bool {
        let (Some(untouched), Some(region)) = (self.call_untouched.get(&inst), region) else { return false };
        untouched.iter().any(|&outer| {
            let mut current = region;
            loop {
                if current == outer { return true; }
                match self.alias_parent(current) {
                    Some(parent) => current = parent,
                    None => return false,
                }
            }
        })
    }

    /// Accesses in regions `a` and `b` may overlap: one contains the other.
    pub fn alias_regions_overlap(&self, a: u32, b: u32) -> bool {
        let contains = |outer: u32, mut inner: u32| loop {
            if inner == outer { return true; }
            match self.alias_parent(inner) {
                Some(parent) => inner = parent,
                None => return false,
            }
        };
        contains(a, b) || contains(b, a)
    }

    pub fn import_signature(&mut self, signature: Signature) -> SigRef {
        if let Some(index) = self.signatures.iter().position(|existing| *existing == signature) {
            return SigRef(index as u32);
        }
        self.signatures.push(signature);
        SigRef(self.signatures.len() as u32 - 1)
    }

    pub fn import_function(&mut self, data: ExtFuncData) -> FuncRef {
        if let Some(index) = self.ext_funcs.iter().position(|existing| *existing == data) {
            return FuncRef(index as u32);
        }
        self.ext_funcs.push(data);
        FuncRef(self.ext_funcs.len() as u32 - 1)
    }

    #[inline]
    pub fn value_type(&self, value: Value) -> Type { self.value_types[value.index()] }

    fn new_value(&mut self, ty: Type) -> Value {
        self.value_types.push(ty);
        Value(self.value_types.len() as u32 - 1)
    }

    /// Number of instructions (diagnostics).
    pub fn num_insts(&self) -> usize { self.insts.len() }

    /// Structural checks: every block is terminated exactly once at its end,
    /// edges pass one value per target parameter with matching types, and
    /// operands are defined values.
    pub fn verify(&self) -> Result<(), String> {
        for (index, block) in self.blocks.iter().enumerate() {
            let label = Block(index as u32);
            let Some((&last, body)) = block.insts.split_last() else {
                return Err(format!("{label} is empty"));
            };
            if !self.insts[last.index()].data.is_terminator() {
                return Err(format!("{label} does not end with a terminator"));
            }
            if let Some(inner) = body.iter().find(|inst| self.insts[inst.index()].data.is_terminator()) {
                return Err(format!("{label} has a terminator ({inner}) before its end"));
            }
            for &inst in &block.insts {
                let node = &self.insts[inst.index()];
                for arg in node.data.args() {
                    if arg.index() >= self.value_types.len() {
                        return Err(format!("{inst} uses undefined {arg}"));
                    }
                }
                for edge in node.data.edges() {
                    let target = &self.blocks[edge.block.index()];
                    if target.params.len() != edge.args.len() {
                        return Err(format!("{inst}: {} expects {} args, got {}", edge.block,
                            target.params.len(), edge.args.len()));
                    }
                    for (&param, &arg) in target.params.iter().zip(&edge.args) {
                        if self.value_type(param) != self.value_type(arg) {
                            return Err(format!("{inst}: {arg} has type {} but {} param {param} is {}",
                                self.value_type(arg), edge.block, self.value_type(param)));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "function {}({:?}) -> {:?} [{:?}]", self.name, self.signature.params,
            self.signature.returns, self.signature.call_conv)?;
        for (index, block) in self.blocks.iter().enumerate() {
            let params = block.params.iter()
                .map(|p| format!("{p}: {}", self.value_type(*p)))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(f, "block{index}({params}){}:", if block.cold { " cold" } else { "" })?;
            for &inst in &block.insts {
                let node = &self.insts[inst.index()];
                let results = node.results.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", ");
                if results.is_empty() {
                    writeln!(f, "    {:?}", node.data)?;
                } else {
                    writeln!(f, "    {results} = {:?}", node.data)?;
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Builder (mirrors cranelift_frontend::FunctionBuilder)
// ============================================================================

/// Builds a LIR `Function`. Method names and argument order follow
/// Cranelift's `FunctionBuilder`/`InstBuilder`, so lowering code reads the
/// same against either.
pub struct FunctionBuilder<'a> {
    pub func: &'a mut Function,
    current: Option<Block>,
}

impl<'a> FunctionBuilder<'a> {
    pub fn new(func: &'a mut Function) -> Self { Self { func, current: None } }

    pub fn create_block(&mut self) -> Block {
        self.func.blocks.push(BlockData::default());
        Block(self.func.blocks.len() as u32 - 1)
    }

    pub fn switch_to_block(&mut self, block: Block) { self.current = Some(block); }

    pub fn current_block(&self) -> Option<Block> { self.current }

    pub fn set_cold_block(&mut self, block: Block) { self.func.blocks[block.index()].cold = true; }

    pub fn append_block_param(&mut self, block: Block, ty: Type) -> Value {
        let value = self.func.new_value(ty);
        self.func.blocks[block.index()].params.push(value);
        value
    }

    /// Give `block` one parameter per function parameter (the entry block).
    pub fn append_block_params_for_function_params(&mut self, block: Block) {
        let params = self.func.signature.params.clone();
        for ty in params {
            self.append_block_param(block, ty);
        }
        self.func.entry.get_or_insert(block);
    }

    pub fn block_params(&self, block: Block) -> &[Value] { &self.func.blocks[block.index()].params }

    pub fn inst_results(&self, inst: Inst) -> &[Value] { &self.func.insts[inst.index()].results }

    /// Sealing is a Cranelift SSA-construction detail: LIR keeps variables
    /// symbolic and the backends resolve them, so these are no-ops.
    pub fn seal_block(&mut self, _block: Block) {}
    pub fn seal_all_blocks(&mut self) {}

    pub fn declare_var(&mut self, ty: Type) -> Variable {
        self.func.variables.push(ty);
        Variable(self.func.variables.len() as u32 - 1)
    }

    pub fn def_var(&mut self, var: Variable, value: Value) {
        self.push(InstData::DefVar { var, value }, &[]);
    }

    pub fn use_var(&mut self, var: Variable) -> Value {
        let ty = self.func.variables[var.index()];
        let inst = self.push(InstData::UseVar { var }, &[ty]);
        self.func.insts[inst.index()].results[0]
    }

    pub fn create_sized_stack_slot(&mut self, data: StackSlotData) -> StackSlot {
        self.func.stack_slots.push(data);
        StackSlot(self.func.stack_slots.len() as u32 - 1)
    }

    pub fn import_function(&mut self, data: ExtFuncData) -> FuncRef { self.func.import_function(data) }

    pub fn import_signature(&mut self, signature: Signature) -> SigRef { self.func.import_signature(signature) }

    pub fn declare_alias_region(&mut self, parent: Option<u32>) -> u32 { self.func.declare_alias_region(parent) }

    /// The most recently emitted instruction.
    pub fn last_inst(&self) -> Option<Inst> { self.func.insts.len().checked_sub(1).map(|index| Inst(index as u32)) }

    pub fn ins(&mut self) -> InstBuilder<'_, 'a> { InstBuilder { b: self } }

    fn push(&mut self, data: InstData, result_types: &[Type]) -> Inst {
        let block = self.current.expect("LIR instruction emitted outside a block");
        let results = result_types.iter().map(|&ty| self.func.new_value(ty)).collect();
        let inst = Inst(self.func.insts.len() as u32);
        self.func.insts.push(InstNode { data, results, block });
        let data = &mut self.func.blocks[block.index()];
        debug_assert!(
            data.insts.last().is_none_or(|last| !self.func.insts[last.index()].data.is_terminator()),
            "LIR instruction emitted after {block}'s terminator",
        );
        data.insts.push(inst);
        inst
    }

    fn push_value(&mut self, data: InstData, ty: Type) -> Value {
        let inst = self.push(data, &[ty]);
        self.func.insts[inst.index()].results[0]
    }

    /// Finishing touches; a no-op kept for Cranelift API parity.
    pub fn finalize(self) {}
}

/// Instruction constructors (Cranelift's `InstBuilder`).
pub struct InstBuilder<'b, 'a> {
    b: &'b mut FunctionBuilder<'a>,
}

fn edge(block: Block, args: &[BlockArg]) -> Edge {
    Edge { block, args: args.iter().map(|arg| arg.value()).collect() }
}

impl InstBuilder<'_, '_> {
    fn ty(&self, value: Value) -> Type { self.b.func.value_type(value) }

    fn int_bin(self, op: IntBinOp, lhs: Value, rhs: Value) -> Value {
        let ty = self.ty(lhs);
        self.b.push_value(InstData::IntBin { op, lhs, rhs }, ty)
    }

    fn int_bin_imm(self, op: IntBinOp, lhs: Value, imm: i64) -> Value {
        let ty = self.ty(lhs);
        self.b.push_value(InstData::IntBinImm { op, lhs, imm }, ty)
    }

    fn float_bin(self, op: FloatBinOp, lhs: Value, rhs: Value) -> Value {
        self.b.push_value(InstData::FloatBin { op, lhs, rhs }, types::F64)
    }

    fn float_un(self, op: FloatUnOp, arg: Value) -> Value {
        self.b.push_value(InstData::FloatUn { op, arg }, types::F64)
    }

    fn conv(self, op: ConvOp, ty: Type, arg: Value) -> Value {
        self.b.push_value(InstData::Conv { op, ty, arg }, ty)
    }

    pub fn iconst(self, ty: Type, imm: i64) -> Value { self.b.push_value(InstData::Iconst { ty, imm }, ty) }
    pub fn f64const(self, value: f64) -> Value {
        self.b.push_value(InstData::F64const { bits: value.to_bits() }, types::F64)
    }

    pub fn iadd(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Iadd, lhs, rhs) }
    pub fn isub(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Isub, lhs, rhs) }
    pub fn imul(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Imul, lhs, rhs) }
    pub fn band(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Band, lhs, rhs) }
    pub fn bor(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Bor, lhs, rhs) }
    pub fn bxor(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Bxor, lhs, rhs) }
    pub fn ishl(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Ishl, lhs, rhs) }
    pub fn ushr(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Ushr, lhs, rhs) }
    pub fn sshr(self, lhs: Value, rhs: Value) -> Value { self.int_bin(IntBinOp::Sshr, lhs, rhs) }

    pub fn iadd_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Iadd, lhs, imm) }
    pub fn imul_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Imul, lhs, imm) }
    pub fn band_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Band, lhs, imm) }
    pub fn bor_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Bor, lhs, imm) }
    pub fn bxor_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Bxor, lhs, imm) }
    pub fn ishl_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Ishl, lhs, imm) }
    pub fn ushr_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Ushr, lhs, imm) }
    /// Napalm's Cranelift fork spells the unsigned-immediate shift this way.
    pub fn ushr_imm_u(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Ushr, lhs, imm) }
    pub fn sshr_imm(self, lhs: Value, imm: i64) -> Value { self.int_bin_imm(IntBinOp::Sshr, lhs, imm) }

    pub fn ineg(self, arg: Value) -> Value {
        let ty = self.ty(arg);
        self.b.push_value(InstData::Ineg { arg }, ty)
    }
    pub fn bnot(self, arg: Value) -> Value { self.int_bin_imm(IntBinOp::Bxor, arg, -1) }

    fn overflow(self, op: OverflowOp, lhs: Value, rhs: Value) -> (Value, Value) {
        let ty = self.ty(lhs);
        let inst = self.b.push(InstData::IntOverflow { op, lhs, rhs }, &[ty, types::I8]);
        let results = &self.b.func.insts[inst.index()].results;
        (results[0], results[1])
    }
    pub fn sadd_overflow(self, lhs: Value, rhs: Value) -> (Value, Value) { self.overflow(OverflowOp::Sadd, lhs, rhs) }
    pub fn ssub_overflow(self, lhs: Value, rhs: Value) -> (Value, Value) { self.overflow(OverflowOp::Ssub, lhs, rhs) }
    pub fn smul_overflow(self, lhs: Value, rhs: Value) -> (Value, Value) { self.overflow(OverflowOp::Smul, lhs, rhs) }

    fn div(self, op: DivOp, lhs: Value, rhs: Value) -> Value {
        let ty = self.ty(lhs);
        self.b.push_value(InstData::IntDiv { op, lhs, rhs }, ty)
    }
    pub fn sdiv(self, lhs: Value, rhs: Value) -> Value { self.div(DivOp::Sdiv, lhs, rhs) }
    pub fn udiv(self, lhs: Value, rhs: Value) -> Value { self.div(DivOp::Udiv, lhs, rhs) }
    pub fn srem(self, lhs: Value, rhs: Value) -> Value { self.div(DivOp::Srem, lhs, rhs) }
    pub fn urem(self, lhs: Value, rhs: Value) -> Value { self.div(DivOp::Urem, lhs, rhs) }
    pub fn udiv_imm(self, lhs: Value, imm: i64) -> Value {
        let ty = self.ty(lhs);
        let divisor = self.b.push_value(InstData::Iconst { ty, imm }, ty);
        self.b.push_value(InstData::IntDiv { op: DivOp::Udiv, lhs, rhs: divisor }, ty)
    }

    pub fn icmp(self, cc: IntCC, lhs: Value, rhs: Value) -> Value {
        self.b.push_value(InstData::Icmp { cc, lhs, rhs }, types::I8)
    }
    pub fn icmp_imm(self, cc: IntCC, lhs: Value, imm: i64) -> Value {
        self.b.push_value(InstData::IcmpImm { cc, lhs, imm }, types::I8)
    }
    /// Napalm's Cranelift fork names the signed- and unsigned-immediate
    /// comparisons apart; LIR immediates are sign-normalized either way.
    pub fn icmp_imm_s(self, cc: IntCC, lhs: Value, imm: i64) -> Value { self.icmp_imm(cc, lhs, imm) }
    pub fn icmp_imm_u(self, cc: IntCC, lhs: Value, imm: i64) -> Value { self.icmp_imm(cc, lhs, imm) }

    pub fn fadd(self, lhs: Value, rhs: Value) -> Value { self.float_bin(FloatBinOp::Fadd, lhs, rhs) }
    pub fn fsub(self, lhs: Value, rhs: Value) -> Value { self.float_bin(FloatBinOp::Fsub, lhs, rhs) }
    pub fn fmul(self, lhs: Value, rhs: Value) -> Value { self.float_bin(FloatBinOp::Fmul, lhs, rhs) }
    pub fn fdiv(self, lhs: Value, rhs: Value) -> Value { self.float_bin(FloatBinOp::Fdiv, lhs, rhs) }
    pub fn fmin(self, lhs: Value, rhs: Value) -> Value { self.float_bin(FloatBinOp::Fmin, lhs, rhs) }
    pub fn fmax(self, lhs: Value, rhs: Value) -> Value { self.float_bin(FloatBinOp::Fmax, lhs, rhs) }
    pub fn fcopysign(self, lhs: Value, rhs: Value) -> Value { self.float_bin(FloatBinOp::Fcopysign, lhs, rhs) }
    pub fn fneg(self, arg: Value) -> Value { self.float_un(FloatUnOp::Fneg, arg) }
    pub fn fabs(self, arg: Value) -> Value { self.float_un(FloatUnOp::Fabs, arg) }
    pub fn floor(self, arg: Value) -> Value { self.float_un(FloatUnOp::Floor, arg) }
    pub fn ceil(self, arg: Value) -> Value { self.float_un(FloatUnOp::Ceil, arg) }
    pub fn trunc(self, arg: Value) -> Value { self.float_un(FloatUnOp::Trunc, arg) }
    pub fn nearest(self, arg: Value) -> Value { self.float_un(FloatUnOp::Nearest, arg) }
    pub fn sqrt(self, arg: Value) -> Value { self.float_un(FloatUnOp::Sqrt, arg) }
    pub fn fcmp(self, cc: FloatCC, lhs: Value, rhs: Value) -> Value {
        self.b.push_value(InstData::Fcmp { cc, lhs, rhs }, types::I8)
    }

    pub fn select(self, condition: Value, if_true: Value, if_false: Value) -> Value {
        let ty = self.ty(if_true);
        self.b.push_value(InstData::Select { condition, if_true, if_false }, ty)
    }

    pub fn uextend(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::Uextend, ty, arg) }
    pub fn sextend(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::Sextend, ty, arg) }
    pub fn ireduce(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::Ireduce, ty, arg) }
    /// Reinterpret bits (flags accepted for Cranelift parity; unused).
    pub fn bitcast(self, ty: Type, _flags: MemFlagsData, arg: Value) -> Value { self.conv(ConvOp::Bitcast, ty, arg) }
    pub fn fcvt_from_sint(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::FcvtFromSint, ty, arg) }
    pub fn fcvt_from_uint(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::FcvtFromUint, ty, arg) }
    pub fn fcvt_to_sint_sat(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::FcvtToSintSat, ty, arg) }
    pub fn fcvt_to_sint(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::FcvtToSint, ty, arg) }
    pub fn fcvt_to_uint(self, ty: Type, arg: Value) -> Value { self.conv(ConvOp::FcvtToUint, ty, arg) }

    pub fn load(self, ty: Type, flags: MemFlagsData, addr: Value, offset: i32) -> Value {
        self.b.push_value(InstData::Load { ty, flags, addr, offset }, ty)
    }
    pub fn store(self, flags: MemFlagsData, value: Value, addr: Value, offset: i32) -> Inst {
        self.b.push(InstData::Store { flags, value, addr, offset }, &[])
    }
    pub fn stack_addr(self, _ty: Type, slot: StackSlot, offset: i32) -> Value {
        self.b.push_value(InstData::StackAddr { slot, offset }, types::I64)
    }

    pub fn call(self, func: FuncRef, args: &[Value]) -> Inst {
        let returns = self.b.func.ext_funcs[func.index()].signature.returns.clone();
        self.b.push(InstData::Call { func, args: ValueList::from_slice(args) }, &returns)
    }
    pub fn assume(self, condition: Value) -> Inst {
        self.b.push(InstData::Assume { condition }, &[])
    }
    pub fn assume_dereferenceable(self, addr: Value, bytes: u32, align: u32) -> Inst {
        self.b.push(InstData::AssumeDereferenceable { addr, bytes, align }, &[])
    }
    pub fn call_indirect(self, sig: SigRef, callee: Value, args: &[Value]) -> Inst {
        let returns = self.b.func.signatures[sig.index()].returns.clone();
        self.b.push(InstData::CallIndirect { sig, callee, args: ValueList::from_slice(args) }, &returns)
    }

    pub fn jump(self, block: Block, args: &[BlockArg]) -> Inst {
        self.b.push(InstData::Jump { dest: edge(block, args) }, &[])
    }
    pub fn brif(self, condition: Value, then: Block, then_args: &[BlockArg], otherwise: Block, otherwise_args: &[BlockArg]) -> Inst {
        self.b.push(InstData::Brif { condition, then: edge(then, then_args), otherwise: edge(otherwise, otherwise_args) }, &[])
    }
    pub fn return_(self, values: &[Value]) -> Inst {
        self.b.push(InstData::Return { values: ValueList::from_slice(values) }, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_records_blocks_params_and_terminators() {
        let mut func = Function::new("f", Signature::new(&[types::I64], &[types::I64], CallConv::Host));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let join = b.create_block();
        let joined = b.append_block_param(join, types::I64);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let zero = b.ins().icmp_imm(IntCC::Equal, x, 0);
        let one = b.ins().iconst(types::I64, 1);
        b.ins().brif(zero, join, &[BlockArg::Value(one)], join, &[BlockArg::Value(x)]);
        b.switch_to_block(join);
        b.ins().return_(&[joined]);
        b.finalize();
        func.verify().unwrap();
        assert_eq!(func.blocks.len(), 2);
        assert_eq!(func.value_type(zero), types::I8);
    }

    #[test]
    fn verifier_rejects_mismatched_edge_arguments() {
        let mut func = Function::new("f", Signature::new(&[], &[], CallConv::Host));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        let target = b.create_block();
        b.append_block_param(target, types::F64);
        b.switch_to_block(entry);
        let word = b.ins().iconst(types::I64, 0);
        b.ins().jump(target, &[BlockArg::Value(word)]);
        b.switch_to_block(target);
        b.ins().return_(&[]);
        assert!(func.verify().unwrap_err().contains("has type i64"));
    }
}
