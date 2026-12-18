//! Napalm IR (WIR) — mid/high-level SSA IR for a register interpreter and JIT.
//!
//! This IR is intentionally Napalm-specific. It keeps source-language semantics
//! explicit (dynamic method invocation, fixed instance fields, fibers, modules,
//! closures) while also exposing optimization-only operations (guards, unboxed
//! numeric operations, deoptimization points, OSR markers).
//!
//! Core design rules:
//! - Data values use SSA `ValueId`s.
//! - Memory/control effects use a separate SSA `EffectId` namespace and never
//!   consume VM registers.
//! - Basic blocks use block parameters instead of Phi instructions.
//! - Every CFG edge carries both data arguments and the current effect token.
//! - Napalm method dispatch is represented by `Invoke`; specialized calls are
//!   introduced only after devirtualization/speculation.
//! - Napalm instance fields are fixed slots, not hidden-class/shape properties.
//! - Captured mutable variables are represented through explicit cells.
//! - `Num` is the Napalm semantic number type. `Int32` and `F64` are internal
//!   optimization representations, not source-visible Napalm types.

#![allow(clippy::large_enum_variant)]
#![allow(clippy::too_many_arguments)]

use crate::napalm_collections::HashMap;
use std::fmt;
use smallvec::SmallVec;
use compact_str::CompactString;

// Canonical HIR snapshots compare actual state between optimization rounds.
// Lookup indexes are derived and omitted; profile maps must not depend on hash
// table iteration order. Constants already serialize their exact f64 bits.
fn serialize_hir_map<K: Ord + serde::Serialize, V: serde::Serialize, S: serde::Serializer>(
    map: &HashMap<K, V>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(&map.iter().collect::<std::collections::BTreeMap<_, _>>(), serializer)
}

fn serialize_hir_strings<S: serde::Serializer>(
    strings: &[CompactString],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(strings.iter().map(CompactString::as_str))
}

macro_rules! id_newtype {
    ($name:ident, $repr:ty) => {
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        #[derive(serde::Serialize, serde::Deserialize)]
        pub struct $name(pub $repr);

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}#{}", stringify!($name), self.0)
            }
        }
    };
}

id_newtype!(ValueId, u32);
id_newtype!(EffectId, u32);
id_newtype!(BlockId, u32);
id_newtype!(InstId, u32);
id_newtype!(FuncId, u32);
id_newtype!(ModuleId, u32);
id_newtype!(ClassId, u32);
id_newtype!(SiteId, u32);
id_newtype!(DeoptId, u32);
id_newtype!(ResumeId, u32);
id_newtype!(StringId, u32);
id_newtype!(MethodSymbol, u32);
id_newtype!(ForeignFnId, u32);
id_newtype!(PrimitiveId, u32);
id_newtype!(ModuleSlot, u32);
id_newtype!(FieldSlot, u16);
id_newtype!(StaticFieldSlot, u16);
id_newtype!(StructuralLayoutId, u32);
id_newtype!(PropertySlotId, u16);

/// A small, canonicalized set of observed/possible runtime classes.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ClassSet {
    classes: SmallVec<[ClassId; 2]>,
}

impl ClassSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn singleton(class: ClassId) -> Self {
        Self {
            classes: SmallVec::from_slice(&[class]),
        }
    }

    pub fn from_iter(classes: impl IntoIterator<Item = ClassId>) -> Self {
        let mut classes: SmallVec<[ClassId; 2]> = classes.into_iter().collect();
        classes.sort_unstable();
        classes.dedup();
        Self { classes }
    }

    pub fn as_slice(&self) -> &[ClassId] {
        &self.classes
    }

    pub fn is_unknown(&self) -> bool {
        self.classes.is_empty()
    }

    pub fn contains(&self, class: ClassId) -> bool {
        self.classes.binary_search(&class).is_ok()
    }
}

impl fmt::Debug for ClassSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.classes.is_empty() {
            return write!(f, "Classes<?>");
        }

        write!(f, "Classes{{")?;
        for (index, class) in self.classes.iter().enumerate() {
            if index != 0 {
                write!(f, ",")?;
            }
            write!(f, "{:?}", class)?;
        }
        write!(f, "}}")
    }
}

/// Napalm semantic types plus a few internal optimization representations.
#[derive(Clone, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Type {
    Bottom,
    Top,

    // Napalm-visible scalar types.
    Null,
    Bool,
    Num,
    String,

    // Napalm-visible heap/runtime types.
    List(Option<Box<Type>>),
    Map,
    GenericMap(Box<Type>, Box<Type>),
    Set(Option<Box<Type>>),
    /// Open structural object contract declared with `interface`.
    Interface(Vec<InterfaceFieldType>),
    /// Closed structural object contract declared with `type X = { ... }`.
    /// Existing fields remain mutable subject to their declared types, but new
    /// properties may not be added after the contract is installed.
    Record(Vec<InterfaceFieldType>),
    Range,
    Class(ClassSet),
    Instance(ClassSet),
    Closure(Option<FuncId>),
    Fiber,
    Foreign(Option<ClassId>),
    Module,
    /// Heap-backed engine builtin instance. The optional element type carries the
    /// source-level payload contract for Event/Emitter/Channel/Receiver and the
    /// compiler-internal resolved value type for Promise-returning native APIs.
    Builtin(BuiltinId, Option<Box<Type>>),
    /// Instance of a generic class with concrete type arguments
    /// (`Holder<number>`). It is a persistent per-instance contract: `fields`
    /// are the class fields whose declared type mentions a type parameter, with
    /// the arguments substituted. SSA values keep `Instance` as their type.
    GenericInstance {
        class: ClassId,
        args: Vec<Type>,
        fields: Vec<InterfaceFieldType>,
    },

    // Internal location/reference type used for captured mutable variables.
    Cell(Box<Type>),

    // Internal optimization representations. These are never Napalm-visible.
    Int32,
    F64,
    RawPtr,

    // Keep unions small and normalize them in optimization passes.
    Union(Vec<Type>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct InterfaceFieldType {
    pub name: String,
    pub ty: Type,
    pub optional: bool,
    pub readonly: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum StructuralLayoutKind {
    Interface,
    Record,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct StructuralPropertyInfo {
    pub slot: PropertySlotId,
    pub name: StringId,
    pub ty: Type,
    pub optional: bool,
    pub readonly: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct StructuralLayoutInfo {
    pub id: StructuralLayoutId,
    pub kind: StructuralLayoutKind,
    /// Canonical structural contract represented by this layout. Keeping the
    /// Type here gives the runtime a cheap cold-path bridge from BindInterface
    /// descriptors to layout IDs without teaching Type about compiler identities.
    pub contract: Type,
    pub properties: Vec<StructuralPropertyInfo>,
}

impl StructuralLayoutInfo {
    #[inline]
    pub fn property(&self, slot: PropertySlotId) -> Option<&StructuralPropertyInfo> {
        self.properties.get(slot.0 as usize).filter(|property| property.slot == slot)
    }
}

impl Type {
    pub fn is_internal_representation(&self) -> bool {
        matches!(self, Type::Int32 | Type::F64 | Type::RawPtr)
    }

    pub fn is_reference_like(&self) -> bool {
        matches!(
            self,
            Type::String
                | Type::List(_)
                | Type::Map
                | Type::GenericMap(_, _)
                | Type::Set(_)
                | Type::Interface(_)
                | Type::Record(_)
                | Type::Range
                | Type::Class(_)
                | Type::Instance(_)
                | Type::Closure(_)
                | Type::Fiber
                | Type::Foreign(_)
                | Type::Module
                | Type::Builtin(_, _)
                | Type::Cell(_)
        )
    }

    pub fn accepts(&self, actual: &Type) -> bool {
        use Type::*;

        if self == actual || matches!(self, Top) || matches!(actual, Bottom) {
            return true;
        }

        match (self, actual) {
            // Every actual alternative must fit the expected type, even when
            // different alternatives are accepted by different union members.
            (expected, Union(actuals)) => actuals.iter().all(|ty| expected.accepts(ty)),
            (Union(expected), actual) => expected.iter().any(|ty| ty.accepts(actual)),
            (Instance(expected), Instance(actual)) | (Class(expected), Class(actual)) => {
                expected.is_unknown()
                    || (!actual.is_unknown()
                        && actual
                            .as_slice()
                            .iter()
                            .all(|class| expected.contains(*class)))
            }
            (Num, Int32 | F64) => true,
            (Instance(expected), GenericInstance { class, .. }) => {
                expected.is_unknown() || expected.contains(*class)
            }
            (Map, Interface(_) | Record(_) | GenericMap(_, _)) => true,
            (Set(None), Set(_)) => true,
            (Set(Some(e)), Set(Some(a))) => e == a,
            (GenericMap(ek, ev), GenericMap(ak, av)) => ek == ak && ev == av,
            (Foreign(None), Foreign(_)) => true,
            (Closure(None), Closure(_)) => true,
            (List(None), List(_)) => true,
            (List(Some(expected)), List(Some(actual))) => expected.accepts(actual),
            // Builtin stream/message objects are invariant when typed because
            // Emitter/Channel accept values as well as Event/Receiver producing
            // them. The unparameterized form is the explicit dynamic/any form.
            (Builtin(expected, None), Builtin(actual, _)) => expected == actual,
            (Builtin(expected_id, Some(expected)), Builtin(actual_id, Some(actual))) => {
                expected_id == actual_id && expected == actual
            }
            _ => false,
        }
    }

    /// Least common semantic supertype used when SSA control-flow merges values.
    ///
    /// This deliberately preserves exact structural contracts only when both
    /// incoming values carry the same contract. Different `interface`/`type`
    /// contracts remain a union rather than being collapsed to a fabricated
    /// structural contract, because runtime structural guards validate installed
    /// contracts, not merely a coincidentally matching object shape.
    pub fn flow_join(&self, other: &Type) -> Type {
        use Type::*;

        if self == other {
            return self.clone();
        }
        if matches!(self, Bottom) {
            return other.clone();
        }
        if matches!(other, Bottom) {
            return self.clone();
        }
        if matches!(self, Top) || matches!(other, Top) {
            return Top;
        }
        // Lists are mutable and each concrete list may carry a persistent element
        // contract. Joining two different element contracts into a wider typed
        // List would incorrectly authorize stores that are valid for only one
        // predecessor. Keep element typing only when the contracts are identical.
        if matches!((self, other), (List(_), List(_))) {
            return List(None);
        }
        // Mutable typed stream/message endpoints are invariant. Merging different
        // payload contracts must erase only the payload precision, never fabricate
        // a wider writable contract.
        if let (Builtin(left, _), Builtin(right, _)) = (self, other) {
            if left == right {
                return Builtin(*left, None);
            }
        }
        if self.accepts(other) {
            return self.clone();
        }
        if other.accepts(self) {
            return other.clone();
        }

        match (self, other) {
            (Int32, F64) | (F64, Int32) => Num,
            (Instance(lhs), Instance(rhs)) => Instance(ClassSet::from_iter(
                lhs.as_slice().iter().chain(rhs.as_slice()).copied(),
            )),
            (Class(lhs), Class(rhs)) => Class(ClassSet::from_iter(
                lhs.as_slice().iter().chain(rhs.as_slice()).copied(),
            )),
            (Closure(_), Closure(_)) => Closure(None),
            (Foreign(_), Foreign(_)) => Foreign(None),
            _ => normalize_flow_union([self.clone(), other.clone()]),
        }
    }

    /// Join a sequence of control-flow values without growing unions without
    /// bound. Eight alternatives are enough to preserve useful polymorphism for
    /// PIC/class specialization while keeping verifier and optimizer costs tiny.
    pub fn flow_join_many(types: impl IntoIterator<Item = Type>) -> Type {
        let mut iter = types.into_iter();
        let Some(first) = iter.next() else {
            return Type::Bottom;
        };
        iter.fold(first, |joined, ty| joined.flow_join(&ty))
    }
}

fn normalize_flow_union(types: impl IntoIterator<Item = Type>) -> Type {
    const MAX_FLOW_UNION: usize = 8;

    fn push(out: &mut Vec<Type>, ty: Type) -> bool {
        match ty {
            Type::Bottom => true,
            Type::Top => false,
            Type::Union(types) => {
                for ty in types {
                    if !push(out, ty) {
                        return false;
                    }
                }
                true
            }
            ty => {
                // If an existing alternative already accepts this one, the new
                // alternative adds no information. Conversely, a broader new
                // alternative subsumes narrower entries already accumulated.
                if out.iter().any(|existing| existing.accepts(&ty)) {
                    return true;
                }
                out.retain(|existing| !ty.accepts(existing));
                out.push(ty);
                out.len() <= MAX_FLOW_UNION
            }
        }
    }

    let mut out = Vec::new();
    for ty in types {
        if !push(&mut out, ty) {
            return Type::Top;
        }
    }
    match out.len() {
        0 => Type::Bottom,
        1 => out.pop().unwrap(),
        _ => Type::Union(out),
    }
}

impl fmt::Debug for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Type::*;
        match self {
            Bottom => write!(f, "⊥"),
            Top => write!(f, "⊤"),
            Null => write!(f, "Null"),
            Bool => write!(f, "Bool"),
            Num => write!(f, "Num"),
            String => write!(f, "String"),
            List(None) => write!(f, "List<?>"),
            List(Some(ty)) => write!(f, "List<{ty:?}>") ,
            Map => write!(f, "Map"),
            GenericMap(k, v) => write!(f, "Map<{k:?}, {v:?}>"),
            Set(None) => write!(f, "Set"),
            Set(Some(t)) => write!(f, "Set<{t:?}>"),
            Interface(fields) => write!(f, "Interface{fields:?}"),
            Record(fields) => write!(f, "Record{fields:?}"),
            Range => write!(f, "Range"),
            Class(classes) => write!(f, "Class<{classes:?}>") ,
            Instance(classes) => write!(f, "Instance<{classes:?}>") ,
            Closure(Some(function)) => write!(f, "Closure<{function:?}>") ,
            Closure(None) => write!(f, "Closure<?>"),
            Fiber => write!(f, "Fiber"),
            Foreign(Some(class)) => write!(f, "Foreign<{class:?}>") ,
            Foreign(None) => write!(f, "Foreign<?>"),
            Module => write!(f, "Module"),
            Builtin(id, None) => write!(f, "{}", id.name()),
            Builtin(id, Some(ty)) => write!(f, "{}<{ty:?}>", id.name()),
            GenericInstance { class, args, .. } => write!(f, "Instance<{class:?}, {args:?}>"),
            Cell(ty) => write!(f, "Cell<{ty:?}>") ,
            Int32 => write!(f, "i32"),
            F64 => write!(f, "f64"),
            RawPtr => write!(f, "ptr"),
            Union(types) => {
                write!(f, "Union(")?;
                for (index, ty) in types.iter().enumerate() {
                    if index != 0 {
                        write!(f, " | ")?;
                    }
                    write!(f, "{ty:?}")?;
                }
                write!(f, ")")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Constant {
    Null,
    Bool(bool),
    /// A Napalm source-level number. Napalm numbers are semantically f64 values.
    Num(#[serde(with = "crate::napalm_burning::f64_bits")] f64),
    String(StringId),
    /// Internal constant introduced by integer-specialization passes.
    Int32(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum MethodKind {
    Getter,
    Setter,
    Method,
    SubscriptGetter,
    SubscriptSetter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct MethodSignature {
    pub name: StringId,
    pub kind: MethodKind,
    /// Number of explicit arguments. The receiver is not included.
    pub arity: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum FunctionKind {
    ModuleBody,
    Method,
    StaticMethod,
    Constructor,
    Closure,
    PrimitiveStub,
    ForeignStub,
}

/// Engine-provided core globals that are implicitly visible in every Napalm module.
///
/// These are semantic identities, not runtime class slots. The interpreter owns
/// the concrete values and installs them into each module's reserved builtin
/// bindings before executing its body.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum BuiltinId {
    Object = 0,
    Class = 1,
    Bool = 2,
    Null = 3,
    Num = 4,
    String = 5,
    List = 6,
    Map = 7,
    Range = 8,
    Fn = 9,
    Fiber = 10,
    System = 11,
    Date = 12,
    Random = 13,
    Promise = 14,
    Timer = 15,
    FFI = 16,
    /// Global JavaScript-compatible asynchronous HTTP function object.
    Fetch = 17,
    /// Runtime support for lazy computed properties and dependency-tracked watchers.
    Reactive = 18,
    Set = 19,
    /// JavaScript-style transparent object interception. Appended so existing
    /// builtin IDs (notably Set) remain stable across the Proxy addition.
    Proxy = 20,
    /// Native Rust decorators. Their module bindings use hidden names (see
    /// `binding_name`) so user declarations named `memoize`, `delay`, ... keep
    /// working and simply shadow the core decorator.
    Memoize = 21,
    Once = 22,
    MemoizeExpiring = 23,
    Delay = 24,
    Debounce = 25,
    Throttle = 26,
    Http = 27,
    HttpGet = 28,
    HttpGetJson = 29,
    HttpPostJson = 30,
    SetTimeout = 31,
    Print = 32,
    /// Immutable event envelope carrying an optional typed payload.
    Event = 33,
    /// One-to-many native event publisher.
    Emitter = 34,
    /// Many-to-many conduit between independently created publishers and receivers.
    Channel = 35,
    /// Subscriber with its own FIFO of Event values.
    Receiver = 36,
    ConcurrentMap = 37,
    ConcurrentSet = 38,
    Generator = 39,
    Bytes = 40,
    ByteBuffer = 41,
    JSON = 42,
    Fs = 43,
    Path = 44,
    Uri = 45,
    FileInfo = 46,
    File = 47,
    Process = 48,
    InputStream = 49,
    OutputStream = 50,
    /// `.orange` package global and builder class.
    Package = 51,
    Database = 52,
    DatabaseQuery = 53,
    /// Native enum of `Database.open` storage/access modes.
    DatabaseMode = 54,
    Regex = 55,
    RegexBuilder = 56,
    RegexMatch = 57,
    RegexCaptures = 58,
}

impl BuiltinId {
    pub const ALL: [Self; 59] = [
        Self::Object, Self::Class, Self::Bool, Self::Null, Self::Num,
        Self::String, Self::List, Self::Map, Self::Range, Self::Fn,
        Self::Fiber, Self::System, Self::Date, Self::Random, Self::Promise,
        Self::Timer, Self::FFI, Self::Fetch, Self::Reactive, Self::Set, Self::Proxy,
        Self::Memoize, Self::Once, Self::MemoizeExpiring, Self::Delay, Self::Debounce,
        Self::Throttle,
        Self::Http, Self::HttpGet, Self::HttpGetJson, Self::HttpPostJson,
        Self::SetTimeout, Self::Print,
        Self::Event, Self::Emitter, Self::Channel, Self::Receiver,
        Self::ConcurrentMap, Self::ConcurrentSet,
        Self::Generator,
        Self::Bytes, Self::ByteBuffer, Self::JSON, Self::Fs, Self::Path, Self::Uri,
        Self::FileInfo, Self::File,
        Self::Process, Self::InputStream, Self::OutputStream,
        Self::Package,
        Self::Database, Self::DatabaseQuery, Self::DatabaseMode,
        Self::Regex, Self::RegexBuilder, Self::RegexMatch, Self::RegexCaptures,
    ];
    pub const COUNT: usize = Self::ALL.len();
    #[inline] pub const fn name(self) -> &'static str {
        match self {
            Self::Object => "Object", Self::Class => "Class", Self::Bool => "Bool",
            Self::Null => "Null", Self::Num => "Num", Self::String => "String",
            Self::List => "List", Self::Map => "Map", Self::Range => "Range",
            Self::Fn => "Fn", Self::Fiber => "Fiber", Self::System => "System",
            Self::Date => "Date",
            Self::Random => "Random",
            Self::Promise => "Promise",
            Self::Timer => "Timer",
            Self::FFI => "FFI",
            Self::Fetch => "fetch",
            Self::Reactive => "__Reactive",
            Self::Set => "Set",
            Self::Proxy => "Proxy",
            Self::Memoize => "memoize",
            Self::Once => "once",
            Self::MemoizeExpiring => "memoizeExpiring",
            Self::Delay => "delay",
            Self::Debounce => "debounce",
            Self::Throttle => "throttle",
            Self::Http => "http",
            Self::HttpGet => "get",
            Self::HttpGetJson => "getJSON",
            Self::HttpPostJson => "postJSON",
            Self::SetTimeout => "setTimeout",
            Self::Print => "print",
            Self::Event => "Event",
            Self::Emitter => "Emitter",
            Self::Channel => "Channel",
            Self::Receiver => "Receiver",
            Self::ConcurrentMap => "ConcurrentMap",
            Self::ConcurrentSet => "ConcurrentSet",
            Self::Generator => "Generator",
            Self::Bytes => "Bytes",
            Self::ByteBuffer => "ByteBuffer",
            Self::JSON => "JSON",
            Self::Fs => "Fs",
            Self::Path => "Path",
            Self::Uri => "Uri",
            Self::FileInfo => "FileInfo",
            Self::File => "File",
            Self::Process => "Process",
            Self::InputStream => "InputStream",
            Self::OutputStream => "OutputStream",
            Self::Package => "Package",
            Self::Database => "Database",
            Self::DatabaseQuery => "DatabaseQuery",
            Self::DatabaseMode => "DatabaseMode",
            Self::Regex => "Regex",
            Self::RegexBuilder => "RegexBuilder",
            Self::RegexMatch => "RegexMatch",
            Self::RegexCaptures => "RegexCaptures",
        }
    }
    /// Module-layout key reserving this builtin. Native decorators and HTTP
    /// client helpers use hidden keys; `lower_name` falls back to them only
    /// when no user binding exists.
    #[inline] pub const fn binding_name(self) -> &'static str {
        match self {
            Self::Memoize => "<native:memoize>",
            Self::Once => "<native:once>",
            Self::MemoizeExpiring => "<native:memoizeExpiring>",
            Self::Delay => "<native:delay>",
            Self::Debounce => "<native:debounce>",
            Self::Throttle => "<native:throttle>",
            Self::HttpGet => "<native:get>",
            Self::HttpGetJson => "<native:getJSON>",
            Self::HttpPostJson => "<native:postJSON>",
            _ => self.name(),
        }
    }
    #[inline] pub const fn is_native_decorator(self) -> bool {
        matches!(
            self,
            Self::Memoize | Self::Once | Self::MemoizeExpiring | Self::Delay | Self::Debounce | Self::Throttle
        )
    }
    #[inline] pub const fn index(self) -> usize { self as usize }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BuiltinBinding {
    pub slot: ModuleSlot,
    pub builtin: BuiltinId,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct Signature {
    pub name: StringId,
    /// IR-level call parameters. Method-like functions include the receiver as
    /// parameter 0; `Invoke` keeps the receiver separate and lowering prepends it.
    pub params: Vec<Type>,
    pub result: Type,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ModuleExport {
    pub name: StringId,
    pub slot: ModuleSlot,
}

/// Code-only module binding copied into isolated concurrent workers. The binding
/// carries no managed state: workers materialize a fresh zero-capture Closure
/// pointing at the same immutable bytecode function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct WorkerFunctionBinding {
    pub slot: ModuleSlot,
    pub function: FuncId,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ModuleInfo {
    pub id: ModuleId,
    /// Canonical module identity used by ImportModule. This is intentionally
    /// independent from the source file path used for diagnostics.
    pub name: StringId,
    pub variable_count: u32,
    /// Public module bindings addressable by `import "..." for Name`.
    /// Keeping this in immutable program metadata lets the VM build the export
    /// table once during initialization instead of registering names at runtime.
    pub exports: Vec<ModuleExport>,
    /// Slots preinitialized by the VM with engine-provided core class objects.
    pub builtin_bindings: Vec<BuiltinBinding>,
    /// Synchronous top-level functions that may be referenced by isolated
    /// concurrent workers without transferring the owning module's data state.
    pub worker_function_bindings: Vec<WorkerFunctionBinding>,
    /// Source bindings whose concurrent collection identity is supplied at launch.
    pub shared_slots: Vec<ModuleSlot>,
    /// Trailing slots appended by whole-program optimizations (for example
    /// shared constant literals). They follow every source-visible binding.
    pub hidden_variable_count: u32,
}

impl ModuleInfo {
    /// Number of leading slots that belong to source-level bindings.
    pub fn source_variable_count(&self) -> u32 {
        self.variable_count - self.hidden_variable_count
    }

    /// Reserve a trailing optimizer-owned slot.
    pub fn add_hidden_slot(&mut self) -> ModuleSlot {
        let slot = ModuleSlot(self.variable_count);
        self.variable_count = self.variable_count.checked_add(1).expect("module slot overflow");
        self.hidden_variable_count += 1;
        slot
    }
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ClassInfo {
    pub id: ClassId,
    pub module: ModuleId,
    pub name: StringId,
    /// Statically known superclass, when the superclass expression resolves to a
    /// class in this Program. Runtime class linking remains authoritative.
    pub superclass: Option<ClassId>,
    /// Instance fields declared directly by this class.
    ///
    /// FieldSlot operands in WIR/bytecode are class-local until runtime class
    /// linking. The interpreter relocates every method/closure owned by the class
    /// by the inherited field count exactly once, after the actual superclass is
    /// known. Hot execution therefore sees absolute fixed-layout field offsets.
    pub own_instance_field_count: u16,
    /// Source-visible type guarantees for fields declared directly by this class.
    /// `Type::Top` represents `any`/untyped fields and intentionally contributes
    /// no specialization fact to the interpreter or JIT.
    pub own_instance_field_types: Vec<Type>,
    /// Source-visible property names of the fields declared directly by this
    /// class, indexed by class-local slot (`keys()`/`entries()` on instances).
    pub own_instance_field_names: Vec<StringId>,
    /// Interfaces and object types this class declares with `implements`.
    /// Subclasses implement everything their ancestors implement.
    pub implements: Vec<Type>,
    /// Per own slot: the declared field type mentions a class type parameter,
    /// so writes are checked against each instance's generic arguments.
    pub own_generic_fields: Vec<bool>,
    /// Static storage slots owned by this class. Static fields are not folded
    /// into the inherited instance layout.
    pub static_field_count: u16,
    pub static_field_types: Vec<Type>,
    pub is_foreign: bool,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ForeignFunctionInfo {
    pub id: ForeignFnId,
    pub module: StringId,
    pub class: StringId,
    pub signature: MethodSymbol,
    pub is_static: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SourceSpan {
    pub file: Option<StringId>,
    pub line: u32,
    pub column: u32,
    pub length: u32,
}

/// Opaque resume location. The bytecode lowerer can later associate this with a
/// concrete bytecode PC without making the IR depend on a bytecode format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub struct ResumePoint {
    pub id: ResumeId,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct SnapshotSlot {
    /// Logical interpreter-visible slot. It is intentionally not a physical VM register.
    pub slot: u32,
    pub value: ValueId,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct InlinedFrameState {
    pub function: FuncId,
    pub resume: ResumePoint,
    pub slots: Vec<SnapshotSlot>,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct DeoptSnapshot {
    pub resume: ResumePoint,
    pub slots: Vec<SnapshotSlot>,
    pub inlined_frames: Vec<InlinedFrameState>,
}

impl DeoptSnapshot {
    pub fn new(resume: ResumePoint) -> Self {
        Self {
            resume,
            slots: Vec::new(),
            inlined_frames: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct DeoptPoint {
    pub id: DeoptId,
    pub snapshot: DeoptSnapshot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum BailoutReason {
    TypeMismatch,
    ClassMismatch,
    BoundsCheck,
    NotInt32,
    NotF64,
    NullValue,
    MegamorphicCall,
    InvalidSpeculation,
    Explicit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum EffectKind {
    Read,
    Write,
    Alloc,
    Call,
    Guard,
    Module,
    Class,
    Fiber,
    Foreign,
    Safepoint,
    Barrier,
    Control,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EffectBehavior {
    None,
    /// Consume the current effect and produce a new effect token.
    Chain(EffectKind),
    /// Consume the current effect without producing a successor token.
    Sink(EffectKind),
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct EffectValue {
    pub id: EffectId,
    pub def: EffectDef,
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize)]
pub enum EffectDef {
    Entry,
    BlockParam(BlockId),
    InstResult(InstId, EffectKind),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum IntUnaryOp {
    Neg,
    BitNot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum IntBinOp {
    Add,
    Sub,
    Mul,
    DivS,
    RemS,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    ShrU,
    Sar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum F64UnaryOp {
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum F64BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum CmpKind {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum CallConv {
    Napalm,
    Fast,
    Foreign,
}

/// Static auto-memoization decision produced by the WIR optimizer.
///
/// Keys are always scalar. Shared-result policies additionally require a
/// whole-program proof of unobservable object identity and GC-rooted results.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum MemoizationKind {
    #[default]
    None,
    /// Pure for scalar arguments, but not part of a recursive SCC.
    Pure,
    /// Pure for scalar arguments and recursive (directly or through a pure SCC).
    Recursive,
    /// Recursive pure allocation with globally shareable results.
    RecursiveShared,
    /// Getter of a `computed` property. Not an auto-memoization result: the
    /// lowerer assigns it. The call boundary validates the cached value against
    /// the reactive dependency graph instead of probing a memo table, and the
    /// return stores it in the instance. `cache_slot` is the first of three
    /// consecutive hidden instance slots (cached value, validation epoch,
    /// observer record); it is class-local until the VM relocates it with the
    /// declaring class's field base.
    Reactive { cache_slot: u16 },
}

impl MemoizationKind {
    /// Whether calls must go through the ordinary call boundary (never be
    /// inlined or entered natively without it).
    #[inline]
    pub const fn enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub const fn is_reactive(self) -> bool {
        matches!(self, Self::Reactive { .. })
    }

    /// Whether results live in a scalar-key memo table.
    #[inline]
    pub const fn uses_memo_table(self) -> bool {
        !matches!(self, Self::None | Self::Reactive { .. })
    }

    #[inline]
    pub const fn is_recursive(self) -> bool {
        matches!(self, Self::Recursive | Self::RecursiveShared)
    }

    #[inline]
    pub const fn allows_heap_results(self) -> bool {
        matches!(self, Self::RecursiveShared)
    }
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct Edge {
    pub target: BlockId,
    pub args: Vec<ValueId>,
    pub effect: EffectId,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct SwitchCase {
    pub value: i64,
    pub edge: Edge,
}

/// Mid/high-level Napalm operations.
#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub enum Inst {
    // ----- Control flow -----
    Jump {
        edge: Edge,
    },
    Branch {
        /// Napalm truthiness is applied by lowering; this value is not required to be Bool.
        cond: ValueId,
        then_edge: Edge,
        else_edge: Edge,
    },
    Switch {
        tag: ValueId,
        default_edge: Edge,
        cases: Vec<SwitchCase>,
    },
    Return(ValueId),
    Unreachable,

    // ----- Bookkeeping / tiering -----
    Safepoint,
    OSRPoint,

    // ----- Constants / value movement -----
    Const(Constant),
    Move(ValueId),

    /// Validate and permanently attach a heap contract. This is a write, never
    /// a speculative guard: optimizers must preserve it even if the value is dead.
    BindInterface {
        value: ValueId,
        expected: Type,
        /// Canonical layout when the top-level contract is structural. Nested
        /// contracts are resolved through Program/RuntimeMetadata by Type.
        layout: Option<StructuralLayoutId>,
    },

    // ----- Speculation / deoptimization -----
    GuardType {
        value: ValueId,
        expected: Type,
        deopt: DeoptId,
    },
    GuardClass {
        value: ValueId,
        expected: ClassSet,
        deopt: DeoptId,
    },
    GuardBounds {
        index: ValueId,
        length: ValueId,
        deopt: DeoptId,
    },
    GuardNotNull {
        value: ValueId,
        deopt: DeoptId,
    },
    GuardInt32 {
        value: ValueId,
        deopt: DeoptId,
    },
    GuardF64 {
        value: ValueId,
        deopt: DeoptId,
    },
    Bailout {
        reason: BailoutReason,
        deopt: DeoptId,
    },

    // ----- Napalm dispatch / calls -----
    /// Generic Napalm method dispatch. This is the semantic operation produced by
    /// the frontend for ordinary method calls and operators.
    Invoke {
        site: SiteId,
        receiver: ValueId,
        method: MethodSymbol,
        args: Vec<ValueId>,
    },
    /// `super.method(...)`; lookup starts at the superclass of `home_class`.
    InvokeSuper {
        site: SiteId,
        home_class: ClassId,
        receiver: ValueId,
        method: MethodSymbol,
        args: Vec<ValueId>,
    },
    /// Known internal target after devirtualization or for compiler-generated calls.
    CallDirect {
        conv: CallConv,
        callee: FuncId,
        args: Vec<ValueId>,
    },
    /// Known closure value after proving the callee is a closure.
    CallClosure {
        conv: CallConv,
        closure: ValueId,
        args: Vec<ValueId>,
    },
    /// Launch a closure marked `concurrent` on the isolated worker pool. The
    /// result is always a Promise; arguments cross the boundary through the
    /// structured-copy transport and never expose caller heap objects.
    Launch {
        closure: ValueId,
        args: Vec<ValueId>,
    },
    /// Tail-position generic Napalm dispatch. Semantically identical to
    /// `return receiver.method(args...)`, but represented as a terminator so the
    /// interpreter/JIT may reuse or elide the current frame.
    TailInvoke {
        site: SiteId,
        receiver: ValueId,
        method: MethodSymbol,
        args: Vec<ValueId>,
    },
    /// Tail-position `super.method(...)`.
    TailInvokeSuper {
        site: SiteId,
        home_class: ClassId,
        receiver: ValueId,
        method: MethodSymbol,
        args: Vec<ValueId>,
    },
    /// Tail-position call to a statically known internal function.
    TailCallDirect {
        conv: CallConv,
        callee: FuncId,
        args: Vec<ValueId>,
    },
    /// Tail-position call through a proven closure value.
    TailCallClosure {
        conv: CallConv,
        closure: ValueId,
        args: Vec<ValueId>,
    },
    /// Call a core VM primitive. The primitive table is runtime-owned.
    CallPrimitive {
        primitive: PrimitiveId,
        args: Vec<ValueId>,
    },
    /// Direct host/foreign call after foreign binding resolution.
    CallForeign {
        foreign: ForeignFnId,
        args: Vec<ValueId>,
    },

    // ----- Classes / instances -----
    /// Creates the runtime class object for a Napalm class declaration.
    CreateClass {
        class: ClassId,
        superclass: Option<ValueId>,
    },
    /// Binds a compiled Napalm method to a class object.
    BindMethod {
        class: ValueId,
        method: MethodSymbol,
        function: FuncId,
        is_static: bool,
    },
    /// Binds a host/foreign method to a class object.
    BindForeignMethod {
        class: ValueId,
        method: MethodSymbol,
        foreign: ForeignFnId,
        is_static: bool,
    },
    AllocInstance {
        class: ClassId,
    },
    AllocForeign {
        class: ClassId,
        size: ValueId,
    },
    /// Loads an instance field. `slot` is local to Function::field_owner in WIR
    /// and is relocated to an absolute fixed-layout slot by runtime class linking.
    LoadField {
        object: ValueId,
        slot: FieldSlot,
    },
    /// Stores an instance field; slot relocation follows LoadField semantics.
    StoreField {
        object: ValueId,
        slot: FieldSlot,
        value: ValueId,
    },
    LoadStaticField {
        class: ValueId,
        slot: StaticFieldSlot,
    },
    StoreStaticField {
        class: ValueId,
        slot: StaticFieldSlot,
        value: ValueId,
    },
    IsInstance {
        value: ValueId,
        class: ValueId,
    },

    // ----- Modules -----
    ImportModule {
        module_name: StringId,
    },
    ImportVariable {
        module: ValueId,
        variable_name: StringId,
    },
    LoadModuleVar {
        module: ModuleId,
        slot: ModuleSlot,
    },
    StoreModuleVar {
        module: ModuleId,
        slot: ModuleSlot,
        value: ValueId,
    },

    // ----- Closures / captured mutable state -----
    /// Allocates a shared mutable cell. Captured mutable locals are rewritten to
    /// cell accesses before closure construction.
    AllocCell {
        initial: ValueId,
    },
    LoadCell {
        cell: ValueId,
    },
    StoreCell {
        cell: ValueId,
        value: ValueId,
    },
    /// Captures are ordered exactly as the callee's `Function::captures` table.
    MakeClosure {
        function: FuncId,
        captures: Vec<ValueId>,
    },

    // ----- Destructuring and spread -----
    /// Append a List directly; returns false without modifying it for other
    /// iterables, which the lowerer handles through the ordinary iterator protocol.
    ListSpread { list: ValueId, source: ValueId },
    MapSpread { map: ValueId, source: ValueId },
    DestructureCheck { source: ValueId, is_array: bool },
    DestructureGet { source: ValueId, key: ValueId },
    DestructureRest { source: ValueId, key: ValueId },
    /// Arguments have already been evaluated, in order, into a List. The method
    /// signature's arity is selected at runtime after checking the ABI limit.
    InvokeSpread {
        receiver: ValueId,
        method: MethodSymbol,
        arguments: ValueId,
        home_class: Option<ClassId>,
    },

    // ----- Lists -----
    AllocList {
        capacity: Option<ValueId>,
    },
    ListLen {
        list: ValueId,
    },
    ListGet {
        list: ValueId,
        index: ValueId,
    },
    ListSet {
        list: ValueId,
        index: ValueId,
        value: ValueId,
    },
    ListAppend {
        list: ValueId,
        value: ValueId,
    },
    ListInsert {
        list: ValueId,
        index: ValueId,
        value: ValueId,
    },
    ListRemoveAt {
        list: ValueId,
        index: ValueId,
    },

    // ----- Maps -----
    AllocMap,
    MapLen {
        map: ValueId,
    },
    MapGet {
        map: ValueId,
        key: ValueId,
    },
    /// Structural property access. `slot` is logical within `layout`; runtime
    /// shape families translate it to the concrete hidden-shape slot. `key` is
    /// retained for bytecode fallback, diagnostics and dictionary-mode semantics.
    LoadProperty {
        object: ValueId,
        key: ValueId,
        layout: StructuralLayoutId,
        slot: PropertySlotId,
    },
    /// Returns the existing value, or inserts and returns `value` in one lookup.
    /// Sets pass their element as both key and value.
    MapLookupOrInsert { map: ValueId, key: ValueId, value: ValueId },
    MapSet {
        map: ValueId,
        key: ValueId,
        value: ValueId,
    },
    StoreProperty {
        object: ValueId,
        key: ValueId,
        value: ValueId,
        layout: StructuralLayoutId,
        slot: PropertySlotId,
    },
    /// PEA rematerialization helper for optional structural properties. The
    /// property is inserted only when `present` is true. This preserves the
    /// semantic difference between an absent optional field and a present field
    /// containing null without forcing PEA to synthesize control-flow blocks.
    StorePropertyIfPresent {
        object: ValueId,
        key: ValueId,
        value: ValueId,
        present: ValueId,
        layout: StructuralLayoutId,
        slot: PropertySlotId,
    },
    MapRemove {
        map: ValueId,
        key: ValueId,
    },

    // ----- Strings -----
    StringLen {
        string: ValueId,
    },
    StringConcat {
        left: ValueId,
        right: ValueId,
    },
    StringSlice {
        string: ValueId,
        start: ValueId,
        count: ValueId,
    },
    StringCodePointAt {
        string: ValueId,
        index: ValueId,
    },

    // ----- Ranges -----
    MakeRange {
        from: ValueId,
        to: ValueId,
        inclusive: bool,
    },

    // ----- Specialized numeric representation operations -----
    IntUnary {
        op: IntUnaryOp,
        value: ValueId,
    },
    IntBin {
        op: IntBinOp,
        left: ValueId,
        right: ValueId,
    },
    F64Unary {
        op: F64UnaryOp,
        value: ValueId,
    },
    F64Bin {
        op: F64BinOp,
        left: ValueId,
        right: ValueId,
    },
    CmpInt {
        kind: CmpKind,
        left: ValueId,
        right: ValueId,
    },
    CmpF64 {
        kind: CmpKind,
        left: ValueId,
        right: ValueId,
    },
    RefEq {
        left: ValueId,
        right: ValueId,
    },
    NumToInt32 {
        value: ValueId,
    },
    NumToF64 {
        value: ValueId,
    },
    Int32ToNum {
        value: ValueId,
    },
    F64ToNum {
        value: ValueId,
    },

    // ----- Async / promises -----
    /// Suspends the current async execution if `promise` is pending. A fulfilled
    /// promise produces its value immediately; rejection propagates through the
    /// current async task.
    Await {
        promise: ValueId,
    },

    // ----- Fibers -----
    MakeFiber {
        closure: ValueId,
    },
    FiberCall {
        fiber: ValueId,
        argument: ValueId,
    },
    FiberTry {
        fiber: ValueId,
        argument: ValueId,
    },
    FiberTransfer {
        fiber: ValueId,
        argument: ValueId,
    },
    FiberTransferError {
        fiber: ValueId,
        error: ValueId,
    },
    FiberYield {
        value: ValueId,
    },
    FiberSuspend,
    FiberAbort {
        error: ValueId,
    },

    // ----- GC lowering hooks -----
    /// Optional explicit barrier pseudo-op. Normal stores are still marked as
    /// writes; a GC lowering pass may insert this when required by the collector.
    WriteBarrier {
        object: ValueId,
        value: ValueId,
    },
    /// Optional explicit read barrier pseudo-op for collectors that require it.
    /// It returns the forwarded/usable reference and therefore has one result.
    ReadBarrier {
        object: ValueId,
    },
}

impl Inst {
    pub fn effect_behavior(&self) -> EffectBehavior {
        use EffectBehavior as B;
        use EffectKind as E;
        use Inst::*;

        match self {
            BindInterface { .. } => B::Chain(E::Write),
            ListSpread { .. } | MapSpread { .. } => B::Chain(E::Write),
            DestructureRest { .. } => B::Chain(E::Alloc),
            DestructureCheck { .. } => B::Chain(E::Guard),
            DestructureGet { .. } => B::Chain(E::Read),
            InvokeSpread { .. } => B::Chain(E::Call),
            Return(_) | Unreachable => B::Sink(E::Control),
            TailInvoke { .. }
            | TailInvokeSuper { .. }
            | TailCallDirect { .. }
            | TailCallClosure { .. } => B::Sink(E::Call),
            Bailout { .. } => B::Sink(E::Guard),
            FiberAbort { .. } => B::Sink(E::Fiber),

            Safepoint | OSRPoint => B::Chain(E::Safepoint),

            GuardType { .. }
            | GuardClass { .. }
            | GuardBounds { .. }
            | GuardNotNull { .. }
            | GuardInt32 { .. }
            | GuardF64 { .. } => B::Chain(E::Guard),

            Invoke { .. }
            | InvokeSuper { .. }
            | CallDirect { .. }
            | CallClosure { .. }
            | Launch { .. }
            | CallPrimitive { .. } => B::Chain(E::Call),

            CallForeign { .. } => B::Chain(E::Foreign),

            CreateClass { .. } => B::Chain(E::Alloc),
            BindMethod { .. } | BindForeignMethod { .. } => B::Chain(E::Class),
            AllocInstance { .. } | AllocForeign { .. } => B::Chain(E::Alloc),
            LoadField { .. } | LoadStaticField { .. } => B::Chain(E::Read),
            StoreField { .. } | StoreStaticField { .. } => B::Chain(E::Write),

            ImportModule { .. }
            | ImportVariable { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. } => B::Chain(E::Module),

            AllocCell { .. } | MakeClosure { .. } => B::Chain(E::Alloc),
            LoadCell { .. } => B::Chain(E::Read),
            StoreCell { .. } => B::Chain(E::Write),

            AllocList { .. }
            | AllocMap
            | StringConcat { .. }
            | StringSlice { .. }
            | MakeRange { .. } => B::Chain(E::Alloc),
            ListLen { .. }
            | ListGet { .. }
            | MapLen { .. }
            | MapGet { .. }
            | LoadProperty { .. }
            | StringCodePointAt { .. } => B::Chain(E::Read),
            ListSet { .. }
            | ListAppend { .. }
            | ListInsert { .. }
            | ListRemoveAt { .. }
            | MapSet { .. }
            | StoreProperty { .. }
            | StorePropertyIfPresent { .. }
            | MapLookupOrInsert { .. } | MapRemove { .. } => B::Chain(E::Write),

            Await { .. } => B::Chain(E::Fiber),
            MakeFiber { .. } => B::Chain(E::Alloc),
            FiberCall { .. }
            | FiberTry { .. }
            | FiberTransfer { .. }
            | FiberTransferError { .. }
            | FiberYield { .. }
            | FiberSuspend => B::Chain(E::Fiber),

            WriteBarrier { .. } | ReadBarrier { .. } => B::Chain(E::Barrier),

            Jump { .. }
            | Branch { .. }
            | Switch { .. }
            | Const(_)
            | Move(_)
            | IsInstance { .. }
            | StringLen { .. }
            | IntUnary { .. }
            | IntBin { .. }
            | F64Unary { .. }
            | F64Bin { .. }
            | CmpInt { .. }
            | CmpF64 { .. }
            | RefEq { .. }
            | NumToInt32 { .. }
            | NumToF64 { .. }
            | Int32ToNum { .. }
            | F64ToNum { .. } => B::None,
        }
    }

    pub fn effect_kind(&self) -> Option<EffectKind> {
        match self.effect_behavior() {
            EffectBehavior::None => None,
            EffectBehavior::Chain(kind) | EffectBehavior::Sink(kind) => Some(kind),
        }
    }

    /// Returns whether evaluating this instruction may transfer control through
    /// Napalm's structured exception machinery.
    ///
    /// This is intentionally about *language/runtime exceptions*, not every
    /// operation that has side effects, allocates, reaches a safepoint, or may
    /// deoptimize. Escape analysis uses this predicate to decide whether a
    /// virtual object must remain materialized when it is live across a protected
    /// instruction. False positives only inhibit scalar replacement; false
    /// negatives can make exceptional snapshots observe an object that no longer
    /// exists, so uncertain dynamic operations belong on the conservative side.
    #[inline]
    pub fn may_throw(&self) -> bool {
        use Inst::*;

        matches!(
            self,
            BindInterface { .. }
                | ListSpread { .. } | MapSpread { .. } | DestructureGet { .. }
                | DestructureRest { .. } | DestructureCheck { .. } | InvokeSpread { .. } |
            // Arbitrary Napalm/host code may raise, and call setup itself can fail.
            Invoke { .. }
                | InvokeSuper { .. }
                | CallDirect { .. }
                | CallClosure { .. }
                | Launch { .. }
                | TailInvoke { .. }
                | TailInvokeSuper { .. }
                | TailCallDirect { .. }
                | TailCallClosure { .. }
                | CallPrimitive { .. }
                | CallForeign { .. }

                // Dynamic class operations validate their runtime operands.
                | CreateClass { .. }
                | BindMethod { .. }
                | BindForeignMethod { .. }
                | AllocForeign { .. }
                | LoadField { .. }
                | StoreField { .. }
                | LoadStaticField { .. }
                | StoreStaticField { .. }

                // Importing can execute another module body; importing a missing
                // module/export is also a catchable runtime error.
                | ImportModule { .. }
                | ImportVariable { .. }

                // These validate that the dynamic operand has the expected heap
                // representation.
                | LoadCell { .. }
                | StoreCell { .. }

                // Collection operations can reject bad receivers/indices/keys.
                | AllocList { capacity: Some(_) }
                | ListLen { .. }
                | ListGet { .. }
                | ListSet { .. }
                | ListAppend { .. }
                | ListInsert { .. }
                | ListRemoveAt { .. }
                | MapLen { .. }
                | MapGet { .. }
                | LoadProperty { .. }
                | MapSet { .. }
                | StoreProperty { .. }
                | StorePropertyIfPresent { .. }
                | MapLookupOrInsert { .. }
                | MapRemove { .. }

                // String operations validate dynamic operands and bounds.
                | StringLen { .. }
                | StringConcat { .. }
                | StringSlice { .. }
                | StringCodePointAt { .. }

                // Promise rejection and fiber errors are explicit exceptional
                // control-flow sources.
                | Await { .. }
                | MakeFiber { .. }
                | FiberCall { .. }
                | FiberTry { .. }
                | FiberTransfer { .. }
                | FiberTransferError { .. }
                | FiberYield { .. }
                | FiberSuspend
                | FiberAbort { .. }
        )
    }

    pub fn result_count(&self) -> usize {
        use Inst::*;

        match self {
            MapSpread { .. } => 0,
            ListSpread { .. } | DestructureGet { .. } | DestructureRest { .. }
            | DestructureCheck { .. } | InvokeSpread { .. } => 1,
            Jump { .. }
            | Branch { .. }
            | Switch { .. }
            | Return(_)
            | Unreachable
            | TailInvoke { .. }
            | TailInvokeSuper { .. }
            | TailCallDirect { .. }
            | TailCallClosure { .. }
            | Safepoint
            | OSRPoint
            | GuardBounds { .. }
            | Bailout { .. }
            | BindMethod { .. }
            | BindForeignMethod { .. }
            | StoreField { .. }
            | StoreStaticField { .. }
            | StoreModuleVar { .. }
            | StoreCell { .. }
            | ListSet { .. }
            | ListAppend { .. }
            | ListInsert { .. }
            | MapSet { .. }
            | StoreProperty { .. }
            | StorePropertyIfPresent { .. }
            | FiberAbort { .. }
            | WriteBarrier { .. } => 0,

            Const(_)
            | Move(_)
            | BindInterface { .. }
            | GuardType { .. }
            | GuardClass { .. }
            | GuardNotNull { .. }
            | GuardInt32 { .. }
            | GuardF64 { .. }
            | Invoke { .. }
            | InvokeSuper { .. }
            | CallDirect { .. }
            | CallClosure { .. }
            | Launch { .. }
            | CallPrimitive { .. }
            | CallForeign { .. }
            | CreateClass { .. }
            | AllocInstance { .. }
            | AllocForeign { .. }
            | LoadField { .. }
            | LoadStaticField { .. }
            | IsInstance { .. }
            | ImportModule { .. }
            | ImportVariable { .. }
            | LoadModuleVar { .. }
            | AllocCell { .. }
            | LoadCell { .. }
            | MakeClosure { .. }
            | AllocList { .. }
            | ListLen { .. }
            | ListGet { .. }
            | ListRemoveAt { .. }
            | AllocMap
            | MapLen { .. }
            | MapGet { .. }
            | LoadProperty { .. }
            | MapLookupOrInsert { .. }
                | MapRemove { .. }
            | StringLen { .. }
            | StringConcat { .. }
            | StringSlice { .. }
            | StringCodePointAt { .. }
            | MakeRange { .. }
            | IntUnary { .. }
            | IntBin { .. }
            | F64Unary { .. }
            | F64Bin { .. }
            | CmpInt { .. }
            | CmpF64 { .. }
            | RefEq { .. }
            | NumToInt32 { .. }
            | NumToF64 { .. }
            | Int32ToNum { .. }
            | F64ToNum { .. }
            | Await { .. }
            | MakeFiber { .. }
            | FiberCall { .. }
            | FiberTry { .. }
            | FiberTransfer { .. }
            | FiberTransferError { .. }
            | FiberYield { .. }
            | FiberSuspend
            | ReadBarrier { .. } => 1,
        }
    }

    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            Inst::Jump { .. }
                | Inst::Branch { .. }
                | Inst::Switch { .. }
                | Inst::Return(_)
                | Inst::TailInvoke { .. }
                | Inst::TailInvokeSuper { .. }
                | Inst::TailCallDirect { .. }
                | Inst::TailCallClosure { .. }
                | Inst::Bailout { .. }
                | Inst::Unreachable
                | Inst::FiberAbort { .. }
        )
    }

    pub fn edges(&self) -> SmallVec<[&Edge; 2]> {
        match self {
            Inst::Jump { edge } => SmallVec::from_slice(&[edge]),
            Inst::Branch {
                then_edge,
                else_edge,
                ..
            } => SmallVec::from_slice(&[then_edge, else_edge]),
            Inst::Switch {
                default_edge,
                cases,
                ..
            } => {
                let mut edges = SmallVec::<[&Edge; 2]>::with_capacity(cases.len() + 1);
                edges.push(default_edge);
                edges.extend(cases.iter().map(|case| &case.edge));
                edges
            }
            _ => SmallVec::new(),
        }
    }

    pub fn operands(&self) -> SmallVec<[ValueId; 4]> {
        use Inst::*;

        let mut out = SmallVec::<[ValueId; 4]>::new();
        match self {
            DestructureCheck { source, .. } => out.push(*source),
            ListSpread { list: left, source: right }
            | MapSpread { map: left, source: right }
            | DestructureGet { source: left, key: right }
            | DestructureRest { source: left, key: right }
            | InvokeSpread { receiver: left, arguments: right, .. } => {
                out.push(*left);
                out.push(*right);
            }
            Jump { edge } => out.extend_from_slice(&edge.args),
            Branch {
                cond,
                then_edge,
                else_edge,
            } => {
                out.push(*cond);
                out.extend_from_slice(&then_edge.args);
                out.extend_from_slice(&else_edge.args);
            }
            Switch {
                tag,
                default_edge,
                cases,
            } => {
                out.push(*tag);
                out.extend_from_slice(&default_edge.args);
                for case in cases {
                    out.extend_from_slice(&case.edge.args);
                }
            }
            Return(value) => out.push(*value),
            Unreachable | Safepoint | OSRPoint | Const(_) | FiberSuspend | AllocMap => {}
            Move(value) => out.push(*value),
            BindInterface { value, .. } | GuardType { value, .. }
            | GuardClass { value, .. }
            | GuardNotNull { value, .. }
            | GuardInt32 { value, .. }
            | GuardF64 { value, .. }
            | IntUnary { value, .. }
            | F64Unary { value, .. }
            | NumToInt32 { value }
            | NumToF64 { value }
            | Int32ToNum { value }
            | F64ToNum { value }
            | Await { promise: value }
            | FiberYield { value }
            | ReadBarrier { object: value } => out.push(*value),
            GuardBounds { index, length, .. } => {
                out.push(*index);
                out.push(*length);
            }
            Bailout { .. } => {}
            Invoke {
                receiver, args, ..
            }
            | InvokeSuper {
                receiver, args, ..
            }
            | TailInvoke {
                receiver, args, ..
            }
            | TailInvokeSuper {
                receiver, args, ..
            } => {
                out.push(*receiver);
                out.extend_from_slice(args);
            }
            CallDirect { args, .. }
            | TailCallDirect { args, .. }
            | CallPrimitive { args, .. }
            | CallForeign { args, .. } => out.extend_from_slice(args),
            CallClosure { closure, args, .. }
            | Launch { closure, args }
            | TailCallClosure { closure, args, .. } => {
                out.push(*closure);
                out.extend_from_slice(args);
            }
            CreateClass { superclass, .. } => {
                if let Some(superclass) = superclass {
                    out.push(*superclass);
                }
            }
            BindMethod { class, .. } | BindForeignMethod { class, .. } => out.push(*class),
            AllocInstance { .. } => {}
            AllocForeign { size, .. } => out.push(*size),
            LoadField { object, .. } => out.push(*object),
            StoreField { object, value, .. } => {
                out.push(*object);
                out.push(*value);
            }
            LoadStaticField { class, .. } => out.push(*class),
            StoreStaticField { class, value, .. } => {
                out.push(*class);
                out.push(*value);
            }
            IsInstance { value, class } => {
                out.push(*value);
                out.push(*class);
            }
            ImportModule { .. } => {}
            ImportVariable { module, .. } => out.push(*module),
            LoadModuleVar { .. } => {}
            StoreModuleVar { value, .. } => out.push(*value),
            AllocCell { initial } => out.push(*initial),
            LoadCell { cell } => out.push(*cell),
            StoreCell { cell, value } => {
                out.push(*cell);
                out.push(*value);
            }
            MakeClosure { captures, .. } => out.extend_from_slice(captures),
            AllocList { capacity } => {
                if let Some(capacity) = capacity {
                    out.push(*capacity);
                }
            }
            ListLen { list } => out.push(*list),
            ListGet { list, index } | ListRemoveAt { list, index } => {
                out.push(*list);
                out.push(*index);
            }
            ListSet { list, index, value } | ListInsert { list, index, value } => {
                out.push(*list);
                out.push(*index);
                out.push(*value);
            }
            ListAppend { list, value } => {
                out.push(*list);
                out.push(*value);
            }
            MapLen { map } => out.push(*map),
            MapGet { map, key } | MapRemove { map, key } => {
                out.push(*map);
                out.push(*key);
            }
            LoadProperty { object, key, .. } => {
                out.push(*object);
                out.push(*key);
            }
            MapLookupOrInsert { map, key, value } | MapSet { map, key, value } => {
                out.push(*map);
                out.push(*key);
                out.push(*value);
            }
            StoreProperty { object, key, value, .. } => {
                out.push(*object);
                out.push(*key);
                out.push(*value);
            }
            StorePropertyIfPresent { object, key, value, present, .. } => {
                out.push(*object);
                out.push(*key);
                out.push(*value);
                out.push(*present);
            }
            StringLen { string } => out.push(*string),
            StringConcat { left, right }
            | IntBin { left, right, .. }
            | F64Bin { left, right, .. }
            | CmpInt { left, right, .. }
            | CmpF64 { left, right, .. }
            | RefEq { left, right } => {
                out.push(*left);
                out.push(*right);
            }
            StringSlice {
                string,
                start,
                count,
            } => {
                out.push(*string);
                out.push(*start);
                out.push(*count);
            }
            StringCodePointAt { string, index } => {
                out.push(*string);
                out.push(*index);
            }
            MakeRange { from, to, .. } => {
                out.push(*from);
                out.push(*to);
            }
            MakeFiber { closure } => out.push(*closure),
            FiberCall { fiber, argument }
            | FiberTry { fiber, argument }
            | FiberTransfer { fiber, argument } => {
                out.push(*fiber);
                out.push(*argument);
            }
            FiberTransferError { fiber, error } => {
                out.push(*fiber);
                out.push(*error);
            }
            FiberAbort { error } => out.push(*error),
            WriteBarrier { object, value } => {
                out.push(*object);
                out.push(*value);
            }
        }
        out
    }

    /// Visits every data SSA operand in-place.
    ///
    /// This is the mutation counterpart to `operands()` and is intentionally
    /// centralized here so optimizer passes do not need to duplicate the full
    /// instruction-shape match every time they perform RAUW/copy propagation.
    pub fn for_each_operand_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        use Inst::*;

        match self {
            DestructureCheck { source, .. } => f(source),
            ListSpread { list: left, source: right }
            | MapSpread { map: left, source: right }
            | DestructureGet { source: left, key: right }
            | DestructureRest { source: left, key: right }
            | InvokeSpread { receiver: left, arguments: right, .. } => {
                f(left);
                f(right);
            }
            Jump { edge } => {
                for value in &mut edge.args {
                    f(value);
                }
            }
            Branch {
                cond,
                then_edge,
                else_edge,
            } => {
                f(cond);
                for value in &mut then_edge.args {
                    f(value);
                }
                for value in &mut else_edge.args {
                    f(value);
                }
            }
            Switch {
                tag,
                default_edge,
                cases,
            } => {
                f(tag);
                for value in &mut default_edge.args {
                    f(value);
                }
                for case in cases {
                    for value in &mut case.edge.args {
                        f(value);
                    }
                }
            }
            Return(value) => f(value),
            Unreachable | Safepoint | OSRPoint | Const(_) | FiberSuspend | AllocMap => {}
            Move(value) => f(value),
            BindInterface { value, .. } | GuardType { value, .. }
            | GuardClass { value, .. }
            | GuardNotNull { value, .. }
            | GuardInt32 { value, .. }
            | GuardF64 { value, .. }
            | IntUnary { value, .. }
            | F64Unary { value, .. }
            | NumToInt32 { value }
            | NumToF64 { value }
            | Int32ToNum { value }
            | F64ToNum { value }
            | Await { promise: value }
            | FiberYield { value }
            | ReadBarrier { object: value } => f(value),
            GuardBounds { index, length, .. } => {
                f(index);
                f(length);
            }
            Bailout { .. } => {}
            Invoke {
                receiver, args, ..
            }
            | InvokeSuper {
                receiver, args, ..
            }
            | TailInvoke {
                receiver, args, ..
            }
            | TailInvokeSuper {
                receiver, args, ..
            } => {
                f(receiver);
                for value in args {
                    f(value);
                }
            }
            CallDirect { args, .. }
            | TailCallDirect { args, .. }
            | CallPrimitive { args, .. }
            | CallForeign { args, .. } => {
                for value in args {
                    f(value);
                }
            }
            CallClosure { closure, args, .. }
            | Launch { closure, args }
            | TailCallClosure { closure, args, .. } => {
                f(closure);
                for value in args {
                    f(value);
                }
            }
            CreateClass { superclass, .. } => {
                if let Some(superclass) = superclass {
                    f(superclass);
                }
            }
            BindMethod { class, .. } | BindForeignMethod { class, .. } => f(class),
            AllocInstance { .. } => {}
            AllocForeign { size, .. } => f(size),
            LoadField { object, .. } => f(object),
            StoreField { object, value, .. } => {
                f(object);
                f(value);
            }
            LoadStaticField { class, .. } => f(class),
            StoreStaticField { class, value, .. } => {
                f(class);
                f(value);
            }
            IsInstance { value, class } => {
                f(value);
                f(class);
            }
            ImportModule { .. } => {}
            ImportVariable { module, .. } => f(module),
            LoadModuleVar { .. } => {}
            StoreModuleVar { value, .. } => f(value),
            AllocCell { initial } => f(initial),
            LoadCell { cell } => f(cell),
            StoreCell { cell, value } => {
                f(cell);
                f(value);
            }
            MakeClosure { captures, .. } => {
                for value in captures {
                    f(value);
                }
            }
            AllocList { capacity } => {
                if let Some(capacity) = capacity {
                    f(capacity);
                }
            }
            ListLen { list } => f(list),
            ListGet { list, index } | ListRemoveAt { list, index } => {
                f(list);
                f(index);
            }
            ListSet { list, index, value } | ListInsert { list, index, value } => {
                f(list);
                f(index);
                f(value);
            }
            ListAppend { list, value } => {
                f(list);
                f(value);
            }
            MapLen { map } => f(map),
            MapGet { map, key } | MapRemove { map, key } => {
                f(map);
                f(key);
            }
            LoadProperty { object, key, .. } => {
                f(object);
                f(key);
            }
            MapLookupOrInsert { map, key, value } | MapSet { map, key, value } => {
                f(map);
                f(key);
                f(value);
            }
            StoreProperty { object, key, value, .. } => {
                f(object);
                f(key);
                f(value);
            }
            StorePropertyIfPresent { object, key, value, present, .. } => {
                f(object);
                f(key);
                f(value);
                f(present);
            }
            StringLen { string } => f(string),
            StringConcat { left, right }
            | IntBin { left, right, .. }
            | F64Bin { left, right, .. }
            | CmpInt { left, right, .. }
            | CmpF64 { left, right, .. }
            | RefEq { left, right } => {
                f(left);
                f(right);
            }
            StringSlice {
                string,
                start,
                count,
            } => {
                f(string);
                f(start);
                f(count);
            }
            StringCodePointAt { string, index } => {
                f(string);
                f(index);
            }
            MakeRange { from, to, .. } => {
                f(from);
                f(to);
            }
            MakeFiber { closure } => f(closure),
            FiberCall { fiber, argument }
            | FiberTry { fiber, argument }
            | FiberTransfer { fiber, argument } => {
                f(fiber);
                f(argument);
            }
            FiberTransferError { fiber, error } => {
                f(fiber);
                f(error);
            }
            FiberAbort { error } => f(error),
            WriteBarrier { object, value } => {
                f(object);
                f(value);
            }
        }
    }

    /// Replaces all occurrences of one SSA data operand in this instruction.
    #[inline]
    pub fn replace_operand(&mut self, from: ValueId, to: ValueId) -> usize {
        if from == to {
            return 0;
        }

        let mut replaced = 0usize;
        self.for_each_operand_mut(|operand| {
            if *operand == from {
                *operand = to;
                replaced += 1;
            }
        });
        replaced
    }

}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct Node {
    pub id: InstId,
    pub kind: Inst,
    /// Almost every instruction yields zero or one SSA value; keep that inline
    /// (same 24-byte footprint as a Vec) instead of one heap block per node.
    pub results: SmallVec<[ValueId; 1]>,
    pub effect_in: Option<EffectId>,
    pub effect_out: Option<EffectId>,
    pub source: Option<SourceSpan>,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct Value {
    pub id: ValueId,
    pub ty: Type,
    pub def: ValueDef,
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize)]
pub enum ValueDef {
    InstResult(InstId, u8),
    BlockParam(BlockId, u16),
    CaptureParam(u16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub enum CaptureMode {
    ByValue,
    /// The captured value is a `Type::Cell` and mutations go through the cell.
    ByCell,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct CaptureParam {
    pub value: ValueId,
    pub ty: Type,
    pub mode: CaptureMode,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct Block {
    pub id: BlockId,
    pub params: Vec<ValueId>,
    pub effect: EffectId,
    pub insts: Vec<InstId>,
    pub sealed: bool,
}

#[derive(Clone, Debug, Default)]
#[derive(serde::Serialize)]
pub struct CallSiteProfile {
    pub receiver_classes: Vec<(ClassId, u64)>,
    pub targets: Vec<(FuncId, u64)>,
}

#[derive(Clone, Copy, Debug, Default)]
#[derive(serde::Serialize)]
pub struct NumericProfile {
    pub int32_hits: u64,
    pub f64_hits: u64,
    pub other_hits: u64,
}

#[derive(Clone, Debug, Default)]
#[derive(serde::Serialize)]
pub struct ProfileData {
    #[serde(serialize_with = "serialize_hir_map")]
    pub block_counters: HashMap<BlockId, u64>,
    #[serde(serialize_with = "serialize_hir_map")]
    pub call_sites: HashMap<SiteId, CallSiteProfile>,
    #[serde(serialize_with = "serialize_hir_map")]
    pub numeric_sites: HashMap<InstId, NumericProfile>,
}

/// Zero-cost exception region used by structured `try`/`catch` and deferred cleanup.
///
/// `protected_blocks` are ordinary SSA blocks whose throwing runtime operations
/// transfer control to `handler`. `error` is a block parameter of `handler`; the
/// bytecode backend assigns it a physical register and the interpreter writes the
/// thrown Napalm value there on handler entry. `depth` resolves nested overlapping
/// regions without putting enter/leave opcodes on the hot path.
#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct ExceptionRegion {
    pub protected_blocks: Vec<BlockId>,
    pub handler: BlockId,
    pub error: ValueId,
    pub depth: u16,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct Function {
    pub id: FuncId,
    pub module: ModuleId,
    pub kind: FunctionKind,
    /// NapalmJIT extension: async functions return a Promise when called and may
    /// contain `Await` instructions. The ordinary FunctionKind remains unchanged
    /// so method/receiver ABI rules stay identical.
    pub is_async: bool,
    /// Concurrent functions are isolated worker entrypoints. Ordinary calls to
    /// them are rejected by the runtime; `launch` is the only legal entry path.
    pub is_concurrent: bool,
    /// Auto-memoization classification computed after WIR optimization.
    pub memoization: MemoizationKind,
    /// Class whose instance-field layout this function was compiled against.
    ///
    /// This is set for methods and for closures lexically nested inside methods.
    /// Their FieldSlot operands are local to this declaring class and are
    /// relocated to absolute offsets when the runtime class is linked.
    pub field_owner: Option<ClassId>,
    pub signature: Signature,
    pub entry: BlockId,
    pub blocks: Vec<Block>,
    pub nodes: Vec<Node>,
    pub values: Vec<Value>,
    pub effects: Vec<EffectValue>,
    pub captures: Vec<CaptureParam>,
    pub deopts: Vec<DeoptPoint>,
    /// Structured exception metadata. It is side-table-only: normal execution
    /// pays no bytecode dispatch cost merely for being inside a try/defer region.
    pub exception_regions: Vec<ExceptionRegion>,
    pub profiles: ProfileData,
    /// Build-only provenance of an AOT call-site specialization clone. The
    /// clone keeps the generic function's source name (stack traces, closures'
    /// `toString`), so optimizers identify and deduplicate clones through this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specialization: Option<SpecializationOrigin>,
}

/// Generic function a specialization clone was copied from and the canonical,
/// interned description of the call-site facts it was specialized for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive(serde::Serialize)]
pub struct SpecializationOrigin {
    pub origin: FuncId,
    pub facts: StringId,
}

impl Function {
    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.blocks.get(id.0 as usize).filter(|block| block.id == id)
    }

    pub fn node(&self, id: InstId) -> Option<&Node> {
        self.nodes.get(id.0 as usize).filter(|node| node.id == id)
    }

    pub fn value(&self, id: ValueId) -> Option<&Value> {
        self.values.get(id.0 as usize).filter(|value| value.id == id)
    }

    pub fn effect(&self, id: EffectId) -> Option<&EffectValue> {
        self.effects.get(id.0 as usize).filter(|effect| effect.id == id)
    }
}

/// Source declaration identity. A `type Alias = InterfaceName` remains a
/// DefineType even when its resolved structural value is an Interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[derive(serde::Serialize)]
pub enum ContractDeclarationKind {
    Interface,
    Type,
}

#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct ContractDeclaration {
    pub module: ModuleId,
    pub name: StringId,
    pub contract: Type,
    pub kind: ContractDeclarationKind,
}

#[derive(Default)]
#[derive(serde::Serialize)]
pub struct Program {
    next_func: u32,
    next_module: u32,
    next_class: u32,
    next_site: u32,
    next_foreign: u32,
    next_primitive: u32,
    next_resume: u32,

    pub functions: Vec<Function>,
    #[serde(skip)]
    function_index: HashMap<FuncId, usize>,
    pub modules: Vec<ModuleInfo>,
    #[serde(skip)]
    module_index: HashMap<ModuleId, usize>,
    pub classes: Vec<ClassInfo>,
    #[serde(skip)]
    class_index: HashMap<ClassId, usize>,
    pub foreign_functions: Vec<ForeignFunctionInfo>,
    pub structural_layouts: Vec<StructuralLayoutInfo>,
    #[serde(skip)]
    structural_layout_index: HashMap<Type, StructuralLayoutId>,
    /// Source names of declared interfaces and type aliases with their
    /// resolved contract, so the runtime can name contracts (`typeof`).
    pub contract_names: Vec<(StringId, Type)>,
    /// Source declarations retained for optional DefineInterface/DefineType
    /// bytecode at the owning module's entry, rather than guessing from Type.
    pub contract_declarations: Vec<ContractDeclaration>,

    #[serde(serialize_with = "serialize_hir_strings")]
    strings: Vec<CompactString>,
    #[serde(skip)]
    string_index: HashMap<CompactString, StringId>,
    methods: Vec<MethodSignature>,
    #[serde(skip)]
    method_index: HashMap<MethodSignature, MethodSymbol>,
}

impl Program {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern_string(&mut self, value: impl AsRef<str>) -> StringId {
        let value = value.as_ref();
        if let Some(id) = self.string_index.get(value) {
            return *id;
        }

        let id = StringId(self.strings.len() as u32);
        let owned = CompactString::new(value);
        self.strings.push(owned.clone());
        self.string_index.insert(owned, id);
        id
    }

    pub fn string(&self, id: StringId) -> Option<&str> {
        self.strings.get(id.0 as usize).map(CompactString::as_str)
    }

    /// Canonicalize a structural interface/record independently from hidden
    /// shapes. Layout slots are logical and survive shape growth/reordering.
    pub fn intern_structural_layout(&mut self, contract: &Type) -> Option<StructuralLayoutId> {
        let (kind, fields) = match contract {
            Type::Interface(fields) => (StructuralLayoutKind::Interface, fields),
            Type::Record(fields) => (StructuralLayoutKind::Record, fields),
            _ => return None,
        };
        if let Some(&id) = self.structural_layout_index.get(contract) {
            return Some(id);
        }
        if fields.len() > u16::MAX as usize {
            return None;
        }
        let id = StructuralLayoutId(self.structural_layouts.len() as u32);
        let mut properties = Vec::with_capacity(fields.len());
        for (index, field) in fields.iter().enumerate() {
            let name = self.intern_string(&field.name);
            properties.push(StructuralPropertyInfo {
                slot: PropertySlotId(index as u16),
                name,
                ty: field.ty.clone(),
                optional: field.optional,
                readonly: field.readonly,
            });
        }
        self.structural_layouts.push(StructuralLayoutInfo {
            id, kind, contract: contract.clone(), properties,
        });
        self.structural_layout_index.insert(contract.clone(), id);
        Some(id)
    }

    #[inline]
    pub fn structural_layout_id(&self, contract: &Type) -> Option<StructuralLayoutId> {
        self.structural_layout_index.get(contract).copied()
    }

    #[inline]
    pub fn structural_layout(&self, id: StructuralLayoutId) -> Option<&StructuralLayoutInfo> {
        self.structural_layouts.get(id.0 as usize).filter(|layout| layout.id == id)
    }

    pub fn intern_method(
        &mut self,
        name: impl AsRef<str>,
        kind: MethodKind,
        arity: u8,
    ) -> MethodSymbol {
        let name = self.intern_string(name);
        let signature = MethodSignature { name, kind, arity };
        if let Some(symbol) = self.method_index.get(&signature) {
            return *symbol;
        }

        let symbol = MethodSymbol(self.methods.len() as u32);
        self.methods.push(signature);
        self.method_index.insert(signature, symbol);
        symbol
    }

    pub fn method(&self, symbol: MethodSymbol) -> Option<MethodSignature> {
        self.methods.get(symbol.0 as usize).copied()
    }

    pub fn reserve_function_id(&mut self) -> FuncId {
        let id = FuncId(self.next_func);
        self.next_func = self.next_func.checked_add(1).expect("function id overflow");
        id
    }

    pub fn push_function(&mut self, function: Function) -> FuncId {
        let id = function.id;
        assert!(
            !self.function_index.contains_key(&id),
            "function id {id:?} is already defined"
        );
        let index = self.functions.len();
        self.functions.push(function);
        self.function_index.insert(id, index);
        id
    }

    pub fn function(&self, id: FuncId) -> Option<&Function> {
        self.function_index
            .get(&id)
            .and_then(|index| self.functions.get(*index))
    }

    pub fn function_mut(&mut self, id: FuncId) -> Option<&mut Function> {
        let index = *self.function_index.get(&id)?;
        self.functions.get_mut(index)
    }

    /// Remove unreachable function bodies without renumbering public FuncIds.
    pub(crate) fn retain_functions(&mut self, mut retain: impl FnMut(&Function) -> bool) {
        self.functions.retain(|function| retain(function));
        self.function_index.clear();
        for (index, function) in self.functions.iter().enumerate() {
            self.function_index.insert(function.id, index);
        }
    }

    pub fn add_module(&mut self, name: impl AsRef<str>, variable_count: u32) -> ModuleId {
        let id = ModuleId(self.next_module);
        self.next_module = self.next_module.checked_add(1).expect("module id overflow");
        let info = ModuleInfo {
            id,
            name: self.intern_string(name),
            variable_count,
            exports: Vec::new(),
            builtin_bindings: Vec::new(),
            worker_function_bindings: Vec::new(),
            shared_slots: Vec::new(),
            hidden_variable_count: 0,
        };
        let index = self.modules.len();
        self.modules.push(info);
        self.module_index.insert(id, index);
        id
    }

    pub fn module(&self, id: ModuleId) -> Option<&ModuleInfo> {
        self.module_index
            .get(&id)
            .and_then(|index| self.modules.get(*index))
    }

    pub fn set_module_exports(&mut self, id: ModuleId, exports: Vec<ModuleExport>) {
        let index = *self
            .module_index
            .get(&id)
            .unwrap_or_else(|| panic!("unknown module {id:?}"));
        let module = &mut self.modules[index];
        for export in &exports {
            assert!(
                export.slot.0 < module.variable_count,
                "module export slot {:?} out of range for {:?}",
                export.slot,
                id
            );
        }
        module.exports = exports;
    }

    pub fn set_module_shared_slots(&mut self, id: ModuleId, slots: Vec<ModuleSlot>) {
        let index = self.module_index[&id];
        assert!(slots.iter().all(|slot| slot.0 < self.modules[index].variable_count));
        self.modules[index].shared_slots = slots;
    }

    pub fn set_module_builtin_bindings(&mut self, id: ModuleId, bindings: Vec<BuiltinBinding>) {
        let index = *self.module_index.get(&id).unwrap_or_else(|| panic!("unknown module {id:?}"));
        let module = &mut self.modules[index];
        for binding in &bindings {
            assert!(binding.slot.0 < module.variable_count, "builtin module slot {:?} out of range for {:?}", binding.slot, id);
        }
        module.builtin_bindings = bindings;
    }

    pub fn set_module_worker_function_bindings(
        &mut self,
        id: ModuleId,
        bindings: Vec<WorkerFunctionBinding>,
    ) {
        let index = *self.module_index.get(&id).unwrap_or_else(|| panic!("unknown module {id:?}"));
        let variable_count = self.modules[index].variable_count;
        for binding in &bindings {
            assert!(
                binding.slot.0 < variable_count,
                "worker function module slot {:?} out of range for {:?}",
                binding.slot,
                id
            );
            assert!(
                self.function_index.contains_key(&binding.function),
                "worker function binding references unknown function {:?}",
                binding.function
            );
        }
        self.modules[index].worker_function_bindings = bindings;
    }

    pub fn add_class(
        &mut self,
        module: ModuleId,
        name: impl AsRef<str>,
        superclass: Option<ClassId>,
        own_instance_field_count: u16,
        static_field_count: u16,
        is_foreign: bool,
    ) -> ClassId {
        let id = ClassId(self.next_class);
        self.next_class = self.next_class.checked_add(1).expect("class id overflow");
        let info = ClassInfo {
            id,
            module,
            name: self.intern_string(name),
            superclass,
            own_instance_field_count,
            own_instance_field_types: vec![Type::Top; own_instance_field_count as usize],
            own_instance_field_names: Vec::new(),
            implements: Vec::new(),
            own_generic_fields: Vec::new(),
            static_field_count,
            static_field_types: vec![Type::Top; static_field_count as usize],
            is_foreign,
        };
        let index = self.classes.len();
        self.classes.push(info);
        self.class_index.insert(id, index);
        id
    }

    pub fn class(&self, id: ClassId) -> Option<&ClassInfo> {
        self.class_index
            .get(&id)
            .and_then(|index| self.classes.get(*index))
    }

    pub fn fresh_site(&mut self) -> SiteId {
        let id = SiteId(self.next_site);
        self.next_site = self.next_site.checked_add(1).expect("site id overflow");
        id
    }

    pub fn fresh_resume_point(&mut self) -> ResumePoint {
        let id = ResumeId(self.next_resume);
        self.next_resume = self
            .next_resume
            .checked_add(1)
            .expect("resume id overflow");
        ResumePoint { id }
    }

    pub fn fresh_primitive(&mut self) -> PrimitiveId {
        let id = PrimitiveId(self.next_primitive);
        self.next_primitive = self
            .next_primitive
            .checked_add(1)
            .expect("primitive id overflow");
        id
    }

    pub fn add_foreign_function(
        &mut self,
        module: impl AsRef<str>,
        class: impl AsRef<str>,
        signature: MethodSymbol,
        is_static: bool,
    ) -> ForeignFnId {
        let id = ForeignFnId(self.next_foreign);
        self.next_foreign = self
            .next_foreign
            .checked_add(1)
            .expect("foreign function id overflow");
        let module = self.intern_string(module);
        let class = self.intern_string(class);
        self.foreign_functions.push(ForeignFunctionInfo {
            id,
            module,
            class,
            signature,
            is_static,
        });
        id
    }
}

pub struct Builder<'p> {
    program: &'p mut Program,
    function: Function,
    current_block: BlockId,
    current_effect: EffectId,
    current_source: Option<SourceSpan>,
}

impl<'p> Builder<'p> {
    pub fn new(
        program: &'p mut Program,
        module: ModuleId,
        name: impl AsRef<str>,
        kind: FunctionKind,
        params: Vec<Type>,
        result: Type,
    ) -> Self {
        assert!(program.module(module).is_some(), "unknown module {module:?}");

        let function_id = program.reserve_function_id();
        let name = program.intern_string(name);
        let entry = BlockId(0);
        let entry_effect = EffectId(0);

        let mut function = Function {
            id: function_id,
            module,
            kind,
            is_async: false,
            is_concurrent: false,
            memoization: MemoizationKind::None,
            field_owner: None,
            signature: Signature {
                name,
                params,
                result,
            },
            entry,
            blocks: Vec::new(),
            nodes: Vec::new(),
            values: Vec::new(),
            effects: vec![EffectValue {
                id: entry_effect,
                def: EffectDef::Entry,
            }],
            captures: Vec::new(),
            deopts: Vec::new(),
            exception_regions: Vec::new(),
            profiles: ProfileData::default(),
            specialization: None,
        };

        // Keep the caller's owned buffer as the signature. Only the types
        // themselves need cloning for the entry block's separate SSA values.
        let mut block_params = Vec::with_capacity(function.signature.params.len());
        for (index, ty) in function.signature.params.iter().enumerate() {
            let value = ValueId(function.values.len() as u32);
            function.values.push(Value {
                id: value,
                ty: ty.clone(),
                def: ValueDef::BlockParam(entry, index as u16),
            });
            block_params.push(value);
        }

        function.blocks.push(Block {
            id: entry,
            params: block_params,
            effect: entry_effect,
            insts: Vec::new(),
            sealed: false,
        });

        Self {
            program,
            function,
            current_block: entry,
            current_effect: entry_effect,
            current_source: None,
        }
    }

    /// Marks this function as using instance-field slots local to `class`.
    ///
    /// Runtime class linking converts those local slots to absolute fixed-layout
    /// offsets exactly once, after the actual superclass is known.
    pub fn set_field_owner(&mut self, class: ClassId) {
        self.function.field_owner = Some(class);
    }

    pub fn function_id(&self) -> FuncId {
        self.function.id
    }

    pub fn current_block(&self) -> BlockId {
        self.current_block
    }

    pub fn current_effect(&self) -> EffectId {
        self.current_effect
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.function.blocks.len()
    }

    #[inline]
    pub fn block_param(&self, block: BlockId, index: usize) -> ValueId {
        self.function
            .block(block)
            .and_then(|block| block.params.get(index))
            .copied()
            .expect("unknown block parameter")
    }

    /// Register a zero-cost structured exception region.
    ///
    /// The handler itself must not be protected by this same region. Nested
    /// outer regions may protect the handler normally.
    pub fn add_exception_region(
        &mut self,
        mut protected_blocks: Vec<BlockId>,
        handler: BlockId,
        error: ValueId,
        depth: u16,
    ) {
        protected_blocks.sort_unstable();
        protected_blocks.dedup();
        assert!(self.function.block(handler).is_some(), "unknown exception handler block");
        assert!(
            !protected_blocks.contains(&handler),
            "exception handler cannot protect itself"
        );
        let error_value = self.function.value(error).expect("unknown exception value");
        assert!(
            matches!(error_value.def, ValueDef::BlockParam(block, _) if block == handler),
            "exception value must be a handler block parameter"
        );
        self.function.exception_regions.push(ExceptionRegion {
            protected_blocks,
            handler,
            error,
            depth,
        });
    }

    pub fn set_source(&mut self, source: Option<SourceSpan>) {
        self.current_source = source;
    }

    pub fn param(&self, index: usize) -> ValueId {
        self.function.blocks[self.function.entry.0 as usize].params[index]
    }

    pub fn capture(&self, index: usize) -> ValueId {
        self.function.captures[index].value
    }

    #[inline]
    pub fn value_type(&self, value: ValueId) -> &Type {
        &self
            .function
            .value(value)
            .expect("unknown value in Builder::value_type")
            .ty
    }

    #[inline]
    pub fn structural_layout_id(&self, contract: &Type) -> Option<StructuralLayoutId> {
        self.program.structural_layout_id(contract)
    }

    #[inline]
    pub fn intern_structural_layout(&mut self, contract: &Type) -> Option<StructuralLayoutId> {
        self.program.intern_structural_layout(contract)
    }

    #[inline]
    pub fn structural_layout(&self, id: StructuralLayoutId) -> Option<&StructuralLayoutInfo> {
        self.program.structural_layout(id)
    }

    /// Refine the semantic type of an already emitted SSA value without changing
    /// its runtime representation. This is used when collection construction
    /// learns a more precise element type after emitting the allocation node.
    pub fn refine_value_type(&mut self, value: ValueId, ty: Type) {
        let slot = self
            .function
            .values
            .get_mut(value.0 as usize)
            .filter(|slot| slot.id == value)
            .expect("unknown value in Builder::refine_value_type");
        slot.ty = ty;
    }

    pub fn add_capture(&mut self, ty: Type, mode: CaptureMode) -> ValueId {
        assert!(
            self.function.nodes.is_empty(),
            "captures must be declared before emitting instructions"
        );
        if mode == CaptureMode::ByCell {
            assert!(
                matches!(&ty, Type::Cell(_)),
                "ByCell captures must have Type::Cell"
            );
        }

        let value = ValueId(self.function.values.len() as u32);
        let index = self.function.captures.len() as u16;
        self.function.values.push(Value {
            id: value,
            ty: ty.clone(),
            def: ValueDef::CaptureParam(index),
        });
        self.function.captures.push(CaptureParam {
            value,
            ty,
            mode,
        });
        value
    }

    pub fn new_block(&mut self, param_types: &[Type]) -> BlockId {
        let block = BlockId(self.function.blocks.len() as u32);
        let effect = self.new_effect(EffectDef::BlockParam(block));
        let mut params = Vec::with_capacity(param_types.len());

        for (index, ty) in param_types.iter().cloned().enumerate() {
            let value = ValueId(self.function.values.len() as u32);
            self.function.values.push(Value {
                id: value,
                ty,
                def: ValueDef::BlockParam(block, index as u16),
            });
            params.push(value);
        }

        self.function.blocks.push(Block {
            id: block,
            params,
            effect,
            insts: Vec::new(),
            sealed: false,
        });
        block
    }

    pub fn add_block_param(&mut self, block: BlockId, ty: Type) -> ValueId {
        let block_ref = self.function.block(block).expect("unknown block");
        assert!(!block_ref.sealed, "cannot add parameters to sealed block {block:?}");
        let index = block_ref.params.len();
        assert!(index <= u16::MAX as usize, "too many block parameters");

        let value = ValueId(self.function.values.len() as u32);
        self.function.values.push(Value {
            id: value,
            ty,
            def: ValueDef::BlockParam(block, index as u16),
        });
        self.function.blocks[block.0 as usize].params.push(value);
        value
    }

    pub fn seal_block(&mut self, block: BlockId) {
        self.function.blocks[block.0 as usize].sealed = true;
    }

    pub fn position_at(&mut self, block: BlockId) {
        let block_ref = self.function.block(block).expect("unknown block");
        self.current_block = block;
        self.current_effect = block_ref
            .insts
            .iter()
            .rev()
            .filter_map(|inst| self.function.node(*inst))
            .find_map(|node| node.effect_out)
            .unwrap_or(block_ref.effect);
    }

    pub fn block_terminated(&self, block: BlockId) -> bool {
        self.function
            .block(block)
            .and_then(|block| block.insts.last())
            .and_then(|inst| self.function.node(*inst))
            .map(|node| node.kind.is_terminator())
            .unwrap_or(false)
    }

    pub fn emit0(&mut self, kind: Inst) -> InstId {
        let (inst, results) = self.emit(kind, &[]);
        debug_assert!(results.is_empty());
        inst
    }

    pub fn emit1(&mut self, kind: Inst, ty: Type) -> ValueId {
        let (_, results) = self.emit_owned(kind, std::iter::once(ty), 1);
        results[0]
    }

    pub fn emit(&mut self, kind: Inst, result_types: &[Type]) -> (InstId, SmallVec<[ValueId; 1]>) {
        self.emit_owned(kind, result_types.iter().cloned(), result_types.len())
    }

    /// Shared emission core; takes result types by value so `emit1` moves its
    /// `Type` instead of cloning it.
    fn emit_owned(
        &mut self,
        kind: Inst,
        result_types: impl Iterator<Item = Type>,
        result_count: usize,
    ) -> (InstId, SmallVec<[ValueId; 1]>) {
        assert!(
            !self.block_terminated(self.current_block),
            "cannot emit after terminator in {:?}",
            self.current_block
        );
        assert!(
            result_count <= u8::MAX as usize,
            "an instruction cannot produce more than 255 SSA values"
        );
        assert_eq!(
            result_count,
            kind.result_count(),
            "wrong result count for instruction {kind:?}"
        );

        let id = InstId(self.function.nodes.len() as u32);
        let effect_behavior = kind.effect_behavior();
        let (effect_in, effect_out) = match effect_behavior {
            EffectBehavior::None => (None, None),
            EffectBehavior::Chain(kind) => (
                Some(self.current_effect),
                Some(self.new_effect(EffectDef::InstResult(id, kind))),
            ),
            EffectBehavior::Sink(_) => (Some(self.current_effect), None),
        };

        let mut results = SmallVec::<[ValueId; 1]>::with_capacity(result_count);
        for (index, ty) in result_types.enumerate() {
            let value = ValueId(self.function.values.len() as u32);
            self.function.values.push(Value {
                id: value,
                ty,
                def: ValueDef::InstResult(id, index as u8),
            });
            results.push(value);
        }

        self.function.nodes.push(Node {
            id,
            kind,
            results: results.clone(),
            effect_in,
            effect_out,
            source: self.current_source,
        });
        self.function.blocks[self.current_block.0 as usize]
            .insts
            .push(id);

        if let Some(effect) = effect_out {
            self.current_effect = effect;
        }

        (id, results)
    }

    pub fn edge(&self, target: BlockId, args: impl Into<Vec<ValueId>>) -> Edge {
        let args = args.into();
        let target_block = self.function.block(target).expect("unknown edge target");
        assert_eq!(
            args.len(),
            target_block.params.len(),
            "wrong argument count for edge to {target:?}"
        );
        for (index, (&arg, &param)) in args.iter().zip(&target_block.params).enumerate() {
            let arg_ty = &self.function.value(arg).expect("unknown edge argument").ty;
            let param_ty = &self
                .function
                .value(param)
                .expect("broken target block parameter")
                .ty;
            assert!(
                param_ty.accepts(arg_ty),
                "edge argument {index} to {target:?} has type {arg_ty:?}, expected {param_ty:?}"
            );
        }

        Edge {
            target,
            args,
            effect: self.current_effect,
        }
    }

    pub fn jump(&mut self, target: BlockId, args: impl Into<Vec<ValueId>>) {
        let edge = self.edge(target, args);
        self.emit0(Inst::Jump { edge });
    }

    pub fn branch(
        &mut self,
        cond: ValueId,
        then_block: BlockId,
        then_args: impl Into<Vec<ValueId>>,
        else_block: BlockId,
        else_args: impl Into<Vec<ValueId>>,
    ) {
        let then_edge = self.edge(then_block, then_args);
        let else_edge = self.edge(else_block, else_args);
        self.emit0(Inst::Branch {
            cond,
            then_edge,
            else_edge,
        });
    }

    pub fn switch(
        &mut self,
        tag: ValueId,
        default_block: BlockId,
        default_args: impl Into<Vec<ValueId>>,
        cases: impl IntoIterator<Item = (i64, BlockId, Vec<ValueId>)>,
    ) {
        let default_edge = self.edge(default_block, default_args);
        let cases = cases
            .into_iter()
            .map(|(value, target, args)| SwitchCase {
                value,
                edge: self.edge(target, args),
            })
            .collect();
        self.emit0(Inst::Switch {
            tag,
            default_edge,
            cases,
        });
    }

    pub fn ret(&mut self, value: ValueId) {
        let actual = &self.function.value(value).expect("unknown return value").ty;
        assert!(
            self.function.signature.result.accepts(actual),
            "return type {actual:?} is not accepted by {:?}",
            self.function.signature.result
        );
        self.emit0(Inst::Return(value));
    }

    pub fn deopt_point(&mut self, snapshot: DeoptSnapshot) -> DeoptId {
        let id = DeoptId(self.function.deopts.len() as u32);
        self.function.deopts.push(DeoptPoint { id, snapshot });
        id
    }

    pub fn fresh_site(&mut self) -> SiteId {
        self.program.fresh_site()
    }

    pub fn const_null(&mut self) -> ValueId {
        self.emit1(Inst::Const(Constant::Null), Type::Null)
    }

    pub fn const_bool(&mut self, value: bool) -> ValueId {
        self.emit1(Inst::Const(Constant::Bool(value)), Type::Bool)
    }

    pub fn const_num(&mut self, value: f64) -> ValueId {
        self.emit1(Inst::Const(Constant::Num(value)), Type::Num)
    }

    pub fn const_i32(&mut self, value: i32) -> ValueId {
        self.emit1(Inst::Const(Constant::Int32(value)), Type::Int32)
    }

    pub fn const_string(&mut self, value: impl AsRef<str>) -> ValueId {
        let string = self.program.intern_string(value);
        self.emit1(Inst::Const(Constant::String(string)), Type::String)
    }

    pub fn intern_method(&mut self, name: &str, kind: MethodKind, arity: u8) -> MethodSymbol {
        self.program.intern_method(name, kind, arity)
    }

    pub fn invoke(
        &mut self,
        receiver: ValueId,
        method: MethodSymbol,
        args: Vec<ValueId>,
    ) -> ValueId {
        self.invoke_typed(receiver, method, args, Type::Top)
    }

    pub fn invoke_typed(
        &mut self,
        receiver: ValueId,
        method: MethodSymbol,
        args: Vec<ValueId>,
        result: Type,
    ) -> ValueId {
        let site = self.program.fresh_site();
        self.emit1(
            Inst::Invoke {
                site,
                receiver,
                method,
                args,
            },
            result,
        )
    }

    pub fn invoke_super(
        &mut self,
        home_class: ClassId,
        receiver: ValueId,
        method: MethodSymbol,
        args: Vec<ValueId>,
    ) -> ValueId {
        let site = self.program.fresh_site();
        self.emit1(
            Inst::InvokeSuper {
                site,
                home_class,
                receiver,
                method,
                args,
            },
            Type::Top,
        )
    }

    pub fn alloc_instance(&mut self, class: ClassId) -> ValueId {
        self.emit1(
            Inst::AllocInstance { class },
            Type::Instance(ClassSet::singleton(class)),
        )
    }

    pub fn load_field(&mut self, object: ValueId, slot: FieldSlot, ty: Type) -> ValueId {
        self.emit1(Inst::LoadField { object, slot }, ty)
    }

    pub fn store_field(&mut self, object: ValueId, slot: FieldSlot, value: ValueId) {
        self.emit0(Inst::StoreField {
            object,
            slot,
            value,
        });
    }

    pub fn alloc_cell(&mut self, initial: ValueId, inner_type: Type) -> ValueId {
        self.emit1(
            Inst::AllocCell { initial },
            Type::Cell(Box::new(inner_type)),
        )
    }

    pub fn load_cell(&mut self, cell: ValueId, ty: Type) -> ValueId {
        self.emit1(Inst::LoadCell { cell }, ty)
    }

    pub fn store_cell(&mut self, cell: ValueId, value: ValueId) {
        self.emit0(Inst::StoreCell { cell, value });
    }

    pub fn make_closure(&mut self, function: FuncId, captures: Vec<ValueId>) -> ValueId {
        self.emit1(
            Inst::MakeClosure { function, captures },
            Type::Closure(Some(function)),
        )
    }

    pub fn guard_class(
        &mut self,
        value: ValueId,
        expected: ClassSet,
        refined_type: Type,
        deopt: DeoptId,
    ) -> ValueId {
        self.emit1(
            Inst::GuardClass {
                value,
                expected,
                deopt,
            },
            refined_type,
        )
    }

    pub fn guard_i32(&mut self, value: ValueId, deopt: DeoptId) -> ValueId {
        self.emit1(Inst::GuardInt32 { value, deopt }, Type::Int32)
    }

    pub fn guard_f64(&mut self, value: ValueId, deopt: DeoptId) -> ValueId {
        self.emit1(Inst::GuardF64 { value, deopt }, Type::F64)
    }

    /// Marks this function as an async entrypoint. Calls to it produce a Promise
    /// and execute the body on the VM async scheduler.
    pub fn set_async(&mut self, is_async: bool) {
        self.function.is_async = is_async;
    }

    /// Marks this function as an isolated parallel entrypoint.
    pub fn set_concurrent(&mut self, is_concurrent: bool) {
        self.function.is_concurrent = is_concurrent;
    }

    pub fn finish(self) -> FuncId {
        for (index, node) in self.function.nodes.iter().enumerate() {
            debug_assert_eq!(node.id.0 as usize, index);
        }
        for (index, value) in self.function.values.iter().enumerate() {
            debug_assert_eq!(value.id.0 as usize, index);
        }
        for (index, effect) in self.function.effects.iter().enumerate() {
            debug_assert_eq!(effect.id.0 as usize, index);
        }

        let id = self.function.id;
        let function = self.function;
        self.program.push_function(function);
        id
    }

    fn new_effect(&mut self, def: EffectDef) -> EffectId {
        let id = EffectId(self.function.effects.len() as u32);
        self.function.effects.push(EffectValue { id, def });
        id
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    InvalidEntryBlock(BlockId),
    InvalidBlockId { index: usize, id: BlockId },
    InvalidNodeId { index: usize, id: InstId },
    InvalidValueId { index: usize, id: ValueId },
    InvalidEffectId { index: usize, id: EffectId },
    InvalidInstructionReference { block: BlockId, inst: InstId },
    InstructionListedMultipleTimes(InstId),
    InstructionNotInBlock(InstId),
    InstructionAfterTerminator { block: BlockId, inst: InstId },
    MissingTerminator(BlockId),
    InvalidValueReference { inst: InstId, value: ValueId },
    OperandType { inst: InstId, value: ValueId, expected: Type, actual: Type },
    InvalidEffectReference { inst: InstId, effect: EffectId },
    InvalidEdgeTarget { inst: InstId, target: BlockId },
    EdgeArgumentCount {
        inst: InstId,
        target: BlockId,
        expected: usize,
        actual: usize,
    },
    EdgeArgumentType {
        inst: InstId,
        target: BlockId,
        index: usize,
        expected: Type,
        actual: Type,
    },
    InvalidEdgeEffect { inst: InstId, effect: EffectId },
    BrokenEffectChain {
        block: BlockId,
        inst: InstId,
        expected: EffectId,
        actual: Option<EffectId>,
    },
    UnexpectedEffectOutput { inst: InstId },
    MissingEffectOutput { inst: InstId },
    BrokenValueDefinition(ValueId),
    BrokenEffectDefinition(EffectId),
    InvalidDeoptId { inst: InstId, deopt: DeoptId },
    InvalidExceptionHandler { handler: BlockId },
    InvalidExceptionBlock { block: BlockId },
    InvalidExceptionValue { handler: BlockId, value: ValueId },
    ExceptionHandlerSelfProtected { handler: BlockId },
    ResultCount { inst: InstId, expected: usize, actual: usize },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VerifyError {}

pub fn verify_function(function: &Function) -> Result<(), Vec<VerifyError>> {
    let _scratch = crate::napalm_arena::StageArena::enter_if_absent("hir-verification");
    let mut errors = Vec::new();

    if function.block(function.entry).is_none() {
        errors.push(VerifyError::InvalidEntryBlock(function.entry));
    }

    for (index, block) in function.blocks.iter().enumerate() {
        if block.id.0 as usize != index {
            errors.push(VerifyError::InvalidBlockId {
                index,
                id: block.id,
            });
        }
    }
    for (index, node) in function.nodes.iter().enumerate() {
        if node.id.0 as usize != index {
            errors.push(VerifyError::InvalidNodeId { index, id: node.id });
        }
    }
    for (index, value) in function.values.iter().enumerate() {
        if value.id.0 as usize != index {
            errors.push(VerifyError::InvalidValueId {
                index,
                id: value.id,
            });
        }
    }
    for (index, effect) in function.effects.iter().enumerate() {
        if effect.id.0 as usize != index {
            errors.push(VerifyError::InvalidEffectId {
                index,
                id: effect.id,
            });
        }
    }

    for region in &function.exception_regions {
        if function.block(region.handler).is_none() {
            errors.push(VerifyError::InvalidExceptionHandler {
                handler: region.handler,
            });
            continue;
        }
        if region.protected_blocks.contains(&region.handler) {
            errors.push(VerifyError::ExceptionHandlerSelfProtected {
                handler: region.handler,
            });
        }
        for &block in &region.protected_blocks {
            if function.block(block).is_none() {
                errors.push(VerifyError::InvalidExceptionBlock { block });
            }
        }
        let valid_error = function.value(region.error).is_some_and(|value| {
            matches!(value.def, ValueDef::BlockParam(block, _) if block == region.handler)
        });
        if !valid_error {
            errors.push(VerifyError::InvalidExceptionValue {
                handler: region.handler,
                value: region.error,
            });
        }
    }

    let mut owner = crate::scratch_vec![None::<BlockId>; function.nodes.len()];

    for block in &function.blocks {
        let Some(block_effect) = function.effect(block.effect) else {
            errors.push(VerifyError::InvalidEffectReference {
                inst: InstId(u32::MAX),
                effect: block.effect,
            });
            continue;
        };

        let valid_block_effect = if block.id == function.entry {
            matches!(block_effect.def, EffectDef::Entry)
        } else {
            matches!(block_effect.def, EffectDef::BlockParam(id) if id == block.id)
        };
        if !valid_block_effect {
            errors.push(VerifyError::BrokenEffectDefinition(block.effect));
        }

        let mut current_effect = block.effect;
        let mut terminated = false;

        for &inst_id in &block.insts {
            let Some(node) = function.node(inst_id) else {
                errors.push(VerifyError::InvalidInstructionReference {
                    block: block.id,
                    inst: inst_id,
                });
                continue;
            };

            if owner[inst_id.0 as usize].replace(block.id).is_some() {
                errors.push(VerifyError::InstructionListedMultipleTimes(inst_id));
            }

            if terminated {
                errors.push(VerifyError::InstructionAfterTerminator {
                    block: block.id,
                    inst: inst_id,
                });
            }

            for operand in node.kind.operands() {
                if function.value(operand).is_none() {
                    errors.push(VerifyError::InvalidValueReference {
                        inst: inst_id,
                        value: operand,
                    });
                }
            }

            if let Inst::StorePropertyIfPresent { present, .. } = &node.kind {
                if let Some(present_value) = function.value(*present) {
                    if present_value.ty != Type::Bool {
                        errors.push(VerifyError::OperandType {
                            inst: inst_id,
                            value: *present,
                            expected: Type::Bool,
                            actual: present_value.ty.clone(),
                        });
                    }
                }
            }

            let expected_results = node.kind.result_count();
            if node.results.len() != expected_results {
                errors.push(VerifyError::ResultCount {
                    inst: inst_id,
                    expected: expected_results,
                    actual: node.results.len(),
                });
            }

            match node.kind.effect_behavior() {
                EffectBehavior::Chain(kind) => {
                    if node.effect_in != Some(current_effect) {
                        errors.push(VerifyError::BrokenEffectChain {
                            block: block.id,
                            inst: inst_id,
                            expected: current_effect,
                            actual: node.effect_in,
                        });
                    }

                    let Some(effect_out) = node.effect_out else {
                        errors.push(VerifyError::MissingEffectOutput { inst: inst_id });
                        continue;
                    };
                    let Some(effect_value) = function.effect(effect_out) else {
                        errors.push(VerifyError::InvalidEffectReference {
                            inst: inst_id,
                            effect: effect_out,
                        });
                        continue;
                    };
                    if !matches!(
                        effect_value.def,
                        EffectDef::InstResult(def_inst, def_kind)
                            if def_inst == inst_id && def_kind == kind
                    ) {
                        errors.push(VerifyError::BrokenEffectDefinition(effect_out));
                    }
                    current_effect = effect_out;
                }
                EffectBehavior::Sink(_) => {
                    if node.effect_in != Some(current_effect) {
                        errors.push(VerifyError::BrokenEffectChain {
                            block: block.id,
                            inst: inst_id,
                            expected: current_effect,
                            actual: node.effect_in,
                        });
                    }
                    if node.effect_out.is_some() {
                        errors.push(VerifyError::UnexpectedEffectOutput { inst: inst_id });
                    }
                }
                EffectBehavior::None => {
                    if node.effect_in.is_some() || node.effect_out.is_some() {
                        errors.push(VerifyError::UnexpectedEffectOutput { inst: inst_id });
                    }
                }
            }

            for edge in node.kind.edges() {
                verify_edge(function, node.id, edge, current_effect, &mut errors);
            }

            verify_deopt_reference(function, node, &mut errors);

            if node.kind.is_terminator() {
                terminated = true;
            }
        }

        if !terminated {
            errors.push(VerifyError::MissingTerminator(block.id));
        }
    }

    // `nodes`, `values`, and `effects` are append-only optimizer arenas.
    // A node not listed by any block is a detached/dead node left behind by an
    // optimization. Live instruction order and liveness are defined exclusively
    // by `Block::insts`. Duplicate live ownership is still rejected above.
    //
    // Keeping stable IDs avoids global renumbering after every DCE/peephole edit.
    let _ = owner;

    for value in &function.values {
        let valid = match value.def {
            ValueDef::InstResult(inst, result_index) => function
                .node(inst)
                .and_then(|node| node.results.get(result_index as usize))
                .is_some_and(|id| *id == value.id),
            ValueDef::BlockParam(block, param_index) => function
                .block(block)
                .and_then(|block| block.params.get(param_index as usize))
                .is_some_and(|id| *id == value.id),
            ValueDef::CaptureParam(capture_index) => function
                .captures
                .get(capture_index as usize)
                .is_some_and(|capture| capture.value == value.id),
        };

        if !valid {
            errors.push(VerifyError::BrokenValueDefinition(value.id));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn verify_edge(
    function: &Function,
    inst: InstId,
    edge: &Edge,
    current_effect: EffectId,
    errors: &mut Vec<VerifyError>,
) {
    let Some(target) = function.block(edge.target) else {
        errors.push(VerifyError::InvalidEdgeTarget {
            inst,
            target: edge.target,
        });
        return;
    };

    if edge.effect != current_effect {
        errors.push(VerifyError::InvalidEdgeEffect {
            inst,
            effect: edge.effect,
        });
    }

    if edge.args.len() != target.params.len() {
        errors.push(VerifyError::EdgeArgumentCount {
            inst,
            target: edge.target,
            expected: target.params.len(),
            actual: edge.args.len(),
        });
        return;
    }

    for (index, (&arg, &param)) in edge.args.iter().zip(&target.params).enumerate() {
        let Some(arg_value) = function.value(arg) else {
            continue;
        };
        let Some(param_value) = function.value(param) else {
            continue;
        };

        if !param_value.ty.accepts(&arg_value.ty) {
            errors.push(VerifyError::EdgeArgumentType {
                inst,
                target: edge.target,
                index,
                expected: param_value.ty.clone(),
                actual: arg_value.ty.clone(),
            });
        }
    }
}

fn verify_deopt_reference(function: &Function, node: &Node, errors: &mut Vec<VerifyError>) {
    let deopt = match &node.kind {
        Inst::GuardType { deopt, .. }
        | Inst::GuardClass { deopt, .. }
        | Inst::GuardBounds { deopt, .. }
        | Inst::GuardNotNull { deopt, .. }
        | Inst::GuardInt32 { deopt, .. }
        | Inst::GuardF64 { deopt, .. }
        | Inst::Bailout { deopt, .. } => Some(*deopt),
        _ => None,
    };

    if let Some(deopt) = deopt {
        let valid = function
            .deopts
            .get(deopt.0 as usize)
            .is_some_and(|point| point.id == deopt);
        if !valid {
            errors.push(VerifyError::InvalidDeoptId {
                inst: node.id,
                deopt,
            });
        }
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "func {:?} {:?}{}{}({:?}) -> {:?}",
            self.id, self.kind,
            if self.is_async { " async" } else { "" },
            if self.is_concurrent { " concurrent" } else { "" },
            self.signature.params, self.signature.result
        )?;

        if !self.captures.is_empty() {
            writeln!(f, "  captures:")?;
            for (index, capture) in self.captures.iter().enumerate() {
                writeln!(
                    f,
                    "    c{} = {:?} : {:?} ({:?})",
                    index, capture.value, capture.ty, capture.mode
                )?;
            }
        }

        for block in &self.blocks {
            write!(f, "{:?}(", block.id)?;
            for (index, param) in block.params.iter().enumerate() {
                if index != 0 {
                    write!(f, ", ")?;
                }
                let ty = self
                    .value(*param)
                    .map(|value| value.ty.clone())
                    .unwrap_or(Type::Top);
                write!(f, "%{:?}: {:?}", param, ty)?;
            }
            writeln!(f, ") [effect {:?}]:", block.effect)?;

            for inst in &block.insts {
                let node = &self.nodes[inst.0 as usize];
                if !node.results.is_empty() {
                    for (index, result) in node.results.iter().enumerate() {
                        if index != 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "%{:?}", result)?;
                    }
                    write!(f, " = ")?;
                } else {
                    write!(f, "  ")?;
                }

                write!(f, "{:?}", node.kind)?;
                match (node.effect_in, node.effect_out) {
                    (Some(effect_in), Some(effect_out)) => {
                        write!(f, "  [E {:?} -> {:?}]", effect_in, effect_out)?;
                    }
                    (Some(effect_in), None) => {
                        write!(f, "  [E {:?} -> sink]", effect_in)?;
                    }
                    (None, Some(effect_out)) => {
                        write!(f, "  [E root -> {:?}]", effect_out)?;
                    }
                    (None, None) => {}
                }
                writeln!(f)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_accepts_each_alternative_of_a_narrower_union() {
        let expected = Type::flow_join_many([Type::Num, Type::String, Type::Bool]);
        let actual = Type::flow_join_many([Type::String, Type::Bool]);
        assert!(expected.accepts(&actual));
        assert!(!actual.accepts(&expected));
        assert!(!expected.accepts(&Type::flow_join_many([Type::String, Type::Null])));
        assert_eq!(expected.flow_join(&actual), expected);
    }

    #[test]
    fn effects_are_threaded_across_cfg_edges() {
        let mut program = Program::new();
        let module = program.add_module("main", 0);
        let class = program.add_class(module, "Box", None, 1, 0, false);

        let function = {
            let mut builder = Builder::new(
                &mut program,
                module,
                "test",
                FunctionKind::ModuleBody,
                vec![],
                Type::Null,
            );

            let cond = builder.const_bool(true);
            let object = builder.alloc_instance(class);
            let one = builder.const_num(1.0);
            builder.store_field(object, FieldSlot(0), one);

            let then_block = builder.new_block(&[Type::Num]);
            let else_block = builder.new_block(&[Type::Num]);
            let join = builder.new_block(&[Type::Num]);

            builder.branch(
                cond,
                then_block,
                vec![one],
                else_block,
                vec![one],
            );

            builder.position_at(then_block);
            let loaded_then = builder.load_field(object, FieldSlot(0), Type::Num);
            builder.jump(join, vec![loaded_then]);

            builder.position_at(else_block);
            let loaded_else = builder.load_field(object, FieldSlot(0), Type::Num);
            builder.jump(join, vec![loaded_else]);

            builder.position_at(join);
            let null = builder.const_null();
            builder.ret(null);

            builder.finish()
        };

        let function = program.function(function).unwrap();
        if let Err(errors) = verify_function(function) {
            panic!("IR verification failed: {errors:#?}\n{function}");
        }
    }

    #[test]
    fn closure_capture_cells_are_explicit() {
        let mut program = Program::new();
        let module = program.add_module("main", 0);

        let inner_id = {
            let mut inner = Builder::new(
                &mut program,
                module,
                "inner",
                FunctionKind::Closure,
                vec![],
                Type::Num,
            );
            let cell = inner.add_capture(
                Type::Cell(Box::new(Type::Num)),
                CaptureMode::ByCell,
            );
            let value = inner.load_cell(cell, Type::Num);
            inner.ret(value);
            inner.finish()
        };

        let outer_id = {
            let mut outer = Builder::new(
                &mut program,
                module,
                "outer",
                FunctionKind::ModuleBody,
                vec![],
                Type::Closure(Some(inner_id)),
            );
            let initial = outer.const_num(42.0);
            let cell = outer.alloc_cell(initial, Type::Num);
            let closure = outer.make_closure(inner_id, vec![cell]);
            outer.ret(closure);
            outer.finish()
        };

        verify_function(program.function(inner_id).unwrap()).unwrap();
        verify_function(program.function(outer_id).unwrap()).unwrap();
    }
}
