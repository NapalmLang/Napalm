//! Napalm core runtime and engine-provided primitives.
//!
//! The frontend/lowerer reserve the standard core globals in every module. The
//! interpreter materializes those globals as builtin class objects. This module
//! owns the method/primitive manifest and the native implementations.

use crate::napalm_interpreter::{
    fast_random_seed, num_to_u32, BuiltinClass, BytesNative, JsonNative, FsNative, FileNative, PathNative, UriNative, ProcessNative, InputStreamNative, OutputStreamNative, PackageNative, Host, HostContext, Interpreter, NativeBuiltin, QuickPrimitive, RuntimeError, StringText, Value,
};
use crate::napalm_ir::{BlockId, Builder, BuiltinId, CaptureMode, CmpKind, FuncId, FunctionKind, Inst, IntBinOp, MethodKind, MethodSymbol, ModuleId, PrimitiveId, Program, Type, ValueId};

use std::io::{self, Write};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::{
    DateTime, Datelike, Duration as ChronoDuration, Local, LocalResult, NaiveDate,
    NaiveDateTime, Offset, TimeZone, Timelike, Utc,
};
use crate::napalm_interpreter::{DatabaseMode, MxNative};
use crate::napalm_interpreter::{RegexNative, PubSubNative, ReactiveNative};

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum BuiltinTarget {
    Instance(BuiltinClass),
    Static(BuiltinId),
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct PrimitiveBinding {
    pub target: BuiltinTarget,
    pub method: MethodSymbol,
    pub primitive: PrimitiveId,
}

#[derive(Clone, Debug, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BuiltinManifest {
    bindings: Vec<PrimitiveBinding>,
    native_bindings: Vec<NativeBinding>,
    primitives: Vec<Option<BuiltinPrimitive>>,
    list_remove: Option<(MethodSymbol, FuncId)>,
    list_functions: Vec<(MethodSymbol, FuncId)>,
    collection_functions: Vec<(BuiltinTarget, MethodSymbol, FuncId)>,
    proxy_functions: Vec<(MethodSymbol, FuncId)>,
    string_add: Option<(MethodSymbol, FuncId)>,
    string_right_add: Option<FuncId>,
    system_print: Option<(MethodSymbol, FuncId)>,
    /// Native decorator wrapper closure bodies, indexed by decorated arity.
    decorator_wrappers: Vec<FuncId>,
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct NativeBinding {
    pub target: BuiltinTarget,
    pub method: MethodSymbol,
    pub native: NativeBuiltin,
}

impl BuiltinManifest {
    pub fn bindings(&self) -> &[PrimitiveBinding] {
        &self.bindings
    }

    /// The builtin behind a primitive id (JIT specialization, diagnostics).
    pub fn primitive_kind(&self, primitive: PrimitiveId) -> Option<BuiltinPrimitive> {
        self.primitives.get(primitive.0 as usize).copied().flatten()
    }

    fn register(
        &mut self,
        program: &mut Program,
        target: BuiltinTarget,
        name: &str,
        kind: MethodKind,
        arity: u8,
        implementation: BuiltinPrimitive,
    ) -> MethodSymbol {
        let method = program.intern_method(name, kind, arity);
        let primitive = program.fresh_primitive();
        let index = primitive.0 as usize;
        if self.primitives.len() <= index {
            self.primitives.resize(index + 1, None);
        }
        self.primitives[index] = Some(implementation);
        self.bindings.push(PrimitiveBinding {
            target,
            method,
            primitive,
        });
        method
    }

    fn register_native(
        &mut self,
        program: &mut Program,
        target: BuiltinTarget,
        name: &str,
        kind: MethodKind,
        arity: u8,
        native: NativeBuiltin,
    ) -> MethodSymbol {
        let method = program.intern_method(name, kind, arity);
        self.native_bindings.push(NativeBinding { target, method, native });
        method
    }

    fn implementation(&self, primitive: PrimitiveId) -> Option<BuiltinPrimitive> {
        self.primitives
            .get(primitive.0 as usize)
            .copied()
            .flatten()
    }
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
enum DateField {
    YearLegacy,
    FullYear,
    Month,
    Date,
    Day,
    Hours,
    Minutes,
    Seconds,
    Milliseconds,
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
enum DateSetField {
    YearLegacy,
    FullYear,
    Month,
    Date,
    Hours,
    Minutes,
    Seconds,
    Milliseconds,
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
enum DateStringFormat {
    String,
    UtcString,
    IsoString,
    DateString,
    TimeString,
    LocaleString,
    LocaleDateString,
    LocaleTimeString,
}

#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) enum BuiltinPrimitive {
    RandomNew,
    RandomInt,
    RangeCount,
    ListIsEmpty,
    MapIsEmpty,
    StringIsEmpty,
    MapKeysIsEmpty,
    ObjectEq,
    ObjectNe,
    ObjectToString,
    ObjectType,

    BoolNot,
    BoolToString,
    NullNot,
    NullToString,

    NumAdd,
    NumSub,
    NumMul,
    NumPow,
    NumDiv,
    NumMod,
    NumInclusiveRange,
    NumExclusiveRange,
    RangeNew,
    NumLt,
    NumLe,
    NumGt,
    NumGe,
    NumEq,
    NumNe,
    NumNeg,
    NumBitNot,
    NumBitAnd,
    NumBitOr,
    NumBitXor,
    NumShl,
    NumShr,
    NumAbs,
    NumFloor,
    NumCeil,
    NumRound,
    NumSqrt,
    NumSin,
    NumCos,
    NumTan,
    NumLog,
    NumExp,
    NumIsInteger,
    NumIsNan,
    NumIsInfinity,
    NumToString,
    NumFromString,
    NumPi,
    NumTau,
    NumInfinity,
    NumNan,

    StringCount,
    StringUtf8Length,
    StringUtf16Length,
    StringCodePointAt,
    StringAdd,
    StringEq,
    StringNe,
    StringSubscript,
    StringContains,
    StringStartsWith,
    StringEndsWith,
    StringIndexOf,
    StringLastIndexOf,
    StringPadStart,
    StringPadEnd,
    StringSplit,
    StringRepeat,
    StringReplace,
    StringReplaceAll,
    StringSlice,
    StringSubstring,
    StringTrim,
    StringTrimStart,
    StringTrimEnd,
    StringToUpperCase,
    StringToLowerCase,
    StringToString,
    StringIterate,
    StringIteratorValue,
    StringFromCodePoint,
    StringHashCode,

    ListCount,
    ListConcat,
    ListAdd,
    ListPush,
    ListPop,
    ListShift,
    ListUnshift,
    ListSetLength,
    ListFill,
    ListInsert,
    ListRemoveAt,
    ListClear,
    ListSubscript,
    ListSubscriptSet,
    ListIterate,
    ListIteratorValue,
    ListToString,
    ListSlice,
    ListReverse,
    ListSortNatural,
    ListSortAfter,
    ListFilled,
    ListNew,
    ListNewNumber,

    MapNew,
    ConcurrentMapNew,
    ConcurrentSetNew,
    MapSet,
    MapDelete,
    MapSpreadInto,
    MapKeysList,
    MapValuesList,
    MapEntriesList,
    SetNew,
    SetCount,
    SetIsEmpty,
    SetAdd,
    SetHas,
    SetDelete,
    SetClear,
    SetIterate,
    SetIteratorValue,
    SetValues,
    SetEntries,
    MapCount,
    MapContainsKey,
    MapSubscript,
    MapSubscriptSet,
    MapRemove,
    MapClear,
    MapIterate,
    MapIteratorValue,
    MapKeys,
    MapKeysCount,
    MapKeysIterate,
    MapKeysIteratorValue,
    MapEntryKey,
    MapEntryValue,
    MapToString,

    RangeFrom,
    RangeTo,
    RangeMin,
    RangeMax,
    RangeInclusive,
    RangeIterate,
    RangeIteratorValue,
    RangeToString,

    SystemPrint,
    SystemWrite,
    SystemClock,
    DecoratorCheck,

    DateNew,
    DateUtc,
    DateParse,
    DateNow,
    DateNowMs,
    DateSleep,
    DateGetTime,
    DateGet(DateField, bool),
    DateTimezoneOffset,
    DateSetTime,
    DateSet(DateSetField, bool),
    DateToString(DateStringFormat),
    DateToJson,

    ListJoinStrings,
}

/// Reserves all method symbols and primitive IDs required by the core runtime.
///
/// Call this before lowering user code into the same `Program`; interning then
/// guarantees that user `Invoke` nodes refer to exactly the same MethodSymbols.
pub fn install_hir_builtins(program: &mut Program) -> BuiltinManifest {
    let mut manifest = BuiltinManifest::default();

    let instance = |class| BuiltinTarget::Instance(class);
    let static_ = |class| BuiltinTarget::Static(class);

    // Object protocol. Bind these to each concrete builtin receiver class below
    // instead of adding inheritance checks to the interpreter hot lookup path.
    for class in [
        BuiltinClass::Null,
        BuiltinClass::Bool,
        BuiltinClass::Num,
        BuiltinClass::String,
        BuiltinClass::Bytes,
        BuiltinClass::ByteBuffer,
        BuiltinClass::FileInfo,
        BuiltinClass::File,
        BuiltinClass::InputStream,
        BuiltinClass::OutputStream,
        BuiltinClass::Package,
        BuiltinClass::Regex,
        BuiltinClass::RegexBuilder,
        BuiltinClass::RegexMatch,
        BuiltinClass::RegexCaptures,
        BuiltinClass::Database,
        BuiltinClass::DatabaseQuery,
        BuiltinClass::List,
        BuiltinClass::Map,
        BuiltinClass::Set,
        BuiltinClass::Proxy,
        BuiltinClass::Range,
        BuiltinClass::Closure,
        BuiltinClass::Fiber,
        BuiltinClass::Generator,
        BuiltinClass::Promise,
        BuiltinClass::MapEntry,
        BuiltinClass::MapKeys,
        BuiltinClass::Random,
        BuiltinClass::FfiLibrary,
        BuiltinClass::FfiFunction,
        BuiltinClass::FfiPointer,
        BuiltinClass::Response,
        BuiltinClass::Headers,
        BuiltinClass::Module,
        BuiltinClass::Date,
        BuiltinClass::NativeDecorator,
        BuiltinClass::Event,
        BuiltinClass::Emitter,
        BuiltinClass::Channel,
        BuiltinClass::Receiver,
    ] {
        manifest.register(program, instance(class), "==", MethodKind::Method, 1, BuiltinPrimitive::ObjectEq);
        manifest.register(program, instance(class), "!=", MethodKind::Method, 1, BuiltinPrimitive::ObjectNe);
        manifest.register(program, instance(class), "toString", MethodKind::Getter, 0, BuiltinPrimitive::ObjectToString);
        manifest.register(program, instance(class), "toString", MethodKind::Method, 0, BuiltinPrimitive::ObjectToString);
    }

    // Null and Bool.
    manifest.register(program, instance(BuiltinClass::Null), "!", MethodKind::Method, 0, BuiltinPrimitive::NullNot);
    manifest.register(program, instance(BuiltinClass::Null), "toString", MethodKind::Getter, 0, BuiltinPrimitive::NullToString);
    manifest.register(program, instance(BuiltinClass::Null), "toString", MethodKind::Method, 0, BuiltinPrimitive::NullToString);
    manifest.register(program, instance(BuiltinClass::Bool), "!", MethodKind::Method, 0, BuiltinPrimitive::BoolNot);
    manifest.register(program, instance(BuiltinClass::Bool), "toString", MethodKind::Getter, 0, BuiltinPrimitive::BoolToString);
    manifest.register(program, instance(BuiltinClass::Bool), "toString", MethodKind::Method, 0, BuiltinPrimitive::BoolToString);

    // Num instance methods and operators.
    let n = instance(BuiltinClass::Num);
    for (name, op) in [
        ("+", BuiltinPrimitive::NumAdd), ("-", BuiltinPrimitive::NumSub),
        ("*", BuiltinPrimitive::NumMul), ("**", BuiltinPrimitive::NumPow),
        ("/", BuiltinPrimitive::NumDiv),
        ("%", BuiltinPrimitive::NumMod), ("<", BuiltinPrimitive::NumLt),
        ("<=", BuiltinPrimitive::NumLe), (">", BuiltinPrimitive::NumGt),
        (">=", BuiltinPrimitive::NumGe), ("==", BuiltinPrimitive::NumEq),
        ("!=", BuiltinPrimitive::NumNe), ("&", BuiltinPrimitive::NumBitAnd),
        ("|", BuiltinPrimitive::NumBitOr), ("^", BuiltinPrimitive::NumBitXor),
        ("<<", BuiltinPrimitive::NumShl), (">>", BuiltinPrimitive::NumShr),
        ("..", BuiltinPrimitive::NumInclusiveRange),
        ("...", BuiltinPrimitive::NumExclusiveRange),
    ] {
        manifest.register(program, n, name, MethodKind::Method, 1, op);
    }
    manifest.register(program, n, "-", MethodKind::Method, 0, BuiltinPrimitive::NumNeg);
    manifest.register(program, n, "~", MethodKind::Method, 0, BuiltinPrimitive::NumBitNot);
    for (name, op) in [
        ("abs", BuiltinPrimitive::NumAbs), ("floor", BuiltinPrimitive::NumFloor),
        ("ceil", BuiltinPrimitive::NumCeil), ("round", BuiltinPrimitive::NumRound),
        ("sqrt", BuiltinPrimitive::NumSqrt), ("sin", BuiltinPrimitive::NumSin),
        ("cos", BuiltinPrimitive::NumCos), ("tan", BuiltinPrimitive::NumTan),
        ("log", BuiltinPrimitive::NumLog), ("exp", BuiltinPrimitive::NumExp),
        ("isInteger", BuiltinPrimitive::NumIsInteger), ("isNan", BuiltinPrimitive::NumIsNan),
        ("isInfinity", BuiltinPrimitive::NumIsInfinity), ("toString", BuiltinPrimitive::NumToString),
    ] {
        manifest.register(program, n, name, MethodKind::Getter, 0, op);
    }
    manifest.register(program, n, "toString", MethodKind::Method, 0, BuiltinPrimitive::NumToString);
    let ns = static_(BuiltinId::Num);
    manifest.register(program, ns, "fromString", MethodKind::Method, 1, BuiltinPrimitive::NumFromString);
    manifest.register(program, ns, "pi", MethodKind::Getter, 0, BuiltinPrimitive::NumPi);
    manifest.register(program, ns, "tau", MethodKind::Getter, 0, BuiltinPrimitive::NumTau);
    manifest.register(program, ns, "infinity", MethodKind::Getter, 0, BuiltinPrimitive::NumInfinity);
    manifest.register(program, ns, "nan", MethodKind::Getter, 0, BuiltinPrimitive::NumNan);

    // String.
    let st = instance(BuiltinClass::String);
    for (name, kind, arity, op) in [
        ("count", MethodKind::Getter, 0, BuiltinPrimitive::StringCount),
        ("length", MethodKind::Getter, 0, BuiltinPrimitive::StringCount),
        ("utf8Length", MethodKind::Getter, 0, BuiltinPrimitive::StringUtf8Length),
        ("utf16Length", MethodKind::Getter, 0, BuiltinPrimitive::StringUtf16Length),
        ("codePointAt", MethodKind::Method, 1, BuiltinPrimitive::StringCodePointAt),
        ("isEmpty", MethodKind::Getter, 0, BuiltinPrimitive::StringIsEmpty),
        ("==", MethodKind::Method, 1, BuiltinPrimitive::StringEq),
        ("!=", MethodKind::Method, 1, BuiltinPrimitive::StringNe),
        ("[]", MethodKind::SubscriptGetter, 1, BuiltinPrimitive::StringSubscript),
        ("contains", MethodKind::Method, 1, BuiltinPrimitive::StringContains),
        ("includes", MethodKind::Method, 1, BuiltinPrimitive::StringContains),
        ("startsWith", MethodKind::Method, 1, BuiltinPrimitive::StringStartsWith),
        ("startsWith", MethodKind::Method, 2, BuiltinPrimitive::StringStartsWith),
        ("endsWith", MethodKind::Method, 1, BuiltinPrimitive::StringEndsWith),
        ("endsWith", MethodKind::Method, 2, BuiltinPrimitive::StringEndsWith),
        ("indexOf", MethodKind::Method, 1, BuiltinPrimitive::StringIndexOf),
        ("indexOf", MethodKind::Method, 2, BuiltinPrimitive::StringIndexOf),
        ("lastIndexOf", MethodKind::Method, 1, BuiltinPrimitive::StringLastIndexOf),
        ("lastIndexOf", MethodKind::Method, 2, BuiltinPrimitive::StringLastIndexOf),
        ("padStart", MethodKind::Method, 1, BuiltinPrimitive::StringPadStart),
        ("padStart", MethodKind::Method, 2, BuiltinPrimitive::StringPadStart),
        ("padEnd", MethodKind::Method, 1, BuiltinPrimitive::StringPadEnd),
        ("padEnd", MethodKind::Method, 2, BuiltinPrimitive::StringPadEnd),
        ("split", MethodKind::Method, 0, BuiltinPrimitive::StringSplit),
        ("split", MethodKind::Method, 1, BuiltinPrimitive::StringSplit),
        ("split", MethodKind::Method, 2, BuiltinPrimitive::StringSplit),
        ("repeat", MethodKind::Method, 1, BuiltinPrimitive::StringRepeat),
        ("replace", MethodKind::Method, 2, BuiltinPrimitive::StringReplace),
        ("replaceAll", MethodKind::Method, 2, BuiltinPrimitive::StringReplaceAll),
        ("slice", MethodKind::Method, 1, BuiltinPrimitive::StringSlice),
        ("slice", MethodKind::Method, 2, BuiltinPrimitive::StringSlice),
        ("substring", MethodKind::Method, 1, BuiltinPrimitive::StringSubstring),
        ("substring", MethodKind::Method, 2, BuiltinPrimitive::StringSubstring),
        ("trim", MethodKind::Method, 0, BuiltinPrimitive::StringTrim),
        ("trimStart", MethodKind::Method, 0, BuiltinPrimitive::StringTrimStart),
        ("trimEnd", MethodKind::Method, 0, BuiltinPrimitive::StringTrimEnd),
        ("toUpperCase", MethodKind::Method, 0, BuiltinPrimitive::StringToUpperCase),
        ("toLowerCase", MethodKind::Method, 0, BuiltinPrimitive::StringToLowerCase),
        ("hashCode", MethodKind::Method, 0, BuiltinPrimitive::StringHashCode),
        ("toString", MethodKind::Getter, 0, BuiltinPrimitive::StringToString),
        ("iterate", MethodKind::Method, 1, BuiltinPrimitive::StringIterate),
        ("iteratorValue", MethodKind::Method, 1, BuiltinPrimitive::StringIteratorValue),
    ] {
        manifest.register(program, st, name, kind, arity, op);
    }
    manifest.register(program, st, "toString", MethodKind::Method, 0, BuiltinPrimitive::StringToString);
    manifest.register(program, static_(BuiltinId::String), "fromCodePoint", MethodKind::Method, 1, BuiltinPrimitive::StringFromCodePoint);

    // Keep String.+ inside Napalm/WIR instead of the host primitive ABI. This lets
    // the RHS use the ordinary virtual `toString()` protocol, including methods
    // implemented by user classes, while still exposing StringConcat to the JIT.
    let string_add_method = program.intern_method("+", MethodKind::Method, 1);
    let to_string_method = program.intern_method("toString", MethodKind::Method, 0);
    let string_module = program.add_module("<core:string>", 0);
    let mut string_add = Builder::new(
        program,
        string_module,
        "String.+",
        FunctionKind::Method,
        vec![Type::String, Type::Top],
        Type::String,
    );
    let left = string_add.param(0);
    let right = string_add.param(1);
    let right = string_add.invoke_typed(right, to_string_method, Vec::new(), Type::String);
    let result = string_add.emit1(Inst::StringConcat { left, right }, Type::String);
    string_add.ret(result);
    manifest.string_add = Some((string_add_method, string_add.finish()));

    // Dynamic `anything + String` needs the same rule even when static analysis
    // could not see the String. The interpreter redirects such Invoke sites to
    // this hidden helper before executing a cached receiver-specific `+` target.
    let mut string_right_add = Builder::new(
        program,
        string_module,
        "<string-right-add>",
        FunctionKind::Method,
        vec![Type::Top, Type::String],
        Type::String,
    );
    let left = string_right_add.param(0);
    let right = string_right_add.param(1);
    let left = string_right_add.invoke_typed(left, to_string_method, Vec::new(), Type::String);
    let result = string_right_add.emit1(Inst::StringConcat { left, right }, Type::String);
    string_right_add.ret(result);
    manifest.string_right_add = Some(string_right_add.finish());

    // Connections own SQLite resources; query construction captures scalar values.
    // `Database.open(mode)` for Memory/Temporary, `Database.open(mode, path)`
    // for the modes that name a file or shared database.
    for arity in [1, 2] {
        manifest.register_native(program, static_(BuiltinId::Database), "open", MethodKind::Method, arity, NativeBuiltin::Database(MxNative::Open));
    }
    for mode in DatabaseMode::ALL {
        manifest.register_native(program, static_(BuiltinId::DatabaseMode), mode.name(), MethodKind::Getter, 0, NativeBuiltin::Database(MxNative::Mode(mode)));
    }
    manifest.register_native(program, static_(BuiltinId::DatabaseQuery), "__capture", MethodKind::Method, 2, NativeBuiltin::Database(MxNative::Capture));
    for (name, arity, native) in [
        ("getVersion", 0, MxNative::GetVersion),
        ("setVersion", 1, MxNative::SetVersion),
        ("execute", 1, MxNative::Execute),
        ("close", 0, MxNative::Close),
    ] {
        manifest.register_native(program, instance(BuiltinClass::Database), name, MethodKind::Method, arity, NativeBuiltin::Database(native));
    }
    manifest.register_native(program, instance(BuiltinClass::Database), "closed", MethodKind::Getter, 0, NativeBuiltin::Database(MxNative::Closed));

    // JSON reuses the fetch stack's codecs.
    manifest.register_native(
        program,
        static_(BuiltinId::JSON),
        "parse",
        MethodKind::Method,
        1,
        NativeBuiltin::Json(JsonNative::Parse),
    );
    manifest.register_native(
        program,
        static_(BuiltinId::JSON),
        "stringify",
        MethodKind::Method,
        1,
        NativeBuiltin::Json(JsonNative::Stringify),
    );

    // Process streams are native heap objects. The Process.* getters return
    // VM-rooted singletons: standard descriptors cannot be closed by scripts.
    for (name, native) in [
        ("stdin", ProcessNative::Stdin),
        ("stdout", ProcessNative::Stdout),
        ("stderr", ProcessNative::Stderr),
        ("args", ProcessNative::Args),
    ] {
        manifest.register_native(program, static_(BuiltinId::Process), name,
            MethodKind::Getter, 0, NativeBuiltin::Process(native));
    }
    for (name, arity, native) in [
        ("cwd", 0, ProcessNative::Cwd),
        ("chdir", 1, ProcessNative::Chdir),
        ("getenv", 1, ProcessNative::Getenv),
        ("exit", 1, ProcessNative::Exit),
    ] {
        manifest.register_native(program, static_(BuiltinId::Process), name,
            MethodKind::Method, arity, NativeBuiltin::Process(native));
    }
    for (name, arity, native) in [
        ("read", 1, InputStreamNative::Read),
        ("readExact", 1, InputStreamNative::ReadExact),
        ("readLine", 0, InputStreamNative::ReadLine),
        ("close", 0, InputStreamNative::Close),
    ] {
        manifest.register_native(program, instance(BuiltinClass::InputStream), name,
            MethodKind::Method, arity, NativeBuiltin::InputStream(native));
    }
    for (name, arity, native) in [
        ("write", 1, OutputStreamNative::Write),
        ("writeAll", 1, OutputStreamNative::WriteAll),
        ("writeText", 1, OutputStreamNative::WriteText),
        ("flush", 0, OutputStreamNative::Flush),
        ("close", 0, OutputStreamNative::Close),
    ] {
        manifest.register_native(program, instance(BuiltinClass::OutputStream), name,
            MethodKind::Method, arity, NativeBuiltin::OutputStream(native));
    }

    // Lexical path operations are platform-independent; the runtime selects the
    // appropriate path syntax from the input (Windows drive/UNC or POSIX).
    // Variadic calls must have a dispatch entry at each legal call arity.
    for arity in 0..=16u8 {
        manifest.register_native(program, static_(BuiltinId::Path), "join",
            MethodKind::Method, arity, NativeBuiltin::Path(PathNative::Join));
        manifest.register_native(program, static_(BuiltinId::Path), "resolve",
            MethodKind::Method, arity, NativeBuiltin::Path(PathNative::Resolve));
    }
    for (name, arity, native) in [
        ("normalize", 1, PathNative::Normalize),
        ("dirname", 1, PathNative::Dirname),
        ("basename", 1, PathNative::Basename),
        ("extension", 1, PathNative::Extension),
        ("isAbsolute", 1, PathNative::IsAbsolute),
        ("relative", 2, PathNative::Relative),
    ] {
        manifest.register_native(program, static_(BuiltinId::Path), name,
            MethodKind::Method, arity, NativeBuiltin::Path(native));
    }
    for (name, native) in [
        ("parse", UriNative::Parse),
        ("fromFilePath", UriNative::FromFilePath),
        ("toFilePath", UriNative::ToFilePath),
    ] {
        manifest.register_native(program, static_(BuiltinId::Uri), name,
            MethodKind::Method, 1, NativeBuiltin::Uri(native));
    }

    // Synchronous native filesystem utilities. File data is transferred through
    // the existing String / Bytes representations, never through an FFI pointer.
    for (name, arity, native) in [
        ("readText", 1, FsNative::ReadText),
        ("open", 2, FsNative::Open),
        ("readBytes", 1, FsNative::ReadBytes),
        ("writeText", 2, FsNative::WriteText),
        ("writeBytes", 2, FsNative::WriteBytes),
        ("exists", 1, FsNative::Exists),
        ("stat", 1, FsNative::Stat),
        ("readDir", 1, FsNative::ReadDir),
        ("realPath", 1, FsNative::RealPath),
        ("mkdir", 1, FsNative::Mkdir),
        ("mkdirAll", 1, FsNative::MkdirAll),
        ("removeFile", 1, FsNative::RemoveFile),
        ("rename", 2, FsNative::Rename),
    ] {
        manifest.register_native(
            program,
            static_(BuiltinId::Fs),
            name,
            MethodKind::Method,
            arity,
            NativeBuiltin::Fs(native),
        );
    }

    for class in [BuiltinClass::FileInfo, BuiltinClass::File] {
        for (name, native) in [
            ("path", FileNative::Path), ("name", FileNative::Name),
            ("modifiedAt", FileNative::ModifiedAt), ("createdAt", FileNative::CreatedAt),
        ] {
            manifest.register_native(program, instance(class), name, MethodKind::Getter, 0, NativeBuiltin::File(native));
        }
    }
    for (name, native) in [
        ("size", FileNative::Size), ("isFile", FileNative::IsFile),
        ("isDirectory", FileNative::IsDirectory), ("isSymlink", FileNative::IsSymlink),
    ] {
        manifest.register_native(program, instance(BuiltinClass::FileInfo), name, MethodKind::Getter, 0, NativeBuiltin::File(native));
    }
    for (name, arity, native) in [
        ("read", 1, FileNative::Read), ("write", 1, FileNative::Write),
        ("seek", 1, FileNative::Seek), ("flush", 0, FileNative::Flush),
        ("close", 0, FileNative::Close),
    ] {
        manifest.register_native(program, instance(BuiltinClass::File), name, MethodKind::Method, arity, NativeBuiltin::File(native));
    }

    // `.orange` packages: tar archives compressed with Zstandard level 18.
    // `Package.package(name)` returns a builder; its mutators return the
    // builder itself so calls chain, and `finish()` writes the package.
    let package_static = static_(BuiltinId::Package);
    manifest.register_native(program, package_static, "package",
        MethodKind::Method, 1, NativeBuiltin::Package(PackageNative::Package));
    for arity in [1, 2] {
        manifest.register_native(program, package_static, "unpackage",
            MethodKind::Method, arity, NativeBuiltin::Package(PackageNative::Unpackage));
    }
    for (name, arity, native) in [
        ("addFile", 1, PackageNative::AddFile),
        ("addFiles", 1, PackageNative::AddFiles),
        ("addFolder", 1, PackageNative::AddFolder),
        ("setPackageDest", 1, PackageNative::SetPackageDest),
        ("finish", 0, PackageNative::Finish),
    ] {
        manifest.register_native(program, instance(BuiltinClass::Package), name,
            MethodKind::Method, arity, NativeBuiltin::Package(native));
    }

    // regexr's public API, with both Rust spelling and Napalm camelCase aliases.
    for (builtin, name, native) in [
        (BuiltinId::Regex, "new", RegexNative::New),
        (BuiltinId::Regex, "escape", RegexNative::Escape),
        (BuiltinId::Regex, "builder", RegexNative::BuilderNew),
        (BuiltinId::RegexBuilder, "new", RegexNative::BuilderNew),
    ] {
        manifest.register_native(program, static_(builtin), name, MethodKind::Method, 1, NativeBuiltin::Regex(native));
    }
    for (class, methods) in [
        (BuiltinClass::Regex, &[
            ("as_str", "asStr", 0, RegexNative::AsStr),
            ("engine_name", "engineName", 0, RegexNative::EngineName),
            ("capture_names", "captureNames", 0, RegexNative::CaptureNames),
            ("is_match", "isMatch", 1, RegexNative::IsMatch),
            ("try_is_match", "tryIsMatch", 1, RegexNative::TryIsMatch),
            ("find", "find", 1, RegexNative::Find),
            ("try_find", "tryFind", 1, RegexNative::TryFind),
            ("find_iter", "findIter", 1, RegexNative::FindIter),
            ("captures", "captures", 1, RegexNative::Captures),
            ("try_captures", "tryCaptures", 1, RegexNative::TryCaptures),
            ("captures_iter", "capturesIter", 1, RegexNative::CapturesIter),
            ("replace", "replace", 2, RegexNative::Replace),
            ("replace_all", "replaceAll", 2, RegexNative::ReplaceAll),
        ][..]),
        (BuiltinClass::RegexBuilder, &[
            ("jit", "jit", 1, RegexNative::Jit),
            ("optimize_prefixes", "optimizePrefixes", 1, RegexNative::OptimizePrefixes),
            ("backtrack_limit", "backtrackLimit", 1, RegexNative::BacktrackLimit),
            ("size_limit", "sizeLimit", 1, RegexNative::SizeLimit),
            ("nest_limit", "nestLimit", 1, RegexNative::NestLimit),
            ("build", "build", 0, RegexNative::Build),
        ][..]),
        (BuiltinClass::RegexMatch, &[
            ("start", "start", 0, RegexNative::Start),
            ("end", "end", 0, RegexNative::End),
            ("as_str", "asStr", 0, RegexNative::AsStr),
            ("as_bytes", "asBytes", 0, RegexNative::AsBytes),
            ("range", "range", 0, RegexNative::Range),
            ("len", "len", 0, RegexNative::Len),
            ("is_empty", "isEmpty", 0, RegexNative::IsEmpty),
        ][..]),
        (BuiltinClass::RegexCaptures, &[
            ("len", "len", 0, RegexNative::Len),
            ("is_empty", "isEmpty", 0, RegexNative::IsEmpty),
            ("get", "get", 1, RegexNative::Get),
            ("name", "name", 1, RegexNative::Name),
        ][..]),
    ] {
        for &(rust, camel, arity, native) in methods {
            manifest.register_native(program, instance(class), rust, MethodKind::Method, arity, NativeBuiltin::Regex(native));
            if camel != rust {
                manifest.register_native(program, instance(class), camel, MethodKind::Method, arity, NativeBuiltin::Regex(native));
            }
        }
    }
    for class in [BuiltinClass::RegexMatch, BuiltinClass::RegexCaptures] {
        manifest.register_native(program, instance(class), "length", MethodKind::Getter, 0, NativeBuiltin::Regex(RegexNative::Len));
    }
    manifest.register_native(program, instance(BuiltinClass::RegexCaptures), "[]", MethodKind::SubscriptGetter, 1, NativeBuiltin::Regex(RegexNative::Index));

    // Native immutable Bytes and mutable ByteBuffer. These are ordinary
    // runtime calls so both JIT tiers use the established GC-safe call ABI.
    let bytes_class = instance(BuiltinClass::Bytes);
    let buffer_class = instance(BuiltinClass::ByteBuffer);
    for (name, arity, native) in [
        ("empty", 0, BytesNative::BytesEmpty),
        ("alloc", 1, BytesNative::BytesAlloc),
        ("fromUtf8", 1, BytesNative::BytesFromUtf8),
        ("fromArray", 1, BytesNative::BytesFromArray),
    ] {
        manifest.register_native(program, static_(BuiltinId::Bytes), name, MethodKind::Method, arity, NativeBuiltin::Bytes(native));
    }
    for arity in [0, 1] {
        manifest.register_native(program, static_(BuiltinId::ByteBuffer), "new", MethodKind::Method, arity, NativeBuiltin::Bytes(BytesNative::BufferNew));
    }
    for (name, kind, arity, native) in [
        ("length", MethodKind::Getter, 0, BytesNative::BytesLength),
        ("isEmpty", MethodKind::Getter, 0, BytesNative::BytesIsEmpty),
        ("[]", MethodKind::SubscriptGetter, 1, BytesNative::BytesIndex),
        ("slice", MethodKind::Method, 1, BytesNative::BytesSlice),
        ("slice", MethodKind::Method, 2, BytesNative::BytesSlice),
        ("clone", MethodKind::Method, 0, BytesNative::BytesClone),
        ("toUtf8", MethodKind::Method, 0, BytesNative::BytesToUtf8),
        ("toArray", MethodKind::Method, 0, BytesNative::BytesToArray),
        ("toMutable", MethodKind::Method, 0, BytesNative::BytesToMutable),
        ("indexOf", MethodKind::Method, 1, BytesNative::BytesIndexOf),
        ("toString", MethodKind::Getter, 0, BytesNative::BytesToString),
        ("toString", MethodKind::Method, 0, BytesNative::BytesToString),
        ("iterate", MethodKind::Method, 1, BytesNative::BytesIterate),
        ("iteratorValue", MethodKind::Method, 1, BytesNative::BytesIteratorValue),
    ] {
        manifest.register_native(program, bytes_class, name, kind, arity, NativeBuiltin::Bytes(native));
    }
    for (name, kind, arity, native) in [
        ("length", MethodKind::Getter, 0, BytesNative::BufferLength),
        ("capacity", MethodKind::Getter, 0, BytesNative::BufferCapacity),
        ("isEmpty", MethodKind::Getter, 0, BytesNative::BufferIsEmpty),
        ("[]", MethodKind::SubscriptGetter, 1, BytesNative::BufferIndex),
        ("[]=", MethodKind::SubscriptSetter, 2, BytesNative::BufferIndexSet),
        ("append", MethodKind::Method, 1, BytesNative::BufferAppend),
        ("reserve", MethodKind::Method, 1, BytesNative::BufferReserve),
        ("resize", MethodKind::Method, 1, BytesNative::BufferResize),
        ("writeUInt8", MethodKind::Method, 1, BytesNative::BufferWriteU8),
        ("writeUInt16BE", MethodKind::Method, 1, BytesNative::BufferWriteU16BE),
        ("writeUInt16LE", MethodKind::Method, 1, BytesNative::BufferWriteU16LE),
        ("writeUInt32BE", MethodKind::Method, 1, BytesNative::BufferWriteU32BE),
        ("writeUInt32LE", MethodKind::Method, 1, BytesNative::BufferWriteU32LE),
        ("take", MethodKind::Method, 1, BytesNative::BufferTake),
        ("peek", MethodKind::Method, 1, BytesNative::BufferPeek),
        ("discard", MethodKind::Method, 1, BytesNative::BufferDiscard),
        ("freeze", MethodKind::Method, 0, BytesNative::BufferFreeze),
        ("clear", MethodKind::Method, 0, BytesNative::BufferClear),
        ("fill", MethodKind::Method, 1, BytesNative::BufferFill),
        ("indexOf", MethodKind::Method, 1, BytesNative::BufferIndexOf),
        ("toUtf8", MethodKind::Method, 0, BytesNative::BufferToUtf8),
        ("toString", MethodKind::Getter, 0, BytesNative::BufferToString),
        ("toString", MethodKind::Method, 0, BytesNative::BufferToString),
        ("iterate", MethodKind::Method, 1, BytesNative::BufferIterate),
        ("iteratorValue", MethodKind::Method, 1, BytesNative::BufferIteratorValue),
    ] {
        manifest.register_native(program, buffer_class, name, kind, arity, NativeBuiltin::Bytes(native));
    }

    // List.
    let list = instance(BuiltinClass::List);
    for (name, kind, arity, op) in [
        ("count", MethodKind::Getter, 0, BuiltinPrimitive::ListCount),
        ("length", MethodKind::Getter, 0, BuiltinPrimitive::ListCount),
        // Keep the historical method form too. Source written before the JS-like
        // property migration commonly uses `list.length()`.
        ("length", MethodKind::Method, 0, BuiltinPrimitive::ListCount),
        ("isEmpty", MethodKind::Getter, 0, BuiltinPrimitive::ListIsEmpty),
        ("+", MethodKind::Method, 1, BuiltinPrimitive::ListConcat),
        ("add", MethodKind::Method, 1, BuiltinPrimitive::ListAdd),
        ("push", MethodKind::Method, 1, BuiltinPrimitive::ListPush),
        ("pop", MethodKind::Method, 0, BuiltinPrimitive::ListPop),
        ("shift", MethodKind::Method, 0, BuiltinPrimitive::ListShift),
        ("unshift", MethodKind::Method, 1, BuiltinPrimitive::ListUnshift),
        ("setLength", MethodKind::Method, 1, BuiltinPrimitive::ListSetLength),
        ("fill", MethodKind::Method, 1, BuiltinPrimitive::ListFill),
        ("insert", MethodKind::Method, 2, BuiltinPrimitive::ListInsert),
        ("removeAt", MethodKind::Method, 1, BuiltinPrimitive::ListRemoveAt),
        ("clear", MethodKind::Method, 0, BuiltinPrimitive::ListClear),
        ("[]", MethodKind::SubscriptGetter, 1, BuiltinPrimitive::ListSubscript),
        ("[]=", MethodKind::SubscriptSetter, 2, BuiltinPrimitive::ListSubscriptSet),
        ("iterate", MethodKind::Method, 1, BuiltinPrimitive::ListIterate),
        ("iteratorValue", MethodKind::Method, 1, BuiltinPrimitive::ListIteratorValue),
        ("toString", MethodKind::Getter, 0, BuiltinPrimitive::ListToString),
        ("concat", MethodKind::Method, 1, BuiltinPrimitive::ListConcat),
        ("slice", MethodKind::Method, 0, BuiltinPrimitive::ListSlice),
        ("slice", MethodKind::Method, 1, BuiltinPrimitive::ListSlice),
        ("slice", MethodKind::Method, 2, BuiltinPrimitive::ListSlice),
        ("reverse", MethodKind::Method, 0, BuiltinPrimitive::ListReverse),
        ("sort", MethodKind::Method, 0, BuiltinPrimitive::ListSortNatural),
    ] {
        manifest.register(program, list, name, kind, arity, op);
    }
    manifest.register(program, list, "toString", MethodKind::Method, 0, BuiltinPrimitive::ListToString);
    manifest.register(program, static_(BuiltinId::List), "filled", MethodKind::Method, 2, BuiltinPrimitive::ListFilled);
    manifest.register(program, static_(BuiltinId::List), "new", MethodKind::Method, 1, BuiltinPrimitive::ListNew);
    // Compiler-only target for `new Array<Number>(n)`. Keeping it on List avoids
    // introducing a second runtime class identity for Array.
    manifest.register(program, static_(BuiltinId::List), "__newNumberArray", MethodKind::Method, 1, BuiltinPrimitive::ListNewNumber);
    let remove = program.intern_method("remove", MethodKind::Method, 1);
    let equals = program.intern_method("==", MethodKind::Method, 1);
    let module = program.add_module("<core:list>", 0);
    let mut b = Builder::new(program, module, "List.remove", FunctionKind::Method,
        vec![Type::List(None), Type::Top], Type::Top);
    let list = b.param(0);
    let value = b.param(1);
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let body = b.new_block(&[]);
    let found = b.new_block(&[]);
    let advance = b.new_block(&[]);
    let missing = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero]);
    b.position_at(header);
    let len = b.emit1(Inst::ListLen { list }, Type::Int32);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, body, vec![], missing, vec![]);
    b.position_at(body);
    let item = b.emit1(Inst::ListGet { list, index }, Type::Top);
    // Dispatch == normally: user-defined equality can execute Napalm and trigger GC.
    let equal = b.invoke(item, equals, vec![value]);
    b.branch(equal, found, vec![], advance, vec![]);
    b.position_at(found);
    let removed = b.emit1(Inst::ListRemoveAt { list, index }, Type::Top);
    b.ret(removed);
    b.position_at(advance);
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next]);
    b.position_at(missing);
    let null = b.const_null();
    b.ret(null);
    manifest.list_remove = Some((remove, b.finish()));

    // Convert elements through the normal virtual protocol, then join all parts
    // in one native allocation instead of repeatedly copying a growing String.
    manifest.register(program, instance(BuiltinClass::List), "__joinStrings",
        MethodKind::Method, 1, BuiltinPrimitive::ListJoinStrings);
    let join_primitive = manifest.bindings.last().unwrap().primitive;
    let subscript = program.intern_method("[]", MethodKind::SubscriptGetter, 1);
    for arity in [0, 1] {
        let method = program.intern_method("join", MethodKind::Method, arity);
        let params = if arity == 0 { vec![Type::List(None)] }
            else { vec![Type::List(None), Type::Top] };
        let mut b = Builder::new(program, module, "List.join", FunctionKind::Method,
            params, Type::String);
        let source = b.param(0);
        let len = b.emit1(Inst::ListLen { list: source }, Type::Int32);
        let separator = if arity == 0 {
            b.const_string(",")
        } else {
            let separator = b.param(1);
            b.invoke_typed(separator, to_string_method, Vec::new(), Type::String)
        };
        let parts = b.emit1(Inst::AllocList { capacity: Some(len) }, Type::List(None));
        let empty = b.const_string("");
        let null = b.const_null();
        let header = b.new_block(&[]);
        let index = b.add_block_param(header, Type::Int32);
        let body = b.new_block(&[]);
        let convert = b.new_block(&[]);
        let append = b.new_block(&[]);
        let text = b.add_block_param(append, Type::String);
        let done = b.new_block(&[]);
        let zero = b.const_i32(0);
        b.jump(header, vec![zero]);
        b.position_at(header);
        let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
        b.branch(more, body, vec![], done, vec![]);
        b.position_at(body);
        // Subscript dispatch returns null if a toString() callback shortened
        // the source. The initial length still determines the separator count.
        let boxed_index = b.emit1(Inst::Int32ToNum { value: index }, Type::Num);
        let item = b.invoke(source, subscript, vec![boxed_index]);
        let missing = b.emit1(Inst::RefEq { left: item, right: null }, Type::Bool);
        b.branch(missing, append, vec![empty], convert, vec![]);
        b.position_at(convert);
        let converted = b.invoke_typed(item, to_string_method, Vec::new(), Type::String);
        b.jump(append, vec![converted]);
        b.position_at(append);
        b.emit0(Inst::ListAppend { list: parts, value: text });
        let one = b.const_i32(1);
        let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
        b.jump(header, vec![next]);
        b.position_at(done);
        let result = b.emit1(Inst::CallPrimitive {
            primitive: join_primitive, args: vec![parts, separator],
        }, Type::String);
        b.ret(result);
        manifest.list_functions.push((method, b.finish()));
    }

    // Higher-order List operations stay in WIR instead of Host primitives. This
    // gives callbacks ordinary Napalm call semantics, lets GC maps remain precise,
    // and leaves the optimizer/JIT free to inline or specialize the loop later.
    let call1 = program.intern_method("call", MethodKind::Method, 1);
    let call2 = program.intern_method("call", MethodKind::Method, 2);

    let map_method = program.intern_method("map", MethodKind::Method, 1);
    let mut b = Builder::new(
        program,
        module,
        "List.map",
        FunctionKind::Method,
        vec![Type::List(None), Type::Top],
        Type::List(None),
    );
    let source = b.param(0);
    let callback = b.param(1);
    let len = b.emit1(Inst::ListLen { list: source }, Type::Int32);
    let result = b.emit1(Inst::AllocList { capacity: Some(len) }, Type::List(None));
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let body = b.new_block(&[]);
    let done = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero]);
    b.position_at(header);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, body, vec![], done, vec![]);
    b.position_at(body);
    let item = b.emit1(Inst::ListGet { list: source, index }, Type::Top);
    let mapped = b.invoke(callback, call1, vec![item]);
    b.emit0(Inst::ListAppend { list: result, value: mapped });
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next]);
    b.position_at(done);
    b.ret(result);
    manifest.list_functions.push((map_method, b.finish()));

    let filter_method = program.intern_method("filter", MethodKind::Method, 1);
    let mut b = Builder::new(
        program,
        module,
        "List.filter",
        FunctionKind::Method,
        vec![Type::List(None), Type::Top],
        Type::List(None),
    );
    let source = b.param(0);
    let callback = b.param(1);
    let len = b.emit1(Inst::ListLen { list: source }, Type::Int32);
    let result = b.emit1(Inst::AllocList { capacity: Some(len) }, Type::List(None));
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let body = b.new_block(&[]);
    let keep = b.new_block(&[]);
    let advance = b.new_block(&[]);
    let done = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero]);
    b.position_at(header);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, body, vec![], done, vec![]);
    b.position_at(body);
    let item = b.emit1(Inst::ListGet { list: source, index }, Type::Top);
    let predicate = b.invoke(callback, call1, vec![item]);
    b.branch(predicate, keep, vec![], advance, vec![]);
    b.position_at(keep);
    b.emit0(Inst::ListAppend { list: result, value: item });
    b.jump(advance, vec![]);
    b.position_at(advance);
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next]);
    b.position_at(done);
    b.ret(result);
    manifest.list_functions.push((filter_method, b.finish()));

    let reduce_method = program.intern_method("reduce", MethodKind::Method, 2);
    let mut b = Builder::new(
        program,
        module,
        "List.reduce",
        FunctionKind::Method,
        vec![Type::List(None), Type::Top, Type::Top],
        Type::Top,
    );
    let source = b.param(0);
    let callback = b.param(1);
    let initial = b.param(2);
    let len = b.emit1(Inst::ListLen { list: source }, Type::Int32);
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let acc = b.add_block_param(header, Type::Top);
    let body = b.new_block(&[]);
    let done = b.new_block(&[]);
    let result = b.add_block_param(done, Type::Top);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero, initial]);
    b.position_at(header);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, body, vec![], done, vec![acc]);
    b.position_at(body);
    let item = b.emit1(Inst::ListGet { list: source, index }, Type::Top);
    let next_acc = b.invoke(callback, call2, vec![acc, item]);
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next, next_acc]);
    b.position_at(done);
    b.ret(result);
    manifest.list_functions.push((reduce_method, b.finish()));

    install_list_search_functions(program, &mut manifest, module, call1, equals);
    install_list_sort_function(program, &mut manifest, module, call2);

    // Collections share the API and key equality; their storage is distinct.
    manifest.register(program, static_(BuiltinId::ConcurrentMap), "new", MethodKind::Method, 0, BuiltinPrimitive::ConcurrentMapNew);
    manifest.register(program, static_(BuiltinId::ConcurrentSet), "new", MethodKind::Method, 0, BuiltinPrimitive::ConcurrentSetNew);
    manifest.register(program, static_(BuiltinId::Map), "new", MethodKind::Method, 0, BuiltinPrimitive::MapNew);
    manifest.register(program, static_(BuiltinId::Set), "new", MethodKind::Method, 0, BuiltinPrimitive::SetNew);
    let set = instance(BuiltinClass::Set);
    for (name, kind, arity, op) in [
        ("size", MethodKind::Getter, 0, BuiltinPrimitive::SetCount),
        ("count", MethodKind::Getter, 0, BuiltinPrimitive::SetCount),
        ("isEmpty", MethodKind::Getter, 0, BuiltinPrimitive::SetIsEmpty),
        ("add", MethodKind::Method, 1, BuiltinPrimitive::SetAdd),
        ("has", MethodKind::Method, 1, BuiltinPrimitive::SetHas),
        ("delete", MethodKind::Method, 1, BuiltinPrimitive::SetDelete),
        ("clear", MethodKind::Method, 0, BuiltinPrimitive::SetClear),
        ("iterate", MethodKind::Method, 1, BuiltinPrimitive::SetIterate),
        ("iteratorValue", MethodKind::Method, 1, BuiltinPrimitive::SetIteratorValue),
        ("values", MethodKind::Method, 0, BuiltinPrimitive::SetValues),
        ("keys", MethodKind::Method, 0, BuiltinPrimitive::SetValues),
        ("entries", MethodKind::Method, 0, BuiltinPrimitive::SetEntries),
    ] {
        manifest.register(program, set, name, kind, arity, op);
    }
    // Map.
    let map = instance(BuiltinClass::Map);
    for (name, kind, arity, op) in [
        ("size", MethodKind::Getter, 0, BuiltinPrimitive::MapCount),
        ("get", MethodKind::Method, 1, BuiltinPrimitive::MapSubscript),
        ("set", MethodKind::Method, 2, BuiltinPrimitive::MapSet),
        ("has", MethodKind::Method, 1, BuiltinPrimitive::MapContainsKey),
        ("delete", MethodKind::Method, 1, BuiltinPrimitive::MapDelete),
        ("count", MethodKind::Getter, 0, BuiltinPrimitive::MapCount),
        ("isEmpty", MethodKind::Getter, 0, BuiltinPrimitive::MapIsEmpty),
        ("containsKey", MethodKind::Method, 1, BuiltinPrimitive::MapContainsKey),
        ("__has", MethodKind::Method, 1, BuiltinPrimitive::MapContainsKey),
        ("__delete", MethodKind::Method, 1, BuiltinPrimitive::MapDelete),
        ("__spreadInto", MethodKind::Method, 1, BuiltinPrimitive::MapSpreadInto),
        ("keys", MethodKind::Method, 0, BuiltinPrimitive::MapKeysList),
        ("values", MethodKind::Method, 0, BuiltinPrimitive::MapValuesList),
        ("entries", MethodKind::Method, 0, BuiltinPrimitive::MapEntriesList),
        ("[]", MethodKind::SubscriptGetter, 1, BuiltinPrimitive::MapSubscript),
        ("[]=", MethodKind::SubscriptSetter, 2, BuiltinPrimitive::MapSubscriptSet),
        ("remove", MethodKind::Method, 1, BuiltinPrimitive::MapRemove),
        ("clear", MethodKind::Method, 0, BuiltinPrimitive::MapClear),
        ("iterate", MethodKind::Method, 1, BuiltinPrimitive::MapIterate),
        ("iteratorValue", MethodKind::Method, 1, BuiltinPrimitive::MapIteratorValue),
        ("keys", MethodKind::Getter, 0, BuiltinPrimitive::MapKeys),
        ("toString", MethodKind::Getter, 0, BuiltinPrimitive::MapToString),
    ] {
        manifest.register(program, map, name, kind, arity, op);
    }

    // Each additional subscript descends into a nested List or Map. Setters
    // reserve one explicit argument for the value within the 16-argument ABI.
    for (target, getter, setter) in [
        (instance(BuiltinClass::List), BuiltinPrimitive::ListSubscript, BuiltinPrimitive::ListSubscriptSet),
        (map, BuiltinPrimitive::MapSubscript, BuiltinPrimitive::MapSubscriptSet),
    ] {
        for arity in 2..=crate::napalm_front::MAX_PARAMETERS as u8 {
            manifest.register(program, target, "[]", MethodKind::SubscriptGetter, arity, getter);
            if arity < crate::napalm_front::MAX_PARAMETERS as u8 {
                manifest.register(program, target, "[]=", MethodKind::SubscriptSetter, arity + 1, setter);
            }
        }
    }

    // Proxy. The proxy object itself owns no properties: property/subscript
    // operations are dispatched by the interpreter to the handler traps. Higher-
    // order enumeration lives in WIR so trap calls remain ordinary Napalm calls.
    manifest.register_native(
        program,
        static_(BuiltinId::Proxy),
        "new",
        MethodKind::Method,
        2,
        NativeBuiltin::ProxyNew,
    );
    manifest.register_native(
        program,
        instance(BuiltinClass::Proxy),
        "__ownKeys",
        MethodKind::Method,
        0,
        NativeBuiltin::ProxyOwnKeys,
    );
    manifest.register_native(
        program,
        instance(BuiltinClass::Proxy),
        "__has",
        MethodKind::Method,
        1,
        NativeBuiltin::ProxyHas,
    );
    manifest.register_native(
        program,
        instance(BuiltinClass::Proxy),
        "__delete",
        MethodKind::Method,
        1,
        NativeBuiltin::ProxyDelete,
    );
    manifest.register_native(
        program,
        instance(BuiltinClass::Proxy),
        "[]",
        MethodKind::SubscriptGetter,
        1,
        NativeBuiltin::ProxySubscriptGet,
    );
    manifest.register_native(
        program,
        instance(BuiltinClass::Proxy),
        "[]=",
        MethodKind::SubscriptSetter,
        2,
        NativeBuiltin::ProxySubscriptSet,
    );

    let proxy_module = program.add_module("<core:proxy>", 0);
    let own_keys = program.intern_method("__ownKeys", MethodKind::Method, 0);
    let subscript = program.intern_method("[]", MethodKind::SubscriptGetter, 1);

    let keys_method = program.intern_method("keys", MethodKind::Method, 0);
    let mut b = Builder::new(
        program,
        proxy_module,
        "Proxy.keys",
        FunctionKind::Method,
        vec![Type::Top],
        Type::List(None),
    );
    let proxy = b.param(0);
    let keys = b.invoke_typed(proxy, own_keys, Vec::new(), Type::List(None));
    b.ret(keys);
    manifest.proxy_functions.push((keys_method, b.finish()));

    let values_method = program.intern_method("values", MethodKind::Method, 0);
    let mut b = Builder::new(
        program,
        proxy_module,
        "Proxy.values",
        FunctionKind::Method,
        vec![Type::Top],
        Type::List(None),
    );
    let proxy = b.param(0);
    let keys = b.invoke_typed(proxy, own_keys, Vec::new(), Type::List(None));
    let len = b.emit1(Inst::ListLen { list: keys }, Type::Int32);
    let result = b.emit1(Inst::AllocList { capacity: Some(len) }, Type::List(None));
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let body = b.new_block(&[]);
    let done = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero]);
    b.position_at(header);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, body, vec![], done, vec![]);
    b.position_at(body);
    let key = b.emit1(Inst::ListGet { list: keys, index }, Type::Top);
    let value = b.invoke(proxy, subscript, vec![key]);
    b.emit0(Inst::ListAppend { list: result, value });
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next]);
    b.position_at(done);
    b.ret(result);
    manifest.proxy_functions.push((values_method, b.finish()));

    let entries_method = program.intern_method("entries", MethodKind::Method, 0);
    let mut b = Builder::new(
        program,
        proxy_module,
        "Proxy.entries",
        FunctionKind::Method,
        vec![Type::Top],
        Type::List(None),
    );
    let proxy = b.param(0);
    let keys = b.invoke_typed(proxy, own_keys, Vec::new(), Type::List(None));
    let len = b.emit1(Inst::ListLen { list: keys }, Type::Int32);
    let result = b.emit1(Inst::AllocList { capacity: Some(len) }, Type::List(None));
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let body = b.new_block(&[]);
    let done = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero]);
    b.position_at(header);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, body, vec![], done, vec![]);
    b.position_at(body);
    let key = b.emit1(Inst::ListGet { list: keys, index }, Type::Top);
    let value = b.invoke(proxy, subscript, vec![key]);
    let two = b.const_i32(2);
    let pair = b.emit1(Inst::AllocList { capacity: Some(two) }, Type::List(None));
    b.emit0(Inst::ListAppend { list: pair, value: key });
    b.emit0(Inst::ListAppend { list: pair, value });
    b.emit0(Inst::ListAppend { list: result, value: pair });
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next]);
    b.position_at(done);
    b.ret(result);
    manifest.proxy_functions.push((entries_method, b.finish()));

    let spread_method = program.intern_method("__spreadInto", MethodKind::Method, 1);
    let mut b = Builder::new(
        program,
        proxy_module,
        "Proxy.__spreadInto",
        FunctionKind::Method,
        vec![Type::Top, Type::Map],
        Type::Map,
    );
    let proxy = b.param(0);
    let destination = b.param(1);
    let keys = b.invoke_typed(proxy, own_keys, Vec::new(), Type::List(None));
    let len = b.emit1(Inst::ListLen { list: keys }, Type::Int32);
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let body = b.new_block(&[]);
    let done = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero]);
    b.position_at(header);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, body, vec![], done, vec![]);
    b.position_at(body);
    let key = b.emit1(Inst::ListGet { list: keys, index }, Type::Top);
    let value = b.invoke(proxy, subscript, vec![key]);
    b.emit0(Inst::MapSet { map: destination, key, value });
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next]);
    b.position_at(done);
    b.ret(destination);
    manifest.proxy_functions.push((spread_method, b.finish()));

    for (name, kind, arity, op) in [
        ("count", MethodKind::Getter, 0, BuiltinPrimitive::MapKeysCount),
        ("isEmpty", MethodKind::Getter, 0, BuiltinPrimitive::MapKeysIsEmpty),
        ("iterate", MethodKind::Method, 1, BuiltinPrimitive::MapKeysIterate),
        ("iteratorValue", MethodKind::Method, 1, BuiltinPrimitive::MapKeysIteratorValue),
    ] {
        manifest.register(program, instance(BuiltinClass::MapKeys), name, kind, arity, op);
    }
    manifest.register(program, instance(BuiltinClass::MapEntry), "key", MethodKind::Getter, 0, BuiltinPrimitive::MapEntryKey);
    manifest.register(program, instance(BuiltinClass::MapEntry), "value", MethodKind::Getter, 0, BuiltinPrimitive::MapEntryValue);

    manifest.register(program, map, "toString", MethodKind::Method, 0, BuiltinPrimitive::MapToString);

    // Expose the existing Map bytecode intrinsics through the public API. The
    // tracing JIT can inline these bodies and use shaped/PIC access or checked
    // dictionary helpers without losing the contracts on generic Maps.
    let module = program.add_module("<core:collections>", 0);
    for (class, arity) in [(BuiltinClass::Map, 2), (BuiltinClass::Set, 1)] {
        let method = program.intern_method("set_if_not_exists", MethodKind::Method, arity);
        let mut b = Builder::new(program, module, format!("{class:?}.set_if_not_exists"),
            FunctionKind::Method, vec![Type::Top; arity as usize + 1], Type::Top);
        let map = b.param(0);
        let key = b.param(1);
        let value = if arity == 1 { key } else { b.param(2) };
        let result = b.emit1(Inst::MapLookupOrInsert { map, key, value }, Type::Top);
        b.ret(result);
        manifest.collection_functions.push((instance(class), method, b.finish()));
    }
    for (name, kind, arity) in [
        ("get", MethodKind::Method, 1),
        ("set", MethodKind::Method, 2),
        ("size", MethodKind::Getter, 0),
    ] {
        let method = program.intern_method(name, kind, arity);
        let mut params = vec![Type::Map];
        params.extend((0..arity).map(|_| Type::Top));
        let mut b = Builder::new(program, module, format!("Map.{name}"), FunctionKind::Method, params, Type::Top);
        let receiver = b.param(0);
        let result = match name {
            "get" => { let key = b.param(1); b.emit1(Inst::MapGet { map: receiver, key }, Type::Top) }
            "set" => {
                let key = b.param(1); let value = b.param(2);
                b.emit0(Inst::MapSet { map: receiver, key, value });
                receiver
            }
            _ => {
                let len = b.emit1(Inst::MapLen { map: receiver }, Type::Int32);
                b.emit1(Inst::Int32ToNum { value: len }, Type::Num)
            }
        };
        b.ret(result);
        manifest.collection_functions.push((map, method, b.finish()));
    }

    // Range.
    manifest.register(program, static_(BuiltinId::Range), "new", MethodKind::Method, 2, BuiltinPrimitive::RangeNew);
    manifest.register(program, static_(BuiltinId::Range), "new", MethodKind::Method, 3, BuiltinPrimitive::RangeNew);
    let range = instance(BuiltinClass::Range);
    for (name, kind, arity, op) in [
        ("from", MethodKind::Getter, 0, BuiltinPrimitive::RangeFrom),
        ("count", MethodKind::Getter, 0, BuiltinPrimitive::RangeCount),
        ("to", MethodKind::Getter, 0, BuiltinPrimitive::RangeTo),
        ("min", MethodKind::Getter, 0, BuiltinPrimitive::RangeMin),
        ("max", MethodKind::Getter, 0, BuiltinPrimitive::RangeMax),
        ("isInclusive", MethodKind::Getter, 0, BuiltinPrimitive::RangeInclusive),
        ("iterate", MethodKind::Method, 1, BuiltinPrimitive::RangeIterate),
        ("iteratorValue", MethodKind::Method, 1, BuiltinPrimitive::RangeIteratorValue),
        ("toString", MethodKind::Getter, 0, BuiltinPrimitive::RangeToString),
    ] {
        manifest.register(program, range, name, kind, arity, op);
    }

    manifest.register(program, range, "toString", MethodKind::Method, 0, BuiltinPrimitive::RangeToString);

    // Fn.new/arity/call(...) are VM-native because closures own bytecode frame metadata.
    manifest.register_native(program, static_(BuiltinId::Fn), "new", MethodKind::Method, 1, NativeBuiltin::FnNew);
    manifest.register_native(program, instance(BuiltinClass::Closure), "arity", MethodKind::Getter, 0, NativeBuiltin::FnArity);
    for arity in 0..=16u8 {
        manifest.register_native(
            program,
            instance(BuiltinClass::Closure),
            "call",
            MethodKind::Method,
            arity,
            NativeBuiltin::FnCall,
        );
    }

    // Fiber operations manipulate the VM scheduler/frame graph and therefore
    // deliberately bypass the Host primitive ABI.
    manifest.register_native(program, static_(BuiltinId::Fiber), "current", MethodKind::Getter, 0, NativeBuiltin::FiberCurrent);
    manifest.register_native(program, static_(BuiltinId::Fiber), "new", MethodKind::Method, 1, NativeBuiltin::FiberNew);
    manifest.register_native(program, static_(BuiltinId::Generator), "__close", MethodKind::Method, 1, NativeBuiltin::GeneratorClose);
    manifest.register_native(program, static_(BuiltinId::Generator), "__is", MethodKind::Method, 1, NativeBuiltin::GeneratorIs);
    manifest.register_native(program, static_(BuiltinId::Generator), "__new", MethodKind::Method, 1, NativeBuiltin::GeneratorNew);
    for arity in 0..=1 {
        for (name, native) in [("next", NativeBuiltin::GeneratorNext), ("return", NativeBuiltin::GeneratorReturn), ("throw", NativeBuiltin::GeneratorThrow)] {
            manifest.register_native(program, instance(BuiltinClass::Generator), name, MethodKind::Method, arity, native);
        }
    }
    manifest.register_native(program, instance(BuiltinClass::Generator), "iterate", MethodKind::Method, 1, NativeBuiltin::GeneratorIterate);
    manifest.register_native(program, instance(BuiltinClass::Generator), "iteratorValue", MethodKind::Method, 1, NativeBuiltin::GeneratorIteratorValue);
    manifest.register_native(program, instance(BuiltinClass::Fiber), "error", MethodKind::Getter, 0, NativeBuiltin::FiberError);
    manifest.register_native(program, instance(BuiltinClass::Fiber), "isDone", MethodKind::Getter, 0, NativeBuiltin::FiberIsDone);
    for arity in 0..=1u8 {
        manifest.register_native(program, instance(BuiltinClass::Fiber), "call", MethodKind::Method, arity, NativeBuiltin::FiberCall);
        manifest.register_native(program, instance(BuiltinClass::Fiber), "try", MethodKind::Method, arity, NativeBuiltin::FiberTry);
        manifest.register_native(program, instance(BuiltinClass::Fiber), "transfer", MethodKind::Method, arity, NativeBuiltin::FiberTransfer);
    }
    manifest.register_native(program, instance(BuiltinClass::Fiber), "transferError", MethodKind::Method, 1, NativeBuiltin::FiberTransferError);
    manifest.register_native(program, static_(BuiltinId::Fiber), "yield", MethodKind::Method, 0, NativeBuiltin::FiberYield);
    manifest.register_native(program, static_(BuiltinId::Fiber), "yield", MethodKind::Method, 1, NativeBuiltin::FiberYield);
    manifest.register_native(program, static_(BuiltinId::Fiber), "suspend", MethodKind::Method, 0, NativeBuiltin::FiberSuspend);
    manifest.register_native(program, static_(BuiltinId::Fiber), "abort", MethodKind::Method, 1, NativeBuiltin::FiberAbort);

    // Promise is the async result object. Settlement is VM-native because it
    // owns suspended continuation edges and participates directly in scheduling.
    manifest.register_native(program, static_(BuiltinId::Promise), "resolve", MethodKind::Method, 1, NativeBuiltin::PromiseResolve);
    manifest.register_native(program, static_(BuiltinId::Promise), "reject", MethodKind::Method, 1, NativeBuiltin::PromiseReject);
    manifest.register_native(program, static_(BuiltinId::Promise), "all", MethodKind::Method, 1, NativeBuiltin::PromiseAll);
    manifest.register_native(program, static_(BuiltinId::Promise), "any", MethodKind::Method, 1, NativeBuiltin::PromiseAny);
    manifest.register_native(program, static_(BuiltinId::Promise), "race", MethodKind::Method, 1, NativeBuiltin::PromiseRace);
    manifest.register_native(program, instance(BuiltinClass::Promise), "cancel", MethodKind::Method, 0, NativeBuiltin::PromiseCancel);
    manifest.register_native(program, instance(BuiltinClass::Promise), "isPending", MethodKind::Getter, 0, NativeBuiltin::PromiseIsPending);
    manifest.register_native(program, instance(BuiltinClass::Promise), "isFulfilled", MethodKind::Getter, 0, NativeBuiltin::PromiseIsFulfilled);
    manifest.register_native(program, instance(BuiltinClass::Promise), "isRejected", MethodKind::Getter, 0, NativeBuiltin::PromiseIsRejected);
    manifest.register_native(program, instance(BuiltinClass::Promise), "isCancelled", MethodKind::Getter, 0, NativeBuiltin::PromiseIsCancelled);

    // Independent publishers/subscribers connected through many-to-many channels.
    for (builtin, native) in [
        (BuiltinId::Event, PubSubNative::EventNew),
        (BuiltinId::Emitter, PubSubNative::EmitterNew),
        (BuiltinId::Channel, PubSubNative::ChannelNew),
        (BuiltinId::Receiver, PubSubNative::ReceiverNew),
    ] {
        manifest.register_native(program, static_(builtin), "new", MethodKind::Method, 0, NativeBuiltin::PubSub(native));
    }
    manifest.register_native(program, static_(BuiltinId::Event), "new", MethodKind::Method, 1, NativeBuiltin::PubSub(PubSubNative::EventNew));
    manifest.register_native(program, instance(BuiltinClass::Event), "data", MethodKind::Getter, 0, NativeBuiltin::PubSub(PubSubNative::EventData));
    for (class, name, arity, native) in [
        (BuiltinClass::Emitter, "publish_to", 1, PubSubNative::PublishTo),
        (BuiltinClass::Emitter, "publishTo", 1, PubSubNative::PublishTo),
        (BuiltinClass::Emitter, "unpublish_from", 1, PubSubNative::UnpublishFrom),
        (BuiltinClass::Emitter, "unpublishFrom", 1, PubSubNative::UnpublishFrom),
        (BuiltinClass::Emitter, "emit", 0, PubSubNative::Emit),
        (BuiltinClass::Emitter, "emit", 1, PubSubNative::Emit),
        // Arity 1 is registered only to report the missing handler clearly.
        (BuiltinClass::Receiver, "subscribe_from", 1, PubSubNative::SubscribeFrom),
        (BuiltinClass::Receiver, "subscribeFrom", 1, PubSubNative::SubscribeFrom),
        (BuiltinClass::Receiver, "subscribe_from", 2, PubSubNative::SubscribeFrom),
        (BuiltinClass::Receiver, "subscribeFrom", 2, PubSubNative::SubscribeFrom),
        (BuiltinClass::Receiver, "unsubscribe_from", 1, PubSubNative::UnsubscribeFrom),
        (BuiltinClass::Receiver, "unsubscribeFrom", 1, PubSubNative::UnsubscribeFrom),
    ] {
        manifest.register_native(program, instance(class), name, MethodKind::Method, arity, NativeBuiltin::PubSub(native));
    }
    for class in [BuiltinClass::Emitter, BuiltinClass::Channel, BuiltinClass::Receiver] {
        manifest.register_native(program, instance(class), "close", MethodKind::Method, 0, NativeBuiltin::PubSub(PubSubNative::Close));
        manifest.register_native(program, instance(class), "closed", MethodKind::Getter, 0, NativeBuiltin::PubSub(PubSubNative::Closed));
    }
    for (class, name, native) in [
        (BuiltinClass::Emitter, "channelCount", PubSubNative::ChannelCount),
        (BuiltinClass::Channel, "emitterCount", PubSubNative::EmitterCount),
        (BuiltinClass::Channel, "receiverCount", PubSubNative::ReceiverCount),
        (BuiltinClass::Receiver, "channelCount", PubSubNative::ChannelCount),
    ] {
        manifest.register_native(program, instance(class), name, MethodKind::Getter, 0, NativeBuiltin::PubSub(native));
    }

    // Timer is a static-only engine class. All operations return cancellable
    // Promises; trailing Napalm blocks are simply the final closure argument.
    manifest.register_native(program, static_(BuiltinId::Timer), "delay", MethodKind::Method, 1, NativeBuiltin::TimerDelay);
    manifest.register_native(program, static_(BuiltinId::Timer), "delay", MethodKind::Method, 2, NativeBuiltin::TimerDelay);
    manifest.register_native(program, static_(BuiltinId::Timer), "microtask", MethodKind::Method, 1, NativeBuiltin::TimerMicrotask);
    manifest.register_native(program, static_(BuiltinId::Timer), "every", MethodKind::Method, 2, NativeBuiltin::TimerEvery);

    // Global fetch() is represented by the ordinary core-static callable object.
    // The VM-native implementation starts asynchronous HTTP work and immediately
    // returns a cancellable Napalm Promise<Response>.
    // Reactive is a compiler/runtime service. Keep its entry points internal so
    // reactivity can be detected before execution and the JIT never compiles a
    // field trace under the wrong tracking policy. Computed properties need no
    // entry point: their getters are reactive-memoized by the call boundary.
    let reactive = static_(BuiltinId::Reactive);
    manifest.register_native(program, reactive, "__registerWatcher", MethodKind::Method, 1, NativeBuiltin::ReactiveWatch);
    manifest.register_native(program, reactive, "__unwatch", MethodKind::Method, 1, NativeBuiltin::ReactiveUnwatch);
    // Entry points of the standalone reactivity prelude (Context/Source/
    // Computed/Effect), see napalm_reactive_vm.rs.
    for (name, arity, native) in [
        ("__reactiveInstall", 2, ReactiveNative::Install),
        ("__effectCreate", 2, ReactiveNative::EffectCreate),
        ("__effectStart", 2, ReactiveNative::EffectStart),
        ("__effectEnd", 0, ReactiveNative::EffectEnd),
        ("__effectDispose", 2, ReactiveNative::EffectDispose),
        ("__effectNext", 0, ReactiveNative::EffectNext),
        ("__effectRefresh", 0, ReactiveNative::EffectRefresh),
        ("__drainBegin", 0, ReactiveNative::DrainBegin),
        ("__drainEnd", 0, ReactiveNative::DrainEnd),
        ("__batchBegin", 0, ReactiveNative::BatchBegin),
        ("__batchEnd", 0, ReactiveNative::BatchEnd),
    ] {
        manifest.register_native(program, reactive, name, MethodKind::Method, arity, NativeBuiltin::Reactive(native));
    }

    manifest.register_native(program, static_(BuiltinId::Fetch), "call", MethodKind::Method, 1, NativeBuiltin::FetchCall);
    manifest.register_native(program, static_(BuiltinId::Fetch), "call", MethodKind::Method, 2, NativeBuiltin::FetchCall);

    let response = instance(BuiltinClass::Response);
    manifest.register_native(program, response, "status", MethodKind::Getter, 0, NativeBuiltin::ResponseStatus);
    manifest.register_native(program, response, "statusText", MethodKind::Getter, 0, NativeBuiltin::ResponseStatusText);
    manifest.register_native(program, response, "ok", MethodKind::Getter, 0, NativeBuiltin::ResponseOk);
    manifest.register_native(program, response, "url", MethodKind::Getter, 0, NativeBuiltin::ResponseUrl);
    manifest.register_native(program, response, "redirected", MethodKind::Getter, 0, NativeBuiltin::ResponseRedirected);
    manifest.register_native(program, response, "headers", MethodKind::Getter, 0, NativeBuiltin::ResponseHeaders);
    manifest.register_native(program, response, "data", MethodKind::Getter, 0, NativeBuiltin::ResponseData);
    manifest.register_native(program, response, "bodyUsed", MethodKind::Getter, 0, NativeBuiltin::ResponseBodyUsed);
    manifest.register_native(program, response, "json", MethodKind::Method, 0, NativeBuiltin::ResponseJson);
    manifest.register_native(program, response, "text", MethodKind::Method, 0, NativeBuiltin::ResponseText);

    let headers = instance(BuiltinClass::Headers);
    manifest.register_native(program, headers, "get", MethodKind::Method, 1, NativeBuiltin::HeadersGet);
    manifest.register_native(program, headers, "has", MethodKind::Method, 1, NativeBuiltin::HeadersHas);

    // Dynamic C FFI. The embedding Host::call_foreign API remains a separate
    // mechanism; these objects are user-visible handles to dlopen/LoadLibrary +
    // libffi calls made by the VM itself.
    manifest.register_native(program, static_(BuiltinId::FFI), "open", MethodKind::Method, 1, NativeBuiltin::FfiOpen);
    manifest.register_native(program, static_(BuiltinId::FFI), "null", MethodKind::Getter, 0, NativeBuiltin::FfiNull);
    manifest.register_native(program, static_(BuiltinId::FFI), "lastError", MethodKind::Getter, 0, NativeBuiltin::FfiLastError);

    manifest.register_native(program, instance(BuiltinClass::FfiLibrary), "name", MethodKind::Getter, 0, NativeBuiltin::FfiLibraryName);
    manifest.register_native(program, instance(BuiltinClass::FfiLibrary), "function", MethodKind::Method, 3, NativeBuiltin::FfiLibraryFunction);

    manifest.register_native(program, instance(BuiltinClass::FfiFunction), "name", MethodKind::Getter, 0, NativeBuiltin::FfiFunctionName);
    for arity in 0..=16u8 {
        manifest.register_native(
            program,
            instance(BuiltinClass::FfiFunction),
            "call",
            MethodKind::Method,
            arity,
            NativeBuiltin::FfiFunctionCall,
        );
    }

    manifest.register_native(program, instance(BuiltinClass::FfiPointer), "isNull", MethodKind::Getter, 0, NativeBuiltin::FfiPointerIsNull);
    manifest.register_native(program, instance(BuiltinClass::FfiPointer), "offset", MethodKind::Method, 1, NativeBuiltin::FfiPointerOffset);
    manifest.register_native(program, instance(BuiltinClass::FfiPointer), "readCString", MethodKind::Method, 0, NativeBuiltin::FfiPointerReadCString);
    manifest.register_native(program, instance(BuiltinClass::FfiPointer), "toString", MethodKind::Getter, 0, NativeBuiltin::FfiPointerToString);
    manifest.register_native(program, instance(BuiltinClass::FfiPointer), "toString", MethodKind::Method, 0, NativeBuiltin::FfiPointerToString);

    // System is static-only; Date also owns heap-backed instance methods.
    let system = static_(BuiltinId::System);
    manifest.register(program, system, "__checkDecorator", MethodKind::Method, 2, BuiltinPrimitive::DecoratorCheck);
    manifest.register(program, system, "print", MethodKind::Method, 0, BuiltinPrimitive::SystemPrint);
    let print_method = manifest.register(program, system, "print", MethodKind::Method, 1, BuiltinPrimitive::SystemPrint);
    let print_primitive = manifest.bindings.last().expect("System.print primitive was just registered").primitive;

    // System.print(value) participates in the exact same virtual conversion
    // protocol as `+` and interpolation. The bound bytecode wrapper overrides the
    // primitive method target below, while CallPrimitive keeps a direct handle to
    // the underlying string-printing primitive and avoids a second method lookup.
    let system_module = program.add_module("<core:system>", 0);
    let mut print = Builder::new(
        program,
        system_module,
        "System.print",
        FunctionKind::StaticMethod,
        vec![Type::Top, Type::Top],
        Type::Top,
    );
    let system_receiver = print.param(0);
    let value = print.param(1);
    let text = print.invoke_typed(value, to_string_method, Vec::new(), Type::String);
    // Preserve the historical `System.print(value)` result (the original value),
    // even though the primitive now receives the protocol-converted String.
    print.emit1(
        Inst::CallPrimitive {
            primitive: print_primitive,
            args: vec![system_receiver, text],
        },
        Type::String,
    );
    print.ret(value);
    manifest.system_print = Some((print_method, print.finish()));

    manifest.register(program, system, "write", MethodKind::Method, 1, BuiltinPrimitive::SystemWrite);
    manifest.register(program, system, "clock", MethodKind::Getter, 0, BuiltinPrimitive::SystemClock);
    manifest.register_native(program, system, "os", MethodKind::Method, 0, NativeBuiltin::SystemOs);
    manifest.register_native(program, system, "arch", MethodKind::Method, 0, NativeBuiltin::SystemArch);
    manifest.register_native(program, system, "gc", MethodKind::Method, 0, NativeBuiltin::SystemGc);
    manifest.register_native(program, system, "__implements", MethodKind::Method, 3, NativeBuiltin::SystemImplements);
    manifest.register_native(program, system, "__inherits", MethodKind::Method, 2, NativeBuiltin::SystemInherits);
    manifest.register_native(program, system, "__typeof", MethodKind::Method, 1, NativeBuiltin::SystemTypeOf);

    // Date follows the JavaScript model: one heap object stores one TimeClip'd
    // millisecond value. Constructor/static overloads are represented by distinct
    // MethodSymbols because Napalm dispatch includes arity in the symbol identity.
    let date = static_(BuiltinId::Date);
    for arity in 0..=7u8 {
        manifest.register(program, date, "new", MethodKind::Method, arity, BuiltinPrimitive::DateNew);
        manifest.register(program, date, "UTC", MethodKind::Method, arity, BuiltinPrimitive::DateUtc);
    }
    manifest.register(program, date, "parse", MethodKind::Method, 1, BuiltinPrimitive::DateParse);
    manifest.register(program, date, "now", MethodKind::Method, 0, BuiltinPrimitive::DateNow);
    manifest.register(program, date, "now", MethodKind::Getter, 0, BuiltinPrimitive::DateNow);
    manifest.register(program, date, "nowMs", MethodKind::Method, 0, BuiltinPrimitive::DateNowMs);
    manifest.register(program, date, "nowMs", MethodKind::Getter, 0, BuiltinPrimitive::DateNowMs);
    manifest.register(program, date, "sleep", MethodKind::Method, 1, BuiltinPrimitive::DateSleep);

    let date_instance = instance(BuiltinClass::Date);
    for name in ["getTime", "valueOf"] {
        manifest.register(program, date_instance, name, MethodKind::Method, 0, BuiltinPrimitive::DateGetTime);
    }
    manifest.register(program, date_instance, "getTimezoneOffset", MethodKind::Method, 0, BuiltinPrimitive::DateTimezoneOffset);

    for (name, field, utc) in [
        ("getYear", DateField::YearLegacy, false),
        ("getFullYear", DateField::FullYear, false),
        ("getUTCFullYear", DateField::FullYear, true),
        ("getMonth", DateField::Month, false),
        ("getUTCMonth", DateField::Month, true),
        ("getDate", DateField::Date, false),
        ("getUTCDate", DateField::Date, true),
        ("getDay", DateField::Day, false),
        ("getUTCDay", DateField::Day, true),
        ("getHours", DateField::Hours, false),
        ("getUTCHours", DateField::Hours, true),
        ("getMinutes", DateField::Minutes, false),
        ("getUTCMinutes", DateField::Minutes, true),
        ("getSeconds", DateField::Seconds, false),
        ("getUTCSeconds", DateField::Seconds, true),
        ("getMilliseconds", DateField::Milliseconds, false),
        ("getUTCMilliseconds", DateField::Milliseconds, true),
    ] {
        manifest.register(program, date_instance, name, MethodKind::Method, 0, BuiltinPrimitive::DateGet(field, utc));
    }

    manifest.register(program, date_instance, "setTime", MethodKind::Method, 1, BuiltinPrimitive::DateSetTime);
    for (name, field, utc, arities) in [
        ("setYear", DateSetField::YearLegacy, false, 1u8..=1u8),
        ("setFullYear", DateSetField::FullYear, false, 1u8..=3u8),
        ("setUTCFullYear", DateSetField::FullYear, true, 1u8..=3u8),
        ("setMonth", DateSetField::Month, false, 1u8..=2u8),
        ("setUTCMonth", DateSetField::Month, true, 1u8..=2u8),
        ("setDate", DateSetField::Date, false, 1u8..=1u8),
        ("setUTCDate", DateSetField::Date, true, 1u8..=1u8),
        ("setHours", DateSetField::Hours, false, 1u8..=4u8),
        ("setUTCHours", DateSetField::Hours, true, 1u8..=4u8),
        ("setMinutes", DateSetField::Minutes, false, 1u8..=3u8),
        ("setUTCMinutes", DateSetField::Minutes, true, 1u8..=3u8),
        ("setSeconds", DateSetField::Seconds, false, 1u8..=2u8),
        ("setUTCSeconds", DateSetField::Seconds, true, 1u8..=2u8),
        ("setMilliseconds", DateSetField::Milliseconds, false, 1u8..=1u8),
        ("setUTCMilliseconds", DateSetField::Milliseconds, true, 1u8..=1u8),
    ] {
        for arity in arities {
            manifest.register(program, date_instance, name, MethodKind::Method, arity, BuiltinPrimitive::DateSet(field, utc));
        }
    }

    for (name, format) in [
        ("toUTCString", DateStringFormat::UtcString),
        ("toGMTString", DateStringFormat::UtcString),
        ("toISOString", DateStringFormat::IsoString),
        ("toDateString", DateStringFormat::DateString),
        ("toTimeString", DateStringFormat::TimeString),
    ] {
        manifest.register(program, date_instance, name, MethodKind::Method, 0, BuiltinPrimitive::DateToString(format));
    }
    // Locale/options arguments are accepted for JS source compatibility. The
    // current implementation deliberately uses the host locale and ignores an
    // explicit locale/options object; Intl-style formatting can be layered later.
    for (name, format) in [
        ("toLocaleString", DateStringFormat::LocaleString),
        ("toLocaleDateString", DateStringFormat::LocaleDateString),
        ("toLocaleTimeString", DateStringFormat::LocaleTimeString),
    ] {
        for arity in 0..=2u8 {
            manifest.register(program, date_instance, name, MethodKind::Method, arity, BuiltinPrimitive::DateToString(format));
        }
    }
    // The unified Napalm String protocol accepts both historical getter syntax and
    // JavaScript-style `toString()`. Date overrides the generic Object formatter.
    manifest.register(program, date_instance, "toString", MethodKind::Getter, 0, BuiltinPrimitive::DateToString(DateStringFormat::String));
    manifest.register(program, date_instance, "toString", MethodKind::Method, 0, BuiltinPrimitive::DateToString(DateStringFormat::String));
    manifest.register(program, date_instance, "toJSON", MethodKind::Method, 0, BuiltinPrimitive::DateToJson);
    manifest.register(program, date_instance, "toJSON", MethodKind::Method, 1, BuiltinPrimitive::DateToJson);

    manifest.register(program, static_(BuiltinId::Random), "new", MethodKind::Method, 0, BuiltinPrimitive::RandomNew);
    for arity in [1, 2] {
        manifest.register(program, instance(BuiltinClass::Random), "int", MethodKind::Method, arity, BuiltinPrimitive::RandomInt);
    }

    install_native_decorators(program, &mut manifest);
    for (name, arity, native) in [
        ("listen", 2, NativeBuiltin::HttpListen),
        ("close", 1, NativeBuiltin::HttpClose),
        ("address", 1, NativeBuiltin::HttpAddress),
        ("startStream", 3, NativeBuiltin::HttpStartStream),
        ("streamWrite", 3, NativeBuiltin::HttpStreamWrite),
        ("streamEnd", 2, NativeBuiltin::HttpStreamEnd),
    ] {
        manifest.register_native(program, static_(BuiltinId::Http), name, MethodKind::Method, arity, native);
    }
    for (id, native, arities) in [
        (BuiltinId::HttpGet, NativeBuiltin::HttpGet, &[1, 2][..]),
        (BuiltinId::HttpGetJson, NativeBuiltin::HttpGetJson, &[1, 2][..]),
        (BuiltinId::HttpPostJson, NativeBuiltin::HttpPostJson, &[2, 3][..]),
    ] {
        for &arity in arities {
            manifest.register_native(program, static_(id), "call", MethodKind::Method, arity, native);
            manifest.register_native(program, static_(BuiltinId::Http), id.name(), MethodKind::Method, arity, native);
        }
    }
    manifest.register_native(program, static_(BuiltinId::SetTimeout), "call", MethodKind::Method, 2, NativeBuiltin::SetTimeout);
    manifest.register(program, static_(BuiltinId::Print), "call", MethodKind::Method, 1, BuiltinPrimitive::SystemPrint);

    manifest
}

/// Head of a List scan loop. The length is snapshotted (elements appended by a
/// callback are not visited) and the live length is re-checked before every
/// read, so a callback that shrinks the List ends the scan instead of reading
/// out of bounds. Both exits jump to `exit` without arguments. Returns the loop
/// header, the Int32 index and the element; the caller closes the loop with
/// [`list_scan_advance`].
fn list_scan_begin(
    b: &mut Builder<'_>,
    list: ValueId,
    len: ValueId,
    exit: BlockId,
) -> (BlockId, ValueId, ValueId) {
    let header = b.new_block(&[]);
    let index = b.add_block_param(header, Type::Int32);
    let live = b.new_block(&[]);
    let body = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(header, vec![zero]);
    b.position_at(header);
    let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: len }, Type::Bool);
    b.branch(more, live, vec![], exit, vec![]);
    b.position_at(live);
    let current = b.emit1(Inst::ListLen { list }, Type::Int32);
    let inside = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: current }, Type::Bool);
    b.branch(inside, body, vec![], exit, vec![]);
    b.position_at(body);
    let item = b.emit1(Inst::ListGet { list, index }, Type::Top);
    (header, index, item)
}

fn list_scan_advance(b: &mut Builder<'_>, header: BlockId, index: ValueId) {
    let one = b.const_i32(1);
    let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
    b.jump(header, vec![next]);
}

fn int32_min(b: &mut Builder<'_>, left: ValueId, right: ValueId) -> ValueId {
    let pick_left = b.new_block(&[]);
    let pick_right = b.new_block(&[]);
    let join = b.new_block(&[]);
    let result = b.add_block_param(join, Type::Int32);
    let less = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left, right }, Type::Bool);
    b.branch(less, pick_left, vec![], pick_right, vec![]);
    b.position_at(pick_left);
    b.jump(join, vec![left]);
    b.position_at(pick_right);
    b.jump(join, vec![right]);
    b.position_at(join);
    result
}

/// indexOf/lastIndexOf/includes (`==` dispatch, like `remove`) and the
/// callback scans forEach/find/findIndex/some/every. Like map/filter, the
/// callbacks receive only the element.
fn install_list_search_functions(
    program: &mut Program,
    manifest: &mut BuiltinManifest,
    module: ModuleId,
    call1: MethodSymbol,
    equals: MethodSymbol,
) {
    #[derive(Clone, Copy, PartialEq)]
    enum Scan { IndexOf, Includes, ForEach, Find, FindIndex, Some, Every }
    for (name, scan, ret) in [
        ("indexOf", Scan::IndexOf, Type::Num),
        ("includes", Scan::Includes, Type::Bool),
        ("forEach", Scan::ForEach, Type::Null),
        ("find", Scan::Find, Type::Top),
        ("findIndex", Scan::FindIndex, Type::Num),
        ("some", Scan::Some, Type::Bool),
        ("every", Scan::Every, Type::Bool),
    ] {
        let method = program.intern_method(name, MethodKind::Method, 1);
        let mut b = Builder::new(program, module, &format!("List.{name}"), FunctionKind::Method,
            vec![Type::List(None), Type::Top], ret);
        let list = b.param(0);
        let operand = b.param(1);
        let len = b.emit1(Inst::ListLen { list }, Type::Int32);
        let exhausted = b.new_block(&[]);
        let (header, index, item) = list_scan_begin(&mut b, list, len, exhausted);
        let test = match scan {
            Scan::IndexOf | Scan::Includes => b.invoke(item, equals, vec![operand]),
            _ => b.invoke(operand, call1, vec![item]),
        };
        if scan == Scan::ForEach {
            list_scan_advance(&mut b, header, index);
        } else {
            let hit = b.new_block(&[]);
            let miss = b.new_block(&[]);
            if scan == Scan::Every {
                // `every` stops on the first falsy result.
                b.branch(test, miss, vec![], hit, vec![]);
            } else {
                b.branch(test, hit, vec![], miss, vec![]);
            }
            b.position_at(miss);
            list_scan_advance(&mut b, header, index);
            b.position_at(hit);
            let found = match scan {
                Scan::IndexOf | Scan::FindIndex => b.emit1(Inst::Int32ToNum { value: index }, Type::Num),
                Scan::Includes | Scan::Some => b.const_bool(true),
                Scan::Every => b.const_bool(false),
                Scan::Find => item,
                Scan::ForEach => unreachable!(),
            };
            b.ret(found);
        }
        b.position_at(exhausted);
        let missing = match scan {
            Scan::IndexOf | Scan::FindIndex => b.const_num(-1.0),
            Scan::Includes | Scan::Some => b.const_bool(false),
            Scan::Every => b.const_bool(true),
            Scan::Find | Scan::ForEach => b.const_null(),
        };
        b.ret(missing);
        manifest.list_functions.push((method, b.finish()));
    }
}

/// `sort(compare)`: a stable bottom-up merge sort written in WIR, so the
/// comparator runs with ordinary Napalm call semantics. Runs are merged into
/// private scratch Lists; the result is written back to the receiver at the
/// end (as far as the receiver still reaches) and the receiver is returned.
fn install_list_sort_function(
    program: &mut Program,
    manifest: &mut BuiltinManifest,
    module: ModuleId,
    call2: MethodSymbol,
) {
    manifest.register(program, BuiltinTarget::Instance(BuiltinClass::List), "__sortAfter",
        MethodKind::Method, 1, BuiltinPrimitive::ListSortAfter);
    let sort_after = manifest.bindings.last().unwrap().primitive;
    let method = program.intern_method("sort", MethodKind::Method, 1);
    let mut b = Builder::new(program, module, "List.sort", FunctionKind::Method,
        vec![Type::List(None), Type::Top], Type::List(None));
    let source = b.param(0);
    let compare = b.param(1);
    let n = b.emit1(Inst::ListLen { list: source }, Type::Int32);
    let one = b.const_i32(1);

    // Private copy: the comparator cannot observe or disturb the scratch Lists.
    let copy = b.emit1(Inst::AllocList { capacity: Some(n) }, Type::List(None));
    let copied = b.new_block(&[]);
    let (copy_header, copy_index, copy_item) = list_scan_begin(&mut b, source, n, copied);
    b.emit0(Inst::ListAppend { list: copy, value: copy_item });
    list_scan_advance(&mut b, copy_header, copy_index);

    let outer = b.new_block(&[]);
    let src = b.add_block_param(outer, Type::List(None));
    let width = b.add_block_param(outer, Type::Int32);
    let pass = b.new_block(&[]);
    let write_back = b.new_block(&[]);
    let sorted = b.add_block_param(write_back, Type::List(None));
    b.position_at(copied);
    b.jump(outer, vec![copy, one]);

    b.position_at(outer);
    let more_passes = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: width, right: n }, Type::Bool);
    b.branch(more_passes, pass, vec![], write_back, vec![src]);

    // One pass merges adjacent runs of `width` elements from src into tmp.
    b.position_at(pass);
    let tmp = b.emit1(Inst::AllocList { capacity: Some(n) }, Type::List(None));
    let run_header = b.new_block(&[]);
    let run = b.add_block_param(run_header, Type::Int32);
    let run_start = b.new_block(&[]);
    let pass_end = b.new_block(&[]);
    let zero = b.const_i32(0);
    b.jump(run_header, vec![zero]);
    b.position_at(run_header);
    let more_runs = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: run, right: n }, Type::Bool);
    b.branch(more_runs, run_start, vec![], pass_end, vec![]);

    b.position_at(run_start);
    let mid_raw = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: run, right: width }, Type::Int32);
    let mid = int32_min(&mut b, mid_raw, n);
    let hi_raw = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: mid, right: width }, Type::Int32);
    let hi = int32_min(&mut b, hi_raw, n);
    let merge = b.new_block(&[]);
    let left = b.add_block_param(merge, Type::Int32);
    let right = b.add_block_param(merge, Type::Int32);
    let check_right = b.new_block(&[]);
    let compare_block = b.new_block(&[]);
    let take_right = b.new_block(&[]);
    let take_left = b.new_block(&[]);
    let drain_left = b.new_block(&[]);
    let drain_left_index = b.add_block_param(drain_left, Type::Int32);
    let drain_left_body = b.new_block(&[]);
    let drain_right = b.new_block(&[]);
    let drain_right_index = b.add_block_param(drain_right, Type::Int32);
    let drain_right_body = b.new_block(&[]);
    let run_next = b.new_block(&[]);
    b.jump(merge, vec![run, mid]);

    b.position_at(merge);
    let left_more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left, right: mid }, Type::Bool);
    b.branch(left_more, check_right, vec![], drain_right, vec![right]);
    b.position_at(check_right);
    let right_more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: right, right: hi }, Type::Bool);
    b.branch(right_more, compare_block, vec![], drain_left, vec![left]);
    b.position_at(compare_block);
    let a = b.emit1(Inst::ListGet { list: src, index: left }, Type::Top);
    let c = b.emit1(Inst::ListGet { list: src, index: right }, Type::Top);
    let order = b.invoke(compare, call2, vec![a, c]);
    let after = b.emit1(Inst::CallPrimitive { primitive: sort_after, args: vec![src, order] }, Type::Bool);
    b.branch(after, take_right, vec![], take_left, vec![]);
    b.position_at(take_right);
    b.emit0(Inst::ListAppend { list: tmp, value: c });
    let right_next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: right, right: one }, Type::Int32);
    b.jump(merge, vec![left, right_next]);
    b.position_at(take_left);
    b.emit0(Inst::ListAppend { list: tmp, value: a });
    let left_next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left, right: one }, Type::Int32);
    b.jump(merge, vec![left_next, right]);

    for (header, index, body, bound) in [
        (drain_left, drain_left_index, drain_left_body, mid),
        (drain_right, drain_right_index, drain_right_body, hi),
    ] {
        b.position_at(header);
        let more = b.emit1(Inst::CmpInt { kind: CmpKind::Lt, left: index, right: bound }, Type::Bool);
        b.branch(more, body, vec![], run_next, vec![]);
        b.position_at(body);
        let item = b.emit1(Inst::ListGet { list: src, index }, Type::Top);
        b.emit0(Inst::ListAppend { list: tmp, value: item });
        let next = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: index, right: one }, Type::Int32);
        b.jump(header, vec![next]);
    }
    b.position_at(run_next);
    b.jump(run_header, vec![hi]);

    b.position_at(pass_end);
    let doubled = b.emit1(Inst::IntBin { op: IntBinOp::Add, left: width, right: width }, Type::Int32);
    b.jump(outer, vec![tmp, doubled]);

    // Write back (bounded by the receiver's live length) and return it.
    b.position_at(write_back);
    let done = b.new_block(&[]);
    let (write_header, write_index, _) = list_scan_begin(&mut b, source, n, done);
    let value = b.emit1(Inst::ListGet { list: sorted, index: write_index }, Type::Top);
    b.emit0(Inst::ListSet { list: source, index: write_index, value });
    list_scan_advance(&mut b, write_header, write_index);
    b.position_at(done);
    b.ret(source);
    manifest.list_functions.push((method, b.finish()));
}

/// Native decorators (`@memoize`, `@debounce(100)`, ...). Applying one returns a
/// real closure with the decorated arity whose body consults the captured
/// native state:
///
/// ```text
/// fn(args) { r = state.__enter(args); if r === state { return state.__store(state.__run(args), args) } return r }
/// ```
fn install_native_decorators(program: &mut Program, manifest: &mut BuiltinManifest) {
    let decorator = BuiltinTarget::Instance(BuiltinClass::NativeDecorator);
    for builtin in BuiltinId::ALL.into_iter().filter(|builtin| builtin.is_native_decorator()) {
        for arity in [1, 2] {
            manifest.register_native(
                program,
                BuiltinTarget::Static(builtin),
                "call",
                MethodKind::Method,
                arity,
                NativeBuiltin::DecoratorBuiltinCall(builtin),
            );
        }
    }
    manifest.register_native(program, decorator, "call", MethodKind::Method, 2, NativeBuiltin::DecoratorApply);

    let module = program.add_module("<core:decorators>", 0);
    let max_arity = crate::napalm_bytecode::ARGUMENT_REGISTER_COUNT as u8;
    // `__store` receives the result plus every argument. At the register limit
    // the arguments are passed as one list instead.
    manifest.register_native(program, decorator, "__storeList", MethodKind::Method, 2, NativeBuiltin::DecoratorStoreList);
    let store_list = program.intern_method("__storeList", MethodKind::Method, 2);
    for arity in 0..=max_arity {
        manifest.register_native(program, decorator, "__enter", MethodKind::Method, arity, NativeBuiltin::DecoratorEnter);
        manifest.register_native(program, decorator, "__run", MethodKind::Method, arity, NativeBuiltin::DecoratorRun);
        let enter = program.intern_method("__enter", MethodKind::Method, arity);
        let run = program.intern_method("__run", MethodKind::Method, arity);
        let store = (arity < max_arity).then(|| {
            manifest.register_native(program, decorator, "__store", MethodKind::Method, arity + 1, NativeBuiltin::DecoratorStore);
            program.intern_method("__store", MethodKind::Method, arity + 1)
        });

        let mut b = Builder::new(
            program,
            module,
            format!("<native decorator/{arity}>"),
            FunctionKind::Closure,
            vec![Type::Top; arity as usize],
            Type::Top,
        );
        let state = b.add_capture(Type::Top, CaptureMode::ByValue);
        let params: Vec<_> = (0..arity as usize).map(|index| b.param(index)).collect();
        let entered = b.invoke(state, enter, params.clone());
        let miss = b.emit1(Inst::RefEq { left: entered, right: state }, Type::Bool);
        let call = b.new_block(&[]);
        let hit = b.new_block(&[]);
        b.branch(miss, call, vec![], hit, vec![]);
        b.position_at(hit);
        b.ret(entered);
        b.position_at(call);
        let result = b.invoke(state, run, params.clone());
        let stored = match store {
            Some(store) => {
                let mut store_args = vec![result];
                store_args.extend(params);
                b.invoke(state, store, store_args)
            }
            None => {
                let capacity = b.const_i32(i32::from(arity));
                let list = b.emit1(Inst::AllocList { capacity: Some(capacity) }, Type::List(None));
                for value in params {
                    b.emit0(Inst::ListAppend { list, value });
                }
                b.invoke(state, store_list, vec![result, list])
            }
        };
        b.ret(stored);
        manifest.decorator_wrappers.push(b.finish());
    }
}

/// Connects the already-reserved manifest to a concrete interpreter.
pub fn install_vm_builtins(interpreter: &mut Interpreter<'_>, manifest: &BuiltinManifest) {
    interpreter.bind_native_decorator_wrappers(&manifest.decorator_wrappers);
    if let Some(function) = manifest.string_right_add {
        interpreter.bind_string_right_add_function(function);
    }
    if let Some((method, function)) = manifest.string_add {
        interpreter.bind_builtin_function(BuiltinClass::String, method, function);
    }
    if let Some((method, function)) = manifest.list_remove {
        interpreter.bind_builtin_function(BuiltinClass::List, method, function);
    }
    for &(method, function) in &manifest.list_functions {
        interpreter.bind_builtin_function(BuiltinClass::List, method, function);
    }
    for &(method, function) in &manifest.proxy_functions {
        interpreter.bind_builtin_function(BuiltinClass::Proxy, method, function);
    }
    for binding in manifest.bindings() {
        match binding.target {
            BuiltinTarget::Instance(class) => {
                interpreter.bind_builtin_primitive(class, binding.method, binding.primitive);
            }
            BuiltinTarget::Static(class) => {
                interpreter.bind_builtin_static_primitive(class, binding.method, binding.primitive);
            }
        }
    }
    for binding in &manifest.native_bindings {
        match binding.target {
            BuiltinTarget::Instance(class) => {
                interpreter.bind_builtin_native(class, binding.method, binding.native);
            }
            BuiltinTarget::Static(class) => {
                interpreter.bind_builtin_static_native(class, binding.method, binding.native);
            }
        }
    }
    for &(target, method, function) in &manifest.collection_functions {
        match target {
            BuiltinTarget::Instance(class) => interpreter.bind_builtin_function(class, method, function),
            BuiltinTarget::Static(class) => interpreter.bind_builtin_static_function(class, method, function),
        }
    }
    // Bind wrapper functions after primitive/native tables so wrappers that use a
    // primitive internally (notably System.print/1) remain the visible target.
    if let Some((method, function)) = manifest.system_print {
        interpreter.bind_builtin_static_function(BuiltinId::System, method, function);
    }
    // Worker VMs need the same stock primitive/native manifest as the parent.
    // Store a clone only after all bindings have been installed so `launch` can
    // lazily create isolated worker interpreters with identical core semantics.
    interpreter.set_builtin_manifest(manifest.clone());
}

pub struct BuiltinHost {
    manifest: BuiltinManifest,
    started: Instant,
}

impl BuiltinHost {
    pub fn new(manifest: BuiltinManifest) -> Self {
        Self {
            manifest,
            started: Instant::now(),
        }
    }
}

impl Host for BuiltinHost {
    fn quick_primitive(&self, primitive: PrimitiveId) -> Option<QuickPrimitive> {
        self.manifest.implementation(primitive)?.quick()
    }

    fn standard_identity_method(&self, primitive: PrimitiveId, name: &str, arity: u8) -> bool {
        matches!(
            (self.manifest.implementation(primitive), name, arity),
            (Some(BuiltinPrimitive::ObjectEq), "==", 1)
                | (Some(BuiltinPrimitive::ObjectNe), "!=", 1)
        )
    }

    /// Tell the tracing JIT which primitive bindings have the exact stock Napalm
    /// numeric semantics that it is allowed to inline.  The JIT must not
    /// specialize merely by method name because embedders may replace primitive
    /// implementations.
    fn standard_numeric_method(&self, primitive: PrimitiveId, name: &str, arity: u8) -> bool {
        use BuiltinPrimitive::*;
        matches!(
            (self.manifest.implementation(primitive), name, arity),
            (Some(NumNeg), "-", 0)
                | (Some(NumAdd), "+", 1)
                | (Some(NumSub), "-", 1)
                | (Some(NumMul), "*", 1)
                | (Some(NumDiv), "/", 1)
                | (Some(NumMod), "%", 1)
                | (Some(NumLt), "<", 1)
                | (Some(NumLe), "<=", 1)
                | (Some(NumGt), ">", 1)
                | (Some(NumGe), ">=", 1)
                | (Some(NumEq), "==", 1)
                | (Some(NumNe), "!=", 1)
                | (Some(NumBitNot), "~", 0)
                | (Some(NumBitAnd), "&", 1)
                | (Some(NumBitOr), "|", 1)
                | (Some(NumBitXor), "^", 1)
                | (Some(NumShl), "<<", 1)
                | (Some(NumShr), ">>", 1)
                | (Some(NumAbs), "abs", 0)
                | (Some(NumFloor), "floor", 0)
                | (Some(NumCeil), "ceil", 0)
                | (Some(NumSqrt), "sqrt", 0)
                | (Some(NumRound), "round", 0)
                | (Some(NumSin), "sin", 0)
                | (Some(NumCos), "cos", 0)
                | (Some(NumTan), "tan", 0)
                | (Some(NumLog), "log", 0)
                | (Some(NumExp), "exp", 0)
                | (Some(NumIsNan), "isNan", 0)
                | (Some(NumIsInfinity), "isInfinity", 0)
                | (Some(NumIsInteger), "isInteger", 0)
        )
    }

    fn standard_list_method(
        &self,
        primitive: PrimitiveId,
        name: &str,
        arity: u8,
    ) -> Option<crate::napalm_tracing_jit::TraceListMethod> {
        use crate::napalm_tracing_jit::TraceListMethod;
        use BuiltinPrimitive::*;
        match (self.manifest.implementation(primitive), name, arity) {
            (Some(ListCount), "length", 0) => Some(TraceListMethod::Length),
            (Some(ListSubscript), "[]", 1) => Some(TraceListMethod::Subscript),
            (Some(ListSubscriptSet), "[]=", 2) => Some(TraceListMethod::SubscriptSet),
            (Some(ListPush), "push", 1) => Some(TraceListMethod::Push),
            (Some(ListAdd), "add", 1) => Some(TraceListMethod::Add),
            (Some(ListIterate), "iterate", 1) => Some(TraceListMethod::Iterate),
            // For an in-range integral iterator this is exactly `list[i]`; any
            // other iterator fails the Subscript guards and replays the Invoke.
            (Some(ListIteratorValue), "iteratorValue", 1) => Some(TraceListMethod::Subscript),
            _ => None,
        }
    }

    fn standard_map_method(
        &self,
        primitive: PrimitiveId,
        name: &str,
        arity: u8,
    ) -> Option<crate::napalm_tracing_jit::TraceMapMethod> {
        use crate::napalm_tracing_jit::TraceMapMethod;
        use BuiltinPrimitive::*;
        match (self.manifest.implementation(primitive), name, arity) {
            (Some(MapSubscript), "[]", 1) => Some(TraceMapMethod::Subscript),
            (Some(MapSubscriptSet), "[]=", 2) => Some(TraceMapMethod::SubscriptSet),
            _ => None,
        }
    }

    fn standard_string_method(
        &self,
        primitive: PrimitiveId,
        name: &str,
        arity: u8,
    ) -> Option<crate::napalm_tracing_jit::TraceStringMethod> {
        use crate::napalm_tracing_jit::TraceStringMethod;
        use BuiltinPrimitive::*;
        match (self.manifest.implementation(primitive), name, arity) {
            (Some(StringSubscript), "[]", 1) => Some(TraceStringMethod::Subscript),
            (Some(StringEq), "==", 1) => Some(TraceStringMethod::Eq),
            (Some(StringNe), "!=", 1) => Some(TraceStringMethod::Ne),
            (Some(StringCount), "length" | "count", 0) => Some(TraceStringMethod::Length),
            (Some(StringCodePointAt), "codePointAt", 1) => Some(TraceStringMethod::CodePointAt),
            _ => None,
        }
    }

    fn call_primitive(
        &mut self,
        context: &mut HostContext<'_>,
        primitive: PrimitiveId,
        args: &[Value],
    ) -> Result<Value, RuntimeError> {
        let implementation = self
            .manifest
            .implementation(primitive)
            .ok_or_else(|| RuntimeError::new(format!("unregistered builtin primitive {primitive:?}")))?;
        execute_primitive(implementation, context, args, self.started)
    }
}

#[inline]
fn receiver(args: &[Value]) -> Result<Value, RuntimeError> {
    args.first().copied().ok_or_else(|| RuntimeError::new("builtin call has no receiver"))
}

#[inline]
fn argument(args: &[Value], index: usize) -> Result<Value, RuntimeError> {
    args.get(index + 1).copied().ok_or_else(|| RuntimeError::new("builtin argument missing"))
}

#[inline]
fn num(value: Value, what: &str) -> Result<f64, RuntimeError> {
    value.as_num().ok_or_else(|| RuntimeError::new(format!("{what} must be a Num")))
}

const DATE_MAX_TIME_MS: f64 = 8_640_000_000_000_000.0;
const DATE_MS_PER_SECOND: i128 = 1_000;
const DATE_MS_PER_MINUTE: i128 = 60 * DATE_MS_PER_SECOND;
const DATE_MS_PER_HOUR: i128 = 60 * DATE_MS_PER_MINUTE;
const DATE_MS_PER_DAY: i128 = 24 * DATE_MS_PER_HOUR;
const DATE_DAY_NAMES: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const DATE_MONTH_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

#[derive(Clone, Copy, Debug)]
struct DateParts {
    year: i64,
    month: u32,
    day: u32,
    weekday: u32,
    hour: u32,
    minute: u32,
    second: u32,
    millisecond: u32,
    /// Seconds east of UTC. ECMAScript getTimezoneOffset returns the negation.
    offset_seconds: i32,
}

#[inline]
fn time_clip(value: f64) -> f64 {
    if !value.is_finite() || value.abs() > DATE_MAX_TIME_MS {
        f64::NAN
    } else {
        value.trunc()
    }
}

#[inline]
fn current_epoch_millis() -> f64 {
    let value = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_secs_f64() * 1000.0,
        Err(error) => -(error.duration().as_secs_f64() * 1000.0),
    };
    time_clip(value)
}

#[inline]
fn finite_date_integer(value: f64) -> Option<i128> {
    // All TimeClip-reachable component values fit comfortably below f64's exact
    // integer limit. Larger source values may only produce an invalid Date unless
    // paired with equally extreme cancellation, which Napalm intentionally avoids
    // materializing through gigantic intermediate calendar arithmetic.
    const LIMIT: f64 = 9_007_199_254_740_991.0;
    (value.is_finite() && value.abs() <= LIMIT).then(|| value.trunc() as i128)
}

/// Howard Hinnant-style proleptic Gregorian conversion, expressed independently
/// here so UTC Date operations support the entire ECMAScript TimeClip range.
#[inline]
fn date_days_from_civil(year: i128, month_one: i128, day: i128) -> i128 {
    let adjusted_year = year - if month_one <= 2 { 1 } else { 0 };
    let era = adjusted_year.div_euclid(400);
    let yoe = adjusted_year - era * 400;
    let shifted_month = month_one + if month_one > 2 { -3 } else { 9 };
    let doy = (153 * shifted_month + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[inline]
fn date_civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days as i128 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    year += if month <= 2 { 1 } else { 0 };
    (year as i64, month as u32, day as u32)
}

fn date_make_utc_components(
    year: f64,
    month: f64,
    day: f64,
    hour: f64,
    minute: f64,
    second: f64,
    millisecond: f64,
    adjust_short_year: bool,
) -> f64 {
    let (Some(mut year), Some(month), Some(day), Some(hour), Some(minute), Some(second), Some(millisecond)) = (
        finite_date_integer(year),
        finite_date_integer(month),
        finite_date_integer(day),
        finite_date_integer(hour),
        finite_date_integer(minute),
        finite_date_integer(second),
        finite_date_integer(millisecond),
    ) else {
        return f64::NAN;
    };
    if adjust_short_year && (0..=99).contains(&year) {
        year += 1900;
    }
    year += month.div_euclid(12);
    let month_one = month.rem_euclid(12) + 1;
    let days = date_days_from_civil(year, month_one, 1) + day - 1;
    let millis = days
        .saturating_mul(DATE_MS_PER_DAY)
        .saturating_add(hour.saturating_mul(DATE_MS_PER_HOUR))
        .saturating_add(minute.saturating_mul(DATE_MS_PER_MINUTE))
        .saturating_add(second.saturating_mul(DATE_MS_PER_SECOND))
        .saturating_add(millisecond);
    if millis.abs() > DATE_MAX_TIME_MS as i128 {
        f64::NAN
    } else {
        time_clip(millis as f64)
    }
}

fn date_utc_parts(millis: f64) -> Option<DateParts> {
    let millis = time_clip(millis);
    if !millis.is_finite() {
        return None;
    }
    let millis = millis as i64;
    let day_ms = DATE_MS_PER_DAY as i64;
    let days = millis.div_euclid(day_ms);
    let mut rest = millis.rem_euclid(day_ms);
    let hour = (rest / DATE_MS_PER_HOUR as i64) as u32;
    rest %= DATE_MS_PER_HOUR as i64;
    let minute = (rest / DATE_MS_PER_MINUTE as i64) as u32;
    rest %= DATE_MS_PER_MINUTE as i64;
    let second = (rest / DATE_MS_PER_SECOND as i64) as u32;
    let millisecond = (rest % DATE_MS_PER_SECOND as i64) as u32;
    let (year, month_one, day) = date_civil_from_days(days);
    Some(DateParts {
        year,
        month: month_one - 1,
        day,
        weekday: (days + 4).rem_euclid(7) as u32,
        hour,
        minute,
        second,
        millisecond,
        offset_seconds: 0,
    })
}

#[inline]
fn date_pick_local(result: LocalResult<DateTime<Local>>) -> Option<DateTime<Local>> {
    match result {
        LocalResult::Single(value) => Some(value),
        LocalResult::Ambiguous(first, second) => {
            if first.timestamp_millis() <= second.timestamp_millis() { Some(first) } else { Some(second) }
        }
        LocalResult::None => None,
    }
}

fn date_local_datetime(millis: f64) -> Option<DateTime<Local>> {
    let millis = time_clip(millis);
    if !millis.is_finite() {
        return None;
    }
    Utc.timestamp_millis_opt(millis as i64)
        .single()
        .map(|value| value.with_timezone(&Local))
}

fn date_local_parts(millis: f64) -> Option<DateParts> {
    let value = date_local_datetime(millis)?;
    Some(DateParts {
        year: value.year() as i64,
        month: value.month0(),
        day: value.day(),
        weekday: value.weekday().num_days_from_sunday(),
        hour: value.hour(),
        minute: value.minute(),
        second: value.second(),
        millisecond: value.timestamp_subsec_millis(),
        offset_seconds: value.offset().fix().local_minus_utc(),
    })
}

/// Convert normalized wall-clock fields through the host timezone. DST overlaps
/// choose the earlier instant, matching JavaScript's compatible disambiguation.
/// For a DST gap, shift by the observed offset delta and retry.
fn date_local_from_naive(naive: NaiveDateTime) -> Option<f64> {
    match Local.from_local_datetime(&naive) {
        LocalResult::Single(value) => return Some(time_clip(value.timestamp_millis() as f64)),
        LocalResult::Ambiguous(first, second) => {
            let value = if first.timestamp_millis() <= second.timestamp_millis() { first } else { second };
            return Some(time_clip(value.timestamp_millis() as f64));
        }
        LocalResult::None => {}
    }

    let mut before = None;
    let mut after = None;
    for minutes in 1..=24 * 60 {
        if before.is_none() {
            before = date_pick_local(Local.from_local_datetime(&(naive - ChronoDuration::minutes(minutes))));
        }
        if after.is_none() {
            after = date_pick_local(Local.from_local_datetime(&(naive + ChronoDuration::minutes(minutes))));
        }
        if before.is_some() && after.is_some() {
            break;
        }
    }
    let (before, after) = (before?, after?);
    let before_offset = before.offset().fix().local_minus_utc();
    let after_offset = after.offset().fix().local_minus_utc();
    let gap = after_offset - before_offset;
    if gap > 0 {
        let shifted = naive + ChronoDuration::seconds(gap as i64);
        if let Some(value) = date_pick_local(Local.from_local_datetime(&shifted)) {
            return Some(time_clip(value.timestamp_millis() as f64));
        }
    }
    Some(time_clip(after.timestamp_millis() as f64))
}

fn date_make_local_components(
    year: f64,
    month: f64,
    day: f64,
    hour: f64,
    minute: f64,
    second: f64,
    millisecond: f64,
    adjust_short_year: bool,
) -> f64 {
    // Normalize overflow in a timezone-independent civil domain first.
    let normalized = date_make_utc_components(
        year, month, day, hour, minute, second, millisecond, adjust_short_year,
    );
    let Some(parts) = date_utc_parts(normalized) else { return f64::NAN; };
    let Ok(year) = i32::try_from(parts.year) else { return normalized; };
    let Some(date) = NaiveDate::from_ymd_opt(year, parts.month + 1, parts.day) else {
        // Chrono intentionally has a smaller civil range than ECMAScript. UTC
        // arithmetic remains correct for those extreme years; local timezone
        // databases do not have meaningful rules there, so fall back to UTC.
        return normalized;
    };
    let Some(naive) = date.and_hms_milli_opt(
        parts.hour,
        parts.minute,
        parts.second,
        parts.millisecond,
    ) else {
        return f64::NAN;
    };
    date_local_from_naive(naive).unwrap_or(normalized)
}

fn date_number(context: &HostContext<'_>, value: Value) -> Option<f64> {
    if let Some(value) = value.as_num() { return Some(value); }
    if let Some(value) = value.as_bool() { return Some(if value { 1.0 } else { 0.0 }); }
    if value.is_null() { return Some(0.0); }
    if let Some(text) = context.string_utf8(value) {
        let text = text.trim();
        if text.is_empty() { return Some(0.0); }
        return text.parse::<f64>().ok();
    }
    None
}

fn date_component_args(context: &HostContext<'_>, args: &[Value]) -> Option<Vec<f64>> {
    args.iter().copied().map(|value| date_number(context, value)).collect()
}

fn date_parse_date_only(text: &str) -> Option<f64> {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year = std::str::from_utf8(&bytes[0..4]).ok()?.parse::<f64>().ok()?;
    let month = std::str::from_utf8(&bytes[5..7]).ok()?.parse::<f64>().ok()?;
    let day = std::str::from_utf8(&bytes[8..10]).ok()?.parse::<f64>().ok()?;
    if !(1.0..=12.0).contains(&month) || !(1.0..=31.0).contains(&day) {
        return Some(f64::NAN);
    }
    let value = date_make_utc_components(year, month - 1.0, day, 0.0, 0.0, 0.0, 0.0, false);
    let parts = date_utc_parts(value)?;
    if parts.year as f64 == year && parts.month as f64 == month - 1.0 && parts.day as f64 == day {
        Some(value)
    } else {
        Some(f64::NAN)
    }
}

fn date_parse_string(text: &str) -> f64 {
    let text = text.trim();
    if text.is_empty() {
        return f64::NAN;
    }
    if let Some(value) = date_parse_date_only(text) {
        return value;
    }
    if let Ok(value) = DateTime::parse_from_rfc3339(text) {
        return time_clip(value.timestamp_millis() as f64);
    }
    if let Ok(value) = DateTime::parse_from_rfc2822(text) {
        return time_clip(value.timestamp_millis() as f64);
    }
    if let Ok(value) = NaiveDateTime::parse_from_str(text, "%a, %d %b %Y %H:%M:%S GMT") {
        return time_clip(Utc.from_utc_datetime(&value).timestamp_millis() as f64);
    }

    // Parse the exact form emitted by Date.toString(). The timezone abbreviation
    // is decorative; the numeric GMT offset is authoritative.
    let core = text.split_once(" (").map_or(text, |(head, _)| head);
    if let Ok(value) = DateTime::<chrono::FixedOffset>::parse_from_str(core, "%a %b %d %Y %H:%M:%S GMT%z") {
        return time_clip(value.timestamp_millis() as f64);
    }

    // ISO date-time without an explicit offset is local time in JavaScript.
    for format in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%dT%H:%M"] {
        if let Ok(value) = NaiveDateTime::parse_from_str(text, format) {
            if let Some(millis) = date_local_from_naive(value) {
                return millis;
            }
        }
    }
    f64::NAN
}

fn date_format_year_iso(year: i64) -> String {
    if (0..=9999).contains(&year) {
        format!("{year:04}")
    } else if year < 0 {
        format!("-{:06}", year.unsigned_abs())
    } else {
        format!("+{year:06}")
    }
}

fn date_format_iso(millis: f64) -> Result<String, RuntimeError> {
    let parts = date_utc_parts(millis)
        .ok_or_else(|| RuntimeError::new("RangeError: Invalid time value"))?;
    Ok(format!(
        "{}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        date_format_year_iso(parts.year),
        parts.month + 1,
        parts.day,
        parts.hour,
        parts.minute,
        parts.second,
        parts.millisecond,
    ))
}

fn date_format_utc_string(millis: f64) -> String {
    let Some(parts) = date_utc_parts(millis) else { return "Invalid Date".to_owned(); };
    format!(
        "{}, {:02} {} {} {:02}:{:02}:{:02} GMT",
        DATE_DAY_NAMES[parts.weekday as usize],
        parts.day,
        DATE_MONTH_NAMES[parts.month as usize],
        if (0..=9999).contains(&parts.year) { format!("{:04}", parts.year) } else { parts.year.to_string() },
        parts.hour,
        parts.minute,
        parts.second,
    )
}

#[inline]
fn date_format_offset(offset_seconds: i32) -> String {
    let sign = if offset_seconds >= 0 { '+' } else { '-' };
    let value = offset_seconds.unsigned_abs();
    format!("{sign}{:02}{:02}", value / 3600, (value % 3600) / 60)
}

fn date_format_local(millis: f64, format: DateStringFormat) -> Result<String, RuntimeError> {
    if matches!(format, DateStringFormat::IsoString) {
        return date_format_iso(millis);
    }
    if matches!(format, DateStringFormat::UtcString) {
        return Ok(date_format_utc_string(millis));
    }
    let Some(parts) = date_local_parts(millis).or_else(|| date_utc_parts(millis)) else {
        return Ok("Invalid Date".to_owned());
    };
    let zone = date_local_datetime(millis)
        .map(|value| value.format("%Z").to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "UTC".to_owned());
    let offset = date_format_offset(parts.offset_seconds);
    let year = if (0..=9999).contains(&parts.year) { format!("{:04}", parts.year) } else { parts.year.to_string() };
    Ok(match format {
        DateStringFormat::String => format!(
            "{} {} {:02} {} {:02}:{:02}:{:02} GMT{} ({})",
            DATE_DAY_NAMES[parts.weekday as usize],
            DATE_MONTH_NAMES[parts.month as usize],
            parts.day,
            year,
            parts.hour,
            parts.minute,
            parts.second,
            offset,
            zone,
        ),
        DateStringFormat::DateString => format!(
            "{} {} {:02} {}",
            DATE_DAY_NAMES[parts.weekday as usize],
            DATE_MONTH_NAMES[parts.month as usize],
            parts.day,
            year,
        ),
        DateStringFormat::TimeString => format!(
            "{:02}:{:02}:{:02} GMT{} ({})",
            parts.hour, parts.minute, parts.second, offset, zone,
        ),
        DateStringFormat::LocaleString => format!(
            "{:02}/{:02}/{}, {:02}:{:02}:{:02}",
            parts.month + 1, parts.day, year, parts.hour, parts.minute, parts.second,
        ),
        DateStringFormat::LocaleDateString => format!("{:02}/{:02}/{}", parts.month + 1, parts.day, year),
        DateStringFormat::LocaleTimeString => format!("{:02}:{:02}:{:02}", parts.hour, parts.minute, parts.second),
        DateStringFormat::UtcString | DateStringFormat::IsoString => unreachable!(),
    })
}

#[inline]
fn date_field_value(parts: DateParts, field: DateField) -> f64 {
    match field {
        DateField::YearLegacy => parts.year as f64 - 1900.0,
        DateField::FullYear => parts.year as f64,
        DateField::Month => parts.month as f64,
        DateField::Date => parts.day as f64,
        DateField::Day => parts.weekday as f64,
        DateField::Hours => parts.hour as f64,
        DateField::Minutes => parts.minute as f64,
        DateField::Seconds => parts.second as f64,
        DateField::Milliseconds => parts.millisecond as f64,
    }
}

fn date_set_components(
    context: &HostContext<'_>,
    current: f64,
    field: DateSetField,
    utc: bool,
    values: &[Value],
) -> f64 {
    let base = if current.is_finite() {
        if utc { date_utc_parts(current) } else { date_local_parts(current).or_else(|| date_utc_parts(current)) }
    } else if matches!(field, DateSetField::FullYear | DateSetField::YearLegacy) {
        // ECMAScript setFullYear can recover an invalid Date using +0 as its base.
        if utc { date_utc_parts(0.0) } else { date_local_parts(0.0).or_else(|| date_utc_parts(0.0)) }
    } else {
        None
    };
    let Some(parts) = base else { return f64::NAN; };
    let Some(values) = date_component_args(context, values) else { return f64::NAN; };
    let get = |index: usize, default: f64| values.get(index).copied().unwrap_or(default);

    let (year, month, day, hour, minute, second, millisecond) = match field {
        DateSetField::YearLegacy => {
            let mut year = get(0, parts.year as f64);
            if year.is_finite() && (0.0..=99.0).contains(&year.trunc()) {
                year = year.trunc() + 1900.0;
            }
            (
                year,
                parts.month as f64,
                parts.day as f64,
                parts.hour as f64,
                parts.minute as f64,
                parts.second as f64,
                parts.millisecond as f64,
            )
        }
        DateSetField::FullYear => (
            get(0, parts.year as f64),
            get(1, parts.month as f64),
            get(2, parts.day as f64),
            parts.hour as f64,
            parts.minute as f64,
            parts.second as f64,
            parts.millisecond as f64,
        ),
        DateSetField::Month => (
            parts.year as f64,
            get(0, parts.month as f64),
            get(1, parts.day as f64),
            parts.hour as f64,
            parts.minute as f64,
            parts.second as f64,
            parts.millisecond as f64,
        ),
        DateSetField::Date => (
            parts.year as f64,
            parts.month as f64,
            get(0, parts.day as f64),
            parts.hour as f64,
            parts.minute as f64,
            parts.second as f64,
            parts.millisecond as f64,
        ),
        DateSetField::Hours => (
            parts.year as f64,
            parts.month as f64,
            parts.day as f64,
            get(0, parts.hour as f64),
            get(1, parts.minute as f64),
            get(2, parts.second as f64),
            get(3, parts.millisecond as f64),
        ),
        DateSetField::Minutes => (
            parts.year as f64,
            parts.month as f64,
            parts.day as f64,
            parts.hour as f64,
            get(0, parts.minute as f64),
            get(1, parts.second as f64),
            get(2, parts.millisecond as f64),
        ),
        DateSetField::Seconds => (
            parts.year as f64,
            parts.month as f64,
            parts.day as f64,
            parts.hour as f64,
            parts.minute as f64,
            get(0, parts.second as f64),
            get(1, parts.millisecond as f64),
        ),
        DateSetField::Milliseconds => (
            parts.year as f64,
            parts.month as f64,
            parts.day as f64,
            parts.hour as f64,
            parts.minute as f64,
            parts.second as f64,
            get(0, parts.millisecond as f64),
        ),
    };
    if utc {
        date_make_utc_components(year, month, day, hour, minute, second, millisecond, false)
    } else {
        date_make_local_components(year, month, day, hour, minute, second, millisecond, false)
    }
}

#[inline]
fn integer(value: Value, what: &str) -> Result<i64, RuntimeError> {
    let n = num(value, what)?;
    if !n.is_finite() || n.fract() != 0.0 {
        return Err(RuntimeError::new(format!("{what} must be an integer")));
    }
    Ok(n as i64)
}

#[inline]
fn bitwise_operand(value: Value, what: &str) -> Result<u32, RuntimeError> {
    Ok(num_to_u32(num(value, what)?))
}

fn normalized_index(index: i64, len: usize) -> Result<usize, RuntimeError> {
    let len_i = len as i64;
    let index = if index < 0 { len_i + index } else { index };
    if index < 0 || index >= len_i {
        Err(RuntimeError::new("index out of bounds"))
    } else {
        Ok(index as usize)
    }
}

#[inline]
fn string_char_len(text: &str) -> usize {
    text.chars().count()
}

/// The receiver as valid UTF-8 text with O(1) length and indexed offsets.
#[inline]
fn receiver_text<'a>(context: &'a HostContext<'_>, value: Value) -> Result<StringText<'a>, RuntimeError> {
    context.string_text(value).ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))
}

#[inline]
fn string_char_to_byte(text: &str, index: usize) -> usize {
    if index == 0 {
        return 0;
    }
    text.char_indices()
        .nth(index)
        .map_or(text.len(), |(byte, _)| byte)
}

#[inline]
fn string_clamp_index(index: i64, len: usize) -> usize {
    index.clamp(0, len.min(i64::MAX as usize) as i64) as usize
}

#[inline]
fn string_relative_index(index: i64, len: usize) -> usize {
    if index < 0 {
        (len as i64).saturating_add(index).max(0) as usize
    } else {
        string_clamp_index(index, len)
    }
}

/// Find a UTF-8 substring but report the position in Napalm String character
/// indices rather than bytes. String indexing intentionally follows Unicode
/// scalar values, matching `.length`, slicing and iteration.
fn string_index_of_chars(text: StringText<'_>, needle: &str, start: usize) -> Option<usize> {
    let haystack = text.as_str();
    let start = start.min(text.char_len());
    if needle.is_empty() {
        return Some(start);
    }
    let start_byte = text.byte_of(start);
    let relative = memchr::memmem::find(&haystack.as_bytes()[start_byte..], needle.as_bytes())?;
    Some(text.char_of(start_byte + relative))
}

fn string_last_index_of_chars(text: StringText<'_>, needle: &str, position: usize) -> Option<usize> {
    let haystack = text.as_str();
    let position = position.min(text.char_len());
    if needle.is_empty() {
        return Some(position);
    }
    // Limit the match's end, not the searched prefix's start. Forward
    // match_indices skips overlaps ("aaa".lastIndexOf("aa") must be 1).
    let start_byte = text.byte_of(position);
    let mut end = start_byte.saturating_add(needle.len()).min(haystack.len());
    while !haystack.is_char_boundary(end) {
        end -= 1;
    }
    memchr::memmem::rfind(&haystack.as_bytes()[..end], needle.as_bytes()).map(|byte| text.char_of(byte))
}

fn string_buffer(byte_len: Option<usize>) -> Result<String, RuntimeError> {
    let byte_len = byte_len.ok_or_else(|| RuntimeError::new("resulting String is too large"))?;
    let mut output = String::new();
    output.try_reserve_exact(byte_len)
        .map_err(|_| RuntimeError::new("resulting String is too large"))?;
    Ok(output)
}

/// Resolve the containing List or Map, leaving the final subscript for the
/// getter or setter. Intermediate list indices cannot be slices; map keys
/// retain their usual semantics regardless of the depth of the lookup.
fn nested_subscript_target(
    context: &HostContext<'_>,
    mut container: Value,
    indices: &[Value],
) -> Result<(Value, Value), RuntimeError> {
    let (&last, path) = indices.split_last()
        .ok_or_else(|| RuntimeError::new("builtin argument missing"))?;
    for &subscript in path {
        container = if let Some(len) = context.list_len(container) {
            let index = normalized_index(integer(subscript, "index")?, len)?;
            context.list_get(container, index)
                .ok_or_else(|| RuntimeError::new("list index out of bounds"))?
        } else if context.map_len(container).is_some() {
            context.map_get(container, subscript)?
        } else {
            return Err(RuntimeError::new("receiver is not List or Map"));
        };
    }
    Ok((container, last))
}

fn slice_bounds(
    from: f64,
    to: f64,
    inclusive: bool,
    len: usize,
) -> Result<(usize, usize, bool), RuntimeError> {
    let length = len as f64;
    // Napalm permits an empty copy at the end, including copies of an empty list.
    if from == length && to == if inclusive { -1.0 } else { length } {
        return Ok((0, 0, false));
    }
    if !from.is_finite() || from.fract() != 0.0 {
        return Err(RuntimeError::new("range start must be an integer"));
    }
    let start = if from < 0.0 { length + from } else { from };
    if start < 0.0 || start >= length {
        return Err(RuntimeError::new("range start out of bounds"));
    }
    if !to.is_finite() || to.fract() != 0.0 {
        return Err(RuntimeError::new("range end must be an integer"));
    }
    let mut end = if to < 0.0 { length + to } else { to };
    if !inclusive {
        if start == end {
            return Ok((start as usize, 0, false));
        }
        end += if end >= start { -1.0 } else { 1.0 };
    }
    if end < 0.0 || end >= length {
        return Err(RuntimeError::new("range end out of bounds"));
    }
    let start = start as usize;
    let end = end as usize;
    Ok((start, start.abs_diff(end) + 1, end < start))
}

impl BuiltinPrimitive {
    /// The stock implementations with an inline common case (see
    /// `QuickPrimitive`).
    fn quick(self) -> Option<QuickPrimitive> {
        use BuiltinPrimitive as B;
        use QuickPrimitive as Q;
        Some(match self {
            B::ObjectEq => Q::ObjectEq,
            B::ObjectNe => Q::ObjectNe,
            B::BoolNot => Q::BoolNot,
            B::StringEq => Q::StringEq,
            B::StringNe => Q::StringNe,
            B::ListCount => Q::ListCount,
            B::ListIsEmpty => Q::ListIsEmpty,
            B::ListIterate => Q::ListIterate,
            B::MapIterate => Q::MapIterate,
            B::ListIteratorValue => Q::ListIteratorValue,
            B::ListSubscript => Q::ListSubscript,
            B::StringCodePointAt => Q::StringCodePointAt,
            B::StringSubscript => Q::StringSubscript,
            B::ListPush => Q::ListPush,
            _ => return None,
        })
    }
}

/// The hot primitives' common cases, ahead of `execute_primitive_full`.
///
/// Measured on the LSP parser (interpreter): ~40 M primitive calls, almost
/// all `StringEq`, list iteration, `codePointAt`, subscripts and a few more
/// trivial ones. The full dispatcher's frame is ~7.6 KB, so every call paid
/// Windows' `__chkstk` page probing on top of the prologue. This one stays
/// small: it never builds a `RuntimeError`. Anything it does not answer
/// (other primitives, wrong types, slow paths, every error) goes to the full
/// dispatcher, which computes the very same result from scratch. The JITs'
/// host-primitive calls take this path; the interpreter's quickened Invoke
/// handlers run the same `HostContext::quick_primitive` without the Host call.
fn execute_primitive(
    op: BuiltinPrimitive,
    context: &mut HostContext<'_>,
    args: &[Value],
    started: Instant,
) -> Result<Value, RuntimeError> {
    if let (Some((&this, rest)), Some(quick)) = (args.split_first(), op.quick()) {
        if let Some(value) = context.quick_primitive(quick, this, rest) {
            return Ok(value);
        }
    }
    execute_primitive_full(op, context, args, started)
}

#[inline(never)]
fn execute_primitive_full(
    op: BuiltinPrimitive,
    context: &mut HostContext<'_>,
    args: &[Value],
    started: Instant,
) -> Result<Value, RuntimeError> {
    use BuiltinPrimitive::*;

    let this = receiver(args)?;
    match op {
        DecoratorCheck => {
            let value = argument(args, 0)?;
            let kind = context.string_utf8(argument(args, 1)?)
                .ok_or_else(|| RuntimeError::new("decorator validation kind must be a string"))?;
            context.check_decorator_value(value, kind)
        }
        RandomNew => {
            Ok(context.allocate_random(fast_random_seed()))
        }
        RandomInt => {
            let (from, to) = if args.len() == 2 {
                (0.0, num(argument(args, 0)?, "upper bound")?)
            } else {
                (num(argument(args, 0)?, "lower bound")?, num(argument(args, 1)?, "upper bound")?)
            };
            const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
            for bound in [from, to] {
                if !bound.is_finite() || bound.fract() != 0.0 || bound.abs() > MAX_SAFE_INTEGER {
                    return Err(RuntimeError::new("Random.int bounds must be safe finite integers"));
                }
            }
            if from >= to {
                return Err(RuntimeError::new("Random.int upper bound must be greater than lower bound"));
            }
            let lower = from as i64;
            let width = (to as i64 - lower) as u64;
            // Rejection avoids the bias of reducing every u64 modulo width.
            let threshold = width.wrapping_neg() % width;
            loop {
                let value = context.random_u64(this)?;
                if value >= threshold {
                    return Ok(Value::from_num((lower + (value % width) as i64) as f64));
                }
            }
        }
        RangeCount => {
            let (from, to, inclusive) = context.range_parts(this)
                .ok_or_else(|| RuntimeError::new("receiver is not Range"))?;
            let distance = (to - from).abs();
            Ok(Value::from_num(if inclusive { distance.floor() + 1.0 } else { distance.ceil() }))
        }
        ListIsEmpty => Ok(Value::from_bool(context.list_len(this)
            .ok_or_else(|| RuntimeError::new("receiver is not List"))? == 0)),
        MapIsEmpty => Ok(Value::from_bool(context.map_len(this)
            .ok_or_else(|| RuntimeError::new("receiver is not Map"))? == 0)),
        StringIsEmpty => Ok(Value::from_bool(context.string_bytes(this)
            .ok_or_else(|| RuntimeError::new("receiver is not String"))?.is_empty())),
        MapKeysIsEmpty => {
            let map = context.map_keys_source(this)?;
            Ok(Value::from_bool(context.map_len(map)
                .ok_or_else(|| RuntimeError::new("receiver is not Map"))? == 0))
        }
        ObjectEq => Ok(Value::from_bool(this.raw_bits() == argument(args, 0)?.raw_bits())),
        ObjectNe => Ok(Value::from_bool(this.raw_bits() != argument(args, 0)?.raw_bits())),
        ObjectToString | BoolToString | NullToString | NumToString | ListToString | MapToString | RangeToString => {
            // Integral Nums format on the stack straight into the new String.
            if let Some(number) = this.as_num() {
                let mut digits = [0u8; crate::napalm_interpreter::INTEGRAL_DIGITS];
                if let Some(text) = crate::napalm_interpreter::format_integral_num(number, &mut digits) {
                    return Ok(context.allocate_bytes(text.as_bytes()));
                }
            }
            Ok(context.allocate_string(context.format_value(this)))
        }
        ObjectType => Ok(Value::NULL),
        BoolNot => Ok(Value::from_bool(!this.as_bool().ok_or_else(|| RuntimeError::new("receiver is not Bool"))?)),
        NullNot => Ok(Value::TRUE),

        NumAdd => {
            let lhs = num(this, "receiver")?;
            let rhs = argument(args, 0)?;
            if let Some(rhs_num) = rhs.as_num() {
                Ok(Value::from_num(lhs + rhs_num))
            } else if let Some(rhs_bytes) = context.string_bytes(rhs).map(|bytes| bytes.to_vec()) {
                let mut out = context.format_value(this).into_bytes();
                out.extend_from_slice(&rhs_bytes);
                Ok(context.allocate_bytes(out))
            } else {
                Err(RuntimeError::new("Number.+ expects Number or String"))
            }
        },
        NumSub => Ok(Value::from_num(num(this, "receiver")? - num(argument(args, 0)?, "argument")?)),
        NumMul => Ok(Value::from_num(num(this, "receiver")? * num(argument(args, 0)?, "argument")?)),
        NumPow => Ok(Value::from_num(num(this, "receiver")?.powf(num(argument(args, 0)?, "argument")?))),
        NumDiv => Ok(Value::from_num(num(this, "receiver")? / num(argument(args, 0)?, "argument")?)),
        NumMod => Ok(Value::from_num(num(this, "receiver")? % num(argument(args, 0)?, "argument")?)),
        NumInclusiveRange | NumExclusiveRange => {
            let from = num(this, "range start")?;
            let to = num(argument(args, 0)?, "range end")?;
            Ok(context.allocate_range(from, to, matches!(op, NumInclusiveRange)))
        }
        RangeNew => {
            let from = num(argument(args, 0)?, "range start")?;
            let to = num(argument(args, 1)?, "range end")?;
            let inclusive = if args.len() > 3 {
                argument(args, 2)?.as_bool().ok_or_else(|| RuntimeError::new("inclusive must be a boolean"))?
            } else { false };
            Ok(context.allocate_range(from, to, inclusive))
        }
        NumLt => Ok(Value::from_bool(num(this, "receiver")? < num(argument(args, 0)?, "argument")?)),
        NumLe => Ok(Value::from_bool(num(this, "receiver")? <= num(argument(args, 0)?, "argument")?)),
        NumGt => Ok(Value::from_bool(num(this, "receiver")? > num(argument(args, 0)?, "argument")?)),
        NumGe => Ok(Value::from_bool(num(this, "receiver")? >= num(argument(args, 0)?, "argument")?)),
        NumEq => Ok(Value::from_bool(argument(args, 0)?.as_num().is_some_and(|rhs| num(this, "receiver").unwrap() == rhs))),
        NumNe => Ok(Value::from_bool(!argument(args, 0)?.as_num().is_some_and(|rhs| num(this, "receiver").unwrap() == rhs))),
        NumNeg => Ok(Value::from_num(-num(this, "receiver")?)),
        NumBitNot => Ok(Value::from_num((!bitwise_operand(this, "receiver")?) as f64)),
        NumBitAnd => Ok(Value::from_num((bitwise_operand(this, "receiver")? & bitwise_operand(argument(args, 0)?, "argument")?) as f64)),
        NumBitOr => Ok(Value::from_num((bitwise_operand(this, "receiver")? | bitwise_operand(argument(args, 0)?, "argument")?) as f64)),
        NumBitXor => Ok(Value::from_num((bitwise_operand(this, "receiver")? ^ bitwise_operand(argument(args, 0)?, "argument")?) as f64)),
        NumShl => Ok(Value::from_num(bitwise_operand(this, "receiver")?.wrapping_shl(bitwise_operand(argument(args, 0)?, "argument")?) as f64)),
        NumShr => Ok(Value::from_num(bitwise_operand(this, "receiver")?.wrapping_shr(bitwise_operand(argument(args, 0)?, "argument")?) as f64)),
        NumAbs => Ok(Value::from_num(num(this, "receiver")?.abs())),
        NumFloor => Ok(Value::from_num(num(this, "receiver")?.floor())),
        NumCeil => Ok(Value::from_num(num(this, "receiver")?.ceil())),
        NumRound => Ok(Value::from_num(num(this, "receiver")?.round())),
        NumSqrt => Ok(Value::from_num(num(this, "receiver")?.sqrt())),
        NumSin => Ok(Value::from_num(num(this, "receiver")?.sin())),
        NumCos => Ok(Value::from_num(num(this, "receiver")?.cos())),
        NumTan => Ok(Value::from_num(num(this, "receiver")?.tan())),
        NumLog => Ok(Value::from_num(num(this, "receiver")?.ln())),
        NumExp => Ok(Value::from_num(num(this, "receiver")?.exp())),
        NumIsInteger => { let n = num(this, "receiver")?; Ok(Value::from_bool(n.is_finite() && n.fract() == 0.0)) }
        NumIsNan => Ok(Value::from_bool(num(this, "receiver")?.is_nan())),
        NumIsInfinity => Ok(Value::from_bool(num(this, "receiver")?.is_infinite())),
        NumFromString => {
            let value = argument(args, 0)?;
            let text = context.string_utf8(value).ok_or_else(|| RuntimeError::new("Num.fromString expects String"))?;
            Ok(text.trim().parse::<f64>().map(Value::from_num).unwrap_or(Value::NULL))
        }
        NumPi => Ok(Value::from_num(std::f64::consts::PI)),
        NumTau => Ok(Value::from_num(std::f64::consts::TAU)),
        NumInfinity => Ok(Value::from_num(f64::INFINITY)),
        NumNan => Ok(Value::from_num(f64::NAN)),

        StringUtf8Length => {
            let text = context.string_bytes(this)
                .ok_or_else(|| RuntimeError::new("receiver is not String"))?;
            Ok(Value::from_num(text.len() as f64))
        }
        StringUtf16Length => {
            let text = context.string_utf8(this)
                .ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))?;
            Ok(Value::from_num(text.encode_utf16().count() as f64))
        }
        StringCodePointAt => {
            let index = integer(argument(args, 0)?, "code point index")?;
            // One-byte code points (the common ASCII case): O(1) instead of
            // counting and walking the whole text on every call.
            if let Some(code) = context.string_code_point_fast(this, index) {
                return Ok(code);
            }
            let text = receiver_text(context, this)?;
            let length = text.char_len() as i64;
            let index = if index < 0 { length.saturating_add(index) } else { index };
            Ok(if index >= 0 && index < length {
                Value::from_num(text.char_at(index as usize) as u32 as f64)
            } else {
                Value::NULL
            })
        }
        StringCount => Ok(Value::from_num(receiver_text(context, this)?.char_len() as f64)),
        StringAdd => {
            // Kept as a compatibility fallback for programs compiled against an
            // older core manifest. New programs bind String.+ to the WIR helper
            // above so user-defined `toString()` overrides participate normally.
            let rhs = argument(args, 0)?;
            let mut out = context.string_bytes(this)
                .ok_or_else(|| RuntimeError::new("receiver is not String"))?
                .to_vec();
            if let Some(bytes) = context.string_bytes(rhs).map(|bytes| bytes.to_vec()) {
                out.extend_from_slice(&bytes);
            } else {
                out.extend_from_slice(context.format_value(rhs).as_bytes());
            }
            Ok(context.allocate_bytes(out))
        }
        StringEq | StringNe => {
            let rhs = argument(args, 0)?;
            let equal = context.strings_equal(this, rhs).unwrap_or(false);
            Ok(Value::from_bool(if matches!(op, StringEq) { equal } else { !equal }))
        }
        StringSubscript => {
            let raw = integer(argument(args, 0)?, "index")?;
            // ASCII receivers index bytes directly, and one-character ASCII
            // results reuse the VM's shared Strings instead of allocating.
            let ascii = context.ascii_string_bytes(this)
                .map(|bytes| {
                    let len = bytes.len() as i64;
                    let index = if raw < 0 { len + raw } else { raw };
                    (0..len).contains(&index).then(|| bytes[index as usize])
                });
            if let Some(byte) = ascii {
                return Ok(match byte {
                    None => Value::NULL,
                    Some(byte) => match context.ascii_char_string(byte) {
                        Some(shared) => shared,
                        None => context.allocate_bytes([byte]),
                    },
                });
            }
            let output = {
                let text = receiver_text(context, this)?;
                let len = text.char_len();
                let index = if raw < 0 { len as i64 + raw } else { raw };
                if index < 0 || index as usize >= len {
                    None
                } else {
                    Some(text.char_at(index as usize).to_string())
                }
            };
            match output {
                Some(output) => Ok(context.allocate_string(output)),
                None => Ok(Value::NULL),
            }
        }
        StringContains => {
            let haystack = context.string_utf8(this)
                .ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))?;
            let needle = context.string_utf8(argument(args, 0)?)
                .ok_or_else(|| RuntimeError::new("argument must be a valid UTF-8 String"))?;
            Ok(Value::from_bool(haystack.contains(needle)))
        }
        StringStartsWith => {
            let text = receiver_text(context, this)?;
            let needle = context.string_utf8(argument(args, 0)?)
                .ok_or_else(|| RuntimeError::new("argument must be a valid UTF-8 String"))?;
            let start = if args.len() > 2 {
                string_clamp_index(integer(argument(args, 1)?, "position")?, text.char_len())
            } else {
                0
            };
            let byte = text.byte_of(start);
            Ok(Value::from_bool(text.as_str()[byte..].starts_with(needle)))
        }
        StringEndsWith => {
            let text = receiver_text(context, this)?;
            let needle = context.string_utf8(argument(args, 0)?)
                .ok_or_else(|| RuntimeError::new("argument must be a valid UTF-8 String"))?;
            let len = text.char_len();
            let end = if args.len() > 2 {
                string_clamp_index(integer(argument(args, 1)?, "end position")?, len)
            } else {
                len
            };
            let byte = text.byte_of(end);
            Ok(Value::from_bool(text.as_str()[..byte].ends_with(needle)))
        }
        StringIndexOf => {
            let text = receiver_text(context, this)?;
            let needle = context.string_utf8(argument(args, 0)?)
                .ok_or_else(|| RuntimeError::new("argument must be a valid UTF-8 String"))?;
            let start = if args.len() > 2 {
                string_clamp_index(integer(argument(args, 1)?, "start position")?, text.char_len())
            } else {
                0
            };
            Ok(Value::from_num(
                string_index_of_chars(text, needle, start).map_or(-1.0, |index| index as f64)
            ))
        }
        StringLastIndexOf => {
            let text = receiver_text(context, this)?;
            let needle = context.string_utf8(argument(args, 0)?)
                .ok_or_else(|| RuntimeError::new("argument must be a valid UTF-8 String"))?;
            let len = text.char_len();
            let position = if args.len() > 2 {
                string_clamp_index(integer(argument(args, 1)?, "position")?, len)
            } else {
                len
            };
            Ok(Value::from_num(
                string_last_index_of_chars(text, needle, position).map_or(-1.0, |index| index as f64)
            ))
        }
        StringPadStart | StringPadEnd => {
            let target = integer(argument(args, 0)?, "target length")?.max(0) as usize;
            let receiver = receiver_text(context, this)?;
            let text = receiver.as_str();
            let padding = if args.len() > 2 {
                context.string_utf8(argument(args, 1)?)
                    .ok_or_else(|| RuntimeError::new("padding must be a valid UTF-8 String"))?
            } else {
                " "
            };
            let needed = target.saturating_sub(receiver.char_len());
            if needed == 0 || padding.is_empty() {
                return Ok(this);
            }
            let padding_len = string_char_len(padding);
            let copies = needed / padding_len;
            let tail = &padding[..string_char_to_byte(padding, needed % padding_len)];
            let mut output = string_buffer(padding.len().checked_mul(copies)
                .and_then(|bytes| bytes.checked_add(tail.len()))
                .and_then(|bytes| bytes.checked_add(text.len())))?;
            if matches!(op, StringPadEnd) {
                output.push_str(text);
            }
            for _ in 0..copies {
                output.push_str(padding);
            }
            output.push_str(tail);
            if matches!(op, StringPadStart) {
                output.push_str(text);
            }
            Ok(context.allocate_string(output))
        }
        StringRepeat => {
            let count = integer(argument(args, 0)?, "repeat count")?;
            if count < 0 {
                return Err(RuntimeError::new("repeat count must be non-negative"));
            }
            let text = context.string_utf8(this)
                .ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))?;
            let mut output = string_buffer(text.len().checked_mul(count as usize))?;
            if !text.is_empty() {
                for _ in 0..count {
                    output.push_str(text);
                }
            }
            Ok(context.allocate_string(output))
        }
        StringSplit => {
            let limit = if args.len() > 2 {
                let limit = integer(argument(args, 1)?, "split limit")?;
                if limit < 0 {
                    return Err(RuntimeError::new("split limit must be non-negative"));
                }
                limit as usize
            } else {
                usize::MAX
            };
            // Shared handles keep the (immutable) text readable across the
            // allocations below; each part is copied once, straight into its
            // String, and the List (rooted once) owns the parts as they come.
            let text_bytes = context.string_buffer(this)
                .ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))?;
            let separator_bytes = if args.len() == 1 {
                None
            } else {
                Some(context.string_buffer(argument(args, 0)?)
                    .ok_or_else(|| RuntimeError::new("separator must be a valid UTF-8 String"))?)
            };
            // SAFETY: `string_buffer` only hands out valid UTF-8.
            let text = unsafe { std::str::from_utf8_unchecked(&text_bytes) };
            let list = context.allocate_list(Vec::new());
            let _list_root = context.root(list);
            let mut push = |context: &mut HostContext<'_>, part: &str| -> Result<(), RuntimeError> {
                let value = context.allocate_bytes(part.as_bytes());
                context.list_push(list, value).map(|_| ())
            };
            match separator_bytes.as_deref() {
                None => push(context, text)?,
                Some([]) => {
                    for (index, ch) in text.char_indices().take(limit) {
                        push(context, &text[index..index + ch.len_utf8()])?;
                    }
                }
                Some(separator) => {
                    // SAFETY: as above.
                    let separator = unsafe { std::str::from_utf8_unchecked(separator) };
                    for part in text.split(separator).take(limit) {
                        push(context, part)?;
                    }
                }
            }
            Ok(list)
        }
        StringReplace | StringReplaceAll => {
            let text = context.string_utf8(this)
                .ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))?;
            let search = context.string_utf8(argument(args, 0)?)
                .ok_or_else(|| RuntimeError::new("search must be a valid UTF-8 String"))?;
            let replacement = context.string_utf8(argument(args, 1)?)
                .ok_or_else(|| RuntimeError::new("replacement must be a valid UTF-8 String"))?;
            let limit = if matches!(op, StringReplace) { 1 } else { usize::MAX };
            let count = text.match_indices(search).take(limit).count();
            if count == 0 {
                return Ok(this);
            }
            let retained = text.len() - count * search.len();
            let mut output = string_buffer(replacement.len().checked_mul(count)
                .and_then(|bytes| bytes.checked_add(retained)))?;
            let mut end = 0;
            for (start, matched) in text.match_indices(search).take(limit) {
                output.push_str(&text[end..start]);
                output.push_str(replacement);
                end = start + matched.len();
            }
            output.push_str(&text[end..]);
            Ok(context.allocate_string(output))
        }
        StringSlice => {
            let (buffer, from, to) = {
                let text = receiver_text(context, this)?;
                let len = text.char_len();
                let start = string_relative_index(integer(argument(args, 0)?, "slice start")?, len);
                let end = if args.len() > 2 {
                    string_relative_index(integer(argument(args, 1)?, "slice end")?, len)
                } else {
                    len
                };
                let (from, to) = if end <= start { (0, 0) } else { (text.byte_of(start), text.byte_of(end)) };
                (context.string_buffer(this).expect("valid receiver"), from, to)
            };
            Ok(context.allocate_bytes(&buffer[from..to]))
        }
        StringSubstring => {
            let (buffer, from, to) = {
                let text = receiver_text(context, this)?;
                let len = text.char_len();
                let mut start = string_clamp_index(integer(argument(args, 0)?, "substring start")?, len);
                let mut end = if args.len() > 2 {
                    string_clamp_index(integer(argument(args, 1)?, "substring end")?, len)
                } else {
                    len
                };
                if start > end {
                    std::mem::swap(&mut start, &mut end);
                }
                (context.string_buffer(this).expect("valid receiver"), text.byte_of(start), text.byte_of(end))
            };
            Ok(context.allocate_bytes(&buffer[from..to]))
        }
        StringTrim | StringTrimStart | StringTrimEnd => {
            let output = {
                let text = context.string_utf8(this)
                    .ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))?;
                match op {
                    StringTrim => text.trim(),
                    StringTrimStart => text.trim_start(),
                    StringTrimEnd => text.trim_end(),
                    _ => unreachable!(),
                }
                .to_owned()
            };
            Ok(context.allocate_string(output))
        }
        StringHashCode => {
            // Java-compatible and deterministic across runs (the internal content
            // hash is process-seeded): h = 31*h + c over UTF-16 code units,
            // wrapping as a signed 32-bit integer. Invalid UTF-8 hashes as its
            // lossy (U+FFFD) decoding.
            let bytes = context.string_bytes(this)
                .ok_or_else(|| RuntimeError::new("receiver is not String"))?;
            let hash = String::from_utf8_lossy(bytes).encode_utf16()
                .fold(0i32, |hash, unit| hash.wrapping_mul(31).wrapping_add(unit as i32));
            Ok(Value::from_num(hash as f64))
        }
        StringToUpperCase | StringToLowerCase => {
            let output = {
                let text = context.string_utf8(this)
                    .ok_or_else(|| RuntimeError::new("receiver is not a valid UTF-8 String"))?;
                if matches!(op, StringToUpperCase) {
                    text.to_uppercase()
                } else {
                    text.to_lowercase()
                }
            };
            Ok(context.allocate_string(output))
        }
        StringToString => Ok(this),
        StringIterate => {
            let len = receiver_text(context, this)?.char_len();
            let next = if argument(args,0)?.is_null() { 0 } else { integer(argument(args,0)?, "iterator")? + 1 };
            Ok(if next >= 0 && (next as usize) < len { Value::from_num(next as f64) } else { Value::FALSE })
        }
        StringIteratorValue => {
            let code = {
                let text = receiver_text(context, this)?;
                let index = normalized_index(integer(argument(args,0)?, "iterator")?, text.char_len())?;
                text.char_at(index)
            };
            if code.is_ascii() {
                if let Some(shared) = context.ascii_char_string(code as u8) {
                    return Ok(shared);
                }
            }
            let mut buffer = [0u8; 4];
            Ok(context.allocate_string(code.encode_utf8(&mut buffer)))
        }
        StringFromCodePoint => {
            let point = integer(argument(args, 0)?, "code point")?;
            let ch = char::from_u32(point as u32).ok_or_else(|| RuntimeError::new("invalid Unicode code point"))?;
            let mut bytes = [0u8; 4];
            Ok(context.allocate_string(ch.encode_utf8(&mut bytes)))
        }

        ListCount => Ok(Value::from_num(context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))? as f64)),
        ListJoinStrings => {
            let len = context.list_len(this)
                .ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let separator = context.string_utf8(argument(args, 0)?)
                .ok_or_else(|| RuntimeError::new("join separator toString() must return a valid UTF-8 String"))?;
            let mut byte_len = separator.len().checked_mul(len.saturating_sub(1));
            for index in 0..len {
                let item = context.list_get(this, index).unwrap();
                let text = context.string_utf8(item)
                    .ok_or_else(|| RuntimeError::new("join element toString() must return a valid UTF-8 String"))?;
                byte_len = byte_len.and_then(|size| size.checked_add(text.len()));
            }
            let mut output = string_buffer(byte_len)?;
            for index in 0..len {
                if index != 0 { output.push_str(separator); }
                let item = context.list_get(this, index).unwrap();
                output.push_str(context.string_utf8(item).unwrap());
            }
            Ok(context.allocate_string(output))
        }
        ListConcat => {
            let rhs = argument(args, 0)?;
            let left_len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let right_len = context.list_len(rhs).ok_or_else(|| RuntimeError::new("List.+ expects List"))?;
            let capacity = left_len.checked_add(right_len)
                .ok_or_else(|| RuntimeError::new("concatenated list is too large"))?;
            let mut values = Vec::with_capacity(capacity);
            for (list, len) in [(this, left_len), (rhs, right_len)] {
                for index in 0..len {
                    values.push(context.list_get(list, index)
                        .ok_or_else(|| RuntimeError::new("list index out of bounds"))?);
                }
            }
            Ok(context.allocate_list(values))
        }
        ListAdd => context.list_push(this, argument(args,0)?),
        ListPush => {
            context.list_push(this, argument(args, 0)?)?;
            Ok(Value::from_num(
                context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))? as f64,
            ))
        }
        ListPop => {
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            if len == 0 {
                Ok(Value::NULL)
            } else {
                context.list_remove_at(this, len - 1)
            }
        }
        ListShift => {
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            if len == 0 {
                Ok(Value::NULL)
            } else {
                context.list_remove_at(this, 0)
            }
        }
        ListUnshift => {
            context.list_insert(this, 0, argument(args, 0)?)?;
            Ok(Value::from_num(
                context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))? as f64,
            ))
        }
        ListSetLength => {
            let len = integer(argument(args, 0)?, "Array length")?;
            if len < 0 {
                return Err(RuntimeError::new("Array length must be non-negative"));
            }
            context.list_resize(this, len as usize)?;
            Ok(Value::from_num(len as f64))
        }
        ListFill => {
            context.list_fill(this, argument(args, 0)?)?;
            Ok(this)
        }
        ListInsert => {
            let index = integer(argument(args,0)?, "index")?;
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let index = if index < 0 { (len as i64 + index + 1).max(0) } else { index } as usize;
            context.list_insert(this, index, argument(args,1)?)
        }
        ListRemoveAt => {
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let index = normalized_index(integer(argument(args,0)?, "index")?, len)?;
            context.list_remove_at(this, index)
        }
        ListClear => { context.list_clear(this)?; Ok(Value::NULL) }
        ListSlice => {
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let start = if args.len() > 1 {
                string_relative_index(integer(argument(args, 0)?, "slice start")?, len)
            } else {
                0
            };
            let end = if args.len() > 2 {
                string_relative_index(integer(argument(args, 1)?, "slice end")?, len)
            } else {
                len
            };
            let values = context.list_values(this, start..end.max(start))
                .ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            Ok(context.allocate_list(values))
        }
        ListReverse => {
            context.list_reorder(this, |items| items.reverse())?;
            Ok(this)
        }
        ListSortNatural => {
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let mut values = context.list_values(this, 0..len)
                .ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            if values.iter().all(|value| value.is_num()) {
                // total_cmp orders -0 before +0 and puts NaN last, so the
                // result is deterministic for every Number input.
                values.sort_by(|a, b| a.as_num().unwrap().total_cmp(&b.as_num().unwrap()));
            } else if values.iter().all(|value| context.string_utf8(*value).is_some()) {
                values.sort_by(|a, b| {
                    context.string_utf8(*a).unwrap().cmp(context.string_utf8(*b).unwrap())
                });
            } else {
                return Err(RuntimeError::new(
                    "sort() without a comparator requires all Numbers or all Strings; pass sort((a, b) => ...)",
                ));
            }
            context.list_reorder(this, |items| {
                if items.len() == values.len() { items.copy_from_slice(&values); }
            })?;
            Ok(this)
        }
        ListSortAfter => {
            // Comparator protocol of sort(compare): a positive Number places
            // `a` after `b`; zero, negative and NaN keep the original order.
            let order = argument(args, 0)?;
            let order = order.as_num()
                .ok_or_else(|| RuntimeError::new("sort comparator must return a Number"))?;
            Ok(Value::from_bool(order > 0.0))
        }
        ListSubscript | MapSubscript => {
            let (container, subscript) = nested_subscript_target(context, this, &args[1..])?;
            if context.map_len(container).is_some() {
                return context.map_get(container, subscript);
            }
            let len = context.list_len(container).ok_or_else(|| RuntimeError::new("receiver is not List or Map"))?;
            if let Some((from, to, inclusive)) = context.range_parts(subscript) {
                let (start, count, reverse) = slice_bounds(from, to, inclusive, len)?;
                let mut values = Vec::with_capacity(count);
                for offset in 0..count {
                    let index = if reverse { start - offset } else { start + offset };
                    values.push(context.list_get(container, index)
                        .ok_or_else(|| RuntimeError::new("list index out of bounds"))?);
                }
                return Ok(context.allocate_list(values));
            }
            let raw = integer(subscript, "index")?;
            let index = if raw < 0 { len as i64 + raw } else { raw };
            if index < 0 || index as usize >= len {
                Ok(Value::NULL)
            } else {
                Ok(context.list_get(container, index as usize).unwrap_or(Value::NULL))
            }
        }
        ListSubscriptSet | MapSubscriptSet => {
            let (&value, indices) = args[1..].split_last()
                .ok_or_else(|| RuntimeError::new("builtin argument missing"))?;
            let (container, subscript) = nested_subscript_target(context, this, indices)?;
            if context.map_len(container).is_some() {
                return context.map_set(container, subscript, value);
            }
            let len = context.list_len(container).ok_or_else(|| RuntimeError::new("receiver is not List or Map"))?;
            let raw = integer(subscript, "index")?;
            let index = if raw < 0 {
                let normalized = len as i64 + raw;
                if normalized < 0 {
                    return Err(RuntimeError::new("list index out of bounds"));
                }
                normalized as usize
            } else {
                raw as usize
            };
            context.list_set_expanding(container, index, value)
        }
        ListIterate => {
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let next = if argument(args,0)?.is_null() { 0 } else { integer(argument(args,0)?, "iterator")? + 1 };
            Ok(if next >= 0 && (next as usize) < len { Value::from_num(next as f64) } else { Value::FALSE })
        }
        ListIteratorValue => {
            let len = context.list_len(this).ok_or_else(|| RuntimeError::new("receiver is not List"))?;
            let index = normalized_index(integer(argument(args,0)?, "iterator")?,len)?;
            context.list_get(this,index).ok_or_else(|| RuntimeError::new("list iterator out of bounds"))
        }
        ListFilled => {
            let count = integer(argument(args,0)?, "count")?;
            if count < 0 || count > 16_777_216 { return Err(RuntimeError::new("invalid List.filled size")); }
            Ok(context.allocate_list(vec![argument(args,1)?; count as usize]))
        }
        ListNew => {
            let count = integer(argument(args,0)?, "Array size")?;
            if count < 0 || count > 16_777_216 {
                return Err(RuntimeError::new("invalid Array size"));
            }
            // Napalm has no user-visible `undefined`; fresh sparse Array slots read
            // as null until written.
            Ok(context.allocate_list(vec![Value::NULL; count as usize]))
        }
        ListNewNumber => {
            let count = integer(argument(args,0)?, "Array<Number> size")?;
            if count < 0 || count > 16_777_216 {
                return Err(RuntimeError::new("invalid Array<Number> size"));
            }
            context.allocate_typed_list(
                vec![Value::from_num(0.0); count as usize],
                Type::Num,
            )
        }

        MapNew => Ok(context.allocate_map_instance()),
        ConcurrentMapNew => Ok(context.allocate_concurrent_collection(false)),
        ConcurrentSetNew => Ok(context.allocate_concurrent_collection(true)),
        SetNew => Ok(context.allocate_set()),
        MapCount => Ok(Value::from_num(context.map_len(this).ok_or_else(|| RuntimeError::new("receiver is not Map"))? as f64)),
        MapContainsKey => Ok(Value::from_bool(context.map_contains_key(this, argument(args,0)?)?)),
        MapSet => { context.map_set(this, argument(args,0)?, argument(args,1)?)?; Ok(this) }
        MapDelete => {
            let key = argument(args,0)?;
            let existed = context.map_contains_key(this, key)?;
            if existed {
                let _ = context.map_remove(this, key)?;
            }
            Ok(Value::from_bool(existed))
        }
        MapSpreadInto => {
            let destination = argument(args, 0)?;
            let len = context.map_len(this).ok_or_else(|| RuntimeError::new("receiver is not Map"))?;
            for index in 0..len {
                let key = context.map_nth_key(this, index)?;
                let value = context.map_nth_value(this, index)?;
                context.map_set(destination, key, value)?;
            }
            Ok(destination)
        }
        MapKeysList | MapValuesList | MapEntriesList => {
            let mut pairs = context.map_pairs(this)?;
            // Napalm object enumeration is deterministic for ordinary Maps. Proxy
            // ownKeys preserves its trap-provided order separately.
            // Format each key once (stable sort), not twice per comparison.
            pairs.sort_by_cached_key(|(key, _)| context.format_value(key.value()));
            match op {
                MapKeysList => Ok(context.allocate_list(
                    pairs.iter().map(|(key, _)| key.value()).collect()
                )),
                MapValuesList => Ok(context.allocate_list(
                    pairs.iter().map(|(_, value)| value.value()).collect()
                )),
                MapEntriesList => {
                    let mut entries = Vec::with_capacity(pairs.len());
                    let mut entry_roots = Vec::with_capacity(pairs.len());
                    for (key, value) in &pairs {
                        let entry = context.allocate_list(vec![key.value(), value.value()]);
                        entry_roots.push(context.root(entry));
                        entries.push(entry);
                    }
                    Ok(context.allocate_list(entries))
                }
                _ => unreachable!(),
            }
        }
        SetCount | SetIsEmpty | SetAdd | SetHas | SetDelete | SetClear | SetIterate | SetIteratorValue | SetValues | SetEntries => {
            let map = context.set_source(this)?;
            match op {
                SetCount => Ok(Value::from_num(context.map_len(map).unwrap() as f64)),
                SetIsEmpty => Ok(Value::from_bool(context.map_len(map).unwrap() == 0)),
                SetAdd => {
                    let item = argument(args,0)?;
                    context.map_set(map, item, item)?;
                    Ok(this)
                }
                SetHas => Ok(Value::from_bool(context.map_contains_key(map, argument(args,0)?)?)),
                SetDelete => {
                    let item = argument(args,0)?;
                    let existed = context.map_contains_key(map, item)?;
                    context.map_remove(map, item)?;
                    Ok(Value::from_bool(existed))
                }
                SetClear => { context.map_clear(map)?; Ok(Value::NULL) }
                SetIterate => {
                    let next = if argument(args,0)?.is_null() { 0 } else { integer(argument(args,0)?, "iterator")? + 1 };
                    Ok(if next >= 0 && (next as usize) < context.map_len(map).unwrap() { Value::from_num(next as f64) } else { Value::FALSE })
                }
                SetIteratorValue => context.map_nth_value(map, integer(argument(args,0)?, "iterator")? as usize),
                SetValues => {
                    let pairs = context.map_pairs(map)?;
                    Ok(context.allocate_list(pairs.iter().map(|(_, value)| value.value()).collect()))
                },
                SetEntries => {
                    let mut entries = Vec::new();
                    let mut roots = Vec::new();
                    let pairs = context.map_pairs(map)?;
                    for (_, value) in &pairs {
                        let value = value.value();
                        let entry = context.allocate_list(vec![value, value]);
                        roots.push(context.root(entry));
                        entries.push(entry);
                    }
                    Ok(context.allocate_list(entries))
                }
                _ => unreachable!(),
            }
        }
        MapRemove => context.map_remove(this, argument(args,0)?),
        MapClear => { context.map_clear(this)?; Ok(Value::NULL) }
        MapIterate | MapKeysIterate => {
            let map = if matches!(op, MapKeysIterate) { context.map_keys_source(this)? } else { this };
            let len = context.map_len(map).ok_or_else(|| RuntimeError::new("receiver is not Map"))?;
            let next = if argument(args,0)?.is_null() { 0 } else { integer(argument(args,0)?, "iterator")? + 1 };
            Ok(if next >= 0 && (next as usize) < len { Value::from_num(next as f64) } else { Value::FALSE })
        }
        MapIteratorValue => context.map_nth_entry(this, integer(argument(args,0)?, "iterator")? as usize),
        MapKeys => context.map_keys(this),
        MapKeysCount => {
            let map = context.map_keys_source(this)?;
            Ok(Value::from_num(context.map_len(map).ok_or_else(|| RuntimeError::new("receiver is not Map"))? as f64))
        }
        MapKeysIteratorValue => {
            let map = context.map_keys_source(this)?;
            context.map_nth_key(map, integer(argument(args,0)?, "iterator")? as usize)
        }
        MapEntryKey => Ok(context.map_entry_parts(this)?.0),
        MapEntryValue => Ok(context.map_entry_parts(this)?.1),

        RangeFrom => Ok(Value::from_num(context.range_parts(this).ok_or_else(|| RuntimeError::new("receiver is not Range"))?.0)),
        RangeTo => Ok(Value::from_num(context.range_parts(this).ok_or_else(|| RuntimeError::new("receiver is not Range"))?.1)),
        RangeMin => { let (a,b,_) = context.range_parts(this).ok_or_else(|| RuntimeError::new("receiver is not Range"))?; Ok(Value::from_num(a.min(b))) }
        RangeMax => { let (a,b,_) = context.range_parts(this).ok_or_else(|| RuntimeError::new("receiver is not Range"))?; Ok(Value::from_num(a.max(b))) }
        RangeInclusive => Ok(Value::from_bool(context.range_parts(this).ok_or_else(|| RuntimeError::new("receiver is not Range"))?.2)),
        RangeIterate => {
            let (from,to,inclusive)=context.range_parts(this).ok_or_else(|| RuntimeError::new("receiver is not Range"))?;
            let current = if argument(args,0)?.is_null() { from } else { num(argument(args,0)?, "iterator")? + if to >= from {1.0}else{-1.0} };
            let valid = if to >= from { if inclusive { current <= to } else { current < to } } else if inclusive { current >= to } else { current > to };
            Ok(if valid { Value::from_num(current) } else { Value::FALSE })
        }
        RangeIteratorValue => Ok(argument(args,0)?),

        SystemPrint => {
            if args.len() == 1 {
                println!();
                Ok(Value::NULL)
            } else {
                let value = argument(args,0)?;
                println!("{}", context.format_value(value));
                Ok(value)
            }
        }
        SystemWrite => {
            print!("{}", context.format_value(argument(args,0)?));
            io::stdout().flush().map_err(|e| RuntimeError::new(format!("stdout write failed: {e}")))?;
            Ok(argument(args,0)?)
        }
        SystemClock => Ok(Value::from_num(started.elapsed().as_secs_f64())),

        DateNew => {
            let supplied = &args[1..];
            let millis = match supplied {
                [] => current_epoch_millis(),
                [value] => {
                    if let Some(millis) = context.date_millis(*value) {
                        millis
                    } else if let Some(text) = context.string_utf8(*value) {
                        date_parse_string(text)
                    } else {
                        date_number(context, *value).map_or(f64::NAN, time_clip)
                    }
                }
                values => {
                    let Some(values) = date_component_args(context, values) else {
                        return Ok(context.allocate_date(f64::NAN));
                    };
                    date_make_local_components(
                        values[0],
                        values[1],
                        values.get(2).copied().unwrap_or(1.0),
                        values.get(3).copied().unwrap_or(0.0),
                        values.get(4).copied().unwrap_or(0.0),
                        values.get(5).copied().unwrap_or(0.0),
                        values.get(6).copied().unwrap_or(0.0),
                        true,
                    )
                }
            };
            Ok(context.allocate_date(time_clip(millis)))
        }
        DateUtc => {
            let supplied = &args[1..];
            if supplied.len() < 2 {
                return Ok(Value::from_num(f64::NAN));
            }
            let Some(values) = date_component_args(context, supplied) else {
                return Ok(Value::from_num(f64::NAN));
            };
            Ok(Value::from_num(date_make_utc_components(
                values[0],
                values[1],
                values.get(2).copied().unwrap_or(1.0),
                values.get(3).copied().unwrap_or(0.0),
                values.get(4).copied().unwrap_or(0.0),
                values.get(5).copied().unwrap_or(0.0),
                values.get(6).copied().unwrap_or(0.0),
                true,
            )))
        }
        DateParse => {
            let value = argument(args, 0)?;
            let millis = if let Some(text) = context.string_utf8(value) {
                date_parse_string(text)
            } else {
                date_parse_string(&context.format_value(value))
            };
            Ok(Value::from_num(millis))
        }
        DateNow | DateNowMs => Ok(Value::from_num(current_epoch_millis())),
        DateSleep => {
            let ms = num(argument(args,0)?, "milliseconds")?;
            if !ms.is_finite() || ms < 0.0 { return Err(RuntimeError::new("Date.sleep expects non-negative milliseconds")); }
            std::thread::sleep(Duration::from_secs_f64(ms / 1000.0));
            Ok(Value::NULL)
        }
        DateGetTime => Ok(Value::from_num(
            context.date_millis(this).ok_or_else(|| RuntimeError::new("receiver is not Date"))?
        )),
        DateGet(field, utc) => {
            let millis = context.date_millis(this).ok_or_else(|| RuntimeError::new("receiver is not Date"))?;
            let parts = if utc {
                date_utc_parts(millis)
            } else {
                date_local_parts(millis).or_else(|| date_utc_parts(millis))
            };
            Ok(Value::from_num(parts.map_or(f64::NAN, |parts| date_field_value(parts, field))))
        }
        DateTimezoneOffset => {
            let millis = context.date_millis(this).ok_or_else(|| RuntimeError::new("receiver is not Date"))?;
            let offset = if !millis.is_finite() {
                f64::NAN
            } else {
                date_local_parts(millis).map_or(0.0, |parts| -(parts.offset_seconds as f64) / 60.0)
            };
            Ok(Value::from_num(offset))
        }
        DateSetTime => {
            let millis = time_clip(date_number(context, argument(args, 0)?).unwrap_or(f64::NAN));
            context.set_date_millis(this, millis)?;
            Ok(Value::from_num(millis))
        }
        DateSet(field, utc) => {
            let current = context.date_millis(this).ok_or_else(|| RuntimeError::new("receiver is not Date"))?;
            let millis = time_clip(date_set_components(context, current, field, utc, &args[1..]));
            context.set_date_millis(this, millis)?;
            Ok(Value::from_num(millis))
        }
        DateToString(format) => {
            let millis = context.date_millis(this).ok_or_else(|| RuntimeError::new("receiver is not Date"))?;
            Ok(context.allocate_string(date_format_local(millis, format)?))
        }
        DateToJson => {
            let millis = context.date_millis(this).ok_or_else(|| RuntimeError::new("receiver is not Date"))?;
            if !millis.is_finite() {
                Ok(Value::NULL)
            } else {
                Ok(context.allocate_string(date_format_iso(millis)?))
            }
        }
    }
}

#[cfg(test)]
mod date_compat_tests {
    use super::*;

    #[test]
    fn utc_construction_rolls_fields_and_preserves_pre_epoch_values() {
        assert_eq!(
            date_make_utc_components(2024.0, 1.0, 29.0, 13.0, 45.0, 30.0, 250.0, true),
            1_709_214_330_250.0,
        );
        assert_eq!(
            date_make_utc_components(2023.0, 13.0, 35.0, 0.0, 0.0, 0.0, 0.0, true),
            1_709_683_200_000.0,
        );
        assert_eq!(
            date_make_utc_components(1969.0, 11.0, 31.0, 23.0, 59.0, 59.0, 999.0, true),
            -1.0,
        );
    }

    #[test]
    fn iso_format_supports_ecmascript_extended_years() {
        let negative = date_make_utc_components(-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, true);
        assert_eq!(date_format_iso(negative).unwrap(), "-000001-01-01T00:00:00.000Z");
        assert_eq!(
            date_format_iso(DATE_MAX_TIME_MS).unwrap(),
            "+275760-09-13T00:00:00.000Z",
        );
    }

    #[test]
    fn parser_handles_iso_date_only_offsets_and_http_dates() {
        assert_eq!(date_parse_string("2024-03-05T10:20:30.123Z"), 1_709_634_030_123.0);
        assert_eq!(date_parse_string("2024-03-05"), 1_709_596_800_000.0);
        assert_eq!(date_parse_string("2024-03-05T12:20:30+02:00"), 1_709_634_030_000.0);
        assert_eq!(date_parse_string("Tue, 05 Mar 2024 10:20:30 GMT"), 1_709_634_030_000.0);
        assert!(date_parse_string("not a date").is_nan());
    }
}


#[cfg(test)]
mod string_collection_compat_tests {
    use super::*;

    #[test]
    fn unicode_string_indices_are_character_based() {
        let text = "café";
        assert_eq!(string_char_len(text), 4);
        assert_eq!(string_char_to_byte(text, 3), 3);
        assert_eq!(string_char_to_byte(text, 4), text.len());
        use crate::napalm_interpreter::with_string_text;
        assert_eq!(with_string_text(text, |t| string_index_of_chars(t, "é", 0)), Some(3));
        assert_eq!(with_string_text("napalm", |t| string_index_of_chars(t, "", 999)), Some(6));
        assert_eq!(with_string_text("napalm", |t| string_last_index_of_chars(t, "a", 6)), Some(3));
        assert_eq!(with_string_text("napalm", |t| string_last_index_of_chars(t, "a", 2)), Some(1));
    }

    #[test]
    fn integral_numbers_format_exactly_like_the_float_formatter() {
        use crate::napalm_interpreter::{format_integral_num, INTEGRAL_DIGITS};
        let mut buffer = [0u8; INTEGRAL_DIGITS];
        for value in [0.0, -0.0, 1.0, -1.0, 9.0, 10.0, 99.0, 100.0, 123_456_789.0, -987_654_321.0,
                      4_294_967_296.0, 9_007_199_254_740_991.0, -9_007_199_254_740_991.0] {
            assert_eq!(format_integral_num(value, &mut buffer), Some(format!("{value:.0}").as_str()), "{value}");
        }
        for value in [0.5, -1.25, 9_007_199_254_740_992.0, 1e300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(format_integral_num(value, &mut buffer), None, "{value}");
        }
    }

    #[test]
    fn unicode_string_indices_use_the_code_point_index() {
        use crate::napalm_interpreter::with_string_text;
        // Long non-ASCII text exercises crumbs, the cursor and byte->index.
        let chars: Vec<char> = (0..3000).map(|i| ['a', 'ñ', '€', '𝄞'][i % 4]).collect();
        let text: String = chars.iter().collect();
        for needle in ["ñ€𝄞a", "𝄞", "a"] {
            let needle_chars: Vec<char> = needle.chars().collect();
            let matches_at = |i: usize| chars[i..].starts_with(&needle_chars);
            for start in [0, 1, 63, 64, 65, 1500, 2999, 3000] {
                let expected = (start..chars.len()).find(|&i| matches_at(i));
                assert_eq!(with_string_text(&text, |t| string_index_of_chars(t, needle, start)), expected);
                let expected_last = (0..=start.min(chars.len() - 1)).rev().find(|&i| matches_at(i));
                assert_eq!(with_string_text(&text, |t| string_last_index_of_chars(t, needle, start)), expected_last);
            }
        }
        with_string_text(&text, |t| {
            assert_eq!(t.char_len(), 3000);
            for i in (0..3000).step_by(97) {
                assert_eq!(t.char_at(i), text.chars().nth(i).unwrap());
                assert_eq!(t.char_of(t.byte_of(i)), i);
            }
        });
    }
}
