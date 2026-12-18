//! Napalm's TypeScript-inspired surface syntax. Runtime-relevant variable types are retained.
//!
//! The frontend produces the existing engine AST directly, retaining source byte
//! spans. The legacy Napalm parser is used only by historical backend regressions.
pub use crate::napalm_front::*;
use crate::napalm_arena::{ScratchVec, ScratchBox, boxed};
use logos::Logos;
use bumpalo::{Bump, collections::Vec as BumpVec};
use smallvec::SmallVec;
use compact_str::CompactString;
use crate::napalm_arena::{ScratchMap as HashMap, ScratchSet as HashSet};

#[path = "napalm_generators.rs"]
mod generators;

#[derive(Logos, Debug, Clone, Copy, PartialEq, Eq)]
#[logos(skip r"[ \t\r]+")]
#[logos(skip(r"//[^\r\n]*", allow_greedy = true))]
enum Kind {
    #[token("[[[", mx_block)]
    MxBlock,
    #[token("/*", comment)]
    Comment,
    #[token("\n")]
    Line,
    #[regex(r"[a-zA-Z_$][a-zA-Z0-9_$]*")]
    Word,
    #[regex(
        r"0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|0[bB][01](?:_?[01])*|0[oO][0-7](?:_?[0-7])*|(?:[0-9](?:_?[0-9])*(?:\.[0-9](?:_?[0-9])*)?|\.[0-9](?:_?[0-9])*)(?:[eE][+-]?[0-9](?:_?[0-9])*)?"
    )]
    Number,
    #[token("\"", string)]
    #[token("'", string)]
    #[token("`", string)]
    String,
    #[regex(r"===|!==|>>>|\?\?=|&&=|\|\|=|\*\*=|<<=|>>=|&=|\|=|\^=|\?\.|\?\?|\.\.\.|\|>|==|!=|<=|>=|=>|\+\+|--|\+=|-=|\*=|/=|%=|\*\*|&&|\|\||<<|>>|[{}()\[\],;:.?+*/%~!&|^=<>@-]")]
    Symbol,
    Eof,
}

fn mx_block(lex: &mut logos::Lexer<'_, Kind>) -> bool {
    if let Some(end) = crate::napalm_mx_front::block_end(lex.remainder()) {
        lex.bump(end);
        true
    } else {
        lex.bump(lex.remainder().len());
        false
    }
}

fn comment(lex: &mut logos::Lexer<'_, Kind>) -> bool {
    if let Some(end) = lex.remainder().find("*/") {
        lex.bump(end + 2);
        true
    } else {
        false
    }
}

// Scan strings and nested ${...} expressions without losing their original spans.
fn quoted_end(bytes: &[u8], start: usize, depth: usize) -> Option<usize> {
    if depth > MAX_INTERPOLATION_DEPTH {
        return None;
    }
    let quote = bytes[start];
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return Some(i + 1);
        }
        if quote != b'`' && bytes[i] == b'\n' {
            return None;
        }
        if quote == b'`' && bytes[i..].starts_with(b"${") {
            i = interpolation_end(bytes, i + 2, depth + 1)? + 1;
        } else {
            i += 1;
        }
    }
    None
}

fn interpolation_end(bytes: &[u8], mut i: usize, depth: usize) -> Option<usize> {
    let mut braces = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"[[[") {
            let body = std::str::from_utf8(&bytes[i + 3..]).ok()?;
            i += 3 + crate::napalm_mx_front::block_end(body)?;
            continue;
        }
        match bytes[i] {
            b'\'' | b'"' | b'`' => i = quoted_end(bytes, i, depth)?,
            b'/' if bytes[i..].starts_with(b"//") => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes[i..].starts_with(b"/*") => {
                i += 2;
                while i + 1 < bytes.len() && &bytes[i..i + 2] != b"*/" {
                    i += 1;
                }
                i += 2;
            }
            b'{' => {
                braces += 1;
                i += 1;
            }
            b'}' if braces == 0 => return Some(i),
            b'}' => {
                braces -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn string(lex: &mut logos::Lexer<'_, Kind>) -> bool {
    let start = lex.span().start;
    if let Some(end) = quoted_end(lex.source().as_bytes(), start, 0) {
        lex.bump(end - lex.span().end);
        true
    } else {
        false
    }
}

#[derive(Clone, Copy, Debug)]
struct Tok {
    kind: Kind,
    span: Span,
}

#[derive(Clone, Debug)]
enum BindingPattern {
    Ident(Ident),
    Array { items: ScratchVec<Option<BindingPattern>>, rest: Option<ScratchBox<BindingPattern>>, span: Span },
    Object { items: ScratchVec<(Expr, BindingPattern)>, rest: Option<ScratchBox<BindingPattern>>, span: Span },
    Default { pattern: ScratchBox<BindingPattern>, value: Expr },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnumMemberValueKind {
    NumericConstant,
    String,
    ComputedNumeric,
}

impl BindingPattern {
    fn span(&self) -> Span {
        match self {
            BindingPattern::Ident(ident) => ident.span,
            BindingPattern::Default { pattern, value } => pattern.span().join(value.span),
            BindingPattern::Array { span, .. } | BindingPattern::Object { span, .. } => *span,
        }
    }

    fn is_ident(&self) -> bool {
        matches!(self, BindingPattern::Ident(_))
    }
}

type Result<T> = std::result::Result<T, ()>;

struct Parser<'a> {
    interfaces: Vec<InterfaceDecl>,
    type_aliases: Vec<TypeAliasDecl>,
    source: &'a str,
    arena: &'a Bump,
    tokens: BumpVec<'a, Tok>,
    // Splitting closing-angle tokens mutates the stream during type lookahead.
    token_splits: ScratchVec<(usize, Tok)>,
    pos: usize,
    depth: usize,
    diagnostics: Vec<Diagnostic>,
    exports: Vec<(Ident, Ident)>,
    immutable: HashSet<Span>,
    parameter_patterns: HashMap<Span, BindingPattern>,
    /// Parameter annotations are keyed by the parameter's stable source span until
    /// the corresponding FunctionBody is assembled. This keeps the existing AST
    /// parameter representation compact while preserving TypeScript annotations.
    parameter_types: HashMap<Span, TypeAnnotation>,
    /// Declared type of a defaulted `name: T = value` parameter, keyed by its
    /// synthetic parameter span. The call boundary accepts `T | null` (an
    /// omitted argument arrives as `null`); the body binding itself is `T`.
    parameter_default_types: HashMap<Span, TypeAnnotation>,
    /// Number of synthesized parameter statements (defaults, destructuring)
    /// prepended to the most recently parsed function body.
    parameter_prefix_len: usize,
    /// Direct `this.name` writes in the current constructor (including lexical closures).
    constructor_properties: Option<Vec<Ident>>,
    synthetic_span: usize,
    generator: Option<generators::GeneratorSignature>,
    /// Module-level interfaces and type aliases, pre-scanned before parsing
    /// statements so a class may implement a contract declared after it.
    contracts: HashMap<String, ContractInfo>,
    /// Facts about classes parsed so far, used to validate contract fields of
    /// subclasses whose superclass is declared earlier in the same module.
    class_summaries: HashMap<String, ClassSummary>,
    /// Generic classes declared in this module (`class Holder<T>`): parameter names.
    generic_classes: HashMap<String, Vec<String>>,
    /// Concrete `Holder<number>` uses, collected after parsing.
    generic_class_uses: Vec<GenericClassUse>,
}

const IMPLEMENTS_METHOD_ERROR: &str =
    "interfaces and types cannot declare methods; declare a class to provide methods";

#[derive(Clone)]
struct ContractInfo {
    type_params: Vec<String>,
    parents: Vec<Ident>,
    body: ContractBody,
}

#[derive(Clone)]
enum ContractBody {
    Fields(Vec<InterfaceField>),
    /// Non-object alias body (`type Id = string | null`, `type P2 = P`).
    Alias(TypeAnnotation),
}

#[derive(Clone, Default)]
struct ClassSummary {
    /// Public instance properties (fields and accessors), including inherited ones.
    properties: HashSet<CompactString>,
    /// Ordinary instance methods, including inherited ones.
    methods: HashSet<CompactString>,
    /// Instance properties backed by a storage field, including inherited ones.
    data_properties: HashSet<CompactString>,
    /// Properties guaranteed to be assigned while constructing an instance.
    initialized: HashSet<CompactString>,
    /// Required contract fields an abstract class leaves to its subclasses,
    /// as `(field, contract)` pairs.
    pending: ScratchVec<(CompactString, String)>,
}

fn classify_variable_type(source: &str, span: Span) -> TypeAnnotation {
    let parts = split_type_top_level(source, '|');
    if parts.len() > 1 {
        return TypeAnnotation::new(TypeAnnotationKind::Union(parts.into_iter()
            .map(|part| classify_variable_type(part, span)).collect()), span);
    }
    if source.trim_start().starts_with('{') {
        let arena = crate::napalm_arena::bump();
        let mut parser = Parser::new(source, 0, source.len(), &arena);
        parser.lines();
        if let Ok(fields) = parser.interface_fields() {
            let mut annotation = TypeAnnotation::new(TypeAnnotationKind::Object(fields), span);
            while parser.eat("[") {
                if !parser.eat("]") { return TypeAnnotation::new(TypeAnnotationKind::Opaque(source.into()), span); }
                annotation = TypeAnnotation::new(TypeAnnotationKind::List(Some(Box::new(annotation))), span);
            }
            parser.lines();
            if parser.peek().kind == Kind::Eof { return annotation; }
            if parser.eat("|") {
                let other = classify_variable_type(&source[parser.peek().span.start..], span);
                return TypeAnnotation::new(TypeAnnotationKind::Union(vec![annotation, other]), span);
            }
        }
        return TypeAnnotation::new(TypeAnnotationKind::Never, span);
    }
    let mut source = source.trim();
    if let Some(rest) = source.strip_prefix("readonly") {
        let boundary = rest
            .chars()
            .next()
            .is_none_or(|ch| !(ch == '_' || ch == '$' || ch.is_ascii_alphanumeric()));
        if boundary {
            source = rest.trim_start();
        }
    }
    let compact: CompactString = source.chars().filter(|ch| !ch.is_whitespace()).collect();
    classify_compact_type(&compact, span)
}

fn classify_compact_type(source: &str, span: Span) -> TypeAnnotation {
    use TypeAnnotationKind as K;

    let source = source.trim();

    if source.len() >= 2 && source.starts_with('(') && source.ends_with(')')
        && encloses_complete_type(source, '(', ')')
    {
        return classify_compact_type(&source[1..source.len() - 1], span);
    }

    let union = split_type_top_level(source, '|');
    if union.len() > 1 {
        return TypeAnnotation::new(
            K::Union(
                union
                    .into_iter()
                    .map(|part| classify_compact_type(part, span))
                    .collect(),
            ),
            span,
        );
    }

    if source.ends_with("[]") {
        let element = classify_compact_type(&source[..source.len() - 2], span);
        return TypeAnnotation::new(K::List(Some(Box::new(element))), span);
    }

    if source.starts_with('[') && source.ends_with(']') {
        let inner = &source[1..source.len() - 1];
        let elements = split_type_top_level(inner, ',');
        let element = match elements.as_slice() {
            [] => None,
            [one] => Some(Box::new(classify_compact_type(one, span))),
            many => Some(Box::new(TypeAnnotation::new(
                K::Union(
                    many.iter()
                        .map(|part| classify_compact_type(part, span))
                        .collect(),
                ),
                span,
            ))),
        };
        return TypeAnnotation::new(K::List(element), span);
    }

    if source.starts_with('{') && source.ends_with('}') {
        return TypeAnnotation::new(K::Opaque(source.to_owned()), span);
    }

    if source.contains("=>") {
        return TypeAnnotation::new(K::Closure, span);
    }

    if let Some((base, args)) = split_generic_type(source) {
        let arguments = split_type_top_level(args, ',');
        return match base {
            "Generator" => TypeAnnotation::new(K::BuiltinGeneric("Generator".into(),
                arguments.first().map(|part| Box::new(classify_variable_type(part, span)))), span),
            "Array" | "ReadonlyArray" | "List" => {
                let element = arguments
                    .first()
                    .map(|part| Box::new(classify_compact_type(part, span)));
                TypeAnnotation::new(K::List(element), span)
            }
            "ConcurrentMap" if arguments.len() == 2 => TypeAnnotation::new(K::BuiltinGeneric(
                base.to_owned(), Some(Box::new(TypeAnnotation::new(K::GenericMap(
                    Box::new(classify_variable_type(arguments[0], span)),
                    Box::new(classify_variable_type(arguments[1], span))), span)))), span),
            "ConcurrentSet" if arguments.len() == 1 => TypeAnnotation::new(K::BuiltinGeneric(
                base.to_owned(), Some(Box::new(classify_variable_type(arguments[0], span)))), span),
            "Map" | "ReadonlyMap" if arguments.len() == 2 => TypeAnnotation::new(K::GenericMap(
                Box::new(classify_variable_type(arguments[0], span)),
                Box::new(classify_variable_type(arguments[1], span))), span),
            "Set" | "ReadonlySet" if arguments.len() == 1 => TypeAnnotation::new(K::Set(
                Some(Box::new(classify_variable_type(arguments[0], span)))), span),
            "Event" | "Emitter" | "Channel" | "Receiver" | "Promise" if arguments.len() == 1 => {
                TypeAnnotation::new(
                    K::BuiltinGeneric(
                        base.to_owned(),
                        Some(Box::new(classify_variable_type(arguments[0], span))),
                    ),
                    span,
                )
            }
            "Map" | "ReadonlyMap" | "Set" | "ReadonlySet" | "ConcurrentMap" | "ConcurrentSet"
            | "Event" | "Emitter" | "Channel" | "Receiver" | "Promise" => {
                TypeAnnotation::new(K::Never, span)
            }
            "Record" => TypeAnnotation::new(K::Map, span),
            "Function" | "Fn" => TypeAnnotation::new(K::Closure, span),
            // Keep the type arguments: generic interfaces/types are registered by
            // their full spelling and generic classes are instantiated per use.
            _ => TypeAnnotation::new(K::Named(source.to_owned()), span),
        };
    }

    let lower = source.to_ascii_lowercase();
    let kind = match lower.as_str() {
        "any" => K::Any,
        "never" => K::Never,
        "null" => K::Null,
        "boolean" | "bool" => K::Bool,
        "number" | "num" => K::Num,
        "string" => K::String,
        "generator" => K::BuiltinGeneric("Generator".into(), None),
        "object" => K::Opaque(source.to_owned()),
        "function" | "fn" => K::Closure,
        "true" | "false" => K::Bool,
        _ if source.starts_with('"') || source.starts_with('\'') || source.starts_with('`') => K::String,
        _ if source.parse::<f64>().is_ok() => K::Num,
        _ if source
            .split('.')
            .all(|part| !part.is_empty() && part.chars().all(|ch| ch == '_' || ch == '$' || ch.is_ascii_alphanumeric())) =>
        {
            K::Named(source.to_owned())
        }
        _ => K::Opaque(source.to_owned()),
    };
    TypeAnnotation::new(kind, span)
}

fn split_generic_type(source: &str) -> Option<(&str, &str)> {
    let open = source.find('<')?;
    if !source.ends_with('>') {
        return None;
    }
    let base = &source[..open];
    let args = &source[open + 1..source.len() - 1];
    let mut depth = 0isize;
    for byte in args.bytes() {
        match byte {
            b'<' => depth += 1,
            b'>' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    (depth == 0).then_some((base, args))
}

fn split_type_top_level(source: &str, separator: char) -> ScratchVec<&str> {
    let mut out = ScratchVec::new();
    let mut start = 0usize;
    let mut angle = 0isize;
    let mut paren = 0isize;
    let mut bracket = 0isize;
    let mut brace = 0isize;
    for (index, ch) in source.char_indices() {
        match ch {
            '<' => angle += 1,
            '>' => angle -= 1,
            '(' => paren += 1,
            ')' => paren -= 1,
            '[' => bracket += 1,
            ']' => bracket -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            _ => {}
        }
        if ch == separator && angle == 0 && paren == 0 && bracket == 0 && brace == 0 {
            out.push(&source[start..index]);
            start = index + ch.len_utf8();
        }
    }
    out.push(&source[start..]);
    out
}

fn encloses_complete_type(source: &str, open: char, close: char) -> bool {
    let mut depth = 0isize;
    for (index, ch) in source.char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 && index + ch.len_utf8() != source.len() {
                return false;
            }
        }
    }
    depth == 0
}

pub fn parse(_name: &str, source: &str) -> ParseOutput {
    let _scratch = crate::napalm_arena::StageArena::enter("front");
    let arena = crate::napalm_arena::bump();
    let mut p = Parser::new(source, 0, source.len(), &arena);
    p.prescan_contracts();
    let statements = p.statements(None);
    p.instantiate_generic_contracts();
    let module = ModuleAst {
        interfaces: p.interfaces,
        type_aliases: p.type_aliases,
        generic_class_uses: std::mem::take(&mut p.generic_class_uses),
        statements,
        span: Span::new(0, source.len()),
        exports: Some(p.exports),
    };
    validate_bindings(&module, &p.immutable, &mut p.diagnostics);
    ParseOutput {
        module,
        diagnostics: p.diagnostics,
    }
}

/// Standalone reactivity (`Context`, `Source`, `Computed`, `Effect`), written in
/// Napalm on top of the class reactivity engine; the effect natives live in
/// `napalm_reactive_vm.rs`. Injected by `with_reactive_prelude`.
pub const REACTIVE_PRELUDE: &str = r#"
// ---- Napalm reactive prelude (Context, Source, Computed, Effect) ----
// Live effects and open batches of this module. `Source.set` calls
// `__reactiveSetHook`, which drains only while effects exist outside batches
// and is an empty function otherwise: `set` stays straight-line field code
// that the JIT keeps inside traces (a hook change is a guard failure).
let __reactiveLiveEffects = 0;
let __reactiveBatchDepth = 0;

function __reactiveNoDrain() {
    return null;
}

let __reactiveSetHook = __reactiveNoDrain;

function __reactiveUpdateHook() {
    if (__reactiveLiveEffects != 0 && __reactiveBatchDepth == 0) {
        __reactiveSetHook = __reactiveDrain;
    } else {
        __reactiveSetHook = __reactiveNoDrain;
    }
}

function __reactiveRefresh() {
    __Reactive.__effectRefresh();
}

function __reactiveDrain() {
    if (__Reactive.__drainBegin()) {
        try {
            // Each step answers the function of an effect whose run has
            // started, or `__reactiveRefresh` when the next effect read a
            // computed value that must be refreshed first: an effect only runs
            // when something it read really changed (equal results stop
            // propagation). Truthiness, not `fn != null`: that is a method
            // call on the closure.
            let fn = __Reactive.__effectNext();
            while (fn) {
                try {
                    fn();
                } finally {
                    __Reactive.__effectEnd();
                }
                fn = __Reactive.__effectNext();
            }
        } finally {
            __Reactive.__drainEnd();
        }
    }
}

class Source {
    constructor(context, value) {
        this.__context = context;
        this.__value = value;
    }

    get() {
        return this.__value;
    }

    set(value) {
        this.__value = value;
        // Outside batches and effect runs, effects run before set() returns.
        __reactiveSetHook();
    }
}

class Computed {
    constructor(context, fn) {
        this.__context = context;
        this.__fn = fn;
    }

    computed value() {
        const fn = this.__fn;
        return fn();
    }

    get() {
        return this.value;
    }
}

class Effect {
    constructor(context, fn) {
        this.__context = context;
        this.__fn = fn;
        this.__disposed = false;
        const id = __Reactive.__effectCreate(this, fn);
        this.__id = id;
        __reactiveLiveEffects = __reactiveLiveEffects + 1;
        __reactiveUpdateHook();
        __Reactive.__effectStart(this, id);
        try {
            fn();
        } finally {
            __Reactive.__effectEnd();
        }
        // Writes of the first run only queued other effects.
        __reactiveDrain();
    }

    get disposed() {
        return this.__disposed;
    }

    dispose() {
        if (this.__disposed) {
            return;
        }
        this.__disposed = true;
        __reactiveLiveEffects = __reactiveLiveEffects - 1;
        __reactiveUpdateHook();
        __Reactive.__effectDispose(this, this.__id);
        this.__context.__forget(this);
    }
}

class Context {
    constructor() {
        // Effects live as long as their Context (or until disposed).
        this.__effects = [];
        __Reactive.__reactiveInstall(__reactiveDrain, __reactiveRefresh);
    }

    source(value) {
        return new Source(this, value);
    }

    computed(fn) {
        return new Computed(this, fn);
    }

    effect(fn) {
        const effect = new Effect(this, fn);
        this.__effects.push(effect);
        return effect;
    }

    batch(fn) {
        __Reactive.__batchBegin();
        __reactiveBatchDepth = __reactiveBatchDepth + 1;
        __reactiveUpdateHook();
        let result = null;
        try {
            result = fn();
        } finally {
            __reactiveBatchDepth = __reactiveBatchDepth - 1;
            __reactiveUpdateHook();
            if (__Reactive.__batchEnd()) {
                __reactiveDrain();
            }
        }
        return result;
    }

    dispose() {
        const effects = this.__effects;
        this.__effects = [];
        for (let i = 0; i < effects.length; i = i + 1) {
            effects[i].dispose();
        }
    }

    __forget(effect) {
        this.__effects = this.__effects.filter((other) => other != effect);
    }
}
"#;

/// Names the reactive prelude declares for user code.
const REACTIVE_PRELUDE_NAMES: [&str; 4] = ["Context", "Source", "Computed", "Effect"];

/// `module` (parsed from `source`) with the reactive prelude when it uses
/// `Context` and declares or imports none of the prelude's names. The prelude
/// text follows the user's (so user spans and line numbers are unchanged) but
/// its statements come first, because classes are defined when their
/// declaration executes. Returns the combined source the spans refer to.
pub fn with_reactive_prelude(source: &str, module: &ModuleAst) -> Option<(String, ModuleAst)> {
    let _scratch = crate::napalm_arena::StageArena::enter("front");
    if !mentions_identifier(source, "Context") {
        return None;
    }
    let declared = module.statements.iter().any(|statement| match &statement.kind {
        StmtKind::Variable { name, .. } => REACTIVE_PRELUDE_NAMES.contains(&name.value.as_str()),
        StmtKind::Class(class) => REACTIVE_PRELUDE_NAMES.contains(&class.name.value.as_str()),
        StmtKind::Import(import) => import.bindings.iter()
            .any(|binding| REACTIVE_PRELUDE_NAMES.contains(&binding.local.value.as_str())),
        _ => false,
    });
    if declared {
        return None;
    }
    let mut combined = String::with_capacity(source.len() + 1 + REACTIVE_PRELUDE.len());
    combined.push_str(source);
    combined.push('\n');
    let start = combined.len();
    combined.push_str(REACTIVE_PRELUDE);
    let arena = crate::napalm_arena::bump();
    let (mut statements, mut interfaces, mut type_aliases, mut generic_class_uses) = {
        let mut p = Parser::new(&combined, start, combined.len(), &arena);
        p.prescan_contracts();
        let statements = p.statements(None);
        p.instantiate_generic_contracts();
        // A prelude that does not parse is a compiler bug (see the test);
        // never inject a half-recovered one.
        if p.diagnostics.iter().any(|diagnostic| diagnostic.severity == DiagnosticSeverity::Error) {
            debug_assert!(false, "reactive prelude does not parse: {:?}", p.diagnostics);
            return None;
        }
        (statements, std::mem::take(&mut p.interfaces), std::mem::take(&mut p.type_aliases), std::mem::take(&mut p.generic_class_uses))
    };
    statements.extend(module.statements.iter().cloned());
    interfaces.extend(module.interfaces.iter().cloned());
    type_aliases.extend(module.type_aliases.iter().cloned());
    generic_class_uses.extend(module.generic_class_uses.iter().cloned());
    let augmented = ModuleAst {
        interfaces,
        type_aliases,
        generic_class_uses,
        statements,
        span: Span::new(0, combined.len()),
        exports: module.exports.clone(),
    };
    Some((combined, augmented))
}

/// Whether `name` occurs in `source` as a whole identifier (comments and
/// strings included: a false positive only injects unused classes).
fn mentions_identifier(source: &str, name: &str) -> bool {
    let is_ident = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'$';
    let bytes = source.as_bytes();
    source.match_indices(name).any(|(at, _)| {
        let before = at.checked_sub(1).map(|index| bytes[index]);
        let after = bytes.get(at + name.len()).copied();
        !before.is_some_and(is_ident) && !after.is_some_and(is_ident)
    })
}

impl<'a> Parser<'a> {
    fn new(source: &'a str, mut start: usize, end: usize, arena: &'a Bump) -> Self {
        if start == 0 {
            if source.starts_with('\u{feff}') {
                start = 3;
            }
            if source[start..].starts_with("#!/") {
                start += source[start..].find('\n').unwrap_or(end - start);
            }
        }
        let mut tokens = BumpVec::new_in(arena);
        let mut diagnostics = Vec::new();
        let mut lexer = Kind::lexer(&source[start..end]);
        while let Some(kind) = lexer.next() {
            let span = Span::new(start + lexer.span().start, start + lexer.span().end);
            match kind {
                Ok(Kind::Comment) => {
                    if source[span.as_range()].contains('\n') {
                        tokens.push(Tok {
                            kind: Kind::Line,
                            span,
                        });
                    }
                }
                Ok(kind) => tokens.push(Tok { kind, span }),
                Err(_) if source[span.as_range()].starts_with("[[[") => diagnostics.push(Diagnostic::error(
                    "MX-L002",
                    "unterminated MX block; expected `]]]`",
                    span,
                )),
                Err(_) => diagnostics.push(Diagnostic::error(
                    "NAPALM-L001",
                    "invalid token or unterminated string/comment",
                    span,
                )),
            }
        }
        tokens.push(Tok {
            kind: Kind::Eof,
            span: Span::empty(end),
        });
        Self {
            interfaces: Vec::new(),
            type_aliases: Vec::new(),
            source,
            tokens,
            arena,
            token_splits: ScratchVec::new(),
            pos: 0,
            depth: 0,
            diagnostics,
            exports: Vec::new(),
            immutable: HashSet::default(),
            parameter_patterns: HashMap::default(),
            parameter_types: HashMap::default(),
            parameter_default_types: HashMap::default(),
            parameter_prefix_len: 0,
            constructor_properties: None,
            synthetic_span: source.len() + 1,
            generator: None,
            contracts: HashMap::default(),
            class_summaries: HashMap::default(),
            generic_classes: HashMap::default(),
            generic_class_uses: Vec::new(),
        }
    }

    /// Record every module-level interface and type alias without emitting
    /// AST or diagnostics; the ordinary statement pass reports any errors.
    fn prescan_contracts(&mut self) {
        let saved_pos = self.pos;
        let saved_diagnostics = self.diagnostics.len();
        let split_checkpoint = self.token_splits.len();
        let mut depth = 0usize;
        let mut index = 0usize;
        while index < self.tokens.len() {
            let token = self.tokens[index];
            if token.kind == Kind::Eof {
                break;
            }
            let text = &self.source[token.span.as_range()];
            if token.kind == Kind::Symbol {
                match text {
                    "{" | "(" | "[" => depth += 1,
                    "}" | ")" | "]" => depth = depth.saturating_sub(1),
                    _ => {}
                }
                index += 1;
                continue;
            }
            let keyword = token.kind == Kind::Word && matches!(text, "interface" | "type");
            let statement_start = index == 0 || {
                let previous = self.tokens[index - 1];
                let previous_text = &self.source[previous.span.as_range()];
                previous.kind == Kind::Line || matches!(previous_text, ";" | "}" | "export")
            };
            let named = self.tokens.get(index + 1).is_some_and(|next| next.kind == Kind::Word);
            if depth != 0 || !keyword || !statement_start || !named {
                index += 1;
                continue;
            }
            self.pos = index + 1;
            let parsed = if text == "interface" {
                self.interface_decl().map(|(decl, type_params)| {
                    (decl.name.value.to_string(), ContractInfo {
                        type_params: type_params.into_iter().map(|param| param.value.into_string()).collect(),
                        parents: decl.parents,
                        body: ContractBody::Fields(decl.fields),
                    })
                })
            } else if matches!(self.tokens.get(index + 2).map(|t| &self.source[t.span.as_range()]), Some("=" | "<")) {
                self.type_alias_decl().map(|decl| {
                    let body = match decl.annotation.kind {
                        TypeAnnotationKind::Object(fields) => ContractBody::Fields(fields),
                        _ => ContractBody::Alias(decl.annotation),
                    };
                    (decl.name.value.to_string(), ContractInfo {
                        type_params: decl.type_params.into_iter().map(|param| param.value.into_string()).collect(),
                        parents: Vec::new(),
                        body,
                    })
                })
            } else {
                Err(())
            };
            match parsed {
                Ok((name, info)) => {
                    self.contracts.entry(name).or_insert(info);
                    index = self.pos;
                }
                Err(()) => index += 1,
            }
        }
        self.restore_token_splits(split_checkpoint);
        self.diagnostics.truncate(saved_diagnostics);
        self.pos = saved_pos;
    }
    /// Generic interfaces and type aliases (`interface Box<T>`, `type Pair<A, B>`).
    ///
    /// Every concrete use such as `Box<number>` becomes an ordinary declaration
    /// named by its compact spelling (`Box<number>`) whose fields have the type
    /// arguments substituted, so the lowerer resolves and enforces it like any
    /// other contract. The bare generic name keeps working unconstrained: its
    /// parameters are `any`. Identifiers in type arguments that are neither
    /// known types nor contracts/classes (e.g. `Box<T>` inside another generic
    /// declaration or a generic function) are type parameters and become `any`.
    fn instantiate_generic_contracts(&mut self) {
        let generic: HashMap<String, ContractInfo> = self
            .contracts
            .iter()
            .filter(|(_, info)| !info.type_params.is_empty())
            .map(|(name, info)| (name.clone(), info.clone()))
            .collect();
        let generic_classes = self.generic_classes.clone();
        if generic.is_empty() && generic_classes.is_empty() {
            return;
        }
        let mut known_names: HashSet<String> = self.contracts.keys().cloned().collect();
        for window in self.tokens.windows(2) {
            if window[0].kind == Kind::Word && &self.source[window[0].span.as_range()] == "class"
                && window[1].kind == Kind::Word
            {
                known_names.insert(self.source[window[1].span.as_range()].to_owned());
            }
        }

        // Original (unsubstituted) bodies, captured before rewriting the raw declarations.
        let interface_templates: HashMap<String, (Vec<Ident>, Vec<InterfaceField>)> = self
            .interfaces
            .iter()
            .filter(|decl| generic.contains_key(decl.name.value.as_str()))
            .map(|decl| (decl.name.value.to_string(), (decl.parents.clone(), decl.fields.clone())))
            .collect();
        let alias_templates: HashMap<String, TypeAnnotation> = self
            .type_aliases
            .iter()
            .filter(|decl| generic.contains_key(decl.name.value.as_str()))
            .map(|decl| (decl.name.value.to_string(), decl.annotation.clone()))
            .collect();

        // Concrete uses anywhere in the module.
        let mut work: Vec<(String, Span)> = Vec::new();
        for index in 0..self.tokens.len().saturating_sub(1) {
            let token = self.tokens[index];
            let text = &self.source[token.span.as_range()];
            if token.kind != Kind::Word || !(generic.contains_key(text) || generic_classes.contains_key(text)) {
                continue;
            }
            let declaring = index > 0 && matches!(
                &self.source[self.tokens[index - 1].span.as_range()],
                "interface" | "type" | "class"
            );
            if declaring || !self.source[self.tokens[index + 1].span.as_range()].starts_with('<') {
                continue;
            }
            if let Some(end) = matching_angle(self.source, self.tokens[index + 1].span.start) {
                work.push((self.source[token.span.start..=end].to_owned(), token.span));
            }
        }

        let mut done = HashSet::<String>::default();
        while let Some((spelling, span)) = work.pop() {
            let Some(open) = spelling.find('<') else { continue };
            let base = spelling[..open].trim().to_owned();
            let params = match (generic.get(&base), generic_classes.get(&base)) {
                (Some(info), _) => &info.type_params,
                (None, Some(params)) => params,
                (None, None) => continue,
            };
            let inner = &spelling[open + 1..spelling.len().saturating_sub(1)];
            let args: Vec<String> = split_type_top_level(inner, ',')
                .into_iter()
                .map(|arg| erase_unknown_type_parameters(arg.trim(), &known_names))
                .collect();
            if args.len() != params.len() {
                self.diagnostics.push(Diagnostic::error(
                    "NAPALM-P001",
                    format!("`{base}` expects {} type argument(s)", params.len()),
                    span,
                ));
                continue;
            }
            let name = compact_type_spelling(&format!("{base}<{}>", args.join(",")));
            if !done.insert(name.clone()) {
                continue;
            }
            for arg in &args {
                queue_generic_uses(arg, span, &mut work);
            }
            if generic_classes.contains_key(&base) && !generic.contains_key(&base) {
                // Generic class: the lowerer derives the per-instance contract.
                self.generic_class_uses.push(GenericClassUse {
                    name: Spanned::new(name.into(), span),
                    class: base,
                    args: args.iter().map(|arg| classify_variable_type(arg, span)).collect(),
                });
                continue;
            }
            let Some(info) = generic.get(&base) else { continue };
            if let Some((parents, fields)) = interface_templates.get(&base) {
                let fields: Vec<InterfaceField> = fields
                    .iter()
                    .map(|field| InterfaceField {
                        annotation: self.substitute_type_parameters(&field.annotation, &info.type_params, &args, &mut work),
                        ..field.clone()
                    })
                    .collect();
                if !self.interfaces.iter().any(|decl| decl.name.value == name) {
                    self.interfaces.push(InterfaceDecl { name: Spanned::new(name.into(), span), parents: parents.clone(), fields });
                }
            } else if let Some(annotation) = alias_templates.get(&base) {
                let annotation = self.substitute_type_parameters(annotation, &info.type_params, &args, &mut work);
                if !self.type_aliases.iter().any(|decl| decl.name.value == name) {
                    self.type_aliases.push(TypeAliasDecl { name: Spanned::new(name.into(), span), type_params: Vec::new(), annotation });
                }
            }
        }

        // The bare generic declaration is the unconstrained form: parameters are `any`.
        let mut ignored = Vec::new();
        for index in 0..self.interfaces.len() {
            let Some(info) = generic.get(self.interfaces[index].name.value.as_str()) else { continue };
            let any = vec!["any".to_owned(); info.type_params.len()];
            let fields: Vec<InterfaceField> = self.interfaces[index]
                .fields
                .clone()
                .into_iter()
                .map(|field| InterfaceField {
                    annotation: self.substitute_type_parameters(&field.annotation, &info.type_params, &any, &mut ignored),
                    ..field
                })
                .collect();
            self.interfaces[index].fields = fields;
        }
        for index in 0..self.type_aliases.len() {
            let Some(info) = generic.get(self.type_aliases[index].name.value.as_str()) else { continue };
            let any = vec!["any".to_owned(); info.type_params.len()];
            let annotation = self.type_aliases[index].annotation.clone();
            self.type_aliases[index].annotation =
                self.substitute_type_parameters(&annotation, &info.type_params, &any, &mut ignored);
        }
    }

    /// Replace whole-word type parameters in an annotation's source spelling and
    /// re-classify it. Generic uses produced by the substitution are queued.
    fn substitute_type_parameters(
        &self,
        annotation: &TypeAnnotation,
        params: &[String],
        args: &[String],
        work: &mut Vec<(String, Span)>,
    ) -> TypeAnnotation {
        let Some(text) = self.source.get(annotation.span.as_range()) else {
            return annotation.clone();
        };
        let mut out = String::with_capacity(text.len());
        let mut word = String::new();
        let flush = |word: &mut String, out: &mut String| {
            match params.iter().position(|param| param == word) {
                Some(index) if args[index].contains('|') => {
                    out.push('(');
                    out.push_str(&args[index]);
                    out.push(')');
                }
                Some(index) => out.push_str(&args[index]),
                None => out.push_str(word),
            }
            word.clear();
        };
        for ch in text.chars() {
            if ch == '_' || ch == '$' || ch.is_ascii_alphanumeric() {
                word.push(ch);
            } else {
                flush(&mut word, &mut out);
                out.push(ch);
            }
        }
        flush(&mut word, &mut out);
        // Queue nested generic uses (`next: Box<T>` becomes `Box<number>`).
        queue_generic_uses(&out, annotation.span, work);
        classify_variable_type(&out, annotation.span)
    }

    fn peek(&self) -> Tok {
        self.tokens[self.pos]
    }
    fn text(&self) -> &'a str {
        &self.source[self.peek().span.as_range()]
    }
    fn at(&self, s: &str) -> bool {
        self.text() == s
    }
    fn bump(&mut self) -> Tok {
        let t = self.peek();
        if t.kind != Kind::Eof {
            self.pos += 1;
        }
        t
    }
    fn eat(&mut self, s: &str) -> bool {
        if self.at(s) {
            self.bump();
            true
        } else {
            false
        }
    }
    fn lines(&mut self) {
        while self.peek().kind == Kind::Line {
            self.bump();
        }
    }
    fn separators(&mut self) {
        while self.peek().kind == Kind::Line || self.at(";") {
            self.bump();
        }
    }
    fn error<T>(&mut self, message: impl Into<String>) -> Result<T> {
        self.diagnostics
            .push(Diagnostic::error("NAPALM-P001", message, self.peek().span));
        Err(())
    }
    fn expect(&mut self, text: &str) -> Result<Tok> {
        if self.at(text) {
            Ok(self.bump())
        } else {
            self.error(format!("expected `{text}`, found `{}`", self.text()))
        }
    }
    fn ident(&mut self) -> Result<Ident> {
        if self.peek().kind != Kind::Word {
            return self.error("expected an identifier");
        }
        let t = self.bump();
        Ok(Spanned::new(
            self.source[t.span.as_range()].into(),
            t.span,
        ))
    }
    fn end(&self, start: usize) -> Span {
        Span::new(start, self.tokens[self.pos.saturating_sub(1)].span.end)
    }
    fn boundary(&mut self) -> Result<()> {
        if self.eat(";")
            || self.peek().kind == Kind::Line
            || self.at("}")
            || self.peek().kind == Kind::Eof
        {
            Ok(())
        } else {
            self.error("expected `;` or a line break after statement")
        }
    }
    fn statements(&mut self, close: Option<&str>) -> Vec<Stmt> {
        let mut out = Vec::new();
        self.separators();
        while self.peek().kind != Kind::Eof && !close.is_some_and(|c| self.at(c)) {
            let before = self.pos;
            match self.declaration(close.is_none()) {
                Ok(statements) => out.extend(statements),
                Err(()) => {
                    while self.peek().kind != Kind::Eof
                        && self.peek().kind != Kind::Line
                        && !self.at(";")
                        && !self.at("}")
                    {
                        self.bump();
                    }
                }
            }
            if before == self.pos {
                self.bump();
            }
            self.separators();
        }
        out
    }
    fn declaration(&mut self, module: bool) -> Result<Vec<Stmt>> {
        self.lines();
        let start = self.peek().span.start;
        if self.at("@") {
            return self.decorated_declaration(module);
        }
        let exported = self.eat("export");
        if exported && !module {
            return self.error("exports are only allowed at module scope");
        }

        // Type-only exports disappear completely. They are accepted so ordinary
        // TypeScript declaration files and mixed source modules need no rewriting.
        if exported && self.eat("type") {
            if self.eat("{") {
                self.lines();
                while !self.at("}") {
                    self.ident()?;
                    if self.eat("as") {
                        self.ident()?;
                    }
                    self.lines();
                    if !self.eat(",") {
                        break;
                    }
                    self.lines();
                }
                self.expect("}")?;
                if self.eat("from") {
                    self.lines();
                    let module = self.string_expr()?;
                    if !matches!(module.kind, ExprKind::String(_)) {
                        return self.error("module specifiers cannot interpolate expressions");
                    }
                }
                self.boundary()?;
                return Ok(Vec::new());
            }
            let decl = self.type_alias_decl()?;
            self.boundary()?;
            if self.interfaces.iter().any(|i| i.name.value == decl.name.value)
                || self.type_aliases.iter().any(|alias| alias.name.value == decl.name.value)
            {
                return self.error("duplicate interface/type declaration");
            }
            self.type_aliases.push(decl);
            return Ok(Vec::new());
        }

        if exported && self.eat("{") {
            let export_start = self.exports.len();
            self.lines();
            while !self.at("}") {
                let type_only = self.eat("type");
                let local = self.ident()?;
                let public = if self.eat("as") {
                    self.ident()?
                } else {
                    local.clone()
                };
                if !type_only {
                    self.exports.push((local, public));
                }
                self.lines();
                if !self.eat(",") {
                    break;
                }
                self.lines();
            }
            self.expect("}")?;
            if self.eat("from") {
                let mut import = self.import()?;
                for (local, _) in &mut self.exports[export_start..] {
                    let imported = local.clone();
                    local.value = compact_str::format_compact!("<reexport:{}>", local.span.start);
                    self.immutable.insert(local.span);
                    import.bindings.push(ImportBinding {
                        imported,
                        local: local.clone(),
                        span: local.span,
                    });
                }
                self.boundary()?;
                return Ok(if import.bindings.is_empty() {
                    Vec::new()
                } else {
                    vec![Stmt {
                        kind: StmtKind::Import(import),
                        span: self.end(start),
                    }]
                });
            }
            self.boundary()?;
            return Ok(Vec::new());
        }

        let default_export = exported && self.eat("default");
        if self.at("@") {
            return self.error("place decorators before `export`");
        }
        if default_export
            && !self.at("class")
            && !self.at("abstract")
            && !self.at("interface")
            && !self.at("enum")
            && !self.at("function")
            && !(self.at("async") && matches!(self.next_text(), "function" | "concurrent"))
            && !(self.at("concurrent") && matches!(self.next_text(), "function" | "async"))
        {
            let name = Spanned::new("<default>".into(), self.peek().span);
            let initializer = self.expr(0)?;
            self.boundary()?;
            self.exports
                .push((name.clone(), Spanned::new("default".into(), name.span)));
            return Ok(vec![Stmt {
                kind: StmtKind::Variable {
                    shared: false,
                    name,
                    annotation: None,
                    initializer: Some(initializer),
                },
                span: self.end(start),
            }]);
        }

        if self.eat("type") {
            if !module {
                return self.error("type aliases must be declared at module scope");
            }
            let decl = self.type_alias_decl()?;
            self.boundary()?;
            if self.interfaces.iter().any(|i| i.name.value == decl.name.value)
                || self.type_aliases.iter().any(|alias| alias.name.value == decl.name.value)
            {
                return self.error("duplicate interface/type declaration");
            }
            self.type_aliases.push(decl);
            return Ok(Vec::new());
        }
        if self.eat("interface") {
            if !module { return self.error("interfaces must be declared at module scope"); }
            let (decl, _) = self.interface_decl()?;
            if self.interfaces.iter().any(|i| i.name.value == decl.name.value)
                || self.type_aliases.iter().any(|alias| alias.name.value == decl.name.value)
            {
                return self.error("duplicate interface/type declaration");
            }
            self.interfaces.push(decl);
            return Ok(Vec::new());
        }

        if self.eat("import") {
            if !module || exported {
                return self.error("imports are only allowed at module scope");
            }
            let type_only = self.eat("type");
            self.lines();
            let side_effect_only = self.peek().kind == Kind::String;
            let import = self.import()?;
            self.boundary()?;
            return Ok(if type_only || (!side_effect_only && import.bindings.is_empty()) {
                Vec::new()
            } else {
                vec![Stmt {
                    kind: StmtKind::Import(import),
                    span: self.end(start),
                }]
            });
        }

        // `declare` is purely a surface/type-system construct in Napalm. We parse
        // enough of the declaration to retain useful diagnostics, then erase it.
        if self.eat("declare") {
            if self.eat("function") {
                self.ident()?;
                self.type_parameters()?;
                self.params()?;
                self.annotation()?;
                self.boundary()?;
                return Ok(Vec::new());
            }
            if self.at("let") || self.at("const") || self.at("var") {
                self.bump();
                loop {
                    self.ident()?;
                    self.eat("!");
                    self.annotation()?;
                    if self.eat("=") {
                        self.expr(0)?;
                    }
                    if !self.eat(",") {
                        break;
                    }
                }
                self.boundary()?;
                return Ok(Vec::new());
            }
            if self.eat("class") {
                self.ident()?;
                self.type_parameters()?;
                if self.eat("extends") {
                    self.ty()?;
                }
                if self.eat("implements") {
                    loop {
                        self.ty()?;
                        if !self.eat(",") {
                            break;
                        }
                    }
                }
                self.lines();
                self.skip_balanced("{", "}")?;
                return Ok(Vec::new());
            }
            if self.eat("namespace") || self.eat("module") {
                if self.peek().kind == Kind::String {
                    self.bump();
                } else {
                    self.ident()?;
                }
                self.lines();
                self.skip_balanced("{", "}")?;
                return Ok(Vec::new());
            }
            return self.error("unsupported `declare` declaration");
        }

        if self.at("namespace") {
            return self.error(format!(
                "`{}` is recognized TypeScript syntax but is not lowered yet",
                self.text()
            ));
        }

        let mut out = if self.eat("enum") {
            self.enum_declaration(start)?
        } else if self.at("let") || self.at("const") || self.at("var") {
            let immutable = self.eat("const");
            if !immutable {
                self.bump();
            }
            let declarations = self.variables(immutable)?;
            self.boundary()?;
            declarations
        } else if self.at("function")
            || (self.at("async") && matches!(self.next_text(), "function" | "concurrent"))
            || (self.at("concurrent") && matches!(self.next_text(), "function" | "async"))
        {
            let mut async_ = false;
            let mut concurrent_ = false;
            loop {
                if !async_ && self.eat("async") {
                    async_ = true;
                } else if !concurrent_ && self.eat("concurrent") {
                    concurrent_ = true;
                } else {
                    break;
                }
            }
            if async_ && concurrent_ {
                return self.error("a `concurrent` function is already asynchronous at its call boundary; use `launch` + `await` instead of `async concurrent`");
            }
            self.expect("function")?;
            let generator = self.eat("*");
            if generator && (async_ || concurrent_) {
                return self.error("async and concurrent generators are not supported");
            }
            let name = if default_export && self.at("(") {
                Spanned::new("<default>".into(), self.peek().span)
            } else {
                self.ident()?
            };
            self.type_parameters()?;
            let params = self.params()?;
            let return_type = self.variable_annotation()?;
            // TypeScript overload signatures have no runtime body. Keep the final
            // implementation only; the overloads are erased like other types.
            if !self.at("{") {
                self.boundary()?;
                return Ok(Vec::new());
            }
            let body = if generator {
                self.generator_body(params, return_type, start)?
            } else {
                self.function_body(params, return_type, start)?
            };
            let initializer = Expr::new(
                if concurrent_ {
                    ExprKind::ConcurrentClosure(body)
                } else if async_ {
                    ExprKind::AsyncClosure(body)
                } else {
                    ExprKind::Closure(body)
                },
                self.end(start),
            );
            vec![Stmt {
                kind: StmtKind::Variable {
                    shared: false,
                    name,
                    annotation: None,
                    initializer: Some(initializer),
                },
                span: self.end(start),
            }]
        } else {
            let abstract_class = self.eat("abstract");
            let foreign = self.eat("foreign");
            if self.eat("class") {
                self.class(start, foreign, abstract_class, default_export)?
            } else if foreign {
                return self.error("expected `class` after `foreign`");
            } else if abstract_class {
                return self.error("expected `class` after `abstract`");
            } else {
                if exported {
                    return self.error("expected an exported declaration");
                }
                vec![self.statement()?]
            }
        };
        if exported {
            for s in &out {
                let name = match &s.kind {
                    StmtKind::Variable { name, .. } => Some(name),
                    StmtKind::Class(c) => Some(&c.name),
                    _ => None,
                };
                if let Some(name) = name {
                    if name.value.starts_with("<destructure:") || name.value.starts_with("<pattern")
                        || name.value.starts_with("<decorator:")
                    {
                        continue;
                    }
                    self.exports.push((
                        name.clone(),
                        if default_export {
                            Spanned::new("default".into(), name.span)
                        } else {
                            name.clone()
                        },
                    ));
                }
            }
        }
        Ok(std::mem::take(&mut out))
    }

    fn decorated_declaration(&mut self, module: bool) -> Result<Vec<Stmt>> {
        let start = self.peek().span.start;
        let decorators = self.decorators()?;
        let declaration_start = self.pos;
        if self.eat("export") {
            self.eat("default");
        }
        self.eat("abstract");
        self.eat("foreign");
        self.eat("async");
        self.eat("concurrent");
        let supported = self.at("class") || self.at("function");
        self.pos = declaration_start;
        if !supported {
            return self.error("decorators are only supported on function and class declarations");
        }
        let declaration = self.declaration(module)?;
        let declared = declaration.iter().find(|stmt| matches!(stmt.kind, StmtKind::Class(_)))
            .or_else(|| declaration.iter().find(|stmt| matches!(&stmt.kind,
                StmtKind::Variable { initializer: Some(Expr {
                    kind: ExprKind::Closure(_) | ExprKind::AsyncClosure(_) | ExprKind::ConcurrentClosure(_), ..
                }), .. })));
        let Some(first) = declared else {
            return self.error("a decorated declaration must have a runtime body");
        };
        let (name, kind) = match &first.kind {
            StmtKind::Class(class) => (class.name.clone(), "class"),
            StmtKind::Variable { name, .. } => (name.clone(), "function"),
            _ => return self.error("expected a function or class declaration"),
        };
        let span = self.end(start);
        let mut ast = DecoratorAst { next_span: &mut self.synthetic_span, anchor: span };
        let initializers = ast.ident("initializers");
        let current = ast.ident("value");
        let mut out = vec![ast.variable(&initializers, Expr::new(ExprKind::List(Vec::new()), span))];
        let mut saved = Vec::new();
        for decorator in decorators {
            let binding = ast.ident("decorator");
            out.push(ast.variable(&binding, decorator));
            saved.push(binding);
        }
        out.extend(declaration);
        out.push(ast.variable(&current, ast.read(&name)));
        for decorator in saved.into_iter().rev() {
            let application = ast.application(ast.read(&decorator), ast.read(&current),
                ast.read(&initializers), &name.value, kind, None);
            out.push(ast.assign(&current, application));
        }
        out.push(ast.assign(&name, ast.read(&current)));
        out.push(ast.run_initializers(ast.read(&initializers), None));
        Ok(out)
    }

    fn decorators(&mut self) -> Result<Vec<Expr>> {
        let mut decorators = Vec::new();
        while self.eat("@") {
            let start = self.tokens[self.pos - 1].span.start;
            self.lines();
            // Only member/call expressions belong to the decorator grammar.
            let mut decorator = Expr::new(ExprKind::Name(self.ident()?), self.end(start));
            loop {
                if self.eat(".") {
                    let name = self.ident()?;
                    decorator = Expr::new(ExprKind::Invoke(InvokeExpr {
                        receiver: Some(Box::new(decorator)),
                        name,
                        args: Vec::new(),
                        syntax: InvokeSyntax::Getter,
                    }), self.end(start));
                } else if self.at("(") {
                    let args = self.args()?;
                    decorator = self.append_chain_call(decorator, args, false, self.end(start));
                } else {
                    break;
                }
            }
            decorators.push(decorator);
            self.lines();
        }
        Ok(decorators)
    }
    fn next_text(&self) -> &'a str {
        self.nth_text(1)
    }

    fn nth_text(&self, offset: usize) -> &'a str {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &self.source[t.span.as_range()])
            .unwrap_or("")
    }

    /// Parse and erase a TypeScript type-argument list. This is intentionally
    /// speculative at expression sites because `<` is also a runtime operator.
    fn type_arguments(&mut self) -> Result<()> {
        self.expect("<")?;
        self.lines();
        if self.at(">") {
            return self.error("a type-argument list cannot be empty");
        }
        loop {
            self.ty()?;
            self.lines();
            if !self.eat(",") {
                break;
            }
            self.lines();
        }
        self.type_close()
    }

    /// If the tokens at the current position form `<T, ...>` immediately followed
    /// by a call, consume them. Roll back completely on failure so `a < b > (c)`
    /// can still be parsed as ordinary operators when it is not a type-argument
    /// list according to our TypeScript-style lookahead.
    fn try_call_type_arguments(&mut self) -> bool {
        if !self.at("<") {
            return false;
        }
        let saved_pos = self.pos;
        let saved_splits = self.token_splits.len();
        let saved_diagnostics = self.diagnostics.len();
        let saved_depth = self.depth;
        if self.type_arguments().is_ok() {
            let after = self.pos;
            self.lines();
            let is_call = self.at("(");
            if is_call {
                return true;
            }
            self.pos = after;
        }
        self.pos = saved_pos;
        self.restore_token_splits(saved_splits);
        self.diagnostics.truncate(saved_diagnostics);
        self.depth = saved_depth;
        false
    }

    fn skip_balanced(&mut self, open: &str, close: &str) -> Result<()> {
        self.expect(open)?;
        let mut depth = 1usize;
        while self.peek().kind != Kind::Eof {
            if self.at(open) {
                depth += 1;
            } else if self.at(close) {
                depth -= 1;
                self.bump();
                if depth == 0 {
                    return Ok(());
                }
                continue;
            }
            self.bump();
        }
        self.error(format!("unterminated `{open}` ... `{close}` block"))
    }
    fn enum_declaration(&mut self, start: usize) -> Result<Vec<Stmt>> {
        let name = self.ident()?;
        self.immutable.insert(name.span);
        self.lines();
        self.expect("{")?;
        self.lines();

        let mut out = Vec::new();
        let empty_map = Expr::new(ExprKind::Map(Vec::new()), name.span);
        out.push(Stmt {
            kind: StmtKind::Variable {
                    shared: false,
                name: name.clone(),
                annotation: None,
                initializer: Some(empty_map),
            },
            span: Span::new(start, name.span.end),
        });

        let mut previous_name: Option<(String, Span)> = None;
        let mut previous_kind: Option<EnumMemberValueKind> = None;
        let mut member_kinds: HashMap<String, EnumMemberValueKind> = HashMap::default();
        let mut member_names: HashSet<String> = HashSet::default();

        while !self.at("}") {
            let (member_name, member_span) = if self.peek().kind == Kind::Word {
                let ident = self.ident()?;
                (ident.value.into_string(), ident.span)
            } else if self.peek().kind == Kind::String {
                let expr = self.string_expr()?;
                let ExprKind::String(bytes) = expr.kind else {
                    return self.error("enum member names cannot be interpolated");
                };
                let member_name = String::from_utf8(bytes).map_err(|_| {
                    self.diagnostics.push(Diagnostic::error(
                        "NAPALM-P001",
                        "enum member names must be valid UTF-8",
                        expr.span,
                    ));
                })?;
                (member_name, expr.span)
            } else {
                return self.error("expected enum member name");
            };

            if !member_names.insert(member_name.clone()) {
                return self.error(format!("duplicate enum member '{member_name}'"));
            }

            self.lines();
            let (mut value, value_kind) = if self.eat("=") {
                self.lines();
                let mut value = self.expr(0)?;
                let kind = enum_initializer_kind(&value, &member_kinds);
                rewrite_enum_member_references(&mut value, &name, &member_names, &member_name);
                (value, kind)
            } else if let Some((previous, previous_span)) = &previous_name {
                match previous_kind {
                    Some(EnumMemberValueKind::NumericConstant) => {
                        let previous_value = enum_member_read(&name, previous, *previous_span);
                        let one = Expr::new(ExprKind::Number(1.0), member_span);
                        (
                            Expr::new(
                                ExprKind::Binary {
                                    left: Box::new(previous_value),
                                    operator: BinaryOp::Add,
                                    right: Box::new(one),
                                },
                                member_span,
                            ),
                            EnumMemberValueKind::NumericConstant,
                        )
                    }
                    Some(EnumMemberValueKind::String | EnumMemberValueKind::ComputedNumeric) => {
                        return self.error(format!(
                            "enum member '{member_name}' needs an initializer after a non-constant numeric member"
                        ));
                    }
                    None => unreachable!(),
                }
            } else {
                (
                    Expr::new(ExprKind::Number(0.0), member_span),
                    EnumMemberValueKind::NumericConstant,
                )
            };

            // Rewrite references once more after auto-generation. This is a no-op
            // for generated values, but keeps the path uniform for future forms.
            rewrite_enum_member_references(&mut value, &name, &member_names, &member_name);

            let forward_target = enum_member_target(&name, &member_name, member_span);
            let forward = Expr::new(
                ExprKind::Assign {
                    target: Box::new(forward_target),
                    value: Box::new(value),
                },
                member_span,
            );
            out.push(Stmt {
                kind: StmtKind::Expression(forward),
                span: member_span,
            });

            if value_kind != EnumMemberValueKind::String {
                let reverse_key = enum_member_read(&name, &member_name, member_span);
                let reverse_target = enum_dynamic_target(&name, reverse_key, member_span);
                let reverse_value = Expr::new(
                    ExprKind::String(member_name.as_bytes().to_vec()),
                    member_span,
                );
                let reverse = Expr::new(
                    ExprKind::Assign {
                        target: Box::new(reverse_target),
                        value: Box::new(reverse_value),
                    },
                    member_span,
                );
                out.push(Stmt {
                    kind: StmtKind::Expression(reverse),
                    span: member_span,
                });
            }

            member_kinds.insert(member_name.clone(), value_kind);
            previous_name = Some((member_name, member_span));
            previous_kind = Some(value_kind);

            self.lines();
            if self.eat(",") {
                self.lines();
                if self.at("}") {
                    break;
                }
            } else if !self.at("}") {
                return self.error("expected `,` or `}` after enum member");
            }
        }

        self.expect("}")?;
        self.eat(";");
        let end = self.tokens.get(self.pos.saturating_sub(1)).map_or(name.span.end, |token| token.span.end);
        if let Some(first) = out.first_mut() {
            first.span = Span::new(start, end);
        }
        Ok(out)
    }

    fn variables(&mut self, immutable: bool) -> Result<Vec<Stmt>> {
        let shared = self.eat("shared");
        let mut out = Vec::new();
        loop {
            self.lines();
            let pattern = self.binding_pattern()?;
            let mut annotation = self.variable_annotation()?;
            let mut initializer = if self.eat("=") {
                self.lines();
                Some(self.expr(0)?)
            } else {
                None
            };
            if shared {
                if let Some(annotation) = annotation.as_mut() { promote_shared_annotation(annotation); }
                if let Some(initializer) = initializer.as_mut() { promote_shared_initializer(initializer); }
            }

            if pattern.is_ident() {
                let BindingPattern::Ident(name) = pattern else { unreachable!() };
                if immutable {
                    self.immutable.insert(name.span);
                }
                if initializer.is_none() {
                    return self.error(if immutable {
                        "a const declaration needs an initializer"
                    } else {
                        "a variable declaration needs an initializer; only class properties may start uninitialized"
                    });
                }
                out.push(Stmt {
                    span: self.end(name.span.start),
                    kind: StmtKind::Variable { shared, name, annotation, initializer },
                });
            } else {
                if shared { return self.error("shared requires a named Map/Set variable; destructuring cannot be shared"); }
                let Some(initializer) = initializer else {
                    return self.error("a destructuring declaration needs an initializer");
                };
                let span = pattern.span();
                let temporary = Spanned::new(compact_str::format_compact!("<destructure:{}>", span.start), span);
                let source = Expr::new(ExprKind::Name(temporary.clone()), span);

                // Evaluate the RHS exactly once. The synthetic binding is not
                // source-addressable and cannot collide with source identifiers.
                out.push(Stmt {
                    span: span.join(initializer.span),
                    kind: StmtKind::Variable {
                        shared,
                        name: temporary,
                        annotation,
                        initializer: Some(initializer),
                    },
                });
                self.expand_binding_pattern(pattern, source, immutable, &mut out)?;
            }

            if !self.eat(",") {
                break;
            }
            self.lines();
        }
        Ok(out)
    }

    fn binding_element(&mut self) -> Result<BindingPattern> {
        let pattern = self.binding_pattern()?;
        self.binding_default(pattern)
    }

    fn binding_default(&mut self, pattern: BindingPattern) -> Result<BindingPattern> {
        if self.eat("=") {
            self.lines();
            Ok(BindingPattern::Default { pattern: boxed(pattern), value: self.expr(1)? })
        } else { Ok(pattern) }
    }

    fn binding_pattern(&mut self) -> Result<BindingPattern> {
        if self.depth >= MAX_PARSE_DEPTH { return self.error("binding pattern is nested too deeply"); }
        self.depth += 1;
        let result = self.binding_pattern_inner();
        self.depth -= 1;
        result
    }

    fn binding_pattern_inner(&mut self) -> Result<BindingPattern> {
        let start = self.peek().span.start;
        if self.eat("[") {
            self.lines();
            let mut items = ScratchVec::new();
            let mut rest = None;
            while !self.at("]") {
                if self.eat(",") { items.push(None); self.lines(); continue; }
                if self.eat("...") {
                    self.lines();
                    rest = Some(boxed(self.binding_pattern()?));
                    self.lines();
                    if !self.at("]") { return self.error("rest element must be last, without a default or trailing comma"); }
                    break;
                }
                items.push(Some(self.binding_element()?));
                self.lines();
                if !self.eat(",") { break; }
                self.lines();
            }
            self.expect("]")?;
            return Ok(BindingPattern::Array { items, rest, span: self.end(start) });
        }
        if self.eat("{") {
            self.lines();
            let mut items = ScratchVec::new();
            let mut rest = None;
            while !self.at("}") {
                if self.eat("...") {
                    self.lines();
                    rest = Some(boxed(BindingPattern::Ident(self.ident()?)));
                    self.lines();
                    if !self.at("}") { return self.error("rest property must be last, without a default or trailing comma"); }
                    break;
                }
                let (key, shorthand) = if self.eat("[") {
                    self.lines();
                    let key = self.expr(0)?;
                    self.lines();
                    self.expect("]")?;
                    (key, None)
                } else if self.peek().kind == Kind::Word {
                    let name = self.ident()?;
                    (Expr::new(ExprKind::String(name.value.as_bytes().to_vec()), name.span), Some(name))
                } else if self.peek().kind == Kind::String {
                    let key = self.string_expr()?;
                    if !matches!(key.kind, ExprKind::String(_)) { return self.error("destructuring keys cannot interpolate"); }
                    (key, None)
                } else if self.peek().kind == Kind::Number {
                    (self.prefix()?, None)
                } else { return self.error("expected a property name in object destructuring"); };
                self.lines();
                let pattern = if self.eat(":") {
                    self.lines();
                    self.binding_element()?
                } else if let Some(name) = shorthand {
                    self.binding_default(BindingPattern::Ident(name))?
                } else { return self.error("destructuring property requires `:` and a binding"); };
                items.push((key, pattern));
                self.lines();
                if !self.eat(",") { break; }
                self.lines();
            }
            self.expect("}")?;
            return Ok(BindingPattern::Object { items, rest, span: self.end(start) });
        }
        Ok(BindingPattern::Ident(self.ident()?))
    }

    fn pattern_temporary(&mut self, tag: &str, span: Span, value: Expr, out: &mut Vec<Stmt>) -> Expr {
        let name = Spanned::new(compact_str::format_compact!("<{tag}:{}>", span.start), Span::empty(span.start));
        out.push(Stmt { span, kind: StmtKind::Variable { shared: false, name: name.clone(), annotation: None, initializer: Some(value) } });
        Expr::new(ExprKind::Name(name), span)
    }

    fn expand_binding_pattern(&mut self, pattern: BindingPattern, source: Expr, immutable: bool, out: &mut Vec<Stmt>) -> Result<()> {
        match pattern {
            BindingPattern::Ident(name) => {
                if immutable { self.immutable.insert(name.span); }
                out.push(Stmt { span: name.span.join(source.span), kind: StmtKind::Variable { shared: false, name, annotation: None, initializer: Some(source) } });
            }
            BindingPattern::Default { pattern, value } => {
                let span = source.span.join(value.span);
                let default = Expr::new(ExprKind::Logical { left: Box::new(source), operator: LogicalOp::Nullish, right: Box::new(value) }, span);
                self.expand_binding_pattern(*pattern, default, immutable, out)?;
            }
            BindingPattern::Array { items, rest, span } => {
                let checked = Expr::new(ExprKind::DestructureCheck { source: Box::new(source), is_array: true }, span);
                let source = self.pattern_temporary("pattern", span, checked, out);
                let count = items.len();
                for (index, item) in items.into_iter().enumerate() {
                    if let Some(item) = item {
                        let access = Expr::new(ExprKind::DestructureGet { source: Box::new(source.clone()), key: Box::new(Expr::new(ExprKind::Number(index as f64), span)) }, span);
                        self.expand_binding_pattern(item, access, immutable, out)?;
                    }
                }
                if let Some(rest) = rest {
                    let value = Expr::new(ExprKind::DestructureRest { source: Box::new(source), key: Box::new(Expr::new(ExprKind::Number(count as f64), span)) }, span);
                    self.expand_binding_pattern(*rest, value, immutable, out)?;
                }
            }
            BindingPattern::Object { items, rest, span } => {
                let checked = Expr::new(ExprKind::DestructureCheck { source: Box::new(source), is_array: false }, span);
                let source = self.pattern_temporary("pattern", span, checked, out);
                let mut excluded = Vec::new();
                for (key, item) in items {
                    let key = self.pattern_temporary("pattern-key", key.span, key, out);
                    excluded.push(key.clone());
                    let access = Expr::new(ExprKind::DestructureGet { source: Box::new(source.clone()), key: Box::new(key) }, span);
                    self.expand_binding_pattern(item, access, immutable, out)?;
                }
                if let Some(rest) = rest {
                    let value = Expr::new(ExprKind::DestructureRest { source: Box::new(source), key: Box::new(Expr::new(ExprKind::List(excluded), span)) }, span);
                    self.expand_binding_pattern(*rest, value, immutable, out)?;
                }
            }
        }
        Ok(())
    }

    fn import(&mut self) -> Result<ImportDecl> {
        self.lines();
        let mut bindings = Vec::new();
        let default = self.peek().kind == Kind::Word;
        if default {
            let local = self.ident()?;
            self.immutable.insert(local.span);
            bindings.push(ImportBinding {
                imported: Spanned::new("default".into(), local.span),
                span: local.span,
                local,
            });
            if self.eat(",") {
                self.lines();
            }
        }
        if self.eat("{") {
            self.lines();
            while !self.at("}") {
                let type_only = self.eat("type");
                let imported = self.ident()?;
                let local = if self.eat("as") {
                    self.ident()?
                } else {
                    imported.clone()
                };
                if !type_only {
                    self.immutable.insert(local.span);
                    bindings.push(ImportBinding {
                        span: imported.span.join(local.span),
                        imported,
                        local,
                    });
                }
                self.lines();
                if !self.eat(",") {
                    break;
                }
                self.lines();
            }
            self.expect("}")?;
            self.lines();
            self.expect("from")?;
            self.lines();
        } else if default {
            self.expect("from")?;
            self.lines();
        }
        if self.peek().kind != Kind::String || self.at("`") {
            return self.error("expected a quoted module specifier");
        }
        let value = self.string_expr()?;
        let ExprKind::String(module) = value.kind else {
            return self.error("module specifiers cannot interpolate expressions");
        };
        Ok(ImportDecl { module, bindings })
    }
    fn block(&mut self) -> Result<Stmt> {
        let start = self.expect("{")?.span.start;
        if self.depth >= MAX_PARSE_DEPTH {
            return self.error("syntax is nested too deeply");
        }
        self.depth += 1;
        let statements = self.statements(Some("}"));
        self.depth -= 1;
        self.expect("}")?;
        Ok(Stmt {
            kind: StmtKind::Block(statements),
            span: self.end(start),
        })
    }
    /// `listen address { route method [paths] (req) => ...; }` is an ordinary
    /// http.listen(address, routes) call after parsing, preserving closure scopes.
    fn listen_expression(&mut self) -> Result<Expr> {
        let start = self.peek().span.start;
        self.expect("listen")?;
        let address = self.expr(0)?;
        self.lines();
        self.expect("{")?;
        self.lines();
        let mut routes = Vec::new();
        while !self.at("}") && self.peek().kind != Kind::Eof {
            self.expect("route")?;
            // Parse the method as a primary; a following [paths] is not an index.
            let method = self.prefix()?;
            self.lines();
            self.expect("[")?;
            self.lines();
            let mut paths = Vec::new();
            while !self.at("]") {
                paths.push(self.expr(1)?);
                self.lines();
                if !self.eat(",") { break; }
                self.lines();
            }
            self.expect("]")?;
            if paths.is_empty() { return self.error("route requires at least one path"); }
            self.lines();
            let handler = self.expr(1)?;
            let span = self.end(start);
            routes.push(Expr::new(ExprKind::List(vec![method, Expr::new(ExprKind::List(paths), span), handler]), span));
            self.boundary()?;
            self.lines();
        }
        self.expect("}")?;
        let span = self.end(start);
        let http = Expr::new(ExprKind::Name(Spanned::new("http".into(), span)), span);
        Ok(invoke(http, "listen", vec![address, Expr::new(ExprKind::List(routes), span)], span))
    }

    fn listen_ahead(&self) -> bool {
        self.at("listen") && self.tokens.get(self.pos + 1)
            .is_some_and(|token| matches!(token.kind, Kind::String | Kind::Word))
    }

    fn statement(&mut self) -> Result<Stmt> {
        if self.depth >= MAX_PARSE_DEPTH {
            return self.error("statement is nested too deeply");
        }
        self.depth += 1;
        let result = self.statement_inner();
        self.depth -= 1;
        result
    }
    fn statement_inner(&mut self) -> Result<Stmt> {
        self.lines();
        let start = self.peek().span.start;
        if self.listen_ahead() {
            let value = self.listen_expression()?;
            self.eat(";");
            return Ok(Stmt { span: value.span, kind: StmtKind::Expression(value) });
        }
        if self.at("{") {
            return self.block();
        }
        if self.at("switch") {
            return self.error("`switch` is recognized JavaScript/TypeScript syntax but is not lowered yet");
        }
        let kind = if self.at("if") || self.at("unless") {
            // `unless (c)` is sugar for `if (!(c))`, including its `else` branch.
            let negate = self.eat("unless");
            if !negate {
                self.bump();
            }
            let condition = self.condition()?;
            let condition = if negate { negated(condition) } else { condition };
            let then_branch = Box::new(self.statement()?);
            self.lines();
            let else_branch = if self.eat("else") {
                Some(Box::new(self.statement()?))
            } else {
                None
            };
            StmtKind::If {
                condition,
                then_branch,
                else_branch,
            }
        } else if self.at("while") || self.at("until") {
            // `until (c)` is sugar for `while (!(c))`.
            let negate = self.eat("until");
            if !negate {
                self.bump();
            }
            let condition = self.condition()?;
            let condition = if negate { negated(condition) } else { condition };
            StmtKind::While {
                condition,
                body: Box::new(self.statement()?),
                increment: None,
            }
        } else if self.eat("do") {
            let body = Box::new(self.statement()?);
            self.lines();
            let negate = self.eat("until");
            if !negate {
                self.expect("while")?;
            }
            let condition = self.condition()?;
            let condition = if negate { negated(condition) } else { condition };
            self.eat(";");
            StmtKind::DoWhile { body, condition }
        } else if self.eat("for") {
            return self.for_loop(start);
        } else if self.eat("try") {
            self.lines();
            let body = Box::new(self.block()?);
            self.lines();
            let catch = if self.eat("catch") {
                let cstart = self.peek().span.start;
                let binding = if self.eat("(") {
                    let n = self.ident()?;
                    self.annotation()?;
                    self.expect(")")?;
                    Some(n)
                } else {
                    None
                };
                self.lines();
                let body = Box::new(self.block()?);
                Some(CatchClause {
                    binding,
                    body,
                    span: self.end(cstart),
                })
            } else {
                None
            };
            self.lines();
            let finally_branch = if self.eat("finally") {
                self.lines();
                Some(Box::new(self.block()?))
            } else {
                None
            };
            if catch.is_none() && finally_branch.is_none() {
                return self.error("try requires catch or finally");
            }
            StmtKind::Try {
                body,
                catch,
                finally_branch,
            }
        } else if self.at("defer") || self.at("errdefer") {
            let error_only = self.eat("errdefer");
            if !error_only {
                self.bump();
            }
            let error_binding = if error_only && self.eat("|") {
                let n = self.ident()?;
                self.expect("|")?;
                Some(n)
            } else {
                if error_only && self.at("(") {
                    return self.error("errdefer bindings use `|error|`, not `(error)`");
                }
                None
            };
            self.lines();
            StmtKind::Defer {
                // `defer` and `errdefer` accept either a block or any single
                // statement. `statement()` already handles `{ ... }`, so this
                // keeps block syntax while also supporting concise forms such as
                // `defer cleanup();` and `errdefer |error| report(error);`.
                body: Box::new(self.statement()?),
                error_only,
                error_binding,
            }
        } else {
            let kind = if self.eat("return") {
                let value = if self.at(";")
                    || self.at("}")
                    || matches!(self.peek().kind, Kind::Line | Kind::Eof)
                {
                    None
                } else {
                    Some(self.expr(0)?)
                };
                let value = if let Some(returned) = self.generator.as_ref().and_then(|g| g.returned.clone()) {
                    let span = self.end(start);
                    Some(Expr::new(ExprKind::TypedCollection {
                        expression: Box::new(value.unwrap_or_else(|| Expr::new(ExprKind::Null, span))),
                        annotation: returned,
                    }, span))
                } else { value };
                StmtKind::Return(value)
            } else if self.eat("throw") {
                if self.peek().kind == Kind::Line {
                    return self.error("a throw expression must start on the same line");
                }
                StmtKind::Throw(self.expr(0)?)
            } else if self.eat("break") {
                StmtKind::Break
            } else if self.eat("continue") {
                StmtKind::Continue
            } else if self.eat(";") {
                return Ok(Stmt {
                    kind: StmtKind::Block(Vec::new()),
                    span: self.end(start),
                });
            } else {
                StmtKind::Expression(self.expr(0)?)
            };
            self.boundary()?;
            kind
        };
        Ok(Stmt {
            kind,
            span: self.end(start),
        })
    }
    fn condition(&mut self) -> Result<Expr> {
        self.lines();
        self.expect("(")?;
        self.lines();
        let value = self.expr(0)?;
        self.lines();
        self.expect(")")?;
        Ok(value)
    }
    fn for_loop(&mut self, start: usize) -> Result<Stmt> {
        self.lines();
        self.expect("(")?;
        self.lines();
        let mut init = Vec::new();
        if self.at("let") || self.at("const") || self.at("var") {
            let immutable = self.eat("const");
            if !immutable {
                self.bump();
            }
            let save = self.pos;
            let pattern = self.binding_pattern()?;
            self.annotation()?;
            let for_in = if self.eat("of") {
                false
            } else if self.eat("in") {
                true
            } else {
                self.pos = save;
                init = self.variables(immutable)?;
                // Continue with the ordinary C-style `for` parser below.
                self.expect(";")?;
                self.lines();
                let condition = if self.at(";") {
                    Expr::new(ExprKind::Bool(true), self.peek().span)
                } else {
                    self.expr(0)?
                };
                self.expect(";")?;
                self.lines();
                let increment = if self.at(")") {
                    None
                } else {
                    Some(self.expr(0)?)
                };
                self.lines();
                self.expect(")")?;
                let body = Box::new(self.statement()?);
                init.push(Stmt {
                    kind: StmtKind::While {
                        condition,
                        body,
                        increment,
                    },
                    span: self.end(start),
                });
                return Ok(Stmt {
                    kind: StmtKind::Block(init),
                    span: self.end(start),
                });
            };

            {
                self.lines();
                let mut iterable = self.expr(0)?;
                if for_in {
                    let span = iterable.span;
                    iterable = Expr::new(
                        ExprKind::Invoke(InvokeExpr {
                            receiver: Some(Box::new(iterable)),
                            name: Spanned::new("keys".into(), span),
                            args: Vec::new(),
                            syntax: InvokeSyntax::Getter,
                        }),
                        span,
                    );
                }
                self.lines();
                self.expect(")")?;
                let body = self.statement()?;

                let (name, body) = match pattern {
                    BindingPattern::Ident(name) => {
                        if immutable {
                            self.immutable.insert(name.span);
                        }
                        (name, body)
                    }
                    pattern => {
                        let pattern_span = pattern.span();
                        let temporary = Spanned::new(
                            compact_str::format_compact!("<for-destructure:{}>", pattern_span.start),
                            pattern_span,
                        );
                        let source = Expr::new(ExprKind::Name(temporary.clone()), pattern_span);
                        let mut prefix = Vec::new();
                        self.expand_binding_pattern(pattern, source, immutable, &mut prefix)?;
                        prefix.push(body);
                        (
                            temporary,
                            Stmt {
                                span: self.end(start),
                                kind: StmtKind::Block(prefix),
                            },
                        )
                    }
                };

                return Ok(Stmt {
                    kind: StmtKind::For {
                        name,
                        iterable,
                        body: Box::new(body),
                    },
                    span: self.end(start),
                });
            }
        } else if !self.at(";") {
            let e = self.expr(0)?;
            init.push(Stmt {
                span: e.span,
                kind: StmtKind::Expression(e),
            });
        }
        self.expect(";")?;
        self.lines();
        let condition = if self.at(";") {
            Expr::new(ExprKind::Bool(true), self.peek().span)
        } else {
            self.expr(0)?
        };
        self.expect(";")?;
        self.lines();
        let increment = if self.at(")") {
            None
        } else {
            Some(self.expr(0)?)
        };
        self.lines();
        self.expect(")")?;
        let body = Box::new(self.statement()?);
        init.push(Stmt {
            kind: StmtKind::While {
                condition,
                body,
                increment,
            },
            span: self.end(start),
        });
        Ok(Stmt {
            kind: StmtKind::Block(init),
            span: self.end(start),
        })
    }

    fn params(&mut self) -> Result<Vec<Ident>> {
        let (params, _) = self.params_with_properties(false)?;
        Ok(params)
    }

    /// Parse TypeScript parameters. Constructor parameter-properties are returned
    /// separately so class lowering can synthesize the same fixed-slot storage as
    /// an explicit `x: T` class field while preserving the existing backend AST.
    fn params_with_properties(&mut self, constructor: bool) -> Result<(Vec<Ident>, Vec<(Ident, Option<TypeAnnotation>)>)> {
        self.expect("(")?;
        self.lines();
        let mut params = Vec::new();
        let mut properties = Vec::new();
        while !self.at(")") {
            let mut property = false;
            loop {
                if self.eat("public") || self.eat("private") || self.eat("protected") {
                    if !constructor {
                        return self.error("parameter visibility modifiers are only valid in constructors");
                    }
                    property = true;
                } else if self.eat("readonly") {
                    if !constructor {
                        return self.error("`readonly` parameter properties are only valid in constructors");
                    }
                    property = true;
                } else if self.eat("override") {
                    if !constructor {
                        return self.error("`override` parameter properties are only valid in constructors");
                    }
                    property = true;
                } else {
                    break;
                }
            }
            if self.eat("...") {
                return self.error("rest parameters are not implemented yet");
            }
            let pattern = self.binding_pattern()?;
            let property_name = match &pattern {
                BindingPattern::Ident(name) => Some(name.clone()),
                _ if property => return self.error("parameter properties require a simple identifier"),
                _ => None,
            };
            // Optionality is a type-system marker: an omitted argument arrives as
            // `null`, so `x?: T` is checked as `T | null`.
            let optional = self.eat("?");
            let declared = self.variable_annotation()?;
            let default = if self.eat("=") {
                if optional {
                    return self.error("a parameter cannot be both optional and have a default value");
                }
                self.lines();
                Some(self.expr(1)?)
            } else {
                None
            };
            let defaulted = default.is_some();
            let annotation = declared.clone().map(|annotation| {
                if !optional || matches!(annotation.kind, TypeAnnotationKind::Null) {
                    return annotation;
                }
                let span = annotation.span;
                let null = TypeAnnotation::new(TypeAnnotationKind::Null, span);
                TypeAnnotation::new(TypeAnnotationKind::Union(vec![annotation, null]), span)
            });
            let param = match (pattern, default) {
                (BindingPattern::Ident(name), None) => name,
                (pattern, default) => {
                    // `x = value` reuses destructuring defaults: the argument is
                    // bound to an untyped synthetic parameter (an omitted
                    // argument arrives as `null`) and the body starts with
                    // `let x: T = <parameter> ?? value`. Defaults are evaluated
                    // on every call, in parameter order, so later defaults may
                    // read earlier parameters; `T` is checked after the default
                    // has been substituted.
                    let pattern = match default {
                        Some(value) => BindingPattern::Default { pattern: boxed(pattern), value },
                        None => pattern,
                    };
                    let span = pattern.span();
                    if defaulted && let Some(declared) = declared.clone() {
                        self.parameter_default_types.insert(span, declared);
                    }
                    self.parameter_patterns.insert(span, pattern);
                    let prefix = if defaulted { DEFAULT_PARAMETER_PREFIX } else { "<parameter:" };
                    Spanned::new(compact_str::format_compact!("{prefix}{}>", span.start), span)
                }
            };
            if !defaulted && let Some(annotation) = annotation.as_ref() {
                self.parameter_types.insert(param.span, annotation.clone());
            }
            if property {
                properties.push((property_name.unwrap(), annotation));
            }
            params.push(param);
            self.lines();
            if !self.eat(",") {
                break;
            }
            self.lines();
        }
        self.expect(")")?;
        if params.len() > MAX_PARAMETERS {
            return self.error("at most 16 parameters are supported");
        }
        Ok((params, properties))
    }
    fn take_parameter_types(&mut self, params: &[Ident]) -> Vec<Option<TypeAnnotation>> {
        params
            .iter()
            .map(|param| self.parameter_types.remove(&param.span))
            .collect()
    }

    fn parameter_bindings(&mut self, params: &[Ident]) -> Result<Vec<Stmt>> {
        let mut prefix = Vec::new();
        for param in params {
            let Some(pattern) = self.parameter_patterns.remove(&param.span) else { continue };
            let source = Expr::new(ExprKind::Name(param.clone()), param.span);
            match (pattern, self.parameter_default_types.remove(&param.span)) {
                // `pattern: T = value`: the declared `T` constrains the value
                // after the default has been substituted.
                (BindingPattern::Default { pattern, value }, Some(annotation)) => {
                    let span = param.span;
                    let initializer = Expr::new(
                        ExprKind::Logical { left: Box::new(source), operator: LogicalOp::Nullish, right: Box::new(value) },
                        span,
                    );
                    let (name, rest) = match *pattern {
                        BindingPattern::Ident(name) => (name, None),
                        pattern => {
                            // A fresh synthetic span: the pattern's own
                            // temporaries already use `Span::empty(span.start)`.
                            let temporary = Span::empty(self.synthetic_span);
                            self.synthetic_span += 1;
                            let name = compact_str::format_compact!("<parameter-default:{}>", span.start);
                            (Spanned::new(name, temporary), Some(pattern))
                        }
                    };
                    let binding = Expr::new(ExprKind::Name(name.clone()), span);
                    prefix.push(Stmt {
                        span,
                        kind: StmtKind::Variable { shared: false, name, annotation: Some(annotation), initializer: Some(initializer) },
                    });
                    if let Some(pattern) = rest {
                        self.expand_binding_pattern(pattern, binding, false, &mut prefix)?;
                    }
                }
                (pattern, _) => self.expand_binding_pattern(pattern, source, false, &mut prefix)?,
            }
        }
        self.parameter_prefix_len = prefix.len();
        Ok(prefix)
    }

    fn function_body(
        &mut self,
        params: Vec<Ident>,
        return_type: Option<TypeAnnotation>,
        start: usize,
    ) -> Result<FunctionBody> {
        self.lines();
        let enclosing_generator = self.generator.take();
        let block = self.block();
        self.generator = enclosing_generator;
        let block = block?;
        let StmtKind::Block(body_statements) = block.kind else {
            unreachable!()
        };
        let param_types = self.take_parameter_types(&params);
        let mut statements = self.parameter_bindings(&params)?;
        statements.extend(body_statements);
        Ok(FunctionBody {
            params,
            param_types,
            return_type,
            kind: FunctionBodyKind::Statements(statements),
            span: self.end(start),
        })
    }

    // An explicit type grammar avoids swallowing malformed declarations while
    // erasing annotations, aliases, interfaces and generic parameter lists.
    fn annotation(&mut self) -> Result<()> {
        if self.eat(":") {
            self.ty()?;
        }
        Ok(())
    }

    fn variable_annotation(&mut self) -> Result<Option<TypeAnnotation>> {
        if !self.eat(":") {
            return Ok(None);
        }

        self.lines();
        let start = self.peek().span.start;
        self.ty()?;
        let end = self
            .tokens
            .get(self.pos.saturating_sub(1))
            .map_or(start, |token| token.span.end);
        let span = Span::new(start, end);
        Ok(Some(classify_variable_type(&self.source[span.as_range()], span)))
    }
    fn type_parameter_names(&mut self) -> Result<Vec<Ident>> {
        let mut params = Vec::new();
        if self.eat("<") {
            loop {
                self.lines();
                params.push(self.ident()?);
                if self.eat("extends") {
                    self.ty()?;
                }
                if self.eat("=") {
                    self.ty()?;
                }
                if !self.eat(",") {
                    break;
                }
            }
            self.type_close()?;
        }
        Ok(params)
    }

    fn type_parameters(&mut self) -> Result<()> {
        let _ = self.type_parameter_names()?;
        Ok(())
    }
    fn restore_token_splits(&mut self, checkpoint: usize) {
        while self.token_splits.len() > checkpoint {
            let (position, original) = self.token_splits.pop().unwrap();
            self.tokens.remove(position + 1);
            self.tokens[position] = original;
        }
    }

    fn type_close(&mut self) -> Result<()> {
        self.lines();
        if matches!(self.text(), ">>" | ">>=" | ">=") {
            let original = self.peek();
            let span = original.span;
            self.token_splits.push((self.pos, original));
            self.tokens[self.pos].span = Span::new(span.start, span.start + 1);
            self.tokens.insert(
                self.pos + 1,
                Tok {
                    kind: Kind::Symbol,
                    span: Span::new(span.start + 1, span.end),
                },
            );
        }
        self.expect(">")?;
        Ok(())
    }
    fn ty(&mut self) -> Result<()> {
        if self.depth >= MAX_PARSE_DEPTH {
            return self.error("type is nested too deeply");
        }
        self.depth += 1;
        let result = self.type_inner();
        self.depth -= 1;
        result
    }
    fn type_inner(&mut self) -> Result<()> {
        self.lines();
        if self.eat("readonly") || self.eat("keyof") || self.eat("typeof") || self.eat("infer") {
            self.ty()?;
        } else if self.eat("...") {
            self.ty()?;
        } else if self.at("{") {
            self.type_object()?;
        } else if self.eat("[") {
            self.lines();
            while !self.at("]") {
                self.ty()?;
                if !self.eat(",") {
                    break;
                }
            }
            self.lines();
            self.expect("]")?;
        } else if self.eat("(") {
            self.lines();
            while !self.at(")") {
                if self.peek().kind == Kind::Word && matches!(self.next_text(), ":" | "?") {
                    self.bump();
                    if self.eat("?") {
                        self.expect(":")?;
                    } else {
                        self.expect(":")?;
                    }
                }
                self.ty()?;
                self.lines();
                if !self.eat(",") {
                    break;
                }
                self.lines();
            }
            self.expect(")")?;
            if self.eat("=>") {
                self.ty()?;
            }
        } else if matches!(self.peek().kind, Kind::Word | Kind::String | Kind::Number) {
            self.bump();
            while self.eat(".") {
                self.ident()?;
            }
            if self.eat("<") {
                loop {
                    self.ty()?;
                    if !self.eat(",") {
                        break;
                    }
                }
                self.type_close()?;
            }
        } else {
            return self.error("expected a type");
        }
        while self.eat("[") {
            if !self.eat("]") {
                self.ty()?;
                self.expect("]")?;
            }
        }
        // Optional tuple/member marker: compile-time only.
        self.eat("?");
        if self.eat("extends") {
            self.ty()?;
            self.expect("?")?;
            self.ty()?;
            self.expect(":")?;
            self.ty()?;
        } else if self.eat("|") || self.eat("&") {
            self.ty()?;
        }
        Ok(())
    }
    /// `Name<T> = Type` after the `type` keyword (without the statement boundary).
    fn type_alias_decl(&mut self) -> Result<TypeAliasDecl> {
        let name = self.ident()?;
        let type_params = self.type_parameter_names()?;
        self.expect("=")?;
        self.lines();
        let type_start = self.peek().span.start;
        self.ty()?;
        let type_end = self
            .tokens
            .get(self.pos.saturating_sub(1))
            .map_or(type_start, |token| token.span.end);
        let span = Span::new(type_start, type_end);
        let annotation = classify_variable_type(&self.source[span.as_range()], span);
        Ok(TypeAliasDecl { name, type_params, annotation })
    }

    /// `Name<T> extends A, B { fields }` after the `interface` keyword.
    fn interface_decl(&mut self) -> Result<(InterfaceDecl, Vec<Ident>)> {
        let name = self.ident()?;
        let type_params = self.type_parameter_names()?;
        let mut parents = Vec::new();
        if self.eat("extends") {
            loop {
                parents.push(self.ident()?);
                if !self.eat(",") {
                    break;
                }
            }
        }
        let fields = self.interface_fields()?;
        Ok((InterfaceDecl { name, parents, fields }, type_params))
    }

    /// Flattened fields of every contract listed after `implements`, as
    /// `(field, depends_on_generic_parameter, contract_name)`. Reports unknown
    /// or non-object contracts and conflicting field declarations.
    fn implemented_contract_fields(&mut self, implements: &[Ident]) -> Vec<(InterfaceField, bool, String)> {
        let mut out: Vec<(InterfaceField, bool, String)> = Vec::new();
        for contract in implements {
            let mut collected = Vec::new();
            if let Err(message) = self.collect_contract_fields(&contract.value, 0, &mut collected) {
                self.diagnostics.push(Diagnostic::error("NAPALM-P001", message, contract.span));
                continue;
            }
            for (field, generic) in collected {
                match out.iter_mut().find(|(existing, ..)| existing.name.value == field.name.value) {
                    Some((existing, existing_generic, existing_contract)) => {
                        if !generic && !*existing_generic && !same_annotation(&existing.annotation, &field.annotation) {
                            self.diagnostics.push(Diagnostic::error(
                                "NAPALM-P001",
                                format!(
                                    "field `{}` has conflicting types in `{existing_contract}` and `{}`",
                                    field.name.value, contract.value
                                ),
                                contract.span,
                            ));
                        }
                        existing.optional &= field.optional;
                    }
                    None => out.push((field, generic, contract.value.to_string())),
                }
            }
        }
        out
    }

    fn collect_contract_fields(
        &self,
        name: &str,
        depth: usize,
        out: &mut Vec<(InterfaceField, bool)>,
    ) -> std::result::Result<(), String> {
        if depth > MAX_PARSE_DEPTH {
            return Err(format!("interface or type `{name}` is recursive"));
        }
        let Some(contract) = self.contracts.get(name) else {
            return Err(format!(
                "unknown interface or type `{name}`; a class can only implement interfaces and object types declared in the same module"
            ));
        };
        for parent in &contract.parents {
            self.collect_contract_fields(&parent.value, depth + 1, out)?;
        }
        let not_object = || format!("`{name}` is not an object type; a class can only implement interfaces and object types");
        let fields = match &contract.body {
            ContractBody::Fields(fields) => fields,
            ContractBody::Alias(TypeAnnotation { kind: TypeAnnotationKind::Named(target), .. }) => {
                let base = target.split('<').next().unwrap_or(target).trim();
                if contract.type_params.iter().any(|param| param == base) || !self.contracts.contains_key(base) {
                    return Err(not_object());
                }
                return self.collect_contract_fields(base, depth + 1, out);
            }
            ContractBody::Alias(_) => return Err(not_object()),
        };
        for field in fields {
            let generic = annotation_mentions(&field.annotation, &contract.type_params);
            match out.iter_mut().find(|(existing, _)| existing.name.value == field.name.value) {
                Some(existing) => *existing = (field.clone(), generic),
                None => out.push((field.clone(), generic)),
            }
        }
        Ok(())
    }

    /// Whether `null` is a valid value of the annotation (`T | null`, `any`,
    /// or an alias of such a type).
    fn annotation_allows_null(&self, annotation: &TypeAnnotation, depth: usize) -> bool {
        match &annotation.kind {
            TypeAnnotationKind::Null | TypeAnnotationKind::Any => true,
            TypeAnnotationKind::Union(parts) => parts.iter().any(|part| self.annotation_allows_null(part, depth)),
            TypeAnnotationKind::Named(name) if depth < MAX_PARSE_DEPTH => match self.contracts.get(name) {
                Some(ContractInfo { body: ContractBody::Alias(alias), .. }) => {
                    self.annotation_allows_null(alias, depth + 1)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn interface_fields(&mut self) -> Result<Vec<InterfaceField>> {
        self.lines();
        self.expect("{")?;
        self.separators();
        let mut fields = Vec::new();
        while !self.at("}") {
            let readonly = self.eat("readonly");
            let field_name = self.ident()?;
            let optional = self.eat("?");
            // Contracts describe data only. Function-typed fields
            // (`onDone: () => void`) remain ordinary data properties.
            if self.at("(") || self.at("<") {
                self.reject_contract_method();
                if !self.eat(",") { self.boundary()?; }
                self.separators();
                continue;
            }
            let Some(annotation) = self.variable_annotation()? else {
                return self.error("interface fields require a type");
            };
            if fields.iter().any(|f: &InterfaceField| f.name.value == field_name.value) {
                return self.error("duplicate interface field");
            }
            fields.push(InterfaceField { name: field_name, annotation, optional, readonly });
            if !self.eat(",") { self.boundary()?; }
            self.separators();
        }
        self.expect("}")?;
        Ok(fields)
    }

    fn type_object(&mut self) -> Result<()> {
        self.lines();
        self.expect("{")?;
        self.separators();
        while !self.at("}") {
            self.eat("readonly");
            self.ident()?;
            self.eat("?");
            if self.at("(") || self.at("<") {
                self.reject_contract_method();
                if !self.eat(",") {
                    self.boundary()?;
                }
                self.separators();
                continue;
            }
            self.expect(":")?;
            self.ty()?;
            if !self.eat(",") {
                self.boundary()?;
            }
            self.separators();
        }
        self.expect("}")?;
        Ok(())
    }

    /// Report a method signature inside an interface/object type and skip it,
    /// so the rest of the contract still parses without cascading errors.
    fn reject_contract_method(&mut self) {
        self.diagnostics.push(Diagnostic::error("NAPALM-P001", IMPLEMENTS_METHOD_ERROR, self.peek().span));
        let mut depth = 0usize;
        loop {
            let kind = self.peek().kind;
            if kind == Kind::Eof {
                break;
            }
            match self.text() {
                "(" | "[" | "{" | "<" => depth += 1,
                ")" | "]" | ">" => depth = depth.saturating_sub(1),
                ">>" => depth = depth.saturating_sub(2),
                ">>>" => depth = depth.saturating_sub(3),
                "}" | "," | ";" if depth == 0 => break,
                "}" => depth -= 1,
                _ if depth == 0 && kind == Kind::Line => break,
                _ => {}
            }
            self.bump();
        }
    }

    fn expr(&mut self, min: u8) -> Result<Expr> {
        if self.depth >= MAX_PARSE_DEPTH {
            return self.error("expression is nested too deeply");
        }
        self.depth += 1;
        let result = self.expression(min);
        self.depth -= 1;
        result
    }
    fn expression(&mut self, min: u8) -> Result<Expr> {
        let mut left = self.prefix()?;
        loop {
            // Newlines may continue member access and binary expressions. Return,
            // throw and postfix ++/-- enforce their own line-terminator rules.
            let save = self.pos;
            self.lines();
            if self.pos != save
                && !(self.at(".")
                    || self.at("?.")
                    || self.at("??")
                    || self.at("&&")
                    || self.at("||")
                    || infix(self.text()).is_some())
            {
                self.pos = save;
            }
            let start = left.span.start;
            if min <= 18 && self.eat("?.") {
                self.lines();
                if self.at("(") {
                    let args = self.args()?;
                    left = self.append_chain_call(left, args, true, self.end(start));
                } else if self.eat("[") {
                    self.lines();
                    let key = self.expr(0)?;
                    self.lines();
                    self.expect("]")?;
                    left = self.append_chain_subscript(left, key, true, self.end(start));
                } else {
                    let name = self.ident()?;
                    left = self.append_chain_property(left, name, true, self.end(start));
                }
                continue;
            }
            if min <= 18 && self.eat(".") {
                self.lines();
                let name = self.ident()?;
                left = self.append_chain_property(left, name, false, self.end(start));
                continue;
            }
            if min <= 18 && self.eat("[") {
                self.lines();
                let key = self.expr(0)?;
                self.lines();
                self.expect("]")?;
                left = self.append_chain_subscript(left, key, false, self.end(start));
                continue;
            }
            if min <= 18 {
                if let Some(array) = self.try_array_constructor_call(&left, start)? {
                    left = array;
                    continue;
                }
            }
            if min <= 18 && self.try_call_type_arguments() {
                // Type arguments are compile-time only. The following iteration
                // consumes the actual argument list and emits the normal call AST.
                continue;
            }
            if min <= 18 && self.at("(") {
                let args = self.args()?;
                left = self.append_chain_call(left, args, false, self.end(start));
                continue;
            }
            if min <= 18 && self.eat("!") {
                // TypeScript non-null assertion. Napalm's current type annotations
                // are erased, so there is intentionally no runtime check here.
                continue;
            }
            if min <= 17 && (self.at("++") || self.at("--")) {
                let op = if self.eat("++") {
                    BinaryOp::Add
                } else {
                    self.bump();
                    BinaryOp::Subtract
                };
                self.assignment_target(&left)?;
                left = Expr::new(
                    ExprKind::Update {
                        target: Box::new(left),
                        operator: op,
                        value: Box::new(Expr::new(ExprKind::Number(1.0), self.end(start))),
                        postfix: true,
                    },
                    self.end(start),
                );
                continue;
            }
            if min <= 10 && self.eat("as") {
                self.ty()?;
                continue;
            }
            if min <= 10 && self.eat("satisfies") {
                self.ty()?;
                continue;
            }
            if matches!(self.text(), ">>>") {
                return self.error(format!("`{}` is recognized TypeScript syntax but is not lowered yet", self.text()));
            }
            if min <= 1 && matches!(self.text(), "&&=" | "||=" | "??=") {
                let operator = match self.text() {
                    "&&=" => LogicalOp::And,
                    "||=" => LogicalOp::Or,
                    _ => LogicalOp::Nullish,
                };
                self.bump();
                self.assignment_target(&left)?;
                self.lines();
                let value = Box::new(self.expr(1)?);
                left = Expr::new(
                    ExprKind::LogicalAssign {
                        target: Box::new(left),
                        operator,
                        value,
                    },
                    self.end(start),
                );
                continue;
            }
            if min <= 1 && self.eat("**=") {
                self.assignment_target(&left)?;
                self.lines();
                let value = Box::new(self.expr(1)?);
                left = Expr::new(
                    ExprKind::Update {
                        target: Box::new(left),
                        operator: BinaryOp::Power,
                        value,
                        postfix: false,
                    },
                    self.end(start),
                );
                continue;
            }
            if min <= 1 && matches!(self.text(), "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "|=" | "&=" | "^=" | "<<=" | ">>=") {
                let op = self.text();
                self.bump();
                if op == "=" { self.destructuring_target(&left)?; }
                else { self.assignment_target(&left)?; }
                self.lines();
                let value = Box::new(self.expr(1)?);
                let kind = if op == "=" {
                    ExprKind::Assign {
                        target: Box::new(left),
                        value,
                    }
                } else {
                    ExprKind::Update {
                        target: Box::new(left),
                        operator: infix(&op[..op.len() - 1]).unwrap().1,
                        value,
                        postfix: false,
                    }
                };
                left = Expr::new(kind, self.end(start));
                continue;
            }
            if min <= 2 && self.eat("?") {
                self.lines();
                let then_expr = Box::new(self.expr(0)?);
                self.lines();
                self.expect(":")?;
                self.lines();
                let else_expr = Box::new(self.expr(1)?);
                left = Expr::new(
                    ExprKind::Conditional {
                        condition: Box::new(left),
                        then_expr,
                        else_expr,
                    },
                    self.end(start),
                );
                continue;
            }
            if self.at("**") {
                let bp = 13;
                if bp < min {
                    break;
                }
                self.bump();
                self.lines();
                // Exponentiation is right-associative: a ** b ** c == a ** (b ** c).
                let right = Box::new(self.expr(bp)?);
                left = Expr::new(
                    ExprKind::Binary {
                        left: Box::new(left),
                        operator: BinaryOp::Power,
                        right,
                    },
                    self.end(start),
                );
                continue;
            }
            if self.at("??") {
                let bp = 3;
                if bp < min {
                    break;
                }
                self.bump();
                self.lines();
                let right = Box::new(self.expr(bp + 1)?);
                left = Expr::new(
                    ExprKind::Logical {
                        left: Box::new(left),
                        operator: LogicalOp::Nullish,
                        right,
                    },
                    self.end(start),
                );
                continue;
            }
            if self.at("&&") || self.at("||") {
                let (bp, operator) = if self.at("&&") {
                    (4, LogicalOp::And)
                } else {
                    (3, LogicalOp::Or)
                };
                if bp < min {
                    break;
                }
                self.bump();
                self.lines();
                let right = Box::new(self.expr(bp + 1)?);
                left = Expr::new(
                    ExprKind::Logical {
                        left: Box::new(left),
                        operator,
                        right,
                    },
                    self.end(start),
                );
                continue;
            }
            let Some((bp, operator)) = infix(self.text()) else {
                break;
            };
            if bp < min {
                break;
            }
            self.bump();
            self.lines();
            let right = Box::new(self.expr(bp + 1)?);
            left = Expr::new(
                ExprKind::Binary {
                    left: Box::new(left),
                    operator,
                    right,
                },
                self.end(start),
            );
        }
        Ok(left)
    }
    fn append_chain_property(
        &mut self,
        left: Expr,
        name: Ident,
        optional: bool,
        span: Span,
    ) -> Expr {
        match left.kind {
            ExprKind::OptionalChain { base, mut segments } => {
                segments.push(OptionalChainSegment::Property {
                    name,
                    optional,
                    call_args: None,
                });
                Expr::new(ExprKind::OptionalChain { base, segments }, span)
            }
            kind if optional => {
                let base = Box::new(Expr::new(kind, left.span));
                Expr::new(
                    ExprKind::OptionalChain {
                        base,
                        segments: vec![OptionalChainSegment::Property {
                            name,
                            optional: true,
                            call_args: None,
                        }],
                    },
                    span,
                )
            }
            kind => Expr::new(
                ExprKind::Invoke(InvokeExpr {
                    receiver: Some(Box::new(Expr::new(kind, left.span))),
                    name,
                    args: Vec::new(),
                    syntax: InvokeSyntax::Getter,
                }),
                span,
            ),
        }
    }

    fn append_chain_subscript(
        &mut self,
        left: Expr,
        key: Expr,
        optional: bool,
        span: Span,
    ) -> Expr {
        match left.kind {
            ExprKind::OptionalChain { base, mut segments } => {
                segments.push(OptionalChainSegment::Subscript { key, optional });
                Expr::new(ExprKind::OptionalChain { base, segments }, span)
            }
            kind if optional => Expr::new(
                ExprKind::OptionalChain {
                    base: Box::new(Expr::new(kind, left.span)),
                    segments: vec![OptionalChainSegment::Subscript {
                        key,
                        optional: true,
                    }],
                },
                span,
            ),
            kind => Expr::new(
                ExprKind::Subscript {
                    receiver: Box::new(Expr::new(kind, left.span)),
                    args: vec![key],
                },
                span,
            ),
        }
    }

    /// Parse JavaScript/TypeScript-style `Array(size)` as pure syntax sugar for
    /// the same List constructor used by `new Array(size)`. Generic element types
    /// are compile-time only and select the exact same specialized constructor as
    /// the `new` spelling, so both forms have identical runtime semantics.
    fn try_array_constructor_call(&mut self, left: &Expr, start: usize) -> Result<Option<Expr>> {
        let ExprKind::Name(name) = &left.kind else {
            return Ok(None);
        };
        if name.value != "Array" {
            return Ok(None);
        }

        if self.at("(") {
            let args = self.args()?;
            if args.len() != 1 {
                return self.error("Array(size) expects exactly one size argument");
            }
            let receiver = Expr::new(
                ExprKind::Name(Spanned::new("List".into(), name.span)),
                self.end(start),
            );
            return Ok(Some(invoke(receiver, "new", args, self.end(start))));
        }

        if !self.at("<") {
            return Ok(None);
        }

        // `Array < value` is a valid relational expression. Speculatively parse
        // type arguments and commit only if they are followed by an argument list.
        let saved_pos = self.pos;
        let saved_splits = self.token_splits.len();
        let saved_diagnostics = self.diagnostics.len();
        let saved_depth = self.depth;
        let type_start = self.peek().span.start;
        if self.type_arguments().is_err() || !self.at("(") {
            self.pos = saved_pos;
            self.restore_token_splits(saved_splits);
            self.diagnostics.truncate(saved_diagnostics);
            self.depth = saved_depth;
            return Ok(None);
        }

        let type_end = self.tokens[self.pos - 1].span.end;
        let inner = self.source[type_start + 1..type_end - 1].trim();
        let parts = split_type_top_level(inner, ',');
        if parts.len() != 1 {
            return self.error("Array expects exactly one element type argument");
        }
        let constructor = match parts[0].trim().to_ascii_lowercase().as_str() {
            "number" | "num" => "__newNumberArray",
            "any" => "new",
            _ => {
                return self.error(
                    "sized generic Array construction currently supports Number or any",
                );
            }
        };
        let args = self.args()?;
        if args.len() != 1 {
            return self.error("Array(size) expects exactly one size argument");
        }
        let receiver = Expr::new(
            ExprKind::Name(Spanned::new("List".into(), name.span)),
            self.end(start),
        );
        Ok(Some(invoke(receiver, constructor, args, self.end(start))))
    }

    fn append_chain_call(
        &mut self,
        left: Expr,
        args: Vec<Expr>,
        optional: bool,
        span: Span,
    ) -> Expr {
        match left.kind {
            ExprKind::OptionalChain { base, mut segments } => {
                // Preserve the fast/direct method representation for the common
                // `obj?.method(...)` and `obj?.method(...).field` cases.
                if !optional {
                    if let Some(OptionalChainSegment::Property { call_args, .. }) =
                        segments.last_mut()
                    {
                        if call_args.is_none() {
                            *call_args = Some(args);
                            return Expr::new(ExprKind::OptionalChain { base, segments }, span);
                        }
                    }
                }
                segments.push(OptionalChainSegment::Call { args, optional });
                Expr::new(ExprKind::OptionalChain { base, segments }, span)
            }
            kind if optional => Expr::new(
                ExprKind::OptionalChain {
                    base: Box::new(Expr::new(kind, left.span)),
                    segments: vec![OptionalChainSegment::Call {
                        args,
                        optional: true,
                    }],
                },
                span,
            ),
            ExprKind::Invoke(mut call) if call.syntax == InvokeSyntax::Getter => {
                call.args = args;
                call.syntax = InvokeSyntax::Method;
                Expr::new(ExprKind::Invoke(call), span)
            }
            kind => invoke(Expr::new(kind, left.span), "call", args, span),
        }
    }

    fn destructuring_target(&mut self, e: &Expr) -> Result<()> {
        match &e.kind {
            ExprKind::List(items) => {
                for (i, item) in items.iter().enumerate() {
                    if matches!(item.kind, ExprKind::Null) && item.span.start == item.span.end { continue; }
                    if let ExprKind::Spread(target) = &item.kind {
                        if i + 1 != items.len() || matches!(target.kind, ExprKind::Assign { .. })
                            || self.rest_has_trailing_comma(item.span.end, e.span.end) {
                            return self.error("rest element must be last and cannot have a default");
                        }
                        self.destructuring_target(target)?;
                    } else { self.destructuring_target(item)?; }
                }
                Ok(())
            }
            ExprKind::Map(entries) => {
                for (i, entry) in entries.iter().enumerate() {
                    if entry.spread {
                        if i + 1 != entries.len() || self.rest_has_trailing_comma(entry.span.end, e.span.end) {
                            return self.error("rest property must be last, without a trailing comma");
                        }
                        self.assignment_target(&entry.value)?;
                    } else { self.destructuring_target(&entry.value)?; }
                }
                Ok(())
            }
            ExprKind::Assign { target, .. } => self.destructuring_target(target),
            _ => self.assignment_target(e),
        }
    }

    fn rest_has_trailing_comma(&self, start: usize, end: usize) -> bool {
        let mut lexer = Kind::lexer(&self.source[start..end]);
        while let Some(token) = lexer.next() {
            if token == Ok(Kind::Symbol) && lexer.slice() == "," { return true; }
        }
        false
    }

    fn assignment_target(&mut self, e: &Expr) -> Result<()> {
        if let Some(properties) = &mut self.constructor_properties {
            if let ExprKind::Invoke(invoke) = &e.kind {
                let mut receiver = invoke.receiver.as_deref();
                while let Some(Expr { kind: ExprKind::Grouped(inner), .. }) = receiver {
                    receiver = Some(inner);
                }
                if invoke.syntax == InvokeSyntax::Getter
                    && invoke.args.is_empty()
                    && receiver.is_some_and(|receiver| matches!(receiver.kind, ExprKind::This))
                {
                    properties.push(invoke.name.clone());
                }
            }
        }
        if matches!(&e.kind, ExprKind::Name(_) | ExprKind::Subscript { .. })
            || matches!(&e.kind, ExprKind::Invoke(i) if i.syntax == InvokeSyntax::Getter)
        {
            Ok(())
        } else {
            self.error("invalid assignment target")
        }
    }
    fn args(&mut self) -> Result<Vec<Expr>> {
        self.expect("(")?;
        self.lines();
        let mut out = Vec::new();
        while !self.at(")") {
            let arg_start = self.peek().span.start;
            let arg = if self.eat("...") {
                self.lines();
                let value = self.expr(1)?;
                Expr::new(ExprKind::Spread(Box::new(value)), self.end(arg_start))
            } else {
                self.expr(0)?
            };
            out.push(arg);
            self.lines();
            if !self.eat(",") {
                break;
            }
            self.lines();
        }
        self.expect(")")?;
        if out.len() > MAX_PARAMETERS {
            return self.error("at most 16 arguments are supported");
        }
        Ok(out)
    }
    fn arrow_ahead(&self) -> bool {
        if !self.at("(") {
            if self.peek().kind != Kind::Word {
                return false;
            }
            if self.next_text() == "=>" {
                return true;
            }
            // `x: T => ...` and `x?: T => ...`. Scan only to the current line so
            // an unrelated later arrow cannot turn a normal expression into one.
            if matches!(self.next_text(), ":" | "?") {
                for i in self.pos + 1..self.tokens.len() {
                    let token = self.tokens[i];
                    if token.kind == Kind::Line || token.kind == Kind::Eof {
                        break;
                    }
                    let text = &self.source[token.span.as_range()];
                    if text == "=>" {
                        return true;
                    }
                    if matches!(text, ";" | "=" | "{") {
                        break;
                    }
                }
            }
            return false;
        }
        let mut depth = 0;
        for i in self.pos..self.tokens.len() {
            let text = &self.source[self.tokens[i].span.as_range()];
            match text {
                "(" => depth += 1,
                ")" => {
                    depth -= 1;
                    if depth == 0 {
                        return self.tokens.get(i + 1).is_some_and(|t| {
                            matches!(&self.source[t.span.as_range()], "=>" | ":")
                        });
                    }
                }
                _ => {}
            }
        }
        false
    }
    fn closure(&mut self, start: usize, async_: bool, function: bool) -> Result<Expr> {
        let generator = function && self.eat("*");
        if generator && async_ {
            return self.error("async generators are not supported");
        }
        if self.at("<") {
            self.type_parameters()?;
        }
        let parenthesized = self.at("(");
        let params = if parenthesized {
            self.params()?
        } else {
            let param = self.ident()?;
            self.eat("?");
            if let Some(annotation) = self.variable_annotation()? {
                self.parameter_types.insert(param.span, annotation);
            }
            vec![param]
        };
        // Named functions and parenthesized arrow functions may carry a return
        // annotation here. For an unparenthesized arrow the preceding annotation
        // was the parameter annotation itself.
        let return_type = if function || parenthesized {
            self.variable_annotation()?
        } else {
            None
        };
        let body = if generator {
            self.generator_body(params, return_type, start)?
        } else if function {
            self.function_body(params, return_type, start)?
        } else {
            self.expect("=>")?;
            self.lines();
            if self.at("{") {
                self.function_body(params, return_type, start)?
            } else {
                let enclosing_generator = self.generator.take();
                let value = self.expr(1);
                self.generator = enclosing_generator;
                let value = value?;
                let param_types = self.take_parameter_types(&params);
                let mut statements = self.parameter_bindings(&params)?;
                let kind = if statements.is_empty() { FunctionBodyKind::Expression(Box::new(value)) }
                else {
                    statements.push(Stmt { span: value.span, kind: StmtKind::Return(Some(value)) });
                    FunctionBodyKind::Statements(statements)
                };
                FunctionBody { params, param_types, return_type, kind, span: self.end(start) }
            }
        };
        Ok(Expr::new(
            if async_ {
                ExprKind::AsyncClosure(body)
            } else {
                ExprKind::Closure(body)
            },
            self.end(start),
        ))
    }
    /// Parse Napalm's compact lambda syntax: `|x| expr` or `|x, y| { ... }`.
    /// Named functions keep their ordinary parenthesized parameter lists; pipes are
    /// reserved for anonymous closures so call-site lambdas stay visually distinct.
    fn pipe_closure(&mut self, start: usize, async_: bool) -> Result<Expr> {
        self.expect("|")?;
        self.lines();
        let mut params = Vec::new();
        if !self.at("|") {
            loop {
                let param = self.ident()?;
                self.eat("?");
                // Preserve the annotation so lowering can validate and refine the
                // dynamic call-boundary value before the body observes it.
                if let Some(annotation) = self.variable_annotation()? {
                    self.parameter_types.insert(param.span, annotation);
                }
                params.push(param);
                self.lines();
                if !self.eat(",") {
                    break;
                }
                self.lines();
            }
        }
        self.expect("|")?;
        if params.len() > MAX_PARAMETERS {
            return self.error(format!(
                "closure has {} parameters, maximum is {}",
                params.len(),
                MAX_PARAMETERS
            ));
        }
        self.lines();
        let body = if self.at("{") {
            self.function_body(params, None, start)?
        } else {
            let enclosing_generator = self.generator.take();
            let value = self.expr(1);
            self.generator = enclosing_generator;
            let value = value?;
            let param_types = self.take_parameter_types(&params);
            FunctionBody {
                params,
                param_types,
                return_type: None,
                kind: FunctionBodyKind::Expression(Box::new(value)),
                span: self.end(start),
            }
        };
        Ok(Expr::new(
            if async_ {
                ExprKind::AsyncClosure(body)
            } else {
                ExprKind::Closure(body)
            },
            self.end(start),
        ))
    }

    fn prefix(&mut self) -> Result<Expr> {
        if self.peek().kind == Kind::MxBlock {
            let span = self.peek().span;
            self.pos += 1;
            return match crate::napalm_mx_front::parse(&self.source[span.start + 3..span.end - 3], span.start + 3) {
                Ok(block) => Ok(Expr::new(ExprKind::Mx(Box::new(block)), span)),
                Err(diagnostic) => { self.diagnostics.push(diagnostic); Err(()) }
            };
        }
        if self.at("yield") {
            return self.generator_yield();
        }
        if self.listen_ahead() {
            return self.listen_expression();
        }
        let start = self.peek().span.start;
        if self.at("<") {
            let saved_pos = self.pos;
            let saved_splits = self.token_splits.len();
            let saved_diagnostics = self.diagnostics.len();
            let saved_depth = self.depth;
            if self.type_parameters().is_ok() && self.arrow_ahead() {
                return self.closure(start, false, false);
            }
            self.pos = saved_pos;
            self.restore_token_splits(saved_splits);
            self.diagnostics.truncate(saved_diagnostics);
            self.depth = saved_depth;

            // Non-JSX TypeScript angle-bracket assertion: `<T>value`.
            self.expect("<")?;
            self.ty()?;
            self.type_close()?;
            self.lines();
            return self.expr(16);
        }
        if self.at("|") {
            return self.pipe_closure(start, false);
        }
        if self.eat("launch") {
            self.lines();
            let call = self.expr(16)?;
            return Ok(Expr::new(ExprKind::Launch(Box::new(call)), self.end(start)));
        }
        if self.eat("concurrent") {
            if self.eat("async") {
                return self.error("`concurrent async` is redundant; concurrent functions are launched asynchronously and return a Promise");
            }
            let closure = if self.at("|") {
                self.pipe_closure(start, false)?
            } else {
                let function = self.eat("function");
                self.closure(start, false, function)?
            };
            let span = closure.span;
            return match closure.kind {
                ExprKind::Closure(body) => Ok(Expr::new(ExprKind::ConcurrentClosure(body), span)),
                _ => unreachable!("non-async closure parser returned a non-closure expression"),
            };
        }
        if self.eat("async") {
            if self.at("|") {
                return self.pipe_closure(start, true);
            }
            let function = self.eat("function");
            return self.closure(start, true, function);
        }
        if self.eat("function") {
            return self.closure(start, false, true);
        }
        if self.arrow_ahead() {
            return self.closure(start, false, false);
        }
        if self.eat("delete") {
            self.lines();
            let target = self.expr(16)?;
            let span = self.end(start);
            let (receiver, key) = match target.kind {
                ExprKind::Invoke(invoke)
                    if invoke.syntax == InvokeSyntax::Getter
                        && invoke.args.is_empty()
                        && invoke.receiver.is_some() =>
                {
                    let receiver = *invoke.receiver.expect("checked above");
                    let key = Expr::new(
                        ExprKind::String(invoke.name.value.as_bytes().to_vec()),
                        invoke.name.span,
                    );
                    (receiver, key)
                }
                ExprKind::Subscript { receiver, mut args } if args.len() == 1 => {
                    (*receiver, args.remove(0))
                }
                _ => {
                    return self.error(
                        "`delete` expects a property or subscript target such as `delete object.key` or `delete object[key]`",
                    );
                }
            };
            return Ok(invoke(receiver, "__delete", vec![key], span));
        }
        if self.eat("typeof") {
            let value = self.expr(16)?;
            return Ok(Expr::new(ExprKind::TypeOf(Box::new(value)), self.end(start)));
        }
        if matches!(self.text(), "void" | "...") {
            return self.error(format!(
                "`{}` is recognized TypeScript syntax but is not lowered yet",
                self.text()
            ));
        }
        if self.eat("await") {
            let value = self.expr(16)?;
            return Ok(Expr::new(ExprKind::Await(Box::new(value)), self.end(start)));
        }
        if self.at("++") || self.at("--") {
            let operator = if self.eat("++") {
                BinaryOp::Add
            } else {
                self.bump();
                BinaryOp::Subtract
            };
            let target = self.expr(18)?;
            self.assignment_target(&target)?;
            return Ok(Expr::new(
                ExprKind::Update {
                    target: Box::new(target),
                    operator,
                    value: Box::new(Expr::new(ExprKind::Number(1.0), self.end(start))),
                    postfix: false,
                },
                self.end(start),
            ));
        }
        if self.at("-") || self.at("!") || self.at("~") || self.at("+") {
            let op = self.text();
            self.bump();
            self.lines();
            let value = self.expr(16)?;
            if op == "+" {
                return Ok(value);
            }
            let operator = match op {
                "-" => UnaryOp::Negate,
                "!" => UnaryOp::Not,
                _ => UnaryOp::Complement,
            };
            return Ok(Expr::new(
                ExprKind::Unary {
                    operator,
                    operand: Box::new(value),
                },
                self.end(start),
            ));
        }
        if self.eat("new") {
            let mut name = self.ident()?;
            let collection_name = name.value.clone();
            let is_array = name.value == "Array";
            if is_array {
                // Array is surface syntax over Napalm's List runtime identity.
                // Keeping one runtime class avoids duplicate IC/class metadata.
                name.value = "List".into();
            }
            let mut receiver = Expr::new(ExprKind::Name(name), self.end(start));
            while self.eat(".") {
                let name = self.ident()?;
                receiver = Expr::new(
                    ExprKind::Invoke(InvokeExpr {
                        receiver: Some(Box::new(receiver)),
                        name,
                        args: Vec::new(),
                        syntax: InvokeSyntax::Getter,
                    }),
                    self.end(start),
                );
            }

            let mut constructor = "new";
            let mut collection_annotation = None;
            if self.at("<") {
                if is_array {
                    let type_start = self.peek().span.start;
                    self.type_arguments()?;
                    let type_end = self.tokens[self.pos - 1].span.end;
                    let inner = self.source[type_start + 1..type_end - 1].trim();
                    let parts = split_type_top_level(inner, ',');
                    if parts.len() != 1 {
                        return self.error("Array expects exactly one element type argument");
                    }
                    match parts[0].trim().to_ascii_lowercase().as_str() {
                        "number" | "num" => constructor = "__newNumberArray",
                        "any" => {}
                        _ => {
                            return self.error(
                                "sized generic Array construction currently supports Number or any",
                            );
                        }
                    }
                } else {
                    let type_start = self.peek().span.start;
                    self.type_arguments()?;
                    let type_end = self.tokens[self.pos - 1].span.end;
                    if matches!(collection_name.as_str(), "Map" | "Set" | "ConcurrentMap" | "ConcurrentSet" | "Event" | "Emitter" | "Channel" | "Receiver") {
                        let spelling = format!("{}{}", collection_name, &self.source[type_start..type_end]);
                        let annotation = classify_variable_type(&spelling, self.end(start));
                        if matches!(annotation.kind, TypeAnnotationKind::Never) {
                            return self.error(match collection_name.as_str() {
                                "Map" => "Map expects two type arguments",
                                "Set" => "Set expects one type argument",
                                "Event" => "Event expects one payload type argument",
                                "Receiver" => "Receiver expects one payload type argument",
                                "Emitter" => "Emitter expects one payload type argument",
                                "Channel" => "Channel expects one message type argument",
                                _ => "invalid generic constructor",
                            });
                        }
                        collection_annotation = Some(annotation);
                    } else if matches!(receiver.kind, ExprKind::Name(_)) {
                        // `new Holder<number>(...)`: bind the new instance to the
                        // generic class instantiation (registered by spelling).
                        let spelling = format!("{}{}", collection_name, &self.source[type_start..type_end]);
                        collection_annotation = Some(TypeAnnotation::new(
                            TypeAnnotationKind::Named(compact_type_spelling(&spelling)),
                            self.end(start),
                        ));
                    }
                }
            }
            let args = self.args()?;
            if is_array && args.len() != 1 {
                return self.error("Array(size) expects exactly one size argument");
            }
            let expression = invoke(receiver, constructor, args, self.end(start));
            return Ok(match collection_annotation {
                Some(annotation) => Expr::new(ExprKind::TypedCollection {
                    expression: Box::new(expression), annotation,
                }, self.end(start)),
                None => expression,
            });
        }
        if self.eat("super") {
            let method = if self.eat(".") {
                Some(self.ident()?)
            } else {
                None
            };
            let syntax = if self.at("(") {
                InvokeSyntax::Method
            } else {
                InvokeSyntax::Getter
            };
            let args = if syntax == InvokeSyntax::Method {
                self.args()?
            } else {
                Vec::new()
            };
            return Ok(Expr::new(
                ExprKind::Super(SuperExpr {
                    method,
                    args,
                    syntax,
                }),
                self.end(start),
            ));
        }
        if self.eat("(") {
            self.lines();
            let value = self.expr(0)?;
            self.lines();
            self.expect(")")?;
            return Ok(Expr::new(
                ExprKind::Grouped(Box::new(value)),
                self.end(start),
            ));
        }
        if self.eat("[") {
            self.lines();
            let mut items = Vec::new();
            while !self.at("]") {
                let item_start = self.peek().span.start;
                if self.eat(",") {
                    items.push(Expr::new(ExprKind::Null, Span::empty(item_start)));
                    self.lines();
                    continue;
                }
                let spread = self.eat("...");
                let item = if spread {
                    self.lines();
                    let value = self.expr(1)?;
                    Expr::new(ExprKind::Spread(Box::new(value)), self.end(item_start))
                } else {
                    self.expr(0)?
                };

                // List comprehensions deliberately reuse `for ... in` rather than
                // introducing a second collection-specific iterator syntax. They
                // are only recognized after the first element expression, so normal
                // list literals and destructuring remain unambiguous.
                self.lines();
                if items.is_empty() && !spread && self.eat("for") {
                    let mut clauses = Vec::new();
                    loop {
                        self.lines();
                        let clause_start = self.peek().span.start;
                        let binding = self.ident()?;
                        self.lines();
                        self.expect("in")?;
                        self.lines();
                        let iterable = self.expr(0)?;
                        let mut filters = Vec::new();
                        loop {
                            self.lines();
                            if !self.eat("if") {
                                break;
                            }
                            self.lines();
                            filters.push(self.expr(0)?);
                        }
                        clauses.push(ListComprehensionClause {
                            binding,
                            iterable,
                            filters,
                            span: self.end(clause_start),
                        });
                        self.lines();
                        if !self.eat("for") {
                            break;
                        }
                    }
                    self.lines();
                    self.expect("]")?;
                    return Ok(Expr::new(
                        ExprKind::ListComprehension {
                            element: Box::new(item),
                            clauses,
                        },
                        self.end(start),
                    ));
                }

                items.push(item);
                self.lines();
                if !self.eat(",") {
                    break;
                }
                self.lines();
            }
            self.expect("]")?;
            return Ok(Expr::new(ExprKind::List(items), self.end(start)));
        }
        if self.eat("{") {
            self.lines();
            let mut entries = Vec::new();
            while !self.at("}") {
                if self.eat("...") {
                    let spread_start = self.tokens[self.pos.saturating_sub(1)].span.start;
                    self.lines();
                    let value = self.expr(1)?;
                    let span = Span::new(spread_start, value.span.end);
                    entries.push(MapEntry {
                        key: Expr::new(ExprKind::Null, span),
                        value,
                        span,
                        spread: true,
                    });
                } else {
                    let key = if self.eat("[") {
                        let key = self.expr(0)?;
                        self.expect("]")?;
                        key
                    } else if self.peek().kind == Kind::Word {
                        let n = self.ident()?;
                        Expr::new(ExprKind::String(n.value.as_bytes().to_vec()), n.span)
                    } else if self.peek().kind == Kind::String {
                        self.string_expr()?
                    } else {
                        self.prefix()?
                    };
                    let value = if self.eat(":") {
                        self.lines();
                        self.expr(0)?
                    } else if let ExprKind::String(bytes) = &key.kind {
                        let target = Expr::new(ExprKind::Name(Spanned::new(
                            String::from_utf8_lossy(bytes).as_ref().into(), key.span)), key.span);
                        if self.eat("=") {
                            self.lines();
                            let value = self.expr(1)?;
                            let span = target.span.join(value.span);
                            Expr::new(ExprKind::Assign { target: Box::new(target), value: Box::new(value) }, span)
                        } else { target }
                    } else {
                        return self.error("expected `:` after object key");
                    };
                    entries.push(MapEntry {
                        span: key.span.join(value.span),
                        key,
                        value,
                        spread: false,
                    });
                }
                self.lines();
                if !self.eat(",") {
                    break;
                }
                self.lines();
            }
            self.expect("}")?;
            return Ok(Expr::new(ExprKind::Map(entries), self.end(start)));
        }
        if self.peek().kind == Kind::String {
            return self.string_expr();
        }
        if self.peek().kind == Kind::Number {
            let source = self.text();
            let normalized;
            let text = if source.as_bytes().contains(&b'_') {
                normalized = source.replace('_', "");
                normalized.as_str()
            } else {
                source
            };
            self.bump();
            let n = if text.starts_with("0x") || text.starts_with("0X") {
                u64::from_str_radix(&text[2..], 16).ok().map(|n| n as f64)
            } else if text.starts_with("0b") || text.starts_with("0B") {
                u64::from_str_radix(&text[2..], 2).ok().map(|n| n as f64)
            } else if text.starts_with("0o") || text.starts_with("0O") {
                u64::from_str_radix(&text[2..], 8).ok().map(|n| n as f64)
            } else {
                text.parse::<f64>().ok()
            };
            return n
                .map(|n| Expr::new(ExprKind::Number(n), self.end(start)))
                .ok_or_else(|| {
                    self.diagnostics.push(Diagnostic::error(
                        "NAPALM-P002",
                        "invalid number",
                        self.end(start),
                    ));
                });
        }
        let name = self.ident()?;
        let kind = match name.value.as_str() {
            "true" => ExprKind::Bool(true),
            "false" => ExprKind::Bool(false),
            "null" => ExprKind::Null,
            "this" => ExprKind::This,
            "construct" | "is" | "in" | "of" | "let" | "const" | "return" | "throw" | "class"
            | "concurrent" | "launch" | "shared"
            | "import" | "export" | "else" | "undefined" => {
                return self.error("unexpected keyword in expression");
            }
            _ => ExprKind::Name(name),
        };
        Ok(Expr::new(kind, self.end(start)))
    }
    fn string_expr(&mut self) -> Result<Expr> {
        let token = self.bump();
        let bytes = self.source.as_bytes();
        let template = bytes[token.span.start] == b'`';
        let mut i = token.span.start + 1;
        let end = token.span.end - 1;
        let mut segment = i;
        let mut parts = Vec::new();
        while i < end {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if template && bytes[i..].starts_with(b"${") {
                parts.push(StringPart::Bytes(self.decode(segment, i)?));
                let close = interpolation_end(bytes, i + 2, 1).ok_or(())?;
                let mut nested = Parser::new(self.source, i + 2, close, self.arena);
                nested.synthetic_span = self.synthetic_span;
                nested.generator = self.generator.clone();
                nested.constructor_properties = self.constructor_properties.take();
                nested.contracts = std::mem::take(&mut self.contracts);
                nested.class_summaries = std::mem::take(&mut self.class_summaries);
                nested.lines();
                let value = nested.expr(0);
                nested.lines();
                if nested.peek().kind != Kind::Eof {
                    let _: Result<()> = nested.error("unexpected tokens in template expression");
                }
                self.synthetic_span = nested.synthetic_span;
                self.constructor_properties = nested.constructor_properties;
                self.contracts = nested.contracts;
                self.class_summaries = nested.class_summaries;
                self.immutable.extend(nested.immutable);
                self.diagnostics.extend(nested.diagnostics);
                parts.push(StringPart::Expression(value?));
                i = close + 1;
                segment = i;
            } else {
                i += 1;
            }
        }
        let tail = self.decode(segment, end)?;
        let kind = if parts.is_empty() {
            ExprKind::String(tail)
        } else {
            parts.push(StringPart::Bytes(tail));
            ExprKind::InterpolatedString(parts)
        };
        Ok(Expr::new(kind, token.span))
    }
    fn decode(&mut self, start: usize, end: usize) -> Result<Vec<u8>> {
        let mut out = String::new();
        let mut chars = self.source[start..end].chars();
        while let Some(c) = chars.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            let Some(c) = chars.next() else {
                return self.error("unterminated escape");
            };
            match c {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '0' => out.push('\0'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'v' => out.push('\u{b}'),
                '\n' => {}
                '\r' => {
                    if chars.as_str().starts_with('\n') {
                        chars.next();
                    }
                }
                'x' | 'u' => {
                    let digits: String = if c == 'u' && chars.as_str().starts_with('{') {
                        chars.next();
                        let mut digits = String::new();
                        loop {
                            match chars.next() {
                                Some('}') => break,
                                Some(c) => digits.push(c),
                                None => return self.error("unterminated Unicode escape"),
                            }
                        }
                        digits
                    } else {
                        chars.by_ref().take(if c == 'x' { 2 } else { 4 }).collect()
                    };
                    let Some(code) = u32::from_str_radix(&digits, 16)
                        .ok()
                        .and_then(char::from_u32)
                    else {
                        return self.error("invalid Unicode escape");
                    };
                    out.push(code);
                }
                '\\' | '\'' | '"' | '`' | '$' => out.push(c),
                _ => return self.error(format!("unknown escape `\\{c}`")),
            }
        }
        Ok(out.into_bytes())
    }

    fn heritage_expr(&mut self) -> Result<Expr> {
        if self.peek().kind != Kind::Word {
            return self.expr(17);
        }
        let start = self.peek().span.start;
        let name = self.ident()?;
        let mut value = Expr::new(ExprKind::Name(name), self.end(start));
        while self.eat(".") {
            let name = self.ident()?;
            value = Expr::new(
                ExprKind::Invoke(InvokeExpr {
                    receiver: Some(Box::new(value)),
                    name,
                    args: Vec::new(),
                    syntax: InvokeSyntax::Getter,
                }),
                self.end(start),
            );
        }
        if self.at("<") {
            self.type_arguments()?;
        }
        if self.at("(") {
            let args = self.args()?;
            value = invoke(value, "call", args, self.end(start));
        }
        Ok(value)
    }

    fn class(
        &mut self,
        start: usize,
        is_foreign: bool,
        is_abstract: bool,
        default_export: bool,
    ) -> Result<Vec<Stmt>> {
        // A nested class owns its own `this`; its members must not declare fields
        // on the enclosing constructor's class.
        let enclosing_constructor_properties = self.constructor_properties.take();
        let name = if default_export && (self.at("{") || self.at("extends")) {
            Spanned::new("<default>".into(), self.peek().span)
        } else {
            self.ident()?
        };
        let type_params = self.type_parameter_names()?;
        if !type_params.is_empty() {
            self.generic_classes.insert(
                name.value.to_string(),
                type_params.iter().map(|param| param.value.to_string()).collect(),
            );
        }
        let superclass = if self.eat("extends") {
            Some(self.heritage_expr()?)
        } else {
            None
        };
        let mut implements = Vec::new();
        if self.eat("implements") {
            loop {
                self.lines();
                let contract = self.ident()?;
                if self.at(".") {
                    return self.error("a class can only implement interfaces and types declared in the same module");
                }
                if self.at("<") {
                    self.type_arguments()?;
                }
                implements.push(contract);
                if !self.eat(",") {
                    break;
                }
            }
        }
        self.lines();
        self.expect("{")?;
        self.separators();
        let mut methods = Vec::new();
        let mut fields = Vec::new();
        let mut initializers = Vec::new();
        let mut parameter_initializers = Vec::new();
        // Watchers are registered only after every ordinary instance field has
        // been initialized, regardless of their textual position in the class.
        // This prevents the watcher's first microtask from observing a partially
        // initialized instance.
        let mut watch_initializers = Vec::new();
        let mut static_initializers = Vec::new();
        let mut member_decorations = Vec::new();
        let mut decorator_arguments = Vec::new();
        let mut method_initializers = Vec::new();
        let mut static_method_initializers = Vec::new();
        let mut ast = DecoratorAst { next_span: &mut self.synthetic_span, anchor: name.span };
        let decorator_payload = ast.ident("payload");
        let decorator_parameter = ast.ident("payloadParameter");
        let mut constructor = None;
        let mut constructor_properties = Vec::new();
        let mut constructor_parameter_prefix = 0;
        // Instance properties with a field initializer / parameter property, and
        // plain declared fields that still need a constructor assignment.
        let mut initialized_properties = HashSet::<CompactString>::default();
        let mut uninitialized_fields = HashSet::<CompactString>::default();
        while !self.at("}") && self.peek().kind != Kind::Eof {
            let member_start = self.peek().span.start;
            let decorators = self.decorators()?;
            let decorated = !decorators.is_empty();
            let mut is_static = false;
            let mut foreign = false;
            let mut async_ = false;
            let mut type_only_member = false;
            loop {
                if self.eat("static") {
                    is_static = true;
                } else if self.eat("foreign") {
                    foreign = true;
                } else if self.eat("async") {
                    async_ = true;
                } else if self.eat("abstract") || self.eat("declare") {
                    type_only_member = true;
                } else if self.eat("public")
                    || self.eat("private")
                    || self.eat("protected")
                    || self.eat("readonly")
                    || self.eat("override")
                {
                } else {
                    break;
                }
            }

            // Napalm historically allowed Napalm-style class methods without a
            // keyword, while the TypeScript-like surface also accepts the explicit
            // `function name(...)` spelling used by ordinary declarations. Treat
            // `function` as a compatibility marker only; it does not change the
            // method ABI or AST representation.
            let explicit_function = self.eat("function");
            let generator = self.eat("*");
            if generator && async_ {
                return self.error("async generators are not supported");
            }

            // ES/TypeScript static initialization blocks map naturally to the
            // synthetic class initializer already used for static field values.
            if is_static && self.at("{") {
                if decorated {
                    return self.error("static blocks cannot be decorated");
                }
                if explicit_function || foreign || async_ || type_only_member {
                    return self.error("a static block cannot be foreign, async, abstract or declare");
                }
                let block = self.block()?;
                let StmtKind::Block(statements) = block.kind else { unreachable!() };
                static_initializers.extend(statements);
                self.separators();
                continue;
            }
            // Operator overloads deliberately reuse Napalm's existing method-symbol
            // ABI. The operator token becomes the method name (for example `+`),
            // so interpreter inline caches and the tracing JIT see an ordinary
            // virtual call rather than a second dispatch mechanism.
            if self.eat("operator") {
                if decorated {
                    return self.error("operator overloads cannot be decorated");
                }
                if explicit_function {
                    return self.error("`function` cannot prefix an operator overload");
                }
                if is_static || foreign || async_ || type_only_member {
                    return self.error("operator overloads must be concrete synchronous instance methods");
                }
                let spelling = self.text().to_owned();
                let Some(operator) = typescript_operator_name(&spelling) else {
                    return self.error(format!("unsupported overloadable operator '{spelling}'"));
                };
                self.bump();
                let params = self.params()?;
                let signature = match params.as_slice() {
                    [] if matches!(operator, OperatorName::Bang | OperatorName::Tilde | OperatorName::Minus) => {
                        MethodSignatureAst::PrefixOperator { operator }
                    }
                    [param] if !matches!(operator, OperatorName::Bang | OperatorName::Tilde) => {
                        MethodSignatureAst::InfixOperator { operator, param: param.clone() }
                    }
                    [] => {
                        return self.error(format!(
                            "operator '{}' is binary and requires one parameter",
                            operator.as_str()
                        ));
                    }
                    _ => {
                        return self.error(format!(
                            "operator '{}' accepts exactly {} parameter{}",
                            operator.as_str(),
                            if matches!(operator, OperatorName::Bang | OperatorName::Tilde) { 0 } else { 1 },
                            if matches!(operator, OperatorName::Bang | OperatorName::Tilde) { "s" } else { "" },
                        ));
                    }
                };
                let return_type = self.variable_annotation()?;
                if !self.at("{") {
                    return self.error("operator overloads require an implementation body");
                }
                let body = Some(self.function_body(params, return_type, member_start)?);
                methods.push(MethodDecl {
                    signature,
                    is_async: false,
                    is_static: false,
                    is_foreign: false,
                    is_constructor: false,
                    attributes: Vec::new(),
                    body,
                    span: self.end(member_start),
                });
                self.separators();
                continue;
            }

            // `computed name() { ... }` creates a lazy cached property. Its body
            // is compiled as the public getter itself; three hidden fixed-layout
            // fields hold the cached value, the reactive epoch at which it was
            // last validated and the VM's bookkeeping. They are what marks the getter as a
            // reactive-memoized function for the lowerer: the VM's call boundary
            // answers a still-valid read without running the body and collects
            // dependencies when it does run.
            //
            // `watch name() { ... }` stores a closure that the reactive runtime
            // schedules as a microtask and re-schedules when any dependency
            // read during the previous run changes.
            // Contextual keywords: `computed(...)` / `watch(...)` (or a
            // generic `<...>` list) right after the word is an ordinary method
            // named `computed` / `watch`.
            let modifier = |parser: &Self, word: &str| {
                parser.at(word) && !matches!(parser.nth_text(1), "(" | "<")
            };
            let reactive_member = if modifier(self, "computed") {
                self.bump();
                Some(true)
            } else if modifier(self, "watch") {
                self.bump();
                Some(false)
            } else {
                None
            };
            if let Some(is_computed) = reactive_member {
                if decorated {
                    return self.error("computed properties and watchers cannot be decorated");
                }
                if explicit_function {
                    return self.error("`function` cannot prefix a computed property or watcher");
                }
                if is_static || foreign || async_ || type_only_member {
                    return self.error("computed properties and watchers must be concrete synchronous instance members");
                }
                let member = self.ident()?;
                self.type_parameters()?;
                let params = self.params()?;
                if !params.is_empty() {
                    return self.error(if is_computed {
                        "a computed property takes no parameters"
                    } else {
                        "a watcher takes no parameters"
                    });
                }
                self.annotation()?;
                if !self.at("{") {
                    return self.error(if is_computed {
                        "a computed property requires a function body"
                    } else {
                        "a watcher requires a function body"
                    });
                }
                // Computed/watch bodies run under reactive machinery; keep
                // their result unconstrained.
                let body = self.function_body(Vec::new(), None, member_start)?;
                if is_computed {
                    let (hidden_fields, getter) =
                        synthesize_computed_property(&member, body, self.end(member_start));
                    fields.extend(hidden_fields);
                    methods.push(getter);
                } else {
                    let (field, initializer) = synthesize_watcher(&member, body);
                    fields.push(field);
                    watch_initializers.push(initializer);
                }
                self.separators();
                continue;
            }

            let access = if (self.at("get") || self.at("set")) && self.next_text() != "(" {
                let t = self.text();
                self.bump();
                Some(t)
            } else {
                None
            };
            let member = self.ident()?;
            let is_constructor = member.value == "constructor";
            let definite = !self.eat("?") && self.eat("!");
            self.type_parameters()?;
            if self.at("(") {
                let (params, parameter_properties) = self.params_with_properties(is_constructor)?;
                let body_params = params.clone();
                let return_type = self.variable_annotation()?;
                let signature = match access {
                    Some("get") if params.is_empty() => MethodSignatureAst::Getter { name: member },
                    Some("set") if params.len() == 1 => MethodSignatureAst::Setter {
                        name: member,
                        param: params[0].clone(),
                    },
                    Some(_) => {
                        return self.error("a getter takes no parameters; a setter takes one");
                    }
                    None => MethodSignatureAst::Method {
                        name: if is_constructor {
                            Spanned::new("new".into(), member.span)
                        } else {
                            member
                        },
                        params,
                    },
                };
                if generator && (is_constructor || access.is_some() || foreign || type_only_member) {
                    return self.error("generators require an ordinary implemented method");
                }
                if is_constructor && (is_static || async_ || access.is_some()) {
                    return self.error("a constructor cannot be static, async or an accessor");
                }
                if is_constructor && constructor.is_some() {
                    return self.error("a class has only one constructor implementation");
                }
                if !parameter_properties.is_empty() && !is_constructor {
                    return self.error("parameter properties are only valid on constructors");
                }
                if type_only_member || (!foreign && !self.at("{")) {
                    if decorated {
                        return self.error("decorated members require a concrete implementation");
                    }
                    if is_constructor {
                        return self.error("a constructor must have an implementation");
                    }
                    self.boundary()?;
                    self.separators();
                    continue;
                }
                if is_constructor {
                    for (property, annotation) in &parameter_properties {
                        initialized_properties.insert(property.value.clone());
                        let value = Expr::new(ExprKind::Name(property.clone()), property.span);
                        let (getter, setter, assignment) =
                            synthesize_class_property(property, false, Some(value));
                        fields.push(ClassFieldDecl {
                            storage: class_storage_ident(property, false),
                            annotation: annotation.clone(),
                            initializer: None,
                            is_static: false,
                        });
                        methods.push(getter);
                        methods.push(setter);
                        if let Some(assignment) = assignment {
                            parameter_initializers.push(assignment);
                        }
                    }
                }
                let body = if foreign {
                    self.boundary()?;
                    None
                } else {
                    if is_constructor {
                        self.constructor_properties = Some(Vec::new());
                    }
                    // Constructors always yield the new instance.
                    let return_type = return_type.filter(|_| !is_constructor);
                    let body = if generator {
                        self.generator_body(body_params, return_type, member_start)?
                    } else {
                        self.function_body(body_params, return_type, member_start)?
                    };
                    if is_constructor {
                        constructor_properties = self.constructor_properties.take().unwrap();
                        constructor_parameter_prefix = self.parameter_prefix_len;
                    }
                    Some(body)
                };
                if is_constructor {
                    constructor = Some(methods.len());
                }
                let mut method = MethodDecl {
                    signature,
                    is_async: async_,
                    is_static,
                    is_foreign: foreign,
                    is_constructor,
                    attributes: Vec::new(),
                    body,
                    span: self.end(member_start),
                };
                if decorated {
                    if is_constructor || foreign {
                        return self.error("constructors and foreign methods cannot be decorated");
                    }
                    if method.body.as_ref().is_some_and(|body| body.params.len() >= MAX_PARAMETERS) {
                        return self.error("decorated methods accept at most 15 arguments plus the receiver");
                    }
                    let mut ast = DecoratorAst { next_span: &mut self.synthetic_span, anchor: method.span };
                    let (wrapper, extra) = ast.decorate_method(&mut method, decorators,
                        &decorator_parameter, &mut decorator_arguments, &mut fields,
                        &mut member_decorations);
                    methods.push(wrapper);
                    if is_static {
                        static_method_initializers.push(extra);
                    } else {
                        method_initializers.push(extra);
                    }
                }
                methods.push(method);
            } else {
                if explicit_function || access.is_some() || async_ || foreign || is_constructor {
                    return self.error("expected a method parameter list");
                }
                let annotation = self.variable_annotation()?;
                let initializer = if self.eat("=") {
                    self.lines();
                    Some(self.expr(0)?)
                } else {
                    None
                };
                self.boundary()?;
                if type_only_member {
                    if decorated {
                        return self.error("decorated fields cannot be abstract or declare");
                    }
                    self.separators();
                    continue;
                }
                let mut extra = None;
                if !is_static {
                    if initializer.is_some() || decorated || definite {
                        initialized_properties.insert(member.value.clone());
                    } else {
                        uninitialized_fields.insert(member.value.clone());
                    }
                }
                let initializer = if decorated {
                    let mut ast = DecoratorAst { next_span: &mut self.synthetic_span, anchor: member.span };
                    let (value, callbacks) = ast.decorate_field(&member, is_static, initializer, decorators,
                        &decorator_parameter, &mut decorator_arguments, &mut fields,
                        &mut member_decorations);
                    extra = Some(callbacks);
                    Some(value)
                } else {
                    initializer
                };
                fields.push(ClassFieldDecl {
                    storage: class_storage_ident(&member, is_static),
                    annotation,
                    initializer: initializer.clone(),
                    is_static,
                });
                // Runtime instance/static storage is already born as null. An absent
                // source initializer therefore means "uninitialized", not an explicit
                // assignment of null to the declared type. Keeping those states distinct
                // lets `width: number;` be initialized by the constructor without weakening
                // the type of later writes to `number | null`.
                let (getter, setter, assignment) =
                    synthesize_class_property(&member, is_static, initializer);
                methods.push(getter);
                methods.push(setter);
                if let Some(assignment) = assignment {
                    if is_static {
                        static_initializers.push(assignment);
                    } else {
                        initializers.push(assignment);
                    }
                }
                if let Some(extra) = extra {
                    if is_static {
                        static_initializers.push(extra);
                    } else {
                        initializers.push(extra);
                    }
                }
            }
            self.separators();
        }
        self.expect("}")?;
        // Infer public fields only after seeing the complete class, so an explicit
        // field/accessor wins regardless of whether it precedes the constructor.
        let mut property_names = methods.iter()
            .filter(|method| !method.is_static)
            .filter_map(|method| match &method.signature {
                MethodSignatureAst::Getter { name } | MethodSignatureAst::Setter { name, .. } => {
                    Some(name.value.clone())
                }
                _ => None,
            })
            .collect::<HashSet<_>>();
        let method_names = methods.iter()
            .filter(|method| !method.is_static && !method.is_constructor)
            .filter_map(|method| match &method.signature {
                MethodSignatureAst::Method { name, .. } => Some(name.value.clone()),
                _ => None,
            })
            .collect::<HashSet<_>>();
        // `None` when the superclass is not a class declared earlier in this
        // module; its members are then unknown and contract checks stay lenient.
        let super_summary = match superclass.as_ref().map(|expr| &expr.kind) {
            None => Some(ClassSummary::default()),
            Some(ExprKind::Name(parent)) => self.class_summaries.get(parent.value.as_str()).cloned(),
            Some(_) => None,
        };
        let contract_fields = self.implemented_contract_fields(&implements);
        let mut conflicting = HashSet::<CompactString>::default();
        // Contract fields become ordinary class properties (fixed storage plus
        // accessors) unless the class or a known ancestor already declares them.
        for (field, generic, contract) in &contract_fields {
            let field_name = &field.name.value;
            let inherited = super_summary.as_ref().is_some_and(|summary| summary.properties.contains(field_name));
            if property_names.contains(field_name) || inherited {
                continue;
            }
            if method_names.contains(field_name)
                || super_summary.as_ref().is_some_and(|summary| summary.methods.contains(field_name))
            {
                self.diagnostics.push(Diagnostic::error(
                    "NAPALM-P001",
                    format!("method `{field_name}` of class `{}` conflicts with field `{field_name}` of `{contract}`", name.value),
                    name.span,
                ));
                conflicting.insert(field_name.clone());
                continue;
            }
            let annotation = if *generic {
                None
            } else if field.optional && !self.annotation_allows_null(&field.annotation, 0) {
                let span = field.annotation.span;
                Some(TypeAnnotation::new(
                    TypeAnnotationKind::Union(vec![
                        field.annotation.clone(),
                        TypeAnnotation::new(TypeAnnotationKind::Null, span),
                    ]),
                    span,
                ))
            } else {
                Some(field.annotation.clone())
            };
            // Synthesized members need spans unique to this class: spans are
            // binding identities, and several classes may implement one contract.
            let member = Spanned::new(field_name.clone(), Span::empty(self.synthetic_span));
            self.synthetic_span += 1;
            fields.push(ClassFieldDecl {
                storage: class_storage_ident(&member, false),
                annotation,
                initializer: None,
                is_static: false,
            });
            let (getter, setter, _) = synthesize_class_property(&member, false, None);
            methods.push(getter);
            methods.push(setter);
            property_names.insert(field_name.clone());
            uninitialized_fields.insert(field_name.clone());
        }
        // Required contract fields (neither `?` nor nullable) must be assigned
        // by a field initializer, a parameter property or the constructor.
        let mut initialized = super_summary.as_ref().map(|summary| summary.initialized.clone()).unwrap_or_default();
        initialized.extend(initialized_properties);
        initialized.extend(constructor_properties.iter().map(|property| property.value.clone()));
        initialized.extend(property_names.iter().filter(|property| !uninitialized_fields.contains(*property)).cloned());
        let mut pending = ScratchVec::<(CompactString, String)>::new();
        let inherited_pending = super_summary.as_ref().map(|summary| summary.pending.clone()).unwrap_or_default();
        let required = contract_fields
            .iter()
            .filter(|(field, ..)| {
                !field.optional
                    && !conflicting.contains(&field.name.value)
                    && !self.annotation_allows_null(&field.annotation, 0)
            })
            .map(|(field, _, contract)| (field.name.value.clone(), contract.clone()));
        for (field, contract) in inherited_pending.into_iter().chain(required.collect::<Vec<_>>()) {
            if !initialized.contains(&field) && !pending.iter().any(|(pending, _)| pending == &field) {
                pending.push((field, contract));
            }
        }
        if super_summary.is_some() && !is_abstract {
            for (field, contract) in pending.drain(..) {
                self.diagnostics.push(Diagnostic::error(
                    "NAPALM-P001",
                    format!(
                        "class `{}` must initialize required field `{field}` of `{contract}` in its constructor",
                        name.value
                    ),
                    name.span,
                ));
            }
        }
        for property in constructor_properties {
            // Reassigning a data property of a known ancestor must reach the
            // inherited storage; a second backing field would shadow it.
            if super_summary.as_ref().is_some_and(|summary| summary.data_properties.contains(&property.value)) {
                continue;
            }
            if !property_names.insert(property.value.clone()) {
                continue;
            }
            fields.push(ClassFieldDecl {
                storage: class_storage_ident(&property, false),
                annotation: None,
                initializer: None,
                is_static: false,
            });
            let (getter, setter, _) = synthesize_class_property(&property, false, None);
            methods.push(getter);
            methods.push(setter);
        }
        let mut summary = super_summary.clone().unwrap_or_default();
        summary.properties.extend(property_names);
        summary.methods.extend(method_names);
        summary.data_properties.extend(
            fields
                .iter()
                .filter(|field| !field.is_static)
                .filter_map(|field| field.storage.value.strip_prefix('_'))
                .map(CompactString::from),
        );
        summary.initialized = initialized;
        summary.pending = pending.into();
        if super_summary.is_some() {
            self.class_summaries.insert(name.value.to_string(), summary);
        } else {
            // Unknown ancestry: subclasses must not be validated against it.
            self.class_summaries.remove(name.value.as_str());
        }
        initializers.splice(0..0, method_initializers);
        let has_initializers =
            !initializers.is_empty() || !parameter_initializers.is_empty() || !watch_initializers.is_empty();
        if has_initializers && constructor.is_none() && superclass.is_some() {
            // A derived class without an explicit constructor inherits every
            // superclass constructor. The lowerer synthesizes one forwarding
            // initializer per inherited arity (`super(...args)`), then runs
            // these field initializers through `INHERITED_FIELD_INITIALIZER`.
            let mut statements = Vec::with_capacity(initializers.len() + watch_initializers.len());
            statements.append(&mut initializers);
            // Register effects last so their initial microtask observes the
            // fully initialized object state.
            statements.append(&mut watch_initializers);
            methods.push(MethodDecl {
                signature: MethodSignatureAst::Method {
                    name: Spanned::new(INHERITED_FIELD_INITIALIZER.into(), name.span),
                    params: Vec::new(),
                },
                is_constructor: false,
                is_static: false,
                is_foreign: false,
                is_async: false,
                attributes: Vec::new(),
                body: Some(FunctionBody {
                    params: Vec::new(),
                    param_types: Vec::new(),
                    return_type: None,
                    kind: FunctionBodyKind::Statements(statements),
                    span: self.end(start),
                }),
                span: self.end(start),
            });
        } else if has_initializers {
            if constructor.is_none() {
                constructor = Some(methods.len());
                let statements = Vec::new();
                methods.push(MethodDecl {
                    signature: MethodSignatureAst::Method {
                        name: Spanned::new("new".into(), name.span),
                        params: Vec::new(),
                    },
                    is_constructor: true,
                    is_static: false,
                    is_foreign: false,
                    is_async: false,
                    attributes: Vec::new(),
                    body: Some(FunctionBody {
                        params: Vec::new(),
                        param_types: Vec::new(),
                        return_type: None,
                        kind: FunctionBodyKind::Statements(statements),
                        span: self.end(start),
                    }),
                    span: self.end(start),
                });
            }
            let method: &mut MethodDecl = &mut methods[constructor.unwrap()];
            if let Some(FunctionBody {
                kind: FunctionBodyKind::Statements(statements),
                ..
            }) = &mut method.body
            {
                let offset = if superclass.is_some() {
                    match statements.iter().position(|s| matches!(&s.kind, StmtKind::Expression(Expr { kind: ExprKind::Super(_), .. }))) {
                        Some(i) => i+1,
                        None => return self.error("a derived constructor with fields must call super() directly before initializing fields"),
                    }
                } else {
                    // Parameter properties read the parameters after their
                    // defaults and destructuring have been applied.
                    constructor_parameter_prefix
                };
                let mut constructor_initializers = Vec::with_capacity(
                    parameter_initializers.len() + initializers.len() + watch_initializers.len(),
                );
                constructor_initializers.append(&mut parameter_initializers);
                constructor_initializers.append(&mut initializers);
                // Register effects last so their initial microtask observes the
                // fully initialized object state.
                constructor_initializers.append(&mut watch_initializers);
                statements.splice(offset..offset, constructor_initializers);
            }
        }
        let has_static_init = !static_initializers.is_empty();
        if has_static_init {
            methods.push(MethodDecl {
                signature: MethodSignatureAst::Method {
                    name: Spanned::new("<initialize-fields>".into(), name.span),
                    params: Vec::new(),
                },
                is_constructor: false,
                is_static: true,
                is_async: false,
                is_foreign: false,
                attributes: Vec::new(),
                body: Some(FunctionBody {
                    params: Vec::new(),
                    param_types: Vec::new(),
                    return_type: None,
                    kind: FunctionBodyKind::Statements(static_initializers),
                    span: self.end(start),
                }),
                span: self.end(start),
            });
        }
        crate::napalm_front::synthesize_not_equal(name.span, &mut methods);
        let class = ClassDecl {
            name: name.clone(),
            superclass,
            is_foreign,
            attributes: Vec::new(),
            implements,
            type_params,
            fields,
            methods,
        };
        let mut out = vec![Stmt {
            kind: StmtKind::Class(class),
            span: self.end(start),
        }];
        member_decorations.extend(static_method_initializers);
        if !member_decorations.is_empty() {
            let span = self.end(start);
            let mut ast = DecoratorAst { next_span: &mut self.synthetic_span, anchor: span };
            let decorate = ast.ident("decorateMembers");
            out.insert(0, ast.variable(&decorator_payload, Expr::new(ExprKind::List(decorator_arguments), span)));
            let StmtKind::Class(class) = &mut out[1].kind else { unreachable!() };
            class.methods.push(ast.method(decorate.clone(), vec![decorator_parameter],
                member_decorations, true));
            out.push(ast.expression(invoke(ast.read(&name), &decorate.value,
                vec![ast.read(&decorator_payload)], span)));
        }
        if has_static_init {
            out.push(Stmt {
                kind: StmtKind::Expression(invoke(
                    Expr::new(ExprKind::Name(name), self.end(start)),
                    "<initialize-fields>",
                    Vec::new(),
                    self.end(start),
                )),
                span: self.end(start),
            });
        }
        self.constructor_properties = enclosing_constructor_properties;
        Ok(out)
    }
}


fn typescript_operator_name(spelling: &str) -> Option<OperatorName> {
    Some(match spelling {
        "!" => OperatorName::Bang,
        "~" => OperatorName::Tilde,
        "-" => OperatorName::Minus,
        "+" => OperatorName::Plus,
        "*" => OperatorName::Star,
        "**" => OperatorName::Power,
        "/" => OperatorName::Slash,
        "%" => OperatorName::Percent,
        "<<" => OperatorName::ShiftLeft,
        ">>" => OperatorName::ShiftRight,
        "&" => OperatorName::Ampersand,
        "^" => OperatorName::Caret,
        "|" => OperatorName::Pipe,
        "<" => OperatorName::Less,
        "<=" => OperatorName::LessEqual,
        ">" => OperatorName::Greater,
        ">=" => OperatorName::GreaterEqual,
        "==" | "===" => OperatorName::EqualEqual,
        "!=" | "!==" => OperatorName::BangEqual,
        _ => return None,
    })
}

fn reactive_static_call(name: &str, args: Vec<Expr>, span: Span) -> Expr {
    invoke(
        Expr::new(
            ExprKind::Name(Spanned::new("__Reactive".into(), span)),
            span,
        ),
        name,
        args,
        span,
    )
}

fn hidden_reactive_field(member: &Ident, kind: &str) -> Ident {
    Spanned::new(compact_str::format_compact!("__reactive_{kind}${}", member.value), member.span)
}

fn instance_field_expr(storage: &Ident) -> Expr {
    Expr::new(ExprKind::Field(storage.clone()), storage.span)
}

/// Hidden storage of a `computed` property, in slot order: its cached value,
/// the reactive epoch at which that value was last known to be current, and
/// the VM's observer record. The lowerer pairs them with the getter of the
/// same name by these exact spellings.
pub(crate) const COMPUTED_HIDDEN_FIELDS: [&str; 3] = ["cache", "epoch", "state"];

pub(crate) fn computed_hidden_field_name(kind: &str, member: &str) -> compact_str::CompactString {
    compact_str::format_compact!("__reactive_computed_{kind}${member}")
}

fn synthesize_computed_property(
    member: &Ident,
    body: FunctionBody,
    span: Span,
) -> ([ClassFieldDecl; 3], MethodDecl) {
    let hidden = |storage: compact_str::CompactString| ClassFieldDecl {
        storage: Spanned::new(storage, member.span),
        annotation: None,
        initializer: None,
        is_static: false,
    };
    let getter = MethodDecl {
        signature: MethodSignatureAst::Getter { name: member.clone() },
        is_async: false,
        is_static: false,
        is_foreign: false,
        is_constructor: false,
        attributes: Vec::new(),
        body: Some(body),
        span,
    };
    (COMPUTED_HIDDEN_FIELDS.map(|kind| hidden(computed_hidden_field_name(kind, &member.value))), getter)
}

fn synthesize_watcher(
    member: &Ident,
    body: FunctionBody,
) -> (ClassFieldDecl, Stmt) {
    let storage = hidden_reactive_field(member, "watch");
    let span = member.span;
    let closure = Expr::new(ExprKind::Closure(body), span);
    let target = instance_field_expr(&storage);
    let initializer = Stmt {
        kind: StmtKind::Expression(Expr::new(
            ExprKind::Assign {
                target: Box::new(target),
                value: Box::new(reactive_static_call("__registerWatcher", vec![closure], span)),
            },
            span,
        )),
        span,
    };
    (
        ClassFieldDecl {
            storage,
            annotation: None,
            initializer: None,
            is_static: false,
        },
        initializer,
    )
}

/// Queue every `Name<...>` spelling inside a type's text; non-generic names
/// are ignored by the instantiation loop.
fn queue_generic_uses(text: &str, span: Span, work: &mut Vec<(String, Span)>) {
    let mut cursor = 0;
    while let Some(found) = text[cursor..].find('<') {
        let open = cursor + found;
        let start = text[..open]
            .rfind(|ch: char| !(ch == '_' || ch == '$' || ch.is_ascii_alphanumeric()))
            .map_or(0, |index| index + 1);
        if start < open {
            if let Some(end) = matching_angle(text, open) {
                work.push((text[start..=end].to_owned(), span));
            }
        }
        cursor = open + 1;
    }
}

/// Index of the `>` closing the `<` at `open` (`=>` arrows do not close).
fn matching_angle(source: &str, open: usize) -> Option<usize> {
    const MAX_TYPE_ARGUMENTS_BYTES: usize = 1024;
    let bytes = source.as_bytes();
    let mut depth = 0usize;
    for index in open..bytes.len().min(open + MAX_TYPE_ARGUMENTS_BYTES) {
        match bytes[index] {
            b'<' => depth += 1,
            b'>' if index > 0 && bytes[index - 1] == b'=' => {}
            b'>' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(index);
                }
            }
            _ => {}
        }
    }
    None
}

/// Canonical name of a generic contract instantiation: no whitespace, so
/// `Pair<number, string>` and `Pair<number,string>` are the same contract.
pub(crate) fn compact_type_spelling(spelling: &str) -> String {
    spelling.chars().filter(|ch| !ch.is_whitespace()).collect()
}

/// Capitalized identifiers in a type argument that are not known types,
/// contracts or classes are type parameters of an enclosing generic
/// declaration/function; they are erased to `any`.
fn erase_unknown_type_parameters(argument: &str, known: &HashSet<String>) -> String {
    const BUILTIN: &[&str] = &[
        "ConcurrentMap", "ConcurrentSet", "Number", "String", "Boolean", "Array", "List", "Map", "Set", "Promise", "Event",
        "Emitter", "Channel", "Receiver", "Date", "Function", "Fn", "Object", "Range", "Fiber",
        "Record", "Proxy", "Bytes", "ByteBuffer",
    ];
    let mut out = String::with_capacity(argument.len());
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        let parameter = word.chars().next().is_some_and(|ch| ch.is_ascii_uppercase())
            && !BUILTIN.contains(&word.as_str())
            && !known.contains(word.as_str());
        out.push_str(if parameter { "any" } else { word });
        word.clear();
    };
    for ch in argument.chars() {
        if ch == '_' || ch == '$' || ch.is_ascii_alphanumeric() {
            word.push(ch);
        } else {
            flush(&mut word, &mut out);
            out.push(ch);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// Whether a contract field annotation refers to one of the contract's own
/// generic parameters (erased to `any` on the implementing class).
fn annotation_mentions(annotation: &TypeAnnotation, names: &[String]) -> bool {
    use TypeAnnotationKind as K;

    if names.is_empty() {
        return false;
    }
    match &annotation.kind {
        K::Named(text) | K::Opaque(text) => text
            .split(|ch: char| !(ch == '_' || ch == '$' || ch.is_ascii_alphanumeric()))
            .any(|word| names.iter().any(|name| name == word)),
        K::List(Some(inner)) | K::Set(Some(inner)) | K::BuiltinGeneric(_, Some(inner)) => {
            annotation_mentions(inner, names)
        }
        K::GenericMap(key, value) => annotation_mentions(key, names) || annotation_mentions(value, names),
        K::Union(parts) => parts.iter().any(|part| annotation_mentions(part, names)),
        K::Object(fields) => fields.iter().any(|field| annotation_mentions(&field.annotation, names)),
        _ => false,
    }
}

/// Structural annotation equality that ignores source spans.
fn same_annotation(left: &TypeAnnotation, right: &TypeAnnotation) -> bool {
    use TypeAnnotationKind as K;

    fn same_optional(left: &Option<Box<TypeAnnotation>>, right: &Option<Box<TypeAnnotation>>) -> bool {
        match (left, right) {
            (Some(left), Some(right)) => same_annotation(left, right),
            (None, None) => true,
            _ => false,
        }
    }
    match (&left.kind, &right.kind) {
        (K::List(left), K::List(right)) | (K::Set(left), K::Set(right)) => same_optional(left, right),
        (K::BuiltinGeneric(left_name, left), K::BuiltinGeneric(right_name, right)) => {
            left_name == right_name && same_optional(left, right)
        }
        (K::GenericMap(left_key, left_value), K::GenericMap(right_key, right_value)) => {
            same_annotation(left_key, right_key) && same_annotation(left_value, right_value)
        }
        (K::Union(left), K::Union(right)) => {
            left.len() == right.len() && left.iter().zip(right).all(|(left, right)| same_annotation(left, right))
        }
        (K::Object(left), K::Object(right)) => {
            left.len() == right.len()
                && left.iter().zip(right).all(|(left, right)| {
                    left.name.value == right.name.value
                        && left.optional == right.optional
                        && left.readonly == right.readonly
                        && same_annotation(&left.annotation, &right.annotation)
                })
        }
        (left, right) => left == right,
    }
}

/// Convert a TypeScript-style class property into the existing Napalm-compatible
/// AST representation: fixed storage plus ordinary getter/setter methods. This
/// keeps all field layout, GC and JIT machinery unchanged while the surface
/// syntax becomes Napalm/TypeScript-like.
fn class_storage_ident(property: &Ident, is_static: bool) -> Ident {
    Spanned::new(
        if is_static {
            compact_str::format_compact!("__{}", property.value)
        } else {
            compact_str::format_compact!("_{}", property.value)
        },
        property.span,
    )
}

fn synthesize_class_property(
    member: &Ident,
    is_static: bool,
    initializer: Option<Expr>,
) -> (MethodDecl, MethodDecl, Option<Stmt>) {
    let storage = Spanned::new(
        compact_str::format_compact!("{}{}", if is_static { "__" } else { "_" }, member.value),
        member.span,
    );
    let field = Expr::new(
        if is_static {
            ExprKind::StaticField(storage)
        } else {
            ExprKind::Field(storage)
        },
        member.span,
    );
    let param = Spanned::new("<value>".into(), member.span);
    // The accessors carry no explicit result annotation: the backing field's
    // declared type already types the LoadField, and return-type inference
    // propagates it to every statically resolved caller.
    let read = FunctionBody {
        params: Vec::new(),
        param_types: Vec::new(),
        return_type: None,
        kind: FunctionBodyKind::Expression(Box::new(field.clone())),
        span: member.span,
    };
    let write = FunctionBody {
        params: Vec::new(),
        param_types: Vec::new(),
        return_type: None,
        kind: FunctionBodyKind::Expression(Box::new(Expr::new(
            ExprKind::Assign {
                target: Box::new(field.clone()),
                value: Box::new(Expr::new(ExprKind::Name(param.clone()), member.span)),
            },
            member.span,
        ))),
        span: member.span,
    };
    let getter = MethodDecl {
        signature: MethodSignatureAst::Getter {
            name: member.clone(),
        },
        body: Some(read),
        is_static,
        is_async: false,
        is_foreign: false,
        is_constructor: false,
        attributes: Vec::new(),
        span: member.span,
    };
    let setter = MethodDecl {
        signature: MethodSignatureAst::Setter {
            name: member.clone(),
            param,
        },
        body: Some(write),
        is_static,
        is_async: false,
        is_foreign: false,
        is_constructor: false,
        attributes: Vec::new(),
        span: member.span,
    };
    let assignment = initializer.map(|initializer| Stmt {
        kind: StmtKind::Expression(Expr::new(
            ExprKind::Assign {
                target: Box::new(field),
                value: Box::new(initializer),
            },
            member.span,
        )),
        span: member.span,
    });
    (getter, setter, assignment)
}

fn enum_name_expr(enum_name: &Ident, span: Span) -> Expr {
    Expr::new(
        ExprKind::Name(Spanned::new(enum_name.value.clone(), span)),
        span,
    )
}

fn enum_string_key(name: &str, span: Span) -> Expr {
    Expr::new(ExprKind::String(name.as_bytes().to_vec()), span)
}

fn enum_dynamic_target(enum_name: &Ident, key: Expr, span: Span) -> Expr {
    Expr::new(
        ExprKind::Subscript {
            receiver: Box::new(enum_name_expr(enum_name, span)),
            args: vec![key],
        },
        span,
    )
}

fn enum_member_target(enum_name: &Ident, member: &str, span: Span) -> Expr {
    enum_dynamic_target(enum_name, enum_string_key(member, span), span)
}

fn enum_member_read(enum_name: &Ident, member: &str, span: Span) -> Expr {
    enum_member_target(enum_name, member, span)
}

fn enum_initializer_kind(
    expr: &Expr,
    prior: &HashMap<String, EnumMemberValueKind>,
) -> EnumMemberValueKind {
    match &expr.kind {
        ExprKind::String(_) => EnumMemberValueKind::String,
        ExprKind::Number(_) => EnumMemberValueKind::NumericConstant,
        ExprKind::Name(name) => prior
            .get(name.value.as_str())
            .copied()
            .unwrap_or(EnumMemberValueKind::ComputedNumeric),
        ExprKind::Grouped(inner) => enum_initializer_kind(inner, prior),
        ExprKind::Unary { operator, operand } => {
            let operand = enum_initializer_kind(operand, prior);
            if operand == EnumMemberValueKind::NumericConstant
                && matches!(operator, UnaryOp::Negate | UnaryOp::Complement)
            {
                EnumMemberValueKind::NumericConstant
            } else {
                EnumMemberValueKind::ComputedNumeric
            }
        }
        ExprKind::Binary { left, operator, right } => {
            let left = enum_initializer_kind(left, prior);
            let right = enum_initializer_kind(right, prior);
            if left == EnumMemberValueKind::NumericConstant
                && right == EnumMemberValueKind::NumericConstant
                && matches!(
                    operator,
                    BinaryOp::Power
                        | BinaryOp::Multiply
                        | BinaryOp::Divide
                        | BinaryOp::Modulo
                        | BinaryOp::Add
                        | BinaryOp::Subtract
                        | BinaryOp::ShiftLeft
                        | BinaryOp::ShiftRight
                        | BinaryOp::BitAnd
                        | BinaryOp::BitXor
                        | BinaryOp::BitOr
                )
            {
                EnumMemberValueKind::NumericConstant
            } else {
                EnumMemberValueKind::ComputedNumeric
            }
        }
        _ => EnumMemberValueKind::ComputedNumeric,
    }
}

fn rewrite_enum_member_references(
    expr: &mut Expr,
    enum_name: &Ident,
    members: &HashSet<String>,
    current_member: &str,
) {
    match &mut expr.kind {
        ExprKind::Mx(_) => {}
        ExprKind::Name(name) if name.value != current_member && members.contains(name.value.as_str()) => {
            let member = name.value.clone();
            let span = name.span;
            *expr = enum_member_read(enum_name, &member, span);
        }
        ExprKind::Unary { operand, .. }
        | ExprKind::TypedCollection { expression: operand, .. }
        | ExprKind::Grouped(operand)
        | ExprKind::GeneratorYield { value: operand, .. }
        | ExprKind::Await(operand)
        | ExprKind::TypeOf(operand)
        | ExprKind::Launch(operand)
        | ExprKind::DestructureCheck { source: operand, .. }
        | ExprKind::Spread(operand) => {
            rewrite_enum_member_references(operand, enum_name, members, current_member);
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Logical { left, right, .. }
        | ExprKind::DestructureGet { source: left, key: right }
        | ExprKind::DestructureRest { source: left, key: right } => {
            rewrite_enum_member_references(left, enum_name, members, current_member);
            rewrite_enum_member_references(right, enum_name, members, current_member);
        }
        ExprKind::Conditional { condition, then_expr, else_expr } => {
            rewrite_enum_member_references(condition, enum_name, members, current_member);
            rewrite_enum_member_references(then_expr, enum_name, members, current_member);
            rewrite_enum_member_references(else_expr, enum_name, members, current_member);
        }
        ExprKind::Assign { target, value }
        | ExprKind::Update { target, value, .. }
        | ExprKind::LogicalAssign { target, value, .. } => {
            rewrite_enum_member_references(target, enum_name, members, current_member);
            rewrite_enum_member_references(value, enum_name, members, current_member);
        }
        ExprKind::Invoke(invoke) => {
            if let Some(receiver) = &mut invoke.receiver {
                rewrite_enum_member_references(receiver, enum_name, members, current_member);
            }
            for arg in &mut invoke.args {
                rewrite_enum_member_references(arg, enum_name, members, current_member);
            }
        }
        ExprKind::Subscript { receiver, args } => {
            rewrite_enum_member_references(receiver, enum_name, members, current_member);
            for arg in args {
                rewrite_enum_member_references(arg, enum_name, members, current_member);
            }
        }
        ExprKind::List(items) => {
            for item in items {
                rewrite_enum_member_references(item, enum_name, members, current_member);
            }
        }
        ExprKind::ListComprehension { element, clauses } => {
            for clause in clauses {
                rewrite_enum_member_references(
                    &mut clause.iterable, enum_name, members, current_member,
                );
                for filter in &mut clause.filters {
                    rewrite_enum_member_references(filter, enum_name, members, current_member);
                }
            }
            rewrite_enum_member_references(element, enum_name, members, current_member);
        }
        ExprKind::Map(entries) => {
            for entry in entries {
                rewrite_enum_member_references(&mut entry.key, enum_name, members, current_member);
                rewrite_enum_member_references(&mut entry.value, enum_name, members, current_member);
            }
        }
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expression(value) = part {
                    rewrite_enum_member_references(value, enum_name, members, current_member);
                }
            }
        }
        ExprKind::OptionalChain { base, segments } => {
            rewrite_enum_member_references(base, enum_name, members, current_member);
            for segment in segments {
                match segment {
                    OptionalChainSegment::Property { call_args, .. } => {
                        if let Some(args) = call_args {
                            for arg in args {
                                rewrite_enum_member_references(arg, enum_name, members, current_member);
                            }
                        }
                    }
                    OptionalChainSegment::Subscript { key, .. } => {
                        rewrite_enum_member_references(key, enum_name, members, current_member);
                    }
                    OptionalChainSegment::Call { args, .. } => {
                        for arg in args {
                            rewrite_enum_member_references(arg, enum_name, members, current_member);
                        }
                    }
                }
            }
        }
        ExprKind::Closure(_)
        | ExprKind::AsyncClosure(_)
        | ExprKind::ConcurrentClosure(_)
        | ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Number(_)
        | ExprKind::String(_)
        | ExprKind::Name(_)
        | ExprKind::Field(_)
        | ExprKind::StaticField(_)
        | ExprKind::This
        | ExprKind::Super(_) => {}
    }
}

struct DecoratorAst<'a> {
    next_span: &'a mut usize,
    anchor: Span,
}

impl DecoratorAst<'_> {
    fn method(&mut self, name: Ident, params: Vec<Ident>, statements: Vec<Stmt>, is_static: bool) -> MethodDecl {
        let span = self.span();
        MethodDecl {
            signature: MethodSignatureAst::Method { name, params: params.clone() },
            is_async: false,
            is_static,
            is_foreign: false,
            is_constructor: false,
            attributes: Vec::new(),
            body: Some(FunctionBody {
                param_types: vec![None; params.len()],
                return_type: None,
                params,
                kind: FunctionBodyKind::Statements(statements),
                span,
            }),
            span,
        }
    }

    fn static_read(&self, name: &Ident) -> Expr {
        Expr::new(ExprKind::StaticField(name.clone()), self.anchor)
    }

    fn store_static(&self, name: &Ident, value: Expr) -> Stmt {
        self.expression(Expr::new(ExprKind::Assign {
            target: Box::new(self.static_read(name)),
            value: Box::new(value),
        }, self.anchor))
    }

    fn state_field(&mut self, role: &str, fields: &mut Vec<ClassFieldDecl>) -> Ident {
        let mut name = self.ident(role);
        name.value = compact_str::format_compact!("__{}", name.value);
        fields.push(ClassFieldDecl {
            storage: name.clone(), annotation: None, initializer: None, is_static: true,
        });
        name
    }

    fn save_decorators(&self, decorators: Vec<Expr>, payload: &Ident, arguments: &mut Vec<Expr>) -> Vec<Expr> {
        decorators.into_iter().map(|decorator| {
            let index = arguments.len();
            arguments.push(decorator);
            Expr::new(ExprKind::Subscript {
                receiver: Box::new(self.read(payload)),
                args: vec![Expr::new(ExprKind::Number(index as f64), self.anchor)],
            }, self.anchor)
        }).collect()
    }

    fn decorate_method(&mut self, original: &mut MethodDecl, decorators: Vec<Expr>,
        payload: &Ident, arguments: &mut Vec<Expr>, fields: &mut Vec<ClassFieldDecl>,
        setup: &mut Vec<Stmt>) -> (MethodDecl, Stmt)
    {
        let signature = original.signature.clone();
        let (public, kind) = match &signature {
            MethodSignatureAst::Method { name, .. } => (name.clone(), "method"),
            MethodSignatureAst::Getter { name } => (name.clone(), "getter"),
            MethodSignatureAst::Setter { name, .. } => (name.clone(), "setter"),
            _ => unreachable!("only named members reach decorator synthesis"),
        };
        let hidden = self.ident("originalMethod");
        match &mut original.signature {
            MethodSignatureAst::Method { name, .. }
            | MethodSignatureAst::Getter { name }
            | MethodSignatureAst::Setter { name, .. } => *name = hidden.clone(),
            _ => unreachable!(),
        }
        let receiver = self.ident("methodReceiver");
        let params = original.body.as_ref().expect("concrete method").params.clone();
        let call_args: Vec<_> = params.iter().map(|param| self.read(param)).collect();
        let original_call = match kind {
            "getter" => Expr::new(ExprKind::Invoke(InvokeExpr {
                receiver: Some(Box::new(self.read(&receiver))), name: hidden.clone(),
                args: Vec::new(), syntax: InvokeSyntax::Getter,
            }), self.anchor),
            "setter" => Expr::new(ExprKind::Assign {
                target: Box::new(Expr::new(ExprKind::Invoke(InvokeExpr {
                    receiver: Some(Box::new(self.read(&receiver))), name: hidden.clone(),
                    args: Vec::new(), syntax: InvokeSyntax::Getter,
                }), self.anchor)),
                value: Box::new(call_args[0].clone()),
            }, self.anchor),
            _ => invoke(self.read(&receiver), &hidden.value, call_args, self.anchor),
        };
        let mut adapter_params = vec![receiver];
        adapter_params.extend(params.clone());
        let adapter = self.closure(adapter_params, vec![Stmt {
            kind: StmtKind::Return(Some(original_call)), span: self.anchor,
        }]);
        let callable = self.state_field("methodValue", fields);
        let queue = self.state_field("methodInitializers", fields);
        setup.push(self.store_static(&callable, adapter));
        setup.push(self.store_static(&queue, Expr::new(ExprKind::List(Vec::new()), self.anchor)));
        let saved = self.save_decorators(decorators, payload, arguments);
        for decorator in saved.into_iter().rev() {
            let application = self.application(decorator, self.static_read(&callable),
                self.static_read(&queue), &public.value, kind, Some(original.is_static));
            setup.push(self.store_static(&callable, application));
        }
        let mut wrapper_args = vec![Expr::new(ExprKind::This, self.anchor)];
        wrapper_args.extend(params.iter().map(|param| self.read(param)));
        let call = invoke(self.static_read(&callable), "call", wrapper_args, self.anchor);
        let mut wrapper = self.method(public, params, vec![Stmt {
            kind: StmtKind::Return(Some(call)), span: self.anchor,
        }], original.is_static);
        wrapper.signature = signature;
        let extra = self.run_initializers(self.static_read(&queue), Some(Expr::new(ExprKind::This, self.anchor)));
        (wrapper, extra)
    }

    fn decorate_field(&mut self, member: &Ident, is_static: bool, initializer: Option<Expr>,
        decorators: Vec<Expr>, payload: &Ident, arguments: &mut Vec<Expr>,
        fields: &mut Vec<ClassFieldDecl>, setup: &mut Vec<Stmt>) -> (Expr, Stmt)
    {
        let transformers = self.state_field("fieldTransformers", fields);
        let queue = self.state_field("fieldInitializers", fields);
        setup.push(self.store_static(&transformers, Expr::new(ExprKind::List(Vec::new()), self.anchor)));
        setup.push(self.store_static(&queue, Expr::new(ExprKind::List(Vec::new()), self.anchor)));
        let saved = self.save_decorators(decorators, payload, arguments);
        for decorator in saved.into_iter().rev() {
            let replacement = self.ident("fieldReplacement");
            let application = self.application(decorator, Expr::new(ExprKind::Null, self.anchor),
                self.static_read(&queue), &member.value, "field", Some(is_static));
            setup.push(self.variable(&replacement, application));
            setup.push(Stmt {
                kind: StmtKind::If {
                    condition: self.read(&replacement),
                    then_branch: Box::new(self.expression(invoke(self.static_read(&transformers),
                        "unshift", vec![self.read(&replacement)], self.anchor))),
                    else_branch: None,
                },
                span: self.anchor,
            });
        }
        let receiver = self.ident("fieldReceiver");
        let value = self.ident("fieldValue");
        let callback = self.ident("fieldTransformer");
        let pipeline = vec![
            Stmt {
                kind: StmtKind::For {
                    name: callback.clone(),
                    iterable: self.static_read(&transformers),
                    body: Box::new(self.assign(&value, invoke(self.read(&callback), "call",
                        vec![self.read(&receiver), self.read(&value)], self.anchor))),
                },
                span: self.anchor,
            },
            Stmt { kind: StmtKind::Return(Some(self.read(&value))), span: self.anchor },
        ];
        let helper = self.closure(vec![receiver, value], pipeline);
        let value = invoke(helper, "call", vec![Expr::new(ExprKind::This, self.anchor),
            initializer.unwrap_or_else(|| Expr::new(ExprKind::Null, self.anchor))], self.anchor);
        let extra = self.run_initializers(self.static_read(&queue), Some(Expr::new(ExprKind::This, self.anchor)));
        (value, extra)
    }

    fn span(&mut self) -> Span {
        // Binding and closure analyses use spans as identities. Synthetic nodes
        // need distinct IDs; executable expressions retain the source anchor.
        let span = Span::empty(*self.next_span);
        *self.next_span += 1;
        span
    }

    fn ident(&mut self, role: &str) -> Ident {
        let span = self.span();
        Spanned::new(compact_str::format_compact!("<decorator:{role}:{}>", span.start), span)
    }

    fn read(&self, name: &Ident) -> Expr {
        Expr::new(ExprKind::Name(name.clone()), self.anchor)
    }

    fn string(&self, value: &str) -> Expr {
        Expr::new(ExprKind::String(value.as_bytes().to_vec()), self.anchor)
    }

    fn expression(&self, expr: Expr) -> Stmt {
        Stmt { kind: StmtKind::Expression(expr), span: self.anchor }
    }

    fn variable(&self, name: &Ident, value: Expr) -> Stmt {
        Stmt {
            kind: StmtKind::Variable {
                    shared: false,
                name: name.clone(),
                annotation: None,
                initializer: Some(value),
            },
            span: self.anchor,
        }
    }

    fn assign(&self, name: &Ident, value: Expr) -> Stmt {
        self.expression(Expr::new(ExprKind::Assign {
            target: Box::new(self.read(name)),
            value: Box::new(value),
        }, self.anchor))
    }

    fn closure(&mut self, params: Vec<Ident>, statements: Vec<Stmt>) -> Expr {
        let span = self.span();
        Expr::new(ExprKind::Closure(FunctionBody {
            param_types: vec![None; params.len()],
            return_type: None,
            params,
            kind: FunctionBodyKind::Statements(statements),
            span,
        }), self.anchor)
    }

    fn check(&self, value: Expr, kind: &str) -> Expr {
        let system = Spanned::new("System".into(), self.anchor);
        invoke(self.read(&system), "__checkDecorator", vec![value, self.string(kind)], self.anchor)
    }

    fn reject_if(&self, condition: Expr, message: &str) -> Stmt {
        Stmt {
            kind: StmtKind::If {
                condition,
                then_branch: Box::new(Stmt { kind: StmtKind::Throw(self.string(message)), span: self.anchor }),
                else_branch: None,
            },
            span: self.anchor,
        }
    }

    fn application(&mut self, decorator: Expr, current: Expr, initializers: Expr,
        name: &str, kind: &str, is_static: Option<bool>) -> Expr
    {
        let value = self.ident("target");
        let callback = self.ident("callback");
        let queue = self.ident("queue");
        let active = self.ident("active");
        let initializer = self.ident("callbackInitializer");
        let span = self.anchor;
        let replacement = self.ident("replacement");
        let initializer_body = vec![
            self.reject_if(Expr::new(ExprKind::Unary {
                operator: UnaryOp::Not,
                operand: Box::new(self.read(&active)),
            }, span), "addInitializer cannot be called after the decorator has finished"),
            self.expression(self.check(self.read(&initializer), "initializer")),
            self.reject_if(Expr::new(ExprKind::Binary {
                left: Box::new(Expr::new(ExprKind::Invoke(InvokeExpr {
                    receiver: Some(Box::new(self.read(&initializer))),
                    name: Spanned::new("arity".into(), span),
                    args: Vec::new(),
                    syntax: InvokeSyntax::Getter,
                }), span)),
                operator: BinaryOp::NotEqual,
                right: Box::new(Expr::new(ExprKind::Number(if is_static.is_some() { 1.0 } else { 0.0 }), span)),
            }, span), "a decorator initializer has the wrong receiver/argument count"),
            self.expression(invoke(self.read(&queue), "add", vec![self.read(&initializer)], span)),
        ];
        let add_initializer = self.closure(vec![initializer], initializer_body);
        let mut entries: Vec<_> =
            [("kind", self.string(kind)),
             ("name", self.string(name)),
             ("addInitializer", add_initializer)]
                .into_iter().map(|(key, value)| MapEntry {
                    key: self.string(key), value, span, spread: false,
                }).collect();
        if let Some(is_static) = is_static {
            for (key, value) in [("static", is_static), ("private", false)] {
                entries.push(MapEntry {
                    key: self.string(key), value: Expr::new(ExprKind::Bool(value), span), span, spread: false,
                });
            }
        }
        let context = Expr::new(ExprKind::Map(entries), span);
        let invocation = invoke(self.check(self.read(&callback), "decorator"), "call",
            vec![self.read(&value), context], span);
        let checked = self.check(self.read(&replacement), if kind == "class" { "class" } else { "function" });
        let return_value = Expr::new(ExprKind::Conditional {
            condition: Box::new(checked),
            then_expr: Box::new(self.read(&replacement)),
            else_expr: Box::new(self.read(&value)),
        }, span);
        let close = self.assign(&active, Expr::new(ExprKind::Bool(false), span));
        let body = vec![
            self.variable(&active, Expr::new(ExprKind::Bool(true), span)),
            Stmt {
                kind: StmtKind::Variable {
                    shared: false,
                    name: replacement.clone(),
                    annotation: Some(TypeAnnotation::new(TypeAnnotationKind::Any, span)),
                    initializer: Some(Expr::new(ExprKind::Null, span)),
                },
                span,
            },
            Stmt {
                kind: StmtKind::Try {
                    body: Box::new(self.assign(&replacement, invocation)),
                    catch: None,
                    finally_branch: Some(Box::new(close)),
                },
                span,
            },
            Stmt { kind: StmtKind::Return(Some(return_value)), span },
        ];
        let helper = self.closure(vec![value, callback, queue], body);
        invoke(helper, "call", vec![current, decorator, initializers], span)
    }

    fn run_initializers(&mut self, queue: Expr, receiver: Option<Expr>) -> Stmt {
        let list = self.ident("initializerList");
        let callback = self.ident("initializer");
        let target = self.ident("initializerReceiver");
        let span = self.anchor;
        let args = receiver.as_ref().map_or_else(Vec::new, |_| vec![self.read(&target)]);
        let body = Stmt {
            kind: StmtKind::For {
                name: callback.clone(),
                iterable: self.read(&list),
                body: Box::new(self.expression(invoke(self.read(&callback), "call", args, span))),
            },
            span,
        };
        let mut params = vec![list];
        let mut args = vec![queue];
        if let Some(receiver) = receiver {
            params.push(target);
            args.push(receiver);
        }
        let helper = self.closure(params, vec![body]);
        self.expression(invoke(helper, "call", args, span))
    }
}

/// `shared` keeps the user-facing Map/Set spelling, but a shared binding is
/// always stored in the concurrent (Papaya) representation. Rewrite the
/// declared type so `const shared m: Map<K, V>` means `ConcurrentMap<K, V>`.
fn promote_shared_annotation(annotation: &mut TypeAnnotation) {
    use TypeAnnotationKind as K;
    let span = annotation.span;
    let kind = std::mem::replace(&mut annotation.kind, K::Any);
    annotation.kind = match kind {
        K::Named(name) if matches!(name.as_str(), "Map" | "ReadonlyMap") => {
            K::BuiltinGeneric("ConcurrentMap".into(), None)
        }
        K::Named(name) if matches!(name.as_str(), "Set" | "ReadonlySet") => {
            K::BuiltinGeneric("ConcurrentSet".into(), None)
        }
        K::Set(None) => K::BuiltinGeneric("ConcurrentSet".into(), None),
        K::GenericMap(key, value) => K::BuiltinGeneric(
            "ConcurrentMap".into(),
            Some(Box::new(TypeAnnotation::new(K::GenericMap(key, value), span))),
        ),
        K::Set(Some(element)) => K::BuiltinGeneric("ConcurrentSet".into(), Some(element)),
        other => other,
    };
}

/// Promote `new Map(...)` / `new Set(...)` (optionally generic or grouped) in
/// a shared declaration to the concurrent constructors.
fn promote_shared_initializer(expr: &mut Expr) {
    match &mut expr.kind {
        ExprKind::TypedCollection { expression, annotation } => {
            promote_shared_annotation(annotation);
            promote_shared_initializer(expression);
        }
        ExprKind::Grouped(inner) => promote_shared_initializer(inner),
        ExprKind::Invoke(invoke)
            if invoke.name.value == "new" && invoke.syntax == InvokeSyntax::Method =>
        {
            if let Some(ExprKind::Name(name)) = invoke.receiver.as_deref_mut().map(|r| &mut r.kind) {
                match name.value.as_str() {
                    "Map" => name.value = "ConcurrentMap".into(),
                    "Set" => name.value = "ConcurrentSet".into(),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Logical negation used by `unless`/`until`, which desugar to `if`/`while`.
fn negated(condition: Expr) -> Expr {
    let span = condition.span;
    Expr::new(
        ExprKind::Unary {
            operator: UnaryOp::Not,
            operand: Box::new(condition),
        },
        span,
    )
}

fn invoke(receiver: Expr, name: &str, args: Vec<Expr>, span: Span) -> Expr {
    Expr::new(
        ExprKind::Invoke(InvokeExpr {
            receiver: Some(Box::new(receiver)),
            name: Spanned::new(name.into(), span),
            args,
            syntax: InvokeSyntax::Method,
        }),
        span,
    )
}
fn infix(op: &str) -> Option<(u8, BinaryOp)> {
    use BinaryOp::*;
    Some(match op {
        "|>" => (2, Pipeline),
        "|" => (5, BitOr),
        "^" => (6, BitXor),
        "&" => (7, BitAnd),
        "==" | "===" => (8, Equal),
        "!=" | "!==" => (8, NotEqual),
        "<" => (9, Less),
        "<=" => (9, LessEqual),
        ">" => (9, Greater),
        ">=" => (9, GreaterEqual),
        "in" => (9, In),
        "instanceof" => (9, Is),
        "inherits" => (9, Inherits),
        "implements" => (9, Implements),
        "<<" => (10, ShiftLeft),
        ">>" => (10, ShiftRight),
        "+" => (11, Add),
        "-" => (11, Subtract),
        "*" => (12, Multiply),
        "/" => (12, Divide),
        "%" => (12, Modulo),
        _ => return None,
    })
}

// Const is a binding rule, not a type check. Resolve names lexically, including
// nested closures and shadowing, before any AST lowering or optimizations.
fn validate_bindings(
    module: &ModuleAst,
    immutable: &HashSet<Span>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    struct Validator<'a> {
        immutable: &'a HashSet<Span>,
        scopes: ScratchVec<HashMap<CompactString, bool>>,
        diagnostics: &'a mut Vec<Diagnostic>,
    }
    impl Validator<'_> {
        fn declare(&mut self, name: &Ident) {
            let scope = self.scopes.last_mut().unwrap();
            if scope
                .insert(name.value.clone(), self.immutable.contains(&name.span))
                .is_some()
            {
                self.diagnostics.push(Diagnostic::error(
                    "NAPALM-B001",
                    format!("duplicate binding '{}'", name.value),
                    name.span,
                ));
            }
        }
        fn statements(&mut self, statements: &[Stmt]) {
            for s in statements {
                match &s.kind {
                    StmtKind::Variable { name, .. } => self.declare(name),
                    StmtKind::Class(c) => self.declare(&c.name),
                    StmtKind::Import(i) => {
                        for b in &i.bindings {
                            self.declare(&b.local);
                        }
                    }
                    _ => {}
                }
            }
            for s in statements {
                self.stmt(s);
            }
        }
        fn body(&mut self, body: &FunctionBody, params: &[Ident]) {
            self.scopes.push(HashMap::default());
            for p in params {
                self.declare(p);
            }
            match &body.kind {
                FunctionBodyKind::Expression(e) => self.expr(e),
                FunctionBodyKind::Statements(s) => self.statements(s),
            }
            self.scopes.pop();
        }
        fn stmt(&mut self, s: &Stmt) {
            match &s.kind {
                StmtKind::Variable { initializer, .. } => {
                    if let Some(e) = initializer {
                        self.expr(e);
                    }
                }
                StmtKind::Class(c) => {
                    if let Some(e) = &c.superclass {
                        self.expr(e);
                    }
                    for m in &c.methods {
                        if let Some(body) = &m.body {
                            let params = match &m.signature {
                                MethodSignatureAst::Method { params, .. }
                                | MethodSignatureAst::SubscriptGetter { params } => params.clone(),
                                MethodSignatureAst::Setter { param, .. }
                                | MethodSignatureAst::InfixOperator { param, .. } => {
                                    vec![param.clone()]
                                }
                                MethodSignatureAst::SubscriptSetter { params, value } => {
                                    let mut p = params.clone();
                                    p.push(value.clone());
                                    p
                                }
                                _ => Vec::new(),
                            };
                            self.body(body, &params);
                        }
                    }
                }
                StmtKind::Block(s) => {
                    self.scopes.push(HashMap::default());
                    self.statements(s);
                    self.scopes.pop();
                }
                StmtKind::If {
                    condition,
                    then_branch,
                    else_branch,
                } => {
                    self.expr(condition);
                    self.stmt(then_branch);
                    if let Some(s) = else_branch {
                        self.stmt(s);
                    }
                }
                StmtKind::While {
                    condition,
                    body,
                    increment,
                } => {
                    self.expr(condition);
                    self.stmt(body);
                    if let Some(e) = increment {
                        self.expr(e);
                    }
                }
                StmtKind::DoWhile { body, condition } => {
                    self.stmt(body);
                    self.expr(condition);
                }
                StmtKind::For {
                    name,
                    iterable,
                    body,
                } => {
                    self.expr(iterable);
                    self.scopes.push(HashMap::default());
                    self.declare(name);
                    self.stmt(body);
                    self.scopes.pop();
                }
                StmtKind::Defer {
                    body,
                    error_binding,
                    ..
                } => {
                    self.scopes.push(HashMap::default());
                    if let Some(n) = error_binding {
                        self.declare(n);
                    }
                    self.stmt(body);
                    self.scopes.pop();
                }
                StmtKind::Try {
                    body,
                    catch,
                    finally_branch,
                } => {
                    self.stmt(body);
                    if let Some(c) = catch {
                        self.scopes.push(HashMap::default());
                        if let Some(n) = &c.binding {
                            self.declare(n);
                        }
                        self.stmt(&c.body);
                        self.scopes.pop();
                    }
                    if let Some(s) = finally_branch {
                        self.stmt(s);
                    }
                }
                StmtKind::Expression(e) | StmtKind::Throw(e) => self.expr(e),
                StmtKind::Return(Some(e)) => self.expr(e),
                _ => {}
            }
        }
        fn assignment(&mut self, target: &Expr) {
            match &target.kind {
                ExprKind::Name(n) => {
                    if self.scopes.iter().rev().find_map(|scope| scope.get(&n.value)).copied() == Some(true) {
                        self.diagnostics.push(Diagnostic::error("NAPALM-B002",
                            format!("cannot assign to immutable binding '{}'", n.value), n.span));
                    }
                }
                ExprKind::List(items) => for item in items { self.assignment(item); },
                ExprKind::Map(entries) => for entry in entries { self.expr(&entry.key); self.assignment(&entry.value); },
                ExprKind::Spread(inner) => self.assignment(inner),
                ExprKind::Assign { target, value } => { self.assignment(target); self.expr(value); }
                _ => self.expr(target),
            }
        }
        fn expr(&mut self, e: &Expr) {
            match &e.kind {
                ExprKind::Assign { target, value }
                | ExprKind::Update { target, value, .. }
                | ExprKind::LogicalAssign { target, value, .. } => {
                    self.assignment(target);
                    self.expr(value);
                }
                ExprKind::Closure(b) | ExprKind::AsyncClosure(b) | ExprKind::ConcurrentClosure(b) => self.body(b, &b.params),
                ExprKind::Invoke(i) => {
                    if let Some(e) = &i.receiver {
                        self.expr(e);
                    }
                    for a in &i.args {
                        self.expr(a);
                    }
                }
                ExprKind::Subscript { receiver, args } => {
                    self.expr(receiver);
                    for a in args {
                        self.expr(a);
                    }
                }
                ExprKind::Super(s) => {
                    for a in &s.args {
                        self.expr(a);
                    }
                }
                ExprKind::List(items) => {
                    for e in items {
                        self.expr(e);
                    }
                }
                ExprKind::ListComprehension { element, clauses } => {
                    let mut scopes = 0usize;
                    for clause in clauses {
                        self.expr(&clause.iterable);
                        self.scopes.push(HashMap::default());
                        scopes += 1;
                        self.declare(&clause.binding);
                        for filter in &clause.filters {
                            self.expr(filter);
                        }
                    }
                    self.expr(element);
                    for _ in 0..scopes {
                        self.scopes.pop();
                    }
                }
                ExprKind::Map(entries) => {
                    for e in entries {
                        if matches!(&e.value.kind, ExprKind::Assign { target, .. } if target.span == e.key.span) {
                            self.diagnostics.push(Diagnostic::error("NAPALM-P001",
                                "shorthand defaults are only valid in destructuring patterns", e.value.span));
                        }
                        self.expr(&e.key);
                        self.expr(&e.value);
                    }
                }
                ExprKind::Unary { operand, .. }
                | ExprKind::TypedCollection { expression: operand, .. }
        | ExprKind::Grouped(operand)
                | ExprKind::GeneratorYield { value: operand, .. }
                | ExprKind::Await(operand)
                | ExprKind::TypeOf(operand)
                | ExprKind::Launch(operand)
                | ExprKind::DestructureCheck { source: operand, .. }
                | ExprKind::Spread(operand) => self.expr(operand),
                ExprKind::DestructureGet { source: left, key: right }
            | ExprKind::DestructureRest { source: left, key: right }
            | ExprKind::Binary { left, right, .. } | ExprKind::Logical { left, right, .. } => {
                    self.expr(left);
                    self.expr(right);
                }
                ExprKind::Conditional {
                    condition,
                    then_expr,
                    else_expr,
                } => {
                    self.expr(condition);
                    self.expr(then_expr);
                    self.expr(else_expr);
                }
                ExprKind::InterpolatedString(parts) => {
                    for p in parts {
                        if let StringPart::Expression(e) = p {
                            self.expr(e);
                        }
                    }
                }
                ExprKind::OptionalChain { base, segments } => {
                    self.expr(base);
                    for segment in segments {
                        match segment {
                            OptionalChainSegment::Property { call_args, .. } => {
                                if let Some(args) = call_args {
                                    for arg in args { self.expr(arg); }
                                }
                            }
                            OptionalChainSegment::Subscript { key, .. } => self.expr(key),
                            OptionalChainSegment::Call { args, .. } => {
                                for arg in args { self.expr(arg); }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut v = Validator {
        immutable,
        scopes: crate::scratch_vec![HashMap::default()],
        diagnostics,
    };
    v.statements(&module.statements);
    let mut exported = HashSet::default();
    for (local, public) in module.exports.as_ref().unwrap() {
        if !v.scopes[0].contains_key(local.value.as_str()) {
            v.diagnostics.push(Diagnostic::error(
                "NAPALM-B003",
                format!("cannot export undefined binding '{}'", local.value),
                local.span,
            ));
        }
        if !exported.insert(&public.value) {
            v.diagnostics.push(Diagnostic::error(
                "NAPALM-B004",
                format!("duplicate export '{}'", public.value),
                public.span,
            ));
        }
    }
}

#[cfg(test)]
mod napalm_syntax_tests {
    use super::*;

    #[test]
    fn speculative_types_restore_split_shift_tokens() {
        let source = "<Outer<Inner>> + 1";
        let arena = crate::napalm_arena::bump();
        let mut parser = Parser::new(source, 0, source.len(), &arena);
        let original: Vec<_> = parser.tokens.iter().map(|t| (t.kind, t.span)).collect();
        // Parsing the nested type splits >>, but the following + rejects a call.
        for _ in 0..3 {
            assert!(!parser.try_call_type_arguments());
            assert_eq!(parser.pos, 0);
            assert!(parser.diagnostics.is_empty());
            assert_eq!(parser.tokens.iter().map(|t| (t.kind, t.span)).collect::<Vec<_>>(), original);
        }

        let module = assert_parses(r#"
            const id = <T>(x: T) => x;
            const first = id<Array<number>>([1]);
            const second = <Array<number>>first;
            const text = `nested ${id<Array<number>>(second)}`;
            const shifted = 8 >> 1;
        "#);
        assert_eq!(module.statements.len(), 5);
    }

    #[test]
    fn bitwise_assignment_tokens_preserve_generic_type_closings() {
        // >>= must still close two nested types followed by an initializer.
        assert_parses("let nested: Array<Array<number>>=[[1]]; nested[0][0] >>= 1;");

        let source = "<Outer<Inner>>= 1";
        let arena = crate::napalm_arena::bump();
        let mut parser = Parser::new(source, 0, source.len(), &arena);
        let original: Vec<_> = parser.tokens.iter().map(|t| (t.kind, t.span)).collect();
        for _ in 0..3 {
            assert!(!parser.try_call_type_arguments());
            assert_eq!(parser.pos, 0);
            assert!(parser.diagnostics.is_empty());
            assert_eq!(parser.tokens.iter().map(|t| (t.kind, t.span)).collect::<Vec<_>>(), original);
        }
    }

    fn assert_parses(source: &str) -> ModuleAst {
        let parsed = parse("syntax.np", source);
        assert!(
            !parsed.has_errors(),
            "Napalm frontend diagnostics: {:#?}",
            parsed.diagnostics
        );
        parsed.module
    }

    #[test]
    fn accepts_explicit_function_keyword_for_class_methods() {
        let module = assert_parses(r#"
            interface Shape {
                name: string;
            }

            class Rect implements Shape {
                name: string;
                width: number;
                height: number;

                constructor(width: number, height: number) {
                    this.name = "rect";
                    this.width = width;
                    this.height = height;
                }

                function area(): number {
                    return this.width * this.height;
                }
            }

            class Box<T> {
                value: T;
                constructor(value: T) { this.value = value; }
                function read(): T { return this.value; }
                function swap(value: T): T {
                    var old = this.value;
                    this.value = value;
                    return old;
                }
            }
        "#);
        assert_eq!(module.statements.len(), 2);
    }

    #[test]
    fn generic_type_alias_retains_declared_parameter_names() {
        let module = assert_parses(r#"
            type Pair<A, B> = { first: A; second: B };
            var pair: Pair<number, string> = { first: 1, second: "x" };
        "#);
        // The generic declaration (unconstrained: parameters are `any`) plus one
        // concrete instantiation per distinct use, named by its compact spelling.
        assert_eq!(module.type_aliases.len(), 2);
        let alias = &module.type_aliases[0];
        assert_eq!(alias.type_params.iter().map(|p| p.value.as_str()).collect::<Vec<_>>(), vec!["A", "B"]);
        let instance = &module.type_aliases[1];
        assert_eq!(instance.name.value, "Pair<number,string>");
        let TypeAnnotationKind::Object(fields) = &instance.annotation.kind else {
            panic!("instantiated alias should be an object type: {:?}", instance.annotation);
        };
        assert_eq!(fields[0].annotation.kind, TypeAnnotationKind::Num);
        assert_eq!(fields[1].annotation.kind, TypeAnnotationKind::String);
    }

    #[test]
    fn parses_erased_types_generics_and_modern_class_syntax() {
        let module = assert_parses(r#"
            import type { ExternalType } from "types";
            import { type OtherType, runtimeValue } from "runtime";

            export type Id<T> = T;
            export type { ExternalType as PublicExternal };

            interface Runnable<T> {
                value: T;
            }

            declare function ambient<T>(value: T): T;
            declare const AMBIENT_VERSION: string;

            abstract class Base<T> {
                abstract run(value: T): T;
                declare cached!: T;

                static {
                    let initialized: bool = true;
                    System.print(initialized);
                }
            }

            class Box<T> extends Base<T> implements Runnable<T> {
                value!: T;
                maybe?: T;

                constructor(public item: T, private readonly id: number) {
                    super();
                    this.value = item;
                }

                run<U>(value: T): T {
                    return value;
                }

                static {
                    System.print("Box initialized");
                }
            }

            function identity<T>(value: T): T;
            function identity<T>(value: T): T {
                return value;
            }

            const genericArrow = <T>(value: T): T => value;
            const typedArrow = (value: number): number => value;
            const a = identity<number>(1);
            const b = new Box<number>(a, 7);
            const c = b.item! satisfies number;
            const d = <number>a;
        "#);

        assert!(!module.statements.is_empty());
    }

    #[test]
    fn parses_js_sugar_with_single_evaluation_shapes() {
        let module = assert_parses(r#"
            const source = [1, 2, 3];
            const xs = [0, ...source, 4];
            const base = {"a": 1, "b": 2};
            const merged = {...base, c: 3};

            const [first, second] = xs;
            const {a, b: renamed} = merged;

            let maybe = null;
            let value = maybe?.child?.run(first)?.result ?? renamed;
            let called = maybe?.(first);
            let powered = 2 ** 3 ** 2;

            let assigned = null;
            assigned ??= renamed;
            assigned &&= powered;
            assigned ||= 1;

            for (const [left, right] of [[1, 2], [3, 4]]) {
                System.print(left + right);
            }

            for (const key in merged) {
                System.print(key);
            }

            let i = 0;
            do {
                i += 1;
            } while (i < 2);

            function acceptsSpreadSyntax(a, b) {
                return a + b;
            }
            acceptsSpreadSyntax(...xs);
        "#);

        assert!(!module.statements.is_empty());
    }

    #[test]
    fn retains_variable_type_annotations_in_the_engine_ast() {
        let module = assert_parses(r#"
            let count: number = 1;
            let label: string = "napalm";
            let enabled: boolean = true;
            let values: number[] = [1, 2, 3];
            let escapeHatch: any = count;
            let inferred = 42;
        "#);

        let expected = [
            TypeAnnotationKind::Num,
            TypeAnnotationKind::String,
            TypeAnnotationKind::Bool,
            TypeAnnotationKind::List(Some(Box::new(TypeAnnotation::new(
                TypeAnnotationKind::Num,
                Span::default(),
            )))),
            TypeAnnotationKind::Any,
        ];

        for (statement, expected_kind) in module.statements.iter().take(5).zip(expected) {
            let StmtKind::Variable { annotation: Some(annotation), .. } = &statement.kind else {
                panic!("expected retained variable type annotation");
            };
            match (&annotation.kind, expected_kind) {
                (TypeAnnotationKind::List(Some(actual)), TypeAnnotationKind::List(Some(expected))) => {
                    assert_eq!(actual.kind, expected.kind);
                }
                (actual, expected) => assert_eq!(actual, &expected),
            }
        }

        let StmtKind::Variable { annotation, .. } = &module.statements[5].kind else {
            panic!("expected inferred variable declaration");
        };
        assert!(annotation.is_none(), "inferred types are intentionally computed by lowering");
    }

    #[test]
    fn retains_interfaces_closed_type_aliases_and_class_field_types() {
        let module = assert_parses(r#"
            interface OpenPoint {
                x: number;
                payload: any;
            }

            type ClosedPoint = {
                x: number;
                payload: any;
            };

            class Point {
                x: number = 1;
                payload: any = null;
                static count: number = 0;
            }
        "#);

        assert_eq!(module.interfaces.len(), 1);
        assert_eq!(module.interfaces[0].name.value, "OpenPoint");
        assert!(matches!(
            &module.interfaces[0].fields[1].annotation.kind,
            TypeAnnotationKind::Any
        ));

        assert_eq!(module.type_aliases.len(), 1);
        assert_eq!(module.type_aliases[0].name.value, "ClosedPoint");
        let TypeAnnotationKind::Object(fields) = &module.type_aliases[0].annotation.kind else {
            panic!("closed object type alias should retain its structural fields");
        };
        assert_eq!(fields.len(), 2);
        assert!(matches!(&fields[0].annotation.kind, TypeAnnotationKind::Num));
        assert!(matches!(&fields[1].annotation.kind, TypeAnnotationKind::Any));

        let class = module
            .statements
            .iter()
            .find_map(|statement| match &statement.kind {
                StmtKind::Class(class) => Some(class),
                _ => None,
            })
            .expect("Point class");
        assert_eq!(class.fields.len(), 3);
        assert!(matches!(
            class.fields[0].annotation.as_ref().map(|annotation| &annotation.kind),
            Some(TypeAnnotationKind::Num)
        ));
        assert!(matches!(
            class.fields[1].annotation.as_ref().map(|annotation| &annotation.kind),
            Some(TypeAnnotationKind::Any)
        ));
        assert!(class.fields[2].is_static);
    }

    #[test]
    fn recognizes_runtime_typescript_features_that_still_need_lowering() {
        for source in [
            "let x = value >>> shift;",
        ] {
            let parsed = parse("future-syntax.np", source);
            assert!(parsed.has_errors(), "feature unexpectedly lowered: {source}");
            assert!(parsed
                .diagnostics
                .iter()
                .any(|d| d.message.contains("recognized TypeScript syntax")));
        }

        let rest = parse("future-syntax.np", "function f(...args) { return args; }");
        assert!(rest.has_errors());
        assert!(rest
            .diagnostics
            .iter()
            .any(|d| d.message.contains("rest parameters are not implemented yet")));

        let optional_default = parse("future-syntax.np", "function f(x?: number = 1) { return x; }");
        assert!(optional_default
            .diagnostics
            .iter()
            .any(|d| d.message.contains("cannot be both optional and have a default value")));
    }

    #[test]
    fn parses_runtime_enums_as_ordered_map_initialization() {
        let module = assert_parses(r#"
            enum Color { Red, Green, Blue }
            enum Status { Pending = 10, Running, Failed = -1, Done = 20 }
            enum Direction { Up = "up", Down = "down" }

            function local_enum() {
                enum State { Start = 3, Next, End = Next + 5 }
                return function () { return [State.Start, State.Next, State.End]; };
            }
        "#);

        // Each enum begins with one binding. Numeric members add forward and
        // reverse assignments; string members only add the forward assignment.
        assert!(matches!(module.statements[0].kind, StmtKind::Variable { .. }));
        assert!(matches!(module.statements[1].kind, StmtKind::Expression(_)));
        assert!(matches!(module.statements[2].kind, StmtKind::Expression(_)));
        assert!(!module.statements.is_empty());
    }

    #[test]
    fn enum_auto_increment_after_string_member_requires_initializer() {
        let parsed = parse("enum.np", r#"enum Bad { A = "a", B }"#);
        assert!(parsed.has_errors());
        assert!(parsed
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.contains("needs an initializer")));
    }

    #[test]
    fn parses_defer_and_errdefer_with_block_or_single_statement() {
        let module = assert_parses(r#"
            function work(fail) {
                defer System.print("single defer");
                errdefer System.print("single errdefer");
                errdefer |error| System.print(error);
                defer {
                    System.print("block defer");
                }

                if (fail) {
                    throw "boom";
                }
            }

            for (let i = 0; i < 2; i = i + 1) {
                defer System.print(i);
                System.print(i);
            }
        "#);

        assert!(!module.statements.is_empty());
    }

    #[test]
    fn parses_thread_first_pipeline_operator() {
        let module = assert_parses(r#"
            function double(value) { return value * 2; }
            function add(value, amount) { return value + amount; }

            const direct = 21 |> double;
            const called = 20 |> add(2);
            const chained = 5 |> double |> add(1);
            const conditional = true ? 10 : 20 |> double;
        "#);

        let initializer = |index: usize| -> &Expr {
            let StmtKind::Variable { initializer: Some(initializer), .. } = &module.statements[index].kind else {
                panic!("expected initialized variable");
            };
            initializer
        };

        assert!(matches!(
            &initializer(2).kind,
            ExprKind::Binary { operator: BinaryOp::Pipeline, .. }
        ));
        assert!(matches!(
            &initializer(3).kind,
            ExprKind::Binary { operator: BinaryOp::Pipeline, .. }
        ));

        let ExprKind::Binary {
            left,
            operator: BinaryOp::Pipeline,
            right,
        } = &initializer(4).kind else {
            panic!("expected outer pipeline");
        };
        assert!(matches!(
            left.kind,
            ExprKind::Binary { operator: BinaryOp::Pipeline, .. }
        ));
        assert!(matches!(right.kind, ExprKind::Invoke(_)));

        let ExprKind::Conditional { else_expr, .. } = &initializer(5).kind else {
            panic!("pipeline must bind more tightly than the conditional operator");
        };
        assert!(matches!(
            else_expr.kind,
            ExprKind::Binary { operator: BinaryOp::Pipeline, .. }
        ));
    }

    #[test]
    fn parses_sized_array_constructors() {
        let module = assert_parses(r#"
            const genericNew = new Array(4);
            const genericCall = Array(4);
            const numbersNew = new Array<Number>(8);
            const numbersCall = Array<Number>(8);
            const anyNew = new Array<any>(2);
            const anyCall = Array<any>(2);
        "#);
        assert_eq!(module.statements.len(), 6);

        let constructor = |statement: &Stmt| -> (String, String, usize) {
            let StmtKind::Variable { initializer: Some(initializer), .. } = &statement.kind else {
                panic!("expected initialized variable");
            };
            let ExprKind::Invoke(call) = &initializer.kind else {
                panic!("Array constructor must lower to an invoke AST");
            };
            let Some(receiver) = call.receiver.as_deref() else {
                panic!("Array constructor invoke must have a receiver");
            };
            let ExprKind::Name(receiver) = &receiver.kind else {
                panic!("Array constructor receiver must be List");
            };
            (receiver.value.to_string(), call.name.value.to_string(), call.args.len())
        };

        assert_eq!(constructor(&module.statements[0]), ("List".into(), "new".into(), 1));
        assert_eq!(constructor(&module.statements[1]), ("List".into(), "new".into(), 1));
        assert_eq!(constructor(&module.statements[2]), ("List".into(), "__newNumberArray".into(), 1));
        assert_eq!(constructor(&module.statements[3]), ("List".into(), "__newNumberArray".into(), 1));
        assert_eq!(constructor(&module.statements[4]), ("List".into(), "new".into(), 1));
        assert_eq!(constructor(&module.statements[5]), ("List".into(), "new".into(), 1));
    }

    #[test]
    fn array_generic_call_does_not_steal_relational_less_than() {
        let module = assert_parses(r#"
            const Array = 10;
            const Number = 20;
            const comparison = Array < Number;
        "#);
        assert_eq!(module.statements.len(), 3);
        let StmtKind::Variable { initializer: Some(initializer), .. } = &module.statements[2].kind else {
            panic!("expected comparison initializer");
        };
        assert!(matches!(
            &initializer.kind,
            ExprKind::Binary { operator: BinaryOp::Less, .. }
        ));
    }

    #[test]
    fn parses_accessors_computed_watchers_and_operator_overloads() {
        let module = assert_parses(r#"
            class Vector {
                x: number = 1;
                y: number = 2;
                _scale: number = 1;

                get scale(): number { return this._scale; }
                set scale(value: number) { this._scale = value; }

                computed magnitude2(): number {
                    return this.x * this.x + this.y * this.y;
                }

                watch traceMagnitude() {
                    System.print(this.magnitude2);
                }

                operator +(other) {
                    return this.x + other.x;
                }

                operator -() {
                    return -this.x;
                }
            }
        "#);

        let StmtKind::Class(class) = &module.statements[0].kind else {
            panic!("expected class declaration");
        };
        assert!(class.methods.iter().any(|method| matches!(
            &method.signature,
            MethodSignatureAst::Getter { name } if name.value == "scale"
        )));
        assert!(class.methods.iter().any(|method| matches!(
            &method.signature,
            MethodSignatureAst::Setter { name, .. } if name.value == "scale"
        )));
        assert!(class.methods.iter().any(|method| matches!(
            &method.signature,
            MethodSignatureAst::Getter { name } if name.value == "magnitude2"
        )));
        assert!(class.methods.iter().any(|method| matches!(
            &method.signature,
            MethodSignatureAst::InfixOperator { operator: OperatorName::Plus, .. }
        )));
        assert!(class.methods.iter().any(|method| matches!(
            &method.signature,
            MethodSignatureAst::PrefixOperator { operator: OperatorName::Minus }
        )));
        for kind in COMPUTED_HIDDEN_FIELDS {
            let name = computed_hidden_field_name(kind, "magnitude2");
            assert!(class.fields.iter().any(|field| field.storage.value == name), "{name}");
        }
        // The body is the getter itself: no closure, no initializer.
        assert!(class.methods.iter().any(|method| matches!(
            &method.signature,
            MethodSignatureAst::Getter { name } if name.value == "magnitude2"
        )));
        assert!(class.fields.iter().any(|field| field.storage.value.contains("__reactive_watch$traceMagnitude")));
    }

    #[test]
    fn constructor_properties_are_deduplicated_and_nested_classes_keep_their_scope() {
        let module = assert_parses(r#"
            class Outer {
                constructor() {
                    this.value = 1;
                    this.value = 2;
                    class Inner { constructor() { this.inner = 3; } }
                    this.after = 4;
                }
            }
        "#);
        let StmtKind::Class(outer) = &module.statements[0].kind else { panic!("expected class") };
        assert_eq!(outer.fields.iter().map(|field| field.storage.value.as_str()).collect::<Vec<_>>(),
            ["_value", "_after"]);
        let constructor = outer.methods.iter().find(|method| method.is_constructor).unwrap();
        let FunctionBodyKind::Statements(statements) = &constructor.body.as_ref().unwrap().kind else {
            panic!("expected constructor statements")
        };
        let inner = statements.iter().find_map(|statement| match &statement.kind {
            StmtKind::Class(class) => Some(class),
            _ => None,
        }).unwrap();
        assert_eq!(inner.fields.len(), 1);
        assert_eq!(inner.fields[0].storage.value, "_inner");
    }

    #[test]
    fn class_properties_may_be_declared_without_initializers_but_variables_may_not() {
        let module = assert_parses(r#"
            class Rect {
                name: string;
                width: number;
                height: number;
                constructor(width: number, height: number) {
                    this.name = "rect";
                    this.width = width;
                    this.height = height;
                }
            }
        "#);
        let StmtKind::Class(class) = &module.statements[0].kind else {
            panic!("expected class declaration");
        };
        assert_eq!(class.fields.len(), 3);
        assert!(class.fields.iter().all(|field| field.initializer.is_none()));

        let parsed = parse("variables.np", "var value: number;");
        assert!(parsed.has_errors());
        assert!(parsed.diagnostics.iter().any(|diagnostic| {
            diagnostic.message.contains("variable declaration needs an initializer")
        }));
    }

    #[test]
    fn parses_pipe_lambdas_and_pipe_errdefer_bindings() {
        let module = assert_parses(r#"
            function work() {
                let mapped = [1, 2, 3].map(|x| x + 1);
                let reduced = [1, 2, 3].reduce(|sum, x| sum + x, 0);
                errdefer |error| System.print(error);
                return [mapped, reduced];
            }
        "#);
        assert!(!module.statements.is_empty());
    }

    #[test]
    fn parses_list_comprehensions_with_filters_and_nested_clauses() {
        let module = assert_parses(r#"
            const values = [1, 2, 3, 4];
            const doubled = [x * 2 for x in values if x >= 3];
            const pairs = [x * 10 + y for x in [1, 2] for y in [3, 4] if y == 4];
            const projected = [{ name: person.name, age: person.age }
                for person in people if person.age >= 30];
        "#);

        let StmtKind::Variable { initializer: Some(initializer), .. } = &module.statements[1].kind else {
            panic!("expected comprehension initializer");
        };
        let ExprKind::ListComprehension { element, clauses } = &initializer.kind else {
            panic!("expected list comprehension");
        };
        assert!(matches!(element.kind, ExprKind::Binary { operator: BinaryOp::Multiply, .. }));
        assert_eq!(clauses.len(), 1);
        assert_eq!(clauses[0].binding.value, "x");
        assert_eq!(clauses[0].filters.len(), 1);

        let StmtKind::Variable { initializer: Some(initializer), .. } = &module.statements[2].kind else {
            panic!("expected nested comprehension initializer");
        };
        let ExprKind::ListComprehension { clauses, .. } = &initializer.kind else {
            panic!("expected nested list comprehension");
        };
        assert_eq!(clauses.len(), 2);
        assert_eq!(clauses[0].binding.value, "x");
        assert_eq!(clauses[1].binding.value, "y");
        assert_eq!(clauses[1].filters.len(), 1);
    }


    #[test]
    fn parses_proxy_in_delete_and_object_spread_surface_syntax() {
        let module = assert_parses(r#"
            var target = { foo: 10 };
            var handler = {
                get: function (t, key, recv) { return t[key]; },
                set: function (t, key, value, recv) { t[key] = value; return true; },
                has: function (t, key) { return key in t; },
                deleteProperty: function (t, key) { delete t[key]; return true; },
                ownKeys: function (t) { return t.keys(); }
            };
            var proxy = new Proxy(target, handler);
            var present = "foo" in proxy;
            delete proxy.foo;
            delete proxy["bar"];
            var copy = { ...proxy, extra: 1 };
        "#);
        assert!(!module.statements.is_empty());
    }





    #[test]
    fn parses_numeric_digit_separators() {
        let module = assert_parses(r#"
            const decimal = 4_000_000;
            const fractional = 12_345.67_89;
            const scientific = 1_000e+3_0;
            const hex = 0xFF_FF;
            const binary = 0b1010_0101;
            const octal = 0o755_123;
        "#);

        let expected = [
            4_000_000.0,
            12_345.6789,
            1_000e30,
            65_535.0,
            165.0,
            0o755123 as f64,
        ];
        for (statement, expected) in module.statements.iter().zip(expected) {
            let StmtKind::Variable { initializer: Some(initializer), .. } = &statement.kind else {
                panic!("expected numeric variable initializer");
            };
            let ExprKind::Number(actual) = &initializer.kind else {
                panic!("expected numeric literal");
            };
            assert_eq!(*actual, expected);
        }

        // `1._0` is not listed: a fraction needs a digit after `.`, so it is the
        // valid member access `(1)._0`, exactly like `1.toString()`.
        for invalid in ["1__000", "1_", "0x_FF", "1_.0", "1e_3"] {
            let parsed = parse("numeric-separator-invalid.np", invalid);
            assert!(parsed.has_errors(), "invalid numeric separator unexpectedly parsed: {invalid}");
        }
    }

}
