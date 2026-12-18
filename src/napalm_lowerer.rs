//! AST -> Napalm IR lowering.
//!
//! This module consumes `napalm_front`'s syntax tree and emits `napalm_ir` SSA.
//! It deliberately keeps the source language dynamic: ordinary operators and
//! method calls become `Invoke`, while syntax-owned operations such as literal
//! list/map construction use dedicated IR nodes.
//!
//! Design goals:
//! - lexical name resolution before code generation;
//! - SSA locals by default;
//! - only captured *mutable* locals are heap cells;
//! - immutable captures are passed by value;
//! - block parameters, never Phi instructions, merge SSA state;
//! - loop-carried locals are explicit block parameters;
//! - method/closure capture chains are resolved before emission;
//! - Napalm dispatch remains generic until later optimization/JIT passes;
//! - all lowering diagnostics are rendered with Ariadne.

#![allow(clippy::large_enum_variant)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

use crate::napalm_arena::ScratchVec as Vec;
use crate::napalm_front::{
    self as front, BinaryOp, ClassDecl, Diagnostic, DiagnosticSeverity, Expr, INHERITED_FIELD_INITIALIZER,
    ExprKind, FunctionBody, FunctionBodyKind, Ident, ImportDecl, InvokeSyntax, LogicalOp,
    MethodDecl, MethodSignatureAst, ModuleAst, Span, Stmt, StmtKind, StringPart,
    TypeAnnotation, TypeAnnotationKind, UnaryOp,
};
use crate::napalm_ir::{
    self as ir, BlockId, Builder, BuiltinBinding, BuiltinId, CaptureMode, ClassId, ClassSet, FieldSlot,
    FuncId, FunctionKind, Inst, MethodKind, MethodSymbol, ModuleExport, ModuleId, ModuleSlot, SourceSpan,
    StaticFieldSlot, Type, ValueId, WorkerFunctionBinding,
};

use ariadne::{Color, Label, Report, ReportKind, Source};
use crate::napalm_arena::{ScratchMap as HashMap, ScratchSet as HashSet, ScratchSmallMap as SmallMap, ScratchSmallMap16 as SmallMap16};
use smallvec::SmallVec;
use compact_str::{CompactString, ToCompactString};
use bumpalo::{Bump, collections::Vec as BumpVec};
use std::cell::OnceCell;
use std::io;
use std::vec::Vec as OwnedVec;

const MAX_NAPALM_ARITY: usize = 16;
const MAX_NAPALM_FIELDS: usize = u16::MAX as usize;
const HASHED_CAPTURE_THRESHOLD: usize = 16;

// =============================================================================
// Public API
// =============================================================================

#[derive(Clone, Debug)]
pub struct LowerOptions {
    /// Canonical module-name substitutions prepared by the module resolver.
    /// The parser keeps the spelling written by the user; lowering rewrites only
    /// the ImportModule operand, so source diagnostics retain the original text.
    pub import_map: crate::napalm_collections::HashMap<String, String>,
    /// Retained for source/API compatibility.
    ///
    /// Field slots are now class-local in WIR and relocated once at runtime
    /// class-link time, so dynamic/imported superclasses no longer make field
    /// layout ambiguous and this option no longer rejects them.
    pub require_static_super_layout_for_fields: bool,
    /// Warn for declarations that shadow another local in an outer lexical scope.
    pub warn_shadowing: bool,
}

impl Default for LowerOptions {
    fn default() -> Self {
        Self {
            import_map: Default::default(),
            require_static_super_layout_for_fields: true,
            warn_shadowing: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoweredModule {
    pub module: ModuleId,
    pub entry: FuncId,
}

#[derive(Debug)]
pub struct LowerOutput {
    pub lowered: Option<LoweredModule>,
    pub diagnostics: std::vec::Vec<Diagnostic>,
}

impl LowerOutput {
    #[inline]
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.severity == DiagnosticSeverity::Error)
    }

    /// Print lowering diagnostics through Ariadne.
    pub fn emit(&self, source_name: &str, source: &str) -> io::Result<()> {
        emit_lower_diagnostics(source_name, source, &self.diagnostics)
    }
}

pub struct OwnedLowerOutput {
    pub program: ir::Program,
    pub lowered: Option<LoweredModule>,
    pub diagnostics: std::vec::Vec<Diagnostic>,
}

impl OwnedLowerOutput {
    #[inline]
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.severity == DiagnosticSeverity::Error)
    }

    pub fn emit(&self, source_name: &str, source: &str) -> io::Result<()> {
        emit_lower_diagnostics(source_name, source, &self.diagnostics)
    }
}

pub fn lower_module(
    program: &mut ir::Program,
    source_name: &str,
    source: &str,
    module_name: &str,
    module: &ModuleAst,
) -> LowerOutput {
    lower_module_with_options(
        program,
        source_name,
        source,
        module_name,
        module,
        LowerOptions::default(),
    )
}

pub fn lower_module_with_options(
    program: &mut ir::Program,
    source_name: &str,
    source: &str,
    module_name: &str,
    module: &ModuleAst,
    options: LowerOptions,
) -> LowerOutput {
    let _scratch = crate::napalm_arena::StageArena::enter("hir-lowering");
    // Standalone reactivity is Napalm code lowered into the modules using it.
    if let Some((combined, module)) = crate::napalm_front_main::with_reactive_prelude(source, module) {
        let mut lowerer = ModuleLowerer::new(program, source_name, &combined, module_name, &module, options);
        let lowered = lowerer.lower();
        // Callers report against the user's source: the prelude's own notes
        // (it is known-good) would point past its end.
        let mut diagnostics = lowerer.diagnostics;
        diagnostics.retain(|diagnostic| diagnostic.labels.iter().all(|label| label.span.start <= source.len()));
        return LowerOutput { lowered, diagnostics };
    }
    let mut lowerer = ModuleLowerer::new(program, source_name, source, module_name, module, options);
    let lowered = lowerer.lower();
    LowerOutput {
        lowered,
        diagnostics: lowerer.diagnostics,
    }
}

pub fn lower_new_program(
    source_name: &str,
    source: &str,
    module_name: &str,
    module: &ModuleAst,
) -> OwnedLowerOutput {
    let mut program = ir::Program::new();
    let output = lower_module(&mut program, source_name, source, module_name, module);
    OwnedLowerOutput {
        program,
        lowered: output.lowered,
        diagnostics: output.diagnostics,
    }
}

pub fn lower_and_report(
    source_name: &str,
    source: &str,
    module_name: &str,
    module: &ModuleAst,
) -> Result<(ir::Program, LoweredModule), ()> {
    let output = lower_new_program(source_name, source, module_name, module);
    let _ = output.emit(source_name, source);
    match output.lowered {
        Some(lowered) if !output.has_errors() => Ok((output.program, lowered)),
        _ => Err(()),
    }
}

pub fn emit_lower_diagnostics(
    source_name: &str,
    source: &str,
    diagnostics: &[Diagnostic],
) -> io::Result<()> {
    for diagnostic in diagnostics {
        let anchor = diagnostic
            .labels
            .first()
            .map(|label| byte_span_to_char_range(source, label.span))
            .unwrap_or(0..0);

        let kind = match diagnostic.severity {
            DiagnosticSeverity::Error => ReportKind::Error,
            DiagnosticSeverity::Warning => ReportKind::Warning,
        };

        let mut report = Report::build(kind, (source_name, anchor))
            .with_code(diagnostic.code)
            .with_message(diagnostic.message.clone());

        for diagnostic_label in &diagnostic.labels {
            let range = byte_span_to_char_range(source, diagnostic_label.span);
            let color = if diagnostic_label.primary {
                Color::Red
            } else {
                Color::Yellow
            };
            let mut label = Label::new((source_name, range)).with_color(color);
            if !diagnostic_label.message.is_empty() {
                label = label.with_message(diagnostic_label.message.clone());
            }
            report = report.with_label(label);
        }

        for note in &diagnostic.notes {
            report = report.with_note(note.clone());
        }

        report.finish().eprint((source_name, Source::from(source)))?;
    }
    Ok(())
}

fn byte_span_to_char_range(source: &str, span: Span) -> std::ops::Range<usize> {
    fn byte_to_char(source: &str, byte: usize) -> usize {
        let clamped = byte.min(source.len());
        source[..clamped].chars().count()
    }
    byte_to_char(source, span.start)..byte_to_char(source, span.end)
}

// =============================================================================
// Source type retention and static assignment checking
// =============================================================================

/// Static type of an unannotated variable or field from its initializer.
/// A `null` initializer is a placeholder for a value assigned later, so the
/// binding stays `any` instead of being constrained to `null`.
fn infer_binding_type_annotation(initializer: &Expr) -> Option<TypeAnnotation> {
    infer_surface_type_annotation(initializer)
        .filter(|annotation| !matches!(annotation.kind, TypeAnnotationKind::Null))
}

fn infer_surface_type_annotation(expr: &Expr) -> Option<TypeAnnotation> {
    use TypeAnnotationKind as K;

    let direct = |kind| Some(TypeAnnotation::new(kind, expr.span));
    match &expr.kind {
        ExprKind::Null => direct(K::Null),
        ExprKind::Bool(_) => direct(K::Bool),
        ExprKind::Number(_) => direct(K::Num),
        ExprKind::String(_) | ExprKind::InterpolatedString(_) => direct(K::String),
        ExprKind::List(items) => {
            let mut elements = Vec::<TypeAnnotation>::new();
            for item in items {
                let item = match &item.kind {
                    ExprKind::Spread(_) => return direct(K::List(None)),
                    _ => infer_surface_type_annotation(item),
                }?;
                if !elements.iter().any(|existing| existing.kind == item.kind) {
                    elements.push(item);
                }
            }
            let element = match elements.len() {
                0 => None,
                1 => Some(Box::new(elements.remove(0))),
                _ => Some(Box::new(TypeAnnotation::new(K::Union(elements.into_vec()), expr.span))),
            };
            direct(K::List(element))
        }
        ExprKind::ListComprehension { element, .. } => {
            let element = infer_surface_type_annotation(element).map(Box::new);
            direct(K::List(element))
        }
        ExprKind::Map(_) => direct(K::Map),
        ExprKind::Closure(_) | ExprKind::AsyncClosure(_) | ExprKind::ConcurrentClosure(_) => direct(K::Closure),
        ExprKind::TypedCollection { annotation, .. } => Some(annotation.clone()),
        ExprKind::GeneratorYield { next_type, .. } => next_type.clone(),
        ExprKind::Grouped(inner) => infer_surface_type_annotation(inner),
        ExprKind::Unary { operator, operand } => match operator {
            UnaryOp::Not => direct(K::Bool),
            UnaryOp::Negate | UnaryOp::Complement => {
                let operand = infer_surface_type_annotation(operand)?;
                matches!(operand.kind, K::Num).then(|| TypeAnnotation::new(K::Num, expr.span))
            }
        },
        ExprKind::Binary {
            left,
            operator,
            right,
        } => match operator {
            BinaryOp::Pipeline => None,
            BinaryOp::Less
            | BinaryOp::LessEqual
            | BinaryOp::Greater
            | BinaryOp::GreaterEqual
            | BinaryOp::In
            | BinaryOp::Is
            | BinaryOp::Inherits
            | BinaryOp::Implements
            | BinaryOp::Equal
            | BinaryOp::NotEqual => direct(K::Bool),
            BinaryOp::InclusiveRange | BinaryOp::ExclusiveRange => {
                direct(K::Named("Range".to_owned()))
            }
            BinaryOp::Add => {
                let left = infer_surface_type_annotation(left);
                let right = infer_surface_type_annotation(right);
                // `+` dispatches on the left operand. Only builtin primitives are
                // known to concatenate with a String; an unknown receiver may
                // overload `+` and return anything.
                let left_kind = left.as_ref().map(|t| &t.kind);
                if matches!(left_kind, Some(K::String))
                    || (matches!(right.as_ref().map(|t| &t.kind), Some(K::String))
                        && matches!(left_kind, Some(K::Num | K::Bool | K::Null)))
                {
                    direct(K::String)
                } else if matches!(left.as_ref().map(|t| &t.kind), Some(K::Num))
                    && matches!(right.as_ref().map(|t| &t.kind), Some(K::Num))
                {
                    direct(K::Num)
                } else {
                    None
                }
            }
            BinaryOp::Power
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo
            | BinaryOp::Subtract
            | BinaryOp::ShiftLeft
            | BinaryOp::ShiftRight
            | BinaryOp::BitAnd
            | BinaryOp::BitXor
            | BinaryOp::BitOr => {
                let left = infer_surface_type_annotation(left)?;
                let right = infer_surface_type_annotation(right)?;
                (matches!(left.kind, K::Num) && matches!(right.kind, K::Num))
                    .then(|| TypeAnnotation::new(K::Num, expr.span))
            }
        },
        ExprKind::Conditional {
            then_expr,
            else_expr,
            ..
        } => {
            let left = infer_surface_type_annotation(then_expr)?;
            let right = infer_surface_type_annotation(else_expr)?;
            if left.kind == right.kind {
                Some(TypeAnnotation::new(left.kind, expr.span))
            } else {
                direct(K::Union(std::vec![left, right]))
            }
        }
        ExprKind::Assign { value, .. }
        | ExprKind::Update { value, .. }
        | ExprKind::LogicalAssign { value, .. }
        | ExprKind::Spread(value) => infer_surface_type_annotation(value),
        ExprKind::Logical { left, right, .. } => {
            let left = infer_surface_type_annotation(left)?;
            let right = infer_surface_type_annotation(right)?;
            if left.kind == right.kind {
                Some(TypeAnnotation::new(left.kind, expr.span))
            } else {
                direct(K::Union(std::vec![left, right]))
            }
        }
        ExprKind::DestructureCheck { source, .. }
        | ExprKind::Await(source) => infer_surface_type_annotation(source),
        ExprKind::Launch(_) => None,
        ExprKind::TypeOf(_) => direct(K::String),
        ExprKind::Invoke(invoke) if invoke.name.value == "new" => {
            let ExprKind::Name(name) = &invoke.receiver.as_ref()?.kind else { return None; };
            match name.value.as_str() {
                "Map" => direct(K::Map), "Set" => direct(K::Set(None)),
                "ConcurrentMap" | "ConcurrentSet" => direct(K::BuiltinGeneric(name.value.to_string(), None)),
                _ => None,
            }
        }
        ExprKind::Invoke(invoke)
            if invoke.name.value == "toString" && invoke.args.is_empty() => direct(K::String),
        ExprKind::Name(_)
        | ExprKind::Field(_)
        | ExprKind::StaticField(_)
        | ExprKind::This
        | ExprKind::Super(_)
        | ExprKind::Invoke(_)
        | ExprKind::Subscript { .. }
        | ExprKind::DestructureGet { .. }
        | ExprKind::DestructureRest { .. }
        | ExprKind::OptionalChain { .. }
        | ExprKind::Mx(_) => None,
    }
}

/// Lookup key of a named contract: generic instantiations are registered by
/// their whitespace-free spelling (Pair<number,string>).
fn contract_key(name: &str) -> std::borrow::Cow<'_, str> {
    if name.contains(char::is_whitespace) {
        std::borrow::Cow::Owned(crate::napalm_front_main::compact_type_spelling(name))
    } else {
        std::borrow::Cow::Borrowed(name)
    }
}

fn supported_interface_annotation(a: &TypeAnnotation, known: &HashMap<CompactString, Type>) -> bool {
    match &a.kind {
        TypeAnnotationKind::Named(n) => known.contains_key(&*contract_key(n)),
        TypeAnnotationKind::Opaque(_) => false,
        TypeAnnotationKind::Object(fields) => fields.iter().all(|f| supported_interface_annotation(&f.annotation, known)),
        TypeAnnotationKind::List(Some(t)) | TypeAnnotationKind::Set(Some(t)) => supported_interface_annotation(t, known),
        TypeAnnotationKind::GenericMap(k, v) => supported_interface_annotation(k, known) && supported_interface_annotation(v, known),
        TypeAnnotationKind::BuiltinGeneric(_, Some(t)) => supported_interface_annotation(t, known),
        TypeAnnotationKind::BuiltinGeneric(_, None) => true,
        TypeAnnotationKind::Union(ts) => ts.iter().all(|t| supported_interface_annotation(t, known)),
        _ => true,
    }
}

fn supported_alias_annotation(
    annotation: &TypeAnnotation,
    known: &HashMap<CompactString, Type>,
    type_params: &HashSet<CompactString>,
) -> bool {
    match &annotation.kind {
        TypeAnnotationKind::Named(name) => type_params.contains(name.as_str()) || known.contains_key(&*contract_key(name)),
        TypeAnnotationKind::Opaque(_) => false,
        TypeAnnotationKind::Object(fields) => fields
            .iter()
            .all(|field| supported_alias_annotation(&field.annotation, known, type_params)),
        TypeAnnotationKind::List(Some(element)) | TypeAnnotationKind::Set(Some(element)) => {
            supported_alias_annotation(element, known, type_params)
        }
        TypeAnnotationKind::GenericMap(k, v) => supported_alias_annotation(k, known, type_params) && supported_alias_annotation(v, known, type_params),
        TypeAnnotationKind::BuiltinGeneric(_, Some(element)) => supported_alias_annotation(element, known, type_params),
        TypeAnnotationKind::BuiltinGeneric(_, None) => true,
        TypeAnnotationKind::Union(types) => types
            .iter()
            .all(|ty| supported_alias_annotation(ty, known, type_params)),
        _ => true,
    }
}

fn invalid_structural_annotation(annotation: &TypeAnnotation, known: &HashMap<CompactString, Type>) -> bool {
    match &annotation.kind {
        TypeAnnotationKind::Object(_) => !supported_interface_annotation(annotation, known),
        TypeAnnotationKind::List(Some(t)) | TypeAnnotationKind::Set(Some(t)) => invalid_structural_annotation(t, known),
        TypeAnnotationKind::GenericMap(k, v) => invalid_structural_annotation(k, known) || invalid_structural_annotation(v, known),
        TypeAnnotationKind::BuiltinGeneric(_, Some(t)) => invalid_structural_annotation(t, known),
        TypeAnnotationKind::BuiltinGeneric(_, None) => false,
        TypeAnnotationKind::Union(ts) => ts.iter().any(|t| invalid_structural_annotation(t, known)),
        _ => false,
    }
}

/// Whether a field annotation refers to one of the class's type parameters.
fn annotation_mentions_type_params(annotation: &TypeAnnotation, params: &[Ident]) -> bool {
    use TypeAnnotationKind as K;
    if params.is_empty() {
        return false;
    }
    match &annotation.kind {
        K::Named(text) | K::Opaque(text) => text
            .split(|ch: char| !(ch == '_' || ch == '$' || ch.is_ascii_alphanumeric()))
            .any(|word| params.iter().any(|param| param.value == word)),
        K::List(Some(inner)) | K::Set(Some(inner)) | K::BuiltinGeneric(_, Some(inner)) => {
            annotation_mentions_type_params(inner, params)
        }
        K::GenericMap(key, value) => {
            annotation_mentions_type_params(key, params) || annotation_mentions_type_params(value, params)
        }
        K::Union(parts) => parts.iter().any(|part| annotation_mentions_type_params(part, params)),
        K::Object(fields) => fields.iter().any(|field| annotation_mentions_type_params(&field.annotation, params)),
        _ => false,
    }
}

/// Resolve a source annotation. `env` maps class type parameters to their
/// concrete arguments when instantiating a generic class (`T` -> number).
fn resolve_type_annotation(
    annotation: &TypeAnnotation,
    classes: &HashMap<CompactString, ClassSet>,
    interfaces: &HashMap<CompactString, Type>,
) -> Type {
    resolve_type_annotation_with(annotation, classes, interfaces, &HashMap::default())
}

fn resolve_type_annotation_with(
    annotation: &TypeAnnotation,
    classes: &HashMap<CompactString, ClassSet>,
    interfaces: &HashMap<CompactString, Type>,
    env: &HashMap<CompactString, Type>,
) -> Type {
    use TypeAnnotationKind as K;

    match &annotation.kind {
        K::Any | K::Opaque(_) => Type::Top,
        K::Never => Type::Bottom,
        K::Null => Type::Null,
        K::Bool => Type::Bool,
        K::Num => Type::Num,
        K::String => Type::String,
        K::List(None) => Type::List(None),
        K::List(Some(element)) => {
            Type::List(Some(Box::new(resolve_type_annotation_with(element, classes, interfaces, env))))
        }
        K::Map => Type::Map,
        K::GenericMap(k, v) => Type::GenericMap(
            Box::new(resolve_type_annotation_with(k, classes, interfaces, env)),
            Box::new(resolve_type_annotation_with(v, classes, interfaces, env))),
        K::Set(element) => Type::Set(element.as_ref().map(|t| Box::new(resolve_type_annotation_with(t, classes, interfaces, env)))),
        K::BuiltinGeneric(name, element) => {
            let builtin = match name.as_str() {
                "ConcurrentMap" => Some(BuiltinId::ConcurrentMap),
                "ConcurrentSet" => Some(BuiltinId::ConcurrentSet),
                "Event" => Some(BuiltinId::Event),
                "Emitter" => Some(BuiltinId::Emitter),
                "Channel" => Some(BuiltinId::Channel),
                "Receiver" => Some(BuiltinId::Receiver),
                "Promise" => Some(BuiltinId::Promise),
                "Generator" => Some(BuiltinId::Generator),
                _ => None,
            };
            builtin.map_or(Type::Top, |builtin| {
                Type::Builtin(
                    builtin,
                    element.as_ref().map(|t| Box::new(resolve_type_annotation_with(t, classes, interfaces, env))),
                )
            })
        }
        K::Object(fields) => Type::Interface(fields.iter().map(|field| ir::InterfaceFieldType {
            name: field.name.value.to_string(),
            ty: resolve_type_annotation_with(&field.annotation, classes, interfaces, env),
            optional: field.optional,
            readonly: field.readonly,
        }).collect()),
        K::Closure => Type::Closure(None),
        K::Named(name) if env.contains_key(name.as_str()) => env[name.as_str()].clone(),
        K::Named(name) if interfaces.contains_key(&*contract_key(name)) => interfaces[&*contract_key(name)].clone(),
        K::Named(name) => match name.split('<').next().unwrap_or(name).rsplit('.').next().unwrap_or(name) {
            "Range" => Type::Range,
            "Fiber" => Type::Fiber,
            "ConcurrentMap" => Type::Builtin(BuiltinId::ConcurrentMap, None),
            "ConcurrentSet" => Type::Builtin(BuiltinId::ConcurrentSet, None),
            "Event" => Type::Builtin(BuiltinId::Event, None),
            "Emitter" => Type::Builtin(BuiltinId::Emitter, None),
            "Channel" => Type::Builtin(BuiltinId::Channel, None),
            "Receiver" => Type::Builtin(BuiltinId::Receiver, None),
            "Promise" => Type::Builtin(BuiltinId::Promise, None),
            "Bytes" => Type::Builtin(BuiltinId::Bytes, None),
            "ByteBuffer" => Type::Builtin(BuiltinId::ByteBuffer, None),
            "FileInfo" => Type::Builtin(BuiltinId::FileInfo, None),
            "File" => Type::Builtin(BuiltinId::File, None),
            "InputStream" => Type::Builtin(BuiltinId::InputStream, None),
            "OutputStream" => Type::Builtin(BuiltinId::OutputStream, None),
            // `Package` is a common class name: a user class keeps priority.
            "Package" if !classes.contains_key("Package") => Type::Builtin(BuiltinId::Package, None),
            "Regex" if !classes.contains_key("Regex") => Type::Builtin(BuiltinId::Regex, None),
            "RegexBuilder" if !classes.contains_key("RegexBuilder") => Type::Builtin(BuiltinId::RegexBuilder, None),
            "RegexMatch" if !classes.contains_key("RegexMatch") => Type::Builtin(BuiltinId::RegexMatch, None),
            "RegexCaptures" if !classes.contains_key("RegexCaptures") => Type::Builtin(BuiltinId::RegexCaptures, None),
            "Function" | "Fn" => Type::Closure(None),
            "Map" => Type::Map,
            "Set" => Type::Set(None),
            "Object" => Type::Top,
            "Array" | "List" => Type::List(None),
            class_name => classes
                .get(class_name)
                .cloned()
                .map(Type::Instance)
                .unwrap_or(Type::Top),
        },
        K::Union(types) => {
            let mut resolved = Vec::new();
            for annotation in types {
                let ty = resolve_type_annotation_with(annotation, classes, interfaces, env);
                if matches!(ty, Type::Top) {
                    return Type::Top;
                }
                if !resolved.contains(&ty) {
                    resolved.push(ty);
                }
            }
            match resolved.len() {
                0 => Type::Bottom,
                1 => resolved.remove(0),
                _ => Type::Union(resolved.into_vec()),
            }
        }
    }
}

fn seal_structural_type(ty: Type) -> Type {
    match ty {
        // `type X = InterfaceName` closes the object bound as X, but does not
        // recursively change the declared semantics of nested interface-valued
        // fields. A child explicitly typed as an interface remains open.
        Type::Interface(fields) => Type::Record(fields),
        Type::Record(fields) => Type::Record(fields),
        // Each object alternative of a top-level alias is a value of the alias and
        // therefore inherits the alias's closed-object semantics.
        Type::Union(types) => Type::Union(types.into_iter().map(seal_structural_type).collect()),
        other => other,
    }
}

fn requires_runtime_contract(ty: &Type) -> bool {
    match ty {
        // Structural objects and typed Lists carry persistent runtime contracts so
        // aliases through `any` cannot bypass later writes.
        Type::Interface(_) | Type::Record(_) | Type::List(Some(_)) | Type::GenericMap(_, _) | Type::Set(Some(_)) => true,
        Type::GenericInstance { .. } => true,
        Type::Builtin(
            BuiltinId::Event | BuiltinId::Emitter | BuiltinId::Channel | BuiltinId::Receiver | BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet | BuiltinId::Generator | BuiltinId::Promise,
            Some(_),
        ) => true,
        Type::Union(ts) => ts.iter().any(requires_runtime_contract),
        _ => false,
    }
}

/// Conservative: can a value of this static type be a Generator, so that an
/// abrupt `for..of` exit must close it?
fn may_be_generator(ty: &Type) -> bool {
    match ty {
        // `Fiber.current` inside a generator body observes the generator object.
        Type::Top | Type::Fiber | Type::Builtin(BuiltinId::Generator, _) => true,
        Type::Cell(inner) => may_be_generator(inner),
        Type::Union(ts) => ts.iter().any(may_be_generator),
        _ => false,
    }
}

fn semantic_source_type(ty: &Type) -> Type {
    match ty {
        Type::Int32 | Type::F64 => Type::Num,
        Type::RawPtr => Type::Top,
        Type::Cell(inner) => semantic_source_type(inner),
        Type::Closure(_) => Type::Closure(None),
        Type::List(Some(inner)) => Type::List(Some(Box::new(semantic_source_type(inner)))),
        Type::Builtin(id, Some(inner)) => Type::Builtin(*id, Some(Box::new(semantic_source_type(inner)))),
        Type::Union(types) => {
            let mut normalized = Vec::new();
            for ty in types {
                let ty = semantic_source_type(ty);
                if matches!(ty, Type::Top) {
                    return Type::Top;
                }
                if !normalized.contains(&ty) {
                    normalized.push(ty);
                }
            }
            match normalized.len() {
                0 => Type::Bottom,
                1 => normalized.remove(0),
                _ => Type::Union(normalized.into_vec()),
            }
        }
        other => other.clone(),
    }
}

fn type_is_unknown(ty: &Type) -> bool {
    match ty {
        Type::Top | Type::RawPtr => true,
        Type::List(None) => true,
        Type::Builtin(_, None) => true,
        Type::Builtin(_, Some(inner)) => type_is_unknown(inner),
        Type::Class(classes) | Type::Instance(classes) => classes.is_unknown(),
        Type::Foreign(None) => true,
        Type::Union(types) => types.iter().any(type_is_unknown),
        _ => false,
    }
}

#[inline]
fn source_field_name(storage_name: &str, is_static: bool) -> &str {
    // TypeScript-style class properties use hidden fixed-layout storage names
    // (`_name` / `__name`). Diagnostics must never expose that compiler ABI.
    if is_static {
        storage_name.strip_prefix("__").unwrap_or(storage_name)
    } else {
        storage_name.strip_prefix('_').unwrap_or(storage_name)
    }
}

fn assignment_is_known_incompatible(expected: &Type, actual: &Type) -> bool {
    if matches!(expected, Type::Top) {
        return false;
    }
    fn may_satisfy(expected: &Type, actual: &Type) -> bool {
        match (expected, actual) {
            (Type::Interface(_) | Type::Record(_), Type::Map | Type::Interface(_) | Type::Record(_)) => true,
            // A class may implement the contract; checked when bound.
            (Type::Interface(_) | Type::Record(_), Type::Instance(_)) => true,
            // Generic arguments are checked on the instance when bound.
            (Type::GenericInstance { class, .. }, Type::Instance(classes)) => {
                classes.is_unknown() || classes.contains(*class)
            }
            (Type::List(Some(e)), Type::List(Some(a))) => may_satisfy(e, a),
            (Type::Builtin(expected_id, Some(_)), Type::Builtin(actual_id, None)) if expected_id == actual_id => true,
            (Type::GenericMap(_, _), Type::Map) | (Type::Set(Some(_)), Type::Set(None)) => true,
            (e, Type::Union(ts)) => ts.iter().all(|a| may_satisfy(e, a)),
            (Type::Union(ts), a) => ts.iter().any(|e| may_satisfy(e, a)),
            _ => expected.accepts(actual),
        }
    }
    let actual = semantic_source_type(actual);
    !type_is_unknown(&actual) && !may_satisfy(expected, &actual)
}

fn display_source_type(ty: &Type) -> String {
    match ty {
        Type::Bottom => "never".to_owned(),
        Type::Top | Type::RawPtr => "any".to_owned(),
        Type::Null => "null".to_owned(),
        Type::Bool => "boolean".to_owned(),
        Type::Num | Type::Int32 | Type::F64 => "number".to_owned(),
        Type::String => "string".to_owned(),
        Type::List(None) => "any[]".to_owned(),
        Type::List(Some(element)) => format!("{}[]", display_source_type(element)),
        Type::Map => "Map".to_owned(),
        Type::GenericMap(k, v) => format!("Map<{}, {}>", display_source_type(k), display_source_type(v)),
        Type::Set(None) => "Set".to_owned(),
        Type::Set(Some(t)) => format!("Set<{}>", display_source_type(t)),
        Type::Interface(_) => "interface".to_owned(),
        Type::Record(_) => "type".to_owned(),
        Type::Range => "Range".to_owned(),
        Type::Class(_) => "class".to_owned(),
        Type::Instance(_) => "instance".to_owned(),
        Type::Closure(_) => "Function".to_owned(),
        Type::Fiber => "Fiber".to_owned(),
        Type::Foreign(_) => "foreign".to_owned(),
        Type::Module => "module".to_owned(),
        Type::Builtin(id, None) => id.name().to_owned(),
        Type::Builtin(id, Some(inner)) => format!("{}<{}>", id.name(), display_source_type(inner)),
        Type::GenericInstance { args, .. } => format!(
            "instance<{}>",
            args.iter().map(display_source_type).collect::<Vec<_>>().join(", ")
        ),
        Type::Cell(inner) => display_source_type(inner),
        Type::Union(types) => types
            .iter()
            .map(display_source_type)
            .collect::<Vec<_>>()
            .join(" | ").into_string(),
    }
}

fn display_type_annotation(annotation: &TypeAnnotation) -> String {
    use TypeAnnotationKind as K;

    match &annotation.kind {
        K::Any => "any".to_owned(),
        K::Never => "never".to_owned(),
        K::Null => "null".to_owned(),
        K::Bool => "boolean".to_owned(),
        K::Num => "number".to_owned(),
        K::String => "string".to_owned(),
        K::List(None) => "any[]".to_owned(),
        K::List(Some(element)) => format!("{}[]", display_type_annotation(element)),
        K::Map => "Map".to_owned(),
        K::GenericMap(k, v) => format!("Map<{}, {}>", display_type_annotation(k), display_type_annotation(v)),
        K::Set(None) => "Set".to_owned(),
        K::Set(Some(t)) => format!("Set<{}>", display_type_annotation(t)),
        K::BuiltinGeneric(name, None) => name.clone(),
        K::BuiltinGeneric(name, Some(t)) => format!("{name}<{}>", display_type_annotation(t)),
        K::Object(_) => "object interface".to_owned(),
        K::Closure => "Function".to_owned(),
        K::Named(name) | K::Opaque(name) => name.clone(),
        K::Union(types) => types
            .iter()
            .map(display_type_annotation)
            .collect::<Vec<_>>()
            .join(" | ").into_string(),
    }
}

// =============================================================================
// Internal identities and semantic analysis
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct BindingId(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FunctionNodeId(usize);

#[derive(Clone, Debug)]
struct BindingInfo {
    name: CompactString,
    declaration: Span,
    owner: FunctionNodeId,
    captured: bool,
    shared: bool,
    mutated: bool,
    synthetic_this: bool,
    /// Explicit annotation or a conservative source-level inference hint. The
    /// lowering stage remains authoritative because WIR can infer more precisely.
    source_type: Option<TypeAnnotation>,
}

#[derive(Clone, Debug)]
enum FunctionAst<'ast> {
    Statements(&'ast [Stmt]),
    Body(&'ast FunctionBody),
}

#[derive(Clone, Debug)]
struct FunctionNode<'ast> {
    parent: Option<FunctionNodeId>,
    ast: FunctionAst<'ast>,
    parameter_count: usize,
    param_bindings: Vec<BindingId>,
    captures: Vec<BindingId>,
    /// Small closures deduplicate against `captures` directly. Only large
    /// capture lists need a separate arena-backed membership table.
    capture_set: Option<HashSet<BindingId>>,
    this_binding: Option<BindingId>,
    closure_span: Option<Span>,
    is_async: bool,
    is_concurrent: bool,
    has_structured_exceptions: bool,
}

#[derive(Clone, Debug)]
struct RootAnalysis<'ast> {
    nodes: Vec<FunctionNode<'ast>>,
    bindings: Vec<BindingInfo>,
    declaration_map: HashMap<Span, BindingId>,
    use_map: HashMap<Span, BindingId>,
    closure_map: HashMap<Span, FunctionNodeId>,
    /// Resolved static contracts of every annotated binding. The analysis and
    /// the module's class/interface tables are immutable while functions lower,
    /// so this is computed once per analysis instead of once per function
    /// (which made lowering quadratic in the number of annotated bindings).
    resolved_binding_types: OnceCell<HashMap<BindingId, StaticBindingType>>,
    /// Direct closure children of each node, in node order.
    children: OnceCell<Vec<Vec<FunctionNodeId>>>,
}

impl<'ast> RootAnalysis<'ast> {
    fn new(root: FunctionNode<'ast>) -> Self {
        Self {
            nodes: crate::scratch_vec![root],
            bindings: Vec::new(),
            declaration_map: HashMap::default(),
            use_map: HashMap::default(),
            closure_map: HashMap::default(),
            resolved_binding_types: OnceCell::new(),
            children: OnceCell::new(),
        }
    }

    fn binding(&self, id: BindingId) -> &BindingInfo {
        &self.bindings[id.0 as usize]
    }

    fn children(&self, parent: FunctionNodeId) -> &[FunctionNodeId] {
        let children = self.children.get_or_init(|| {
            let mut children = crate::scratch_vec![Vec::new(); self.nodes.len()];
            for (index, node) in self.nodes.iter().enumerate() {
                if let Some(parent) = node.parent {
                    children[parent.0].push(FunctionNodeId(index));
                }
            }
            children
        });
        &children[parent.0]
    }

    fn resolved_binding_types(
        &self,
        classes: &HashMap<CompactString, ClassSet>,
        interfaces: &HashMap<CompactString, Type>,
    ) -> &HashMap<BindingId, StaticBindingType> {
        self.resolved_binding_types.get_or_init(|| {
            self.bindings
                .iter()
                .enumerate()
                .filter_map(|(index, binding)| {
                    binding.source_type.as_ref().map(|annotation| {
                        (
                            BindingId(index as u32),
                            StaticBindingType {
                                expected: resolve_type_annotation(annotation, classes, interfaces),
                                origin: annotation.span,
                                display: display_type_annotation(annotation),
                            },
                        )
                    })
                })
                .collect()
        })
    }
}

/// Function-local view of static binding contracts: the analysis-wide resolved
/// annotations shared by reference, plus refinements registered while lowering
/// this function (which shadow the shared entry).
struct BindingTypes<'a> {
    shared: &'a HashMap<BindingId, StaticBindingType>,
    local: HashMap<BindingId, StaticBindingType>,
}

impl<'a> BindingTypes<'a> {
    #[inline]
    fn get(&self, binding: &BindingId) -> Option<&StaticBindingType> {
        self.local.get(binding).or_else(|| self.shared.get(binding))
    }

    #[inline]
    fn contains_key(&self, binding: &BindingId) -> bool {
        self.local.contains_key(binding) || self.shared.contains_key(binding)
    }

    #[inline]
    fn insert(&mut self, binding: BindingId, ty: StaticBindingType) {
        self.local.insert(binding, ty);
    }
}

struct Analyzer<'ast> {
    analysis: RootAnalysis<'ast>,
    /// Lexical scope stack. Block scopes hold a handful of names, so each
    /// push is an inline table instead of a fresh hashed allocation.
    scopes: Vec<SmallMap16<CompactString, BindingId>>,
    current_function: FunctionNodeId,
    function_stack: Vec<FunctionNodeId>,
    module_root: bool,
    diagnostics: std::vec::Vec<Diagnostic>,
    warn_shadowing: bool,
}

impl<'ast> Analyzer<'ast> {
    fn module(module: &'ast ModuleAst, warn_shadowing: bool) -> (RootAnalysis<'ast>, std::vec::Vec<Diagnostic>) {
        let root = FunctionNode {
            parent: None,
            ast: FunctionAst::Statements(&module.statements),
            parameter_count: 0,
            param_bindings: Vec::new(),
            captures: Vec::new(),
            capture_set: None,
            this_binding: None,
            closure_span: None,
            is_async: false,
            is_concurrent: false,
            has_structured_exceptions: false,
        };
        let mut analyzer = Self {
            analysis: RootAnalysis::new(root),
            scopes: crate::scratch_vec![SmallMap16::default()],
            current_function: FunctionNodeId(0),
            function_stack: crate::scratch_vec![FunctionNodeId(0)],
            module_root: true,
            diagnostics: std::vec::Vec::new(),
            warn_shadowing,
        };
        for statement in &module.statements {
            analyzer.visit_stmt(statement, true);
        }
        (analyzer.analysis, analyzer.diagnostics)
    }

    fn method(
        method: &'ast MethodDecl,
        warn_shadowing: bool,
    ) -> (RootAnalysis<'ast>, std::vec::Vec<Diagnostic>) {
        // Foreign/bodyless methods are handled before analysis.
        let body = method.body.as_ref().expect("analyzed method has a body");
        let formal_params = method_formal_params(&method.signature);
        let parameter_count = formal_params.clone().count();
        let root = FunctionNode {
            parent: None,
            ast: FunctionAst::Body(body),
            parameter_count,
            param_bindings: Vec::new(),
            captures: Vec::new(),
            capture_set: None,
            this_binding: None,
            closure_span: None,
            is_async: method.is_async,
            is_concurrent: false,
            has_structured_exceptions: false,
        };
        let mut analyzer = Self {
            analysis: RootAnalysis::new(root),
            scopes: crate::scratch_vec![SmallMap16::default()],
            current_function: FunctionNodeId(0),
            function_stack: crate::scratch_vec![FunctionNodeId(0)],
            module_root: false,
            diagnostics: std::vec::Vec::new(),
            warn_shadowing,
        };

        let this_binding = analyzer.declare_synthetic_this(method.span);
        analyzer.analysis.nodes[0].this_binding = Some(this_binding);
        let mut param_bindings = Vec::with_capacity(parameter_count);
        for (index, param) in formal_params.enumerate() {
            let source_type = body.param_types.get(index).cloned().flatten();
            param_bindings.push(analyzer.declare_typed(param, source_type));
        }
        analyzer.analysis.nodes[0].param_bindings = param_bindings.into();
        analyzer.visit_function_body_contents(&body);
        (analyzer.analysis, analyzer.diagnostics)
    }

    fn declare_synthetic_this(&mut self, span: Span) -> BindingId {
        let id = BindingId(self.analysis.bindings.len() as u32);
        self.analysis.bindings.push(BindingInfo {
            name: "this".into(),
            declaration: Span::empty(span.start),
            owner: self.current_function,
            captured: false,
            shared: false,
            mutated: false,
            synthetic_this: true,
            source_type: None,
        });
        id
    }

    fn declare(&mut self, ident: &Ident) -> BindingId {
        self.declare_typed(ident, None)
    }

    fn declare_typed(&mut self, ident: &Ident, source_type: Option<TypeAnnotation>) -> BindingId {
        if self.warn_shadowing
            && self
                .scopes
                .iter()
                .rev()
                .skip(1)
                .any(|scope| scope.contains_key(&ident.value))
        {
            self.diagnostics.push(
                Diagnostic::warning(
                    "NAPALM-L001",
                    format!("local '{}' shadows an outer local", ident.value),
                    ident.span,
                )
                .with_note("Napalm permits shadowing; this warning is informational."),
            );
        }

        let id = BindingId(self.analysis.bindings.len() as u32);
        self.analysis.bindings.push(BindingInfo {
            name: ident.value.clone(),
            declaration: ident.span,
            owner: self.current_function,
            captured: false,
            shared: false,
            mutated: false,
            synthetic_this: false,
            source_type,
        });
        self.analysis.declaration_map.insert(ident.span, id);
        self.scopes
            .last_mut()
            .expect("analysis scope stack cannot be empty")
            .insert(ident.value.clone(), id);
        id
    }

    fn resolve(&self, name: &str) -> Option<BindingId> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
    }

    fn iterable_element_source_type(&self, expr: &Expr) -> Option<TypeAnnotation> {
        let annotation = match &expr.kind {
            ExprKind::Name(name) => self
                .resolve(&name.value)
                .and_then(|binding| self.analysis.bindings[binding.0 as usize].source_type.clone()),
            ExprKind::Grouped(inner) => return self.iterable_element_source_type(inner),
            _ => infer_surface_type_annotation(expr),
        }?;
        match annotation.kind {
            TypeAnnotationKind::List(Some(element)) => Some(*element),
            TypeAnnotationKind::BuiltinGeneric(name, Some(element)) if name == "Generator" => Some(*element),
            _ => None,
        }
    }

    fn note_binding_use(&mut self, ident: &Ident, write: bool) {
        let Some(binding) = self.resolve(&ident.value) else {
            if is_implicit_receiver_name(&ident.value) {
                self.note_this_use();
            }
            return;
        };
        self.analysis.use_map.insert(ident.span, binding);
        if write {
            self.analysis.bindings[binding.0 as usize].mutated = true;
        }
        self.capture_if_needed(binding);
    }

    fn note_this_use(&mut self) {
        let this = self
            .function_stack
            .iter()
            .rev()
            .find_map(|function| self.analysis.nodes[function.0].this_binding);
        if let Some(binding) = this {
            self.capture_if_needed(binding);
        }
    }

    fn capture_if_needed(&mut self, binding: BindingId) {
        let owner = self.analysis.bindings[binding.0 as usize].owner;
        if owner == self.current_function {
            return;
        }
        self.analysis.bindings[binding.0 as usize].captured = true;

        let owner_pos = self
            .function_stack
            .iter()
            .position(|function| *function == owner)
            .expect("binding owner must be an active lexical function");
        for function in self.function_stack.iter().skip(owner_pos + 1).copied() {
            let node = &mut self.analysis.nodes[function.0];
            let is_new = match &mut node.capture_set {
                Some(captures) => captures.insert(binding),
                None => !node.captures.contains(&binding),
            };
            if is_new {
                node.captures.push(binding);
                if node.capture_set.is_none() && node.captures.len() == HASHED_CAPTURE_THRESHOLD {
                    node.capture_set = Some(node.captures.iter().copied().collect());
                }
            }
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(SmallMap16::default());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn visit_stmt(&mut self, stmt: &'ast Stmt, module_level: bool) {
        match &stmt.kind {
            StmtKind::Variable { shared, name, annotation, initializer } => {
                if module_level && self.module_root {
                    if let Some(initializer) = initializer {
                        self.visit_expr(initializer);
                    }
                } else {
                    let source_type = annotation
                        .clone()
                        .or_else(|| initializer.as_ref().and_then(infer_binding_type_annotation));
                    let binding = self.declare_typed(name, source_type);
                    self.analysis.bindings[binding.0 as usize].shared = *shared;
                    if let Some(initializer) = initializer {
                        self.visit_expr(initializer);
                    }
                    // A closure in its own initializer captures the binding
                    // before the value exists. It needs an initially empty cell.
                    if self.analysis.bindings[binding.0 as usize].captured {
                        self.analysis.bindings[binding.0 as usize].mutated = true;
                    }
                }
            }
            StmtKind::Class(class) => {
                if !(module_level && self.module_root) {
                    self.declare(&class.name);
                }
                if let Some(superclass) = &class.superclass {
                    self.visit_expr(superclass);
                }
                // Methods are compilation roots, not lexical closures of the
                // surrounding statement scope.
            }
            StmtKind::Import(import) => {
                if !(module_level && self.module_root) {
                    for binding in &import.bindings {
                        self.declare(&binding.local);
                    }
                }
            }
            StmtKind::Block(statements) => {
                self.push_scope();
                for statement in statements {
                    self.visit_stmt(statement, false);
                }
                self.pop_scope();
            }
            StmtKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.visit_expr(condition);
                self.visit_stmt(then_branch, false);
                if let Some(else_branch) = else_branch {
                    self.visit_stmt(else_branch, false);
                }
            }
            StmtKind::While { condition, body, increment } => {
                self.visit_expr(condition);
                self.visit_stmt(body, false);
                if let Some(e) = increment { self.visit_expr(e); }
            }
            StmtKind::DoWhile { body, condition } => {
                self.visit_stmt(body, false);
                self.visit_expr(condition);
            }
            StmtKind::For {
                name,
                iterable,
                body,
            } => {
                self.visit_expr(iterable);
                self.push_scope();
                self.declare(name);
                self.visit_stmt(body, false);
                self.pop_scope();
            }
            StmtKind::Defer { body, error_binding, .. } => {
                self.analysis.nodes[self.current_function.0].has_structured_exceptions = true;
                self.push_scope();
                if let Some(binding) = error_binding {
                    self.declare(binding);
                }
                self.visit_stmt(body, false);
                self.pop_scope();
            }
            StmtKind::Try {
                body,
                catch,
                finally_branch,
            } => {
                self.analysis.nodes[self.current_function.0].has_structured_exceptions = true;
                self.push_scope();
                self.visit_stmt(body, false);
                self.pop_scope();
                if let Some(catch) = catch {
                    self.push_scope();
                    if let Some(binding) = &catch.binding {
                        self.declare(binding);
                    }
                    self.visit_stmt(&catch.body, false);
                    self.pop_scope();
                }
                if let Some(finally_branch) = finally_branch {
                    self.push_scope();
                    self.visit_stmt(finally_branch, false);
                    self.pop_scope();
                }
            }
            StmtKind::Throw(value) => {
                self.visit_expr(value);
            }
            StmtKind::Break | StmtKind::Continue => {}
            StmtKind::Return(value) => {
                if let Some(value) = value {
                    self.visit_expr(value);
                }
            }
            StmtKind::Expression(expr) => self.visit_expr(expr),
        }
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        match &expr.kind {
            ExprKind::Mx(block) => {
                for name in crate::napalm_mx_front::parameters(block) {
                    self.note_binding_use(&Ident::new(name.value.as_str().into(), name.span), false);
                }
            }
            ExprKind::Null | ExprKind::Bool(_) | ExprKind::Number(_) | ExprKind::String(_) => {}
            ExprKind::InterpolatedString(parts) => {
                for part in parts {
                    if let StringPart::Expression(expr) = part {
                        self.visit_expr(expr);
                    }
                }
            }
            ExprKind::Name(name) => self.note_binding_use(name, false),
            ExprKind::Field(_) | ExprKind::StaticField(_) | ExprKind::This => self.note_this_use(),
            ExprKind::Super(super_expr) => {
                self.note_this_use();
                for arg in &super_expr.args {
                    self.visit_expr(arg);
                }
            }
            ExprKind::List(items) => {
                for item in items {
                    self.visit_expr(item);
                }
            }
            ExprKind::ListComprehension { element, clauses } => {
                let mut scopes = 0usize;
                for clause in clauses {
                    // The iterable sees bindings introduced by earlier clauses,
                    // but never its own binding. Filters do see the new binding.
                    self.visit_expr(&clause.iterable);
                    let source_type = self.iterable_element_source_type(&clause.iterable);
                    self.push_scope();
                    scopes += 1;
                    self.declare_typed(&clause.binding, source_type);
                    for filter in &clause.filters {
                        self.visit_expr(filter);
                    }
                }
                self.visit_expr(element);
                for _ in 0..scopes {
                    self.pop_scope();
                }
            }
            ExprKind::Map(entries) => {
                for entry in entries {
                    self.visit_expr(&entry.key);
                    self.visit_expr(&entry.value);
                }
            }
            ExprKind::TypedCollection { expression: inner, .. } | ExprKind::Grouped(inner) => self.visit_expr(inner),
            ExprKind::Unary { operand, .. } => self.visit_expr(operand),
            ExprKind::DestructureGet { source: left, key: right }
            | ExprKind::DestructureRest { source: left, key: right }
            | ExprKind::Binary { left, right, .. } | ExprKind::Logical { left, right, .. } => {
                self.visit_expr(left);
                self.visit_expr(right);
            }
            ExprKind::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                self.visit_expr(condition);
                self.visit_expr(then_expr);
                self.visit_expr(else_expr);
            }
            ExprKind::Assign { target, value }
            | ExprKind::Update { target, value, .. }
            | ExprKind::LogicalAssign { target, value, .. } => {
                self.visit_assignment_target(target);
                self.visit_expr(value);
            }
            ExprKind::Invoke(invoke) => {
                if let Some(receiver) = &invoke.receiver {
                    self.visit_expr(receiver);
                } else {
                    self.note_this_use();
                }
                for arg in &invoke.args {
                    self.visit_expr(arg);
                }
            }
            ExprKind::Subscript { receiver, args } => {
                self.visit_expr(receiver);
                for arg in args {
                    self.visit_expr(arg);
                }
            }
            ExprKind::DestructureCheck { source: value, .. } | ExprKind::Spread(value) => self.visit_expr(value),
            ExprKind::OptionalChain { base, segments } => {
                self.visit_expr(base);
                for segment in segments {
                    match segment {
                        front::OptionalChainSegment::Property { call_args, .. } => {
                            if let Some(args) = call_args {
                                for arg in args { self.visit_expr(arg); }
                            }
                        }
                        front::OptionalChainSegment::Subscript { key, .. } => self.visit_expr(key),
                        front::OptionalChainSegment::Call { args, .. } => {
                            for arg in args { self.visit_expr(arg); }
                        }
                    }
                }
            }
            ExprKind::GeneratorYield { value, .. } | ExprKind::Await(value) | ExprKind::Launch(value) | ExprKind::TypeOf(value) => self.visit_expr(value),
            ExprKind::Closure(body) => self.visit_closure(body, false, false),
            ExprKind::AsyncClosure(body) => self.visit_closure(body, true, false),
            ExprKind::ConcurrentClosure(body) => self.visit_closure(body, false, true),
        }
    }

    fn visit_assignment_target(&mut self, target: &'ast Expr) {
        match &target.kind {
            ExprKind::List(items) => for item in items { self.visit_assignment_target(item); },
            ExprKind::Map(entries) => for entry in entries {
                self.visit_expr(&entry.key);
                self.visit_assignment_target(&entry.value);
            },
            ExprKind::Spread(inner) => self.visit_assignment_target(inner),
            ExprKind::Assign { target, value } => {
                self.visit_assignment_target(target);
                self.visit_expr(value);
            }

            ExprKind::Name(name) => self.note_binding_use(name, true),
            ExprKind::Field(_) | ExprKind::StaticField(_) => self.note_this_use(),
            ExprKind::Invoke(invoke) => {
                if let Some(receiver) = &invoke.receiver {
                    self.visit_expr(receiver);
                } else {
                    self.note_this_use();
                }
            }
            ExprKind::Subscript { receiver, args } => {
                self.visit_expr(receiver);
                for arg in args {
                    self.visit_expr(arg);
                }
            }
            _ => self.visit_expr(target),
        }
    }

    fn visit_closure(&mut self, body: &'ast FunctionBody, is_async: bool, is_concurrent: bool) {
        let parent = self.current_function;
        let id = FunctionNodeId(self.analysis.nodes.len());
        let this_binding = self.analysis.nodes[parent.0].this_binding;
        self.analysis.nodes.push(FunctionNode {
            parent: Some(parent),
            ast: FunctionAst::Body(body),
            parameter_count: body.params.len(),
            param_bindings: Vec::new(),
            captures: Vec::new(),
            capture_set: None,
            this_binding,
            closure_span: Some(body.span),
            is_async,
            is_concurrent,
            has_structured_exceptions: false,
        });
        self.analysis.closure_map.insert(body.span, id);

        self.current_function = id;
        self.function_stack.push(id);
        self.push_scope();

        let mut params = Vec::with_capacity(body.params.len());
        for (index, param) in body.params.iter().enumerate() {
            let source_type = body.param_types.get(index).cloned().flatten();
            params.push(self.declare_typed(param, source_type));
        }
        self.analysis.nodes[id.0].param_bindings = params.into();
        self.visit_function_body_contents(body);

        self.pop_scope();
        self.function_stack.pop();
        self.current_function = parent;
    }

    fn visit_function_body_contents(&mut self, body: &'ast FunctionBody) {
        match &body.kind {
            FunctionBodyKind::Expression(expr) => self.visit_expr(expr),
            FunctionBodyKind::Statements(statements) => {
                for statement in statements {
                    self.visit_stmt(statement, false);
                }
            }
        }
    }
}

// =============================================================================
// Module/class planning
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct MethodKey {
    name: CompactString,
    kind: MethodKind,
    arity: u8,
}

// Match MethodKey's hash field order without allocating a name on every lookup.
#[derive(Hash)]
struct MethodKeyRef<'a> {
    name: &'a str,
    kind: MethodKind,
    arity: u8,
}

impl hashbrown::Equivalent<MethodKey> for MethodKeyRef<'_> {
    fn equivalent(&self, key: &MethodKey) -> bool {
        self.name == key.name && self.kind == key.kind && self.arity == key.arity
    }
}

#[derive(Clone, Debug, Default)]
struct SymbolTable {
    methods: HashMap<MethodKey, MethodSymbol>,
}

impl SymbolTable {
    fn get(&self, name: &str, kind: MethodKind, arity: usize) -> Option<MethodSymbol> {
        let arity = u8::try_from(arity).ok()?;
        self.methods
            .get(&MethodKeyRef {
                name,
                kind,
                arity,
            })
            .copied()
    }

    fn expect(&self, name: &str, kind: MethodKind, arity: usize) -> MethodSymbol {
        self.get(name, kind, arity)
            .unwrap_or_else(|| panic!("method symbol was not preinterned: {name}/{arity:?}"))
    }
}

/// What a default-parameter arity adapter forwards to.
#[derive(Clone, Copy, Debug)]
enum DefaultArityTarget {
    /// The class's own full-arity method body (instance or static).
    Method(FuncId),
    /// The class's own full-arity constructor body (`<init>new`).
    Initializer(FuncId),
}

#[derive(Clone, Debug)]
struct MethodPlan {
    symbol: MethodSymbol,
    function: Option<FuncId>,
    foreign: Option<ir::ForeignFnId>,
    bind_static: bool,
}

#[derive(Debug)]
struct ClassPlan {
    id: ClassId,
    /// Hidden module root for this lexical class, independent of user rebinding.
    class_slot: ModuleSlot,
    declaration_span: Span,
    superclass: Option<ClassId>,
    /// Instance fields declared directly by this class. Slots always start at
    /// zero; runtime class linking adds the inherited field base once.
    fields: HashMap<CompactString, FieldSlot>,
    field_types: HashMap<CompactString, Type>,
    static_fields: HashMap<CompactString, StaticFieldSlot>,
    static_field_types: HashMap<CompactString, Type>,
    methods: Vec<MethodPlan>,
}

#[derive(Clone, Debug)]
struct StaticBindingType {
    expected: Type,
    origin: Span,
    display: String,
}

#[derive(Clone, Debug)]
struct ModuleLayout {
    shared: HashSet<CompactString>,
    slots: HashMap<CompactString, ModuleSlot>,
}

impl ModuleLayout {
    fn get(&self, name: &str) -> Option<ModuleSlot> {
        self.slots.get(name).copied()
    }
}

struct ModuleLowerer<'p, 's, 'a> {
    program: &'p mut ir::Program,
    source_name: &'s str,
    source: &'s str,
    line_starts: Vec<usize>,
    module_name: &'s str,
    ast: &'a ModuleAst,
    options: LowerOptions,
    diagnostics: std::vec::Vec<Diagnostic>,
    source_file: ir::StringId,
    module_id: Option<ModuleId>,
    module_layout: ModuleLayout,
    module_binding_types: HashMap<CompactString, StaticBindingType>,
    symbols: SymbolTable,
    class_plans: HashMap<Span, ClassPlan>,
    top_level_classes: HashMap<CompactString, ClassId>,
    /// What a class name means in a type annotation: the class plus every
    /// class of this module that (transitively) extends it. ClassSet holds
    /// exact runtime classes, so a nominal annotation needs the descendants.
    top_level_class_sets: HashMap<CompactString, ClassSet>,
    interface_types: HashMap<CompactString, Type>,
    string_ids: HashMap<CompactString, ir::StringId>,
    /// Source import spelling -> canonical resolved module StringId. Kept
    /// separate from string_ids so an ordinary literal like "./dep" retains
    /// its exact source value even when the same bytes name an import.
    import_ids: HashMap<CompactString, ir::StringId>,
    closure_functions: HashMap<(usize, usize), FuncId>,
    method_functions: HashMap<Span, FuncId>,
    /// Synchronous module-level closures are immutable code identities for
    /// isolated workers. Their managed closure objects are never transferred.
    worker_function_names: HashSet<CompactString>,
}

impl<'p, 's, 'a> ModuleLowerer<'p, 's, 'a> {
    fn new(
        program: &'p mut ir::Program,
        source_name: &'s str,
        source: &'s str,
        module_name: &'s str,
        ast: &'a ModuleAst,
        options: LowerOptions,
    ) -> Self {
        let source_file = program.intern_string(source_name);
        let line_starts = source_line_starts(source);
        let worker_function_names: HashSet<CompactString> = ast
            .statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                StmtKind::Variable {
                    name,
                    initializer: Some(Expr { kind: ExprKind::Closure(_), .. }),
                    ..
                } => Some(name.value.clone()),
                _ => None,
            })
            .collect();
        Self {
            program,
            source_name,
            source,
            line_starts,
            module_name,
            ast,
            options,
            diagnostics: std::vec::Vec::new(),
            source_file,
            module_id: None,
            module_layout: ModuleLayout {
                shared: HashSet::default(),
                slots: HashMap::default(),
            },
            module_binding_types: HashMap::default(),
            symbols: SymbolTable::default(),
            class_plans: HashMap::default(),
            top_level_classes: HashMap::default(),
            top_level_class_sets: HashMap::default(),
            interface_types: HashMap::default(),
            string_ids: HashMap::default(),
            import_ids: HashMap::default(),
            closure_functions: HashMap::default(),
            method_functions: HashMap::default(),
            worker_function_names,
        }
    }

    fn lower(&mut self) -> Option<LoweredModule> {
        self.plan_module_slots();
        let module_id = self
            .program
            .add_module(self.module_name, self.module_layout.slots.len() as u32);
        self.module_id = Some(module_id);
        self.program.set_module_shared_slots(module_id, self.module_layout.shared.iter()
            .filter_map(|name| self.module_layout.get(name)).collect());
        self.install_module_exports(module_id);
        let builtin_bindings = BuiltinId::ALL
            .into_iter()
            .filter_map(|builtin| {
                self.module_layout
                    .get(builtin.binding_name())
                    .map(|slot| BuiltinBinding { slot, builtin })
            })
            .collect();
        self.program
            .set_module_builtin_bindings(module_id, builtin_bindings);

        self.plan_classes(module_id);
        self.plan_interfaces();
        self.plan_generic_class_uses();
        self.plan_class_contracts();
        self.plan_module_binding_types();
        self.collect_and_intern_symbols();
        self.preintern_strings();
        self.compile_methods(module_id);

        let (analysis, analyzer_diagnostics) = Analyzer::module(self.ast, self.options.warn_shadowing);
        self.diagnostics.extend(analyzer_diagnostics);
        self.compile_closure_descendants(module_id, &analysis, FunctionNodeId(0), None);
        self.install_worker_function_bindings(module_id, &analysis);

        let spec = FunctionSpec {
            name: format!("<module {}>", self.module_name),
            kind: FunctionKind::ModuleBody,
            class: None,
            class_span: None,
            method_symbol: None,
            constructor: false,
            static_method: false,
            is_async: false,
            is_concurrent: false,
        };
        let entry = self.compile_function_node(module_id, &analysis, FunctionNodeId(0), spec)?;

        if self.has_errors() {
            None
        } else {
            Some(LoweredModule {
                module: module_id,
                entry,
            })
        }
    }

    fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|diagnostic| diagnostic.severity == DiagnosticSeverity::Error)
    }

    fn error(&mut self, code: &'static str, message: impl Into<String>, span: Span) {
        self.diagnostics.push(Diagnostic::error(code, message, span));
    }

    fn warning(&mut self, code: &'static str, message: impl Into<String>, span: Span) {
        self.diagnostics
            .push(Diagnostic::warning(code, message, span));
    }

    fn plan_module_slots(&mut self) {
        let mut declarations: Vec<(CompactString, Span)> = Vec::new();
        for statement in &self.ast.statements {
            match &statement.kind {
                StmtKind::Variable { name, shared, .. } => {
                    if *shared { self.module_layout.shared.insert(name.value.clone()); }
                    declarations.push((name.value.clone(), name.span));
                }
                StmtKind::Class(class) => {
                    declarations.push((class.name.value.clone(), class.name.span));
                }
                StmtKind::Import(import) => {
                    declarations.extend(
                        import
                            .bindings
                            .iter()
                            .map(|binding| (binding.local.value.clone(), binding.local.span)),
                    );
                }
                _ => {}
            }
        }

        let mut next = 0u32;

        // Core globals are ordinary module slots after lowering. This keeps the
        // runtime hot path identical to user globals: one indexed load, no name
        // lookup and no dedicated LoadBuiltin opcode.
        for builtin in BuiltinId::ALL {
            self.module_layout
                .slots
                .insert(builtin.binding_name().into(), ModuleSlot(next));
            next += 1;
        }

        // Keep lexical class objects accessible from inherited instance methods
        // and nested closures, even when the user-facing class name is rebound.
        let mut classes = Vec::new();
        collect_class_declarations(&self.ast.statements, &mut classes);
        for (class, _) in classes {
            self.module_layout.slots.insert(
                compact_str::format_compact!("<class:{}>", class.name.span.start), ModuleSlot(next),
            );
            next += 1;
        }

        for (name, span) in declarations {
            self.insert_module_slot(&name, span, &mut next);
        }
    }

    fn plan_interfaces(&mut self) {
        let mut pending_interfaces: Vec<_> = self.ast.interfaces.iter().collect();
        let mut pending_aliases: Vec<_> = self.ast.type_aliases.iter().collect();

        while !pending_interfaces.is_empty() || !pending_aliases.is_empty() {
            let before = pending_interfaces.len() + pending_aliases.len();

            pending_interfaces.retain(|decl| {
                if !decl
                    .parents
                    .iter()
                    .all(|parent| self.interface_types.contains_key(&parent.value))
                    || !decl.fields.iter().all(|field| {
                        supported_interface_annotation(&field.annotation, &self.interface_types)
                    })
                {
                    return true;
                }

                let mut fields: Vec<ir::InterfaceFieldType> = Vec::new();
                for parent in &decl.parents {
                    let inherited = match &self.interface_types[&parent.value] {
                        Type::Interface(fields) | Type::Record(fields) => fields,
                        _ => {
                            self.diagnostics.push(Diagnostic::error(
                                "NAPALM-T002",
                                "an interface can only extend a structural interface/type",
                                parent.span,
                            ));
                            continue;
                        }
                    };
                    for field in inherited {
                        if let Some(old) = fields.iter().find(|candidate| candidate.name == field.name) {
                            if old != field {
                                self.diagnostics.push(Diagnostic::error(
                                    "NAPALM-T002",
                                    "conflicting inherited interface fields",
                                    parent.span,
                                ));
                            }
                        } else {
                            fields.push(field.clone());
                        }
                    }
                }

                for field in &decl.fields {
                    let field_ty = ir::InterfaceFieldType {
                        name: field.name.value.to_string(),
                        ty: resolve_type_annotation(
                            &field.annotation,
                            &self.top_level_class_sets,
                            &self.interface_types,
                        ),
                        optional: field.optional,
                        readonly: field.readonly,
                    };
                    if let Some(old) = fields.iter().find(|candidate| candidate.name == field_ty.name) {
                        if old != &field_ty {
                            self.diagnostics.push(Diagnostic::error(
                                "NAPALM-T002",
                                "incompatible interface field override",
                                field.name.span,
                            ));
                        }
                    } else {
                        fields.push(field_ty);
                    }
                }

                self.interface_types
                    .insert(decl.name.value.clone(), Type::Interface(fields.into_vec()));
                false
            });

            pending_aliases.retain(|decl| {
                let type_params = decl
                    .type_params
                    .iter()
                    .map(|param| param.value.clone())
                    .collect::<HashSet<_>>();
                if !supported_alias_annotation(&decl.annotation, &self.interface_types, &type_params) {
                    return true;
                }
                // Generic placeholders are intentionally erased to Top here. The
                // alias still preserves its structural shape, while concrete type
                // arguments remain a compile-time-only surface feature for now.
                let resolved = resolve_type_annotation(
                    &decl.annotation,
                    &self.top_level_class_sets,
                    &self.interface_types,
                );
                self.interface_types
                    .insert(decl.name.value.clone(), seal_structural_type(resolved));
                false
            });

            let after = pending_interfaces.len() + pending_aliases.len();
            if after == before {
                for decl in pending_interfaces.drain(..) {
                    self.diagnostics.push(Diagnostic::error(
                        "NAPALM-T002",
                        "unresolved, recursive or unsupported interface field type or parent",
                        decl.name.span,
                    ));
                }
                for decl in pending_aliases.drain(..) {
                    self.diagnostics.push(Diagnostic::error(
                        "NAPALM-T002",
                        "unresolved, recursive or unsupported type alias",
                        decl.name.span,
                    ));
                }
                break;
            }
        }

        // Let the runtime name these contracts (`typeof` reports
        // "Object implementation of Name"). Sorted for deterministic output.
        let mut named: Vec<(&CompactString, &Type)> = self.interface_types.iter().collect();
        named.sort_by(|left, right| left.0.cmp(right.0));
        let named: Vec<(CompactString, Type)> = named.into_iter().map(|(name, ty)| (name.clone(), ty.clone())).collect();
        for (name, ty) in named {
            let id = self.program.intern_string(&name);
            if !self.program.contract_names.iter().any(|(existing, existing_ty)| *existing == id && *existing_ty == ty) {
                self.program.contract_names.push((id, ty));
            }
        }

        // Preserve declaration kind separately from the resolved structural
        // type. The latter is not sufficient to distinguish a type alias of an
        // interface from an actual interface declaration.
        let module = self.module_id.expect("module id is assigned before contract planning");
        for (name, kind) in self.ast.interfaces.iter().map(|decl| (
            &decl.name.value,
            ir::ContractDeclarationKind::Interface,
        )).chain(self.ast.type_aliases.iter().map(|decl| (
            &decl.name.value,
            ir::ContractDeclarationKind::Type,
        ))) {
            let Some(contract) = self.interface_types.get(name).cloned() else { continue; };
            let name_id = self.program.intern_string(name);
            self.program.contract_declarations.push(ir::ContractDeclaration {
                module,
                name: name_id,
                contract,
                kind,
            });
        }
    }

    /// Contracts of concrete generic class uses (`Holder<number>`): the fields
    /// whose declared type mentions a type parameter, with the arguments
    /// substituted. Registered by spelling next to interfaces, so both
    /// `new Holder<number>(...)` and `h: Holder<number>` bind them.
    fn plan_generic_class_uses(&mut self) {
        let mut classes = Vec::new();
        collect_class_declarations(&self.ast.statements, &mut classes);
        for generic_use in &self.ast.generic_class_uses {
            let Some((class, _)) = classes
                .iter()
                .find(|(class, top)| *top && class.name.value == generic_use.class)
                .or_else(|| classes.iter().find(|(class, _)| class.name.value == generic_use.class))
            else {
                continue;
            };
            let Some(plan) = self.class_plans.get(&class.name.span) else { continue };
            let class_id = plan.id;
            let args: Vec<Type> = generic_use
                .args
                .iter()
                .map(|arg| resolve_type_annotation(arg, &self.top_level_class_sets, &self.interface_types))
                .collect();
            let env: HashMap<CompactString, Type> = class
                .type_params
                .iter()
                .zip(&args)
                .map(|(param, arg)| (param.value.clone(), arg.clone()))
                .collect();
            let fields = class
                .fields
                .iter()
                .filter(|field| !field.is_static)
                .filter_map(|field| {
                    let annotation = field.annotation.as_ref()?;
                    if !annotation_mentions_type_params(annotation, &class.type_params) {
                        return None;
                    }
                    Some(ir::InterfaceFieldType {
                        name: field.storage.value.strip_prefix('_').unwrap_or(&field.storage.value).to_owned(),
                        ty: resolve_type_annotation_with(annotation, &self.top_level_class_sets, &self.interface_types, &env),
                        optional: false,
                        readonly: false,
                    })
                })
                .collect();
            self.interface_types.insert(
                generic_use.name.value.clone(),
                Type::GenericInstance { class: class_id, args: args.into_vec(), fields },
            );
        }
    }

    /// Record the structural contracts each class declares with `implements`.
    /// Runs after `plan_interfaces` so contract names are resolved; the
    /// runtime propagates them to subclasses when linking class layouts.
    fn plan_class_contracts(&mut self) {
        let mut classes = Vec::new();
        collect_class_declarations(&self.ast.statements, &mut classes);
        for (class, _) in classes {
            if class.implements.is_empty() {
                continue;
            }
            let Some(plan) = self.class_plans.get(&class.name.span) else {
                continue;
            };
            let id = plan.id;
            let contracts: Vec<Type> = class
                .implements
                .iter()
                .filter_map(|name| self.interface_types.get(&name.value))
                .filter(|ty| matches!(ty, Type::Interface(_) | Type::Record(_)))
                .cloned()
                .collect();
            if let Some(info) = self.program.classes.iter_mut().find(|info| info.id == id) {
                info.implements = contracts.into_vec();
            }
        }
    }

    fn plan_module_binding_types(&mut self) {
        for statement in &self.ast.statements {
            let StmtKind::Variable {
                shared: _,
                name,
                annotation,
                initializer,
            } = &statement.kind
            else {
                continue;
            };

            let source_type = annotation
                .clone()
                .or_else(|| initializer.as_ref().and_then(infer_binding_type_annotation));
            if source_type.as_ref().is_some_and(|a| invalid_structural_annotation(a, &self.interface_types)) {
                self.diagnostics.push(Diagnostic::error("NAPALM-T002", "unsupported field type in object interface", name.span));
            }
            let (expected, origin, display) = match source_type.as_ref() {
                Some(annotation) => (
                    resolve_type_annotation(annotation, &self.top_level_class_sets, &self.interface_types),
                    annotation.span,
                    display_type_annotation(annotation),
                ),
                None => (Type::Top, name.span, "any".to_owned()),
            };
            self.module_binding_types.insert(
                name.value.clone(),
                StaticBindingType {
                    expected,
                    origin,
                    display,
                },
            );
        }
    }

    fn install_module_exports(&mut self, module: ModuleId) {
        // Napalm module-level bindings are public by name. Builtins and hidden
        // lexical class roots deliberately stay private. Imported bindings are
        // included, matching Napalm's ordinary module-variable semantics.
        let mut names = Vec::<(CompactString, ModuleSlot)>::new();
        let mut seen = HashSet::<CompactString>::default();

        for statement in &self.ast.statements {
            match &statement.kind {
                StmtKind::Variable { name, .. } => {
                    if let Some(slot) = self.module_layout.get(&name.value) {
                        if seen.insert(name.value.clone()) {
                            names.push((name.value.clone(), slot));
                        }
                    }
                }
                StmtKind::Class(class) => {
                    if let Some(slot) = self.module_layout.get(&class.name.value) {
                        if seen.insert(class.name.value.clone()) {
                            names.push((class.name.value.clone(), slot));
                        }
                    }
                }
                StmtKind::Import(import) => {
                    for binding in &import.bindings {
                        if let Some(slot) = self.module_layout.get(&binding.local.value) {
                            if seen.insert(binding.local.value.clone()) {
                                names.push((binding.local.value.clone(), slot));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(explicit) = &self.ast.exports {
            names = explicit.iter().filter_map(|(local, public)| {
                self.module_layout.get(&local.value).map(|slot| (public.value.clone(), slot))
            }).collect();
        }
        let exports = names
            .into_iter()
            .map(|(name, slot)| ModuleExport {
                name: self.program.intern_string(name),
                slot,
            })
            .collect();
        self.program.set_module_exports(module, exports);
    }

    fn insert_module_slot(&mut self, name: &str, span: Span, next: &mut u32) {
        if self.module_layout.slots.contains_key(name) {
            self.error(
                "NAPALM-L002",
                format!("module variable '{name}' is already declared"),
                span,
            );
            return;
        }
        self.module_layout
            .slots
            .insert(name.into(), ModuleSlot(*next));
        *next += 1;
    }

    fn plan_classes(&mut self, module: ModuleId) {
        let mut declaration_refs = Vec::new();
        collect_class_declarations(&self.ast.statements, &mut declaration_refs);
        // The AST is immutable for the entire Lowerer lifetime. Keep stable raw
        // pointers instead of deep-cloning ClassDecl (including methods/bodies)
        // merely to work around field-disjoint mutable borrows of `self` below.
        // No pointer escapes this planning phase.
        let declarations: SmallVec<[(*const ClassDecl, bool); 8]> = declaration_refs
            .into_iter()
            .map(|(class, top)| (class as *const ClassDecl, top))
            .collect();

        // First reserve every runtime class id so forward class references can be
        // resolved during the second pass.
        for &(class_ptr, top_level) in &declarations {
            let class = unsafe { &*class_ptr };
            let id = self.program.add_class(
                module,
                &class.name.value,
                None,
                0,
                0,
                class.is_foreign,
            );
            if top_level {
                self.top_level_classes
                    .insert(class.name.value.clone(), id);
            }
            self.class_plans.insert(
                class.name.span,
                ClassPlan {
                    id,
                    class_slot: self.module_layout.get(&format!("<class:{}>", class.name.span.start)).unwrap(),
                    declaration_span: class.name.span,
                    superclass: None,
                    fields: HashMap::default(),
                    field_types: HashMap::default(),
                    static_fields: HashMap::default(),
                    static_field_types: HashMap::default(),
                    methods: Vec::new(),
                },
            );
        }

        // Annotation types are nominal: `Node` admits every class of this
        // module that (transitively) extends `Node` by name. Subclasses from
        // other modules, or behind a computed `extends`, are not visible here;
        // the runtime contract check accepts them by walking the superclass
        // chain.
        let parents: HashMap<CompactString, CompactString> = declarations
            .iter()
            .filter(|&&(_, top_level)| top_level)
            .filter_map(|&(class_ptr, _)| {
                let class = unsafe { &*class_ptr };
                match class.superclass.as_ref().map(|expr| &expr.kind) {
                    Some(ExprKind::Name(parent)) => Some((class.name.value.clone(), parent.value.clone())),
                    _ => None,
                }
            })
            .collect();
        for (name, &id) in &self.top_level_classes {
            let descendants = self.top_level_classes.iter().filter(|(candidate, _)| {
                let mut cursor = parents.get(*candidate);
                // Bounded: a cyclic `extends` is reported elsewhere.
                for _ in 0..self.top_level_classes.len() {
                    match cursor {
                        Some(parent) if parent == name => return true,
                        Some(parent) => cursor = parents.get(parent),
                        None => return false,
                    }
                }
                false
            }).map(|(_, &descendant)| descendant);
            self.top_level_class_sets.insert(name.clone(), ClassSet::from_iter(std::iter::once(id).chain(descendants)));
        }

        // Field names are lexical to the class and can appear in nested closures
        // inside methods, so gather the complete set before assigning slots.
        let mut local_instance_fields: HashMap<Span, SmallVec<[&str; 8]>> = HashMap::default();
        let mut local_static_fields: HashMap<Span, SmallVec<[&str; 8]>> = HashMap::default();
        // Instance properties every class exposes itself: its accessors plus the
        // implicit fixed fields planned below. Subclasses consult this to avoid
        // reserving shadow slots for inherited properties.
        let mut inherited_properties: HashMap<Span, HashSet<&str>> = HashMap::default();
        for &(class_ptr, _) in &declarations {
            let class = unsafe { &*class_ptr };
            let mut instance = SmallVec::<[&str; 8]>::new();
            let mut statics = SmallVec::<[&str; 8]>::new();
            for method in &class.methods {
                let Some(body) = &method.body else { continue };
                let mut method_instance = SmallVec::<[&str; 8]>::new();
                collect_fields_in_body(body, &mut method_instance, &mut statics);
                // `this.name` inside a static method refers to the class object,
                // never to an instance. Do not accidentally reserve instance slots
                // for those writes.
                if !method.is_static {
                    instance.extend(method_instance);
                }
            }
            // The hidden cache/epoch storage of `computed` properties is only
            // ever touched by the VM, so no method body mentions it.
            instance.extend(
                class
                    .fields
                    .iter()
                    .filter(|field| !field.is_static && field.storage.value.starts_with("__reactive_computed_"))
                    .map(|field| field.storage.value.as_str()),
            );

            // Declared accessors (including the accessors synthesized for typed
            // class fields) keep their method semantics. A `this.x = ...` write to
            // such a property must call the setter instead of creating a second,
            // shadow fixed slot named `x` beside the backing `_x` field.
            let accessor_names = class
                .methods
                .iter()
                .filter(|method| !method.is_static)
                .filter_map(|method| match &method.signature {
                    MethodSignatureAst::Getter { name } | MethodSignatureAst::Setter { name, .. } => {
                        Some(name.value.as_str())
                    }
                    _ => None,
                })
                .collect::<HashSet<_>>();
            instance.retain(|name| !accessor_names.contains(name));

            dedup_preserve_order(&mut instance);
            dedup_preserve_order(&mut statics);
            let mut exposed = accessor_names;
            exposed.extend(instance.iter().copied());
            inherited_properties.insert(class.name.span, exposed);
            local_instance_fields.insert(class.name.span, instance);
            local_static_fields.insert(class.name.span, statics);
        }

        // A `this.x = ...` write in a subclass whose statically-known superclass
        // already owns `x` (as an accessor or a fixed field) must reach that
        // inherited property. Reserving a subclass-local slot would shadow it:
        // superclass methods and external reads would never observe the write.
        let class_by_name: HashMap<&str, &ClassDecl> = declarations
            .iter()
            .map(|&(class_ptr, _)| {
                let class = unsafe { &*class_ptr };
                (class.name.value.as_str(), class)
            })
            .collect();
        for &(class_ptr, _) in &declarations {
            let class = unsafe { &*class_ptr };
            let mut inherited = HashSet::<&str>::default();
            let mut visited = HashSet::<Span>::default();
            let mut superclass = class.superclass.as_ref();
            while let Some(ExprKind::Name(name)) = superclass.map(|expr| &expr.kind) {
                let Some(parent) = class_by_name.get(name.value.as_str()) else { break };
                if !visited.insert(parent.name.span) {
                    break; // Cycles are diagnosed by resolve_class_layout.
                }
                if let Some(exposed) = inherited_properties.get(&parent.name.span) {
                    inherited.extend(exposed.iter().copied());
                }
                superclass = parent.superclass.as_ref();
            }
            if !inherited.is_empty() {
                if let Some(instance) = local_instance_fields.get_mut(&class.name.span) {
                    // `_name` fields keep the classic per-class private storage;
                    // only JS-style `this.name` properties are shared.
                    instance.retain(|name| name.starts_with('_') || !inherited.contains(name));
                }
            }
        }

        // Resolve statically-known superclass identities for metadata/cycle
        // diagnostics. Instance field slots remain local to the declaring class;
        // runtime class linking relocates them after the actual superclass is
        // known, so imported/dynamic superclasses are fully supported.
        let mut resolving = HashSet::default();
        let mut resolved = HashSet::default();
        for &(class_ptr, _) in &declarations {
            let class = unsafe { &*class_ptr };
            self.resolve_class_layout(
                class,
                &local_instance_fields,
                &local_static_fields,
                &mut resolving,
                &mut resolved,
            );
        }
    }

    fn resolve_class_layout(
        &mut self,
        class: &ClassDecl,
        local_instance_fields: &HashMap<Span, SmallVec<[&str; 8]>>,
        local_static_fields: &HashMap<Span, SmallVec<[&str; 8]>>,
        resolving: &mut HashSet<Span>,
        resolved: &mut HashSet<Span>,
    ) {
        let key = class.name.span;
        if resolved.contains(&key) {
            return;
        }
        if !resolving.insert(key) {
            self.error(
                "NAPALM-L003",
                "cyclic statically-known superclass relationship",
                class.name.span,
            );
            return;
        }

        let static_super = class.superclass.as_ref().and_then(|expr| match &expr.kind {
            ExprKind::Name(name) => self.top_level_classes.get(&name.value).copied(),
            _ => None,
        });

        // Recurse only to preserve the useful compile-time cycle diagnostic.
        // Slot numbering itself is independent of the superclass layout.
        if let Some(super_id) = static_super {
            if let Some((super_decl, _)) = find_class_by_id(self.program, super_id, self.ast) {
                // `self.ast` is immutable while lowering. Capture the stable node
                // address before mutably recursing through `self` to avoid cloning
                // the complete superclass AST subtree.
                let super_decl = super_decl as *const ClassDecl;
                self.resolve_class_layout(
                    unsafe { &*super_decl },
                    local_instance_fields,
                    local_static_fields,
                    resolving,
                    resolved,
                );
            }
        }

        let locals = local_instance_fields.get(&key).cloned().unwrap_or_default();
        if locals.len() > MAX_NAPALM_FIELDS {
            self.error(
                "NAPALM-L005",
                "class contains too many instance fields",
                class.name.span,
            );
        }

        let statics = local_static_fields.get(&key).cloned().unwrap_or_default();
        if statics.len() > MAX_NAPALM_FIELDS {
            self.error(
                "NAPALM-L006",
                "class contains too many static fields",
                class.name.span,
            );
        }

        // Fixed-layout slots are local to the declaring class here. The runtime
        // turns them into absolute slots:
        //
        //   absolute = superclass.total_instance_fields + local_slot
        //
        // once, when CreateClass executes.
        let mut fields = HashMap::<CompactString, FieldSlot>::default();
        for (index, name) in locals.into_iter().enumerate() {
            fields.insert(name.into(), FieldSlot(index as u16));
        }

        let mut static_fields = HashMap::<CompactString, StaticFieldSlot>::default();
        for (index, name) in statics.into_iter().enumerate() {
            static_fields.insert(name.into(), StaticFieldSlot(index as u16));
        }

        let mut field_types = HashMap::default();
        let mut static_field_types = HashMap::default();
        for field in &class.fields {
            let expected = field
                .annotation
                .as_ref()
                .map(|annotation| {
                    resolve_type_annotation(
                        annotation,
                        &self.top_level_class_sets,
                        &self.interface_types,
                    )
                })
                .or_else(|| {
                    field.initializer.as_ref().and_then(infer_binding_type_annotation).map(
                        |annotation| {
                            resolve_type_annotation(
                                &annotation,
                                &self.top_level_class_sets,
                                &self.interface_types,
                            )
                        },
                    )
                })
                .unwrap_or(Type::Top);
            if field.is_static {
                static_field_types.insert(field.storage.value.clone(), expected);
            } else {
                field_types.insert(field.storage.value.clone(), expected);
            }
        }

        // Public property names by slot: a declared `x: T` field is stored as
        // `_x` behind `x` accessors, so it is reported as `x`.
        // Interned in slot order: `fields` is a hash map, and string ids are
        // numbered in interning order (reproducible builds).
        let mut field_names = crate::scratch_vec![ir::StringId(0); fields.len()];
        let mut by_slot: Vec<_> = fields.iter().collect();
        by_slot.sort_unstable_by_key(|(_, slot)| slot.0);
        for (name, slot) in by_slot {
            let public = name.strip_prefix('_').unwrap_or(name);
            field_names[slot.0 as usize] = self.program.intern_string(public);
        }
        // Fields typed with a class type parameter (`item: T`) are checked per
        // instance against its generic arguments.
        let mut generic_fields = crate::scratch_vec![false; fields.len()];
        for field in class.fields.iter().filter(|field| !field.is_static) {
            let mentions = field
                .annotation
                .as_ref()
                .is_some_and(|annotation| annotation_mentions_type_params(annotation, &class.type_params));
            if let (true, Some(slot)) = (mentions, fields.get(&field.storage.value)) {
                generic_fields[slot.0 as usize] = true;
            }
        }

        let id = self.class_plans[&key].id;
        if let Some(info) = self.program.classes.iter_mut().find(|info| info.id == id) {
            info.superclass = static_super;
            info.own_instance_field_count = fields.len() as u16;
            info.own_instance_field_types = std::vec![Type::Top; fields.len()];
            for (name, slot) in &fields {
                info.own_instance_field_types[slot.0 as usize] =
                    field_types.get(name.as_str()).cloned().unwrap_or(Type::Top);
            }
            info.own_instance_field_names = field_names.into_vec();
            info.own_generic_fields = generic_fields.into_vec();
            info.static_field_count = static_fields.len() as u16;
            info.static_field_types = std::vec![Type::Top; static_fields.len()];
            for (name, slot) in &static_fields {
                info.static_field_types[slot.0 as usize] =
                    static_field_types.get(name.as_str()).cloned().unwrap_or(Type::Top);
            }
        }

        let plan = self.class_plans.get_mut(&key).unwrap();
        plan.superclass = static_super;
        plan.fields = fields;
        plan.field_types = field_types;
        plan.static_fields = static_fields;
        plan.static_field_types = static_field_types;

        resolving.remove(&key);
        resolved.insert(key);
    }

    fn collect_and_intern_symbols(&mut self) {
        let mut keys = HashSet::default();
        collect_method_keys_in_statements(&self.ast.statements, &mut keys);

        // Compiler-generated protocol calls.
        keys.insert(MethodKey {
            name: "iterate".into(),
            kind: MethodKind::Method,
            arity: 1,
        });
        keys.insert(MethodKey {
            name: "iteratorValue".into(),
            kind: MethodKind::Method,
            arity: 1,
        });
        keys.insert(MethodKey {
            name: "toString".into(),
            kind: MethodKind::Getter,
            arity: 0,
        });
        keys.insert(MethodKey {
            name: "toString".into(),
            kind: MethodKind::Method,
            arity: 0,
        });
        // Napalm surface sugar lowered by the compiler itself.
        keys.insert(MethodKey {
            name: "keys".into(),
            kind: MethodKind::Getter,
            arity: 0,
        });
        keys.insert(MethodKey {
            name: "[]".into(),
            kind: MethodKind::SubscriptGetter,
            arity: 1,
        });
        keys.insert(MethodKey {
            name: "__spreadInto".into(),
            kind: MethodKind::Method,
            arity: 1,
        });
        // `inherits`, `implements` and `instanceof Contract` lower to hidden
        // System natives.
        keys.insert(MethodKey {
            name: "__inherits".into(),
            kind: MethodKind::Method,
            arity: 2,
        });
        keys.insert(MethodKey {
            name: "__implements".into(),
            kind: MethodKind::Method,
            arity: 3,
        });
        keys.insert(MethodKey {
            name: "__typeof".into(),
            kind: MethodKind::Method,
            arity: 1,
        });

        // A fixed order: the set's hasher is seeded per process, and symbols
        // are numbered in interning order, so iterating it directly made every
        // compilation of the same source number methods differently.
        let mut keys: Vec<MethodKey> = keys.into_iter().collect();
        keys.sort_unstable_by(|a, b| (a.name.as_str(), a.kind as u8, a.arity).cmp(&(b.name.as_str(), b.kind as u8, b.arity)));
        for key in keys {
            let symbol = self.program.intern_method(&key.name, key.kind, key.arity);
            self.symbols.methods.insert(key, symbol);
        }
    }

    fn preintern_strings(&mut self) {
        self.string_ids.insert(self.source_name.to_compact_string(), self.program.intern_string(self.source_name));
        self.string_ids.insert(self.module_name.to_compact_string(), self.program.intern_string(self.module_name));
        let arena = crate::napalm_arena::bump();
        let mut strings = BumpVec::new_in(&arena);
        collect_strings_in_statements(&self.ast.statements, &mut strings);
        for bytes in strings {
            if let Ok(text) = std::str::from_utf8(&bytes) {
                let id = self.program.intern_string(text);
                self.string_ids.insert(text.to_compact_string(), id);
            }
        }
        // Import names are needed by every compilation root, including methods
        // and nested closures. Discover them through the frontend's exhaustive
        // AST walker rather than only scanning statement blocks.
        for import in front::module_imports(self.ast) {
            if let Ok(module_name) = std::str::from_utf8(&import.module) {
                let id = self.program.intern_string(module_name);
                self.string_ids.insert(module_name.to_compact_string(), id);
            }
            for binding in &import.bindings {
                let id = self.program.intern_string(&binding.imported.value);
                self.string_ids.insert(binding.imported.value.to_compact_string(), id);
            }
        }

        // Resolved module identities may not occur literally in source. Keep a
        // dedicated import lookup instead of overwriting string_ids: the program
        // may legitimately contain an ordinary string literal whose bytes equal
        // an import specifier, and that literal must preserve its source value.
        // Sorted: the map's hasher is seeded per instance (reproducible builds).
        let mut imports: Vec<_> = self.options.import_map.iter().collect();
        imports.sort_unstable();
        for (source_spelling, canonical) in imports {
            let id = self.program.intern_string(canonical);
            self.string_ids.insert(canonical.to_compact_string(), id);
            self.import_ids.insert(source_spelling.to_compact_string(), id);
        }
    }

    fn compile_methods(&mut self, module: ModuleId) {
        let mut class_refs = Vec::new();
        collect_class_declarations(&self.ast.statements, &mut class_refs);
        for (class, _) in class_refs {
            let class_id = self.class_plans[&class.name.span].id;
            let mut plans = Vec::new();
            for method in &class.methods {
                let Some((name, kind, arity)) = method_signature_key(&method.signature) else {
                    continue;
                };
                if arity > MAX_NAPALM_ARITY {
                    self.error(
                        "NAPALM-L007",
                        format!("Napalm methods may have at most {MAX_NAPALM_ARITY} parameters"),
                        method.span,
                    );
                    continue;
                }
                let symbol = self.symbols.expect(&name, kind, arity);
                let bind_static = method.is_static || method.is_constructor;

                if method.is_foreign || method.body.is_none() {
                    let foreign = self.program.add_foreign_function(
                        self.module_name,
                        &class.name.value,
                        symbol,
                        bind_static,
                    );
                    plans.push(MethodPlan {
                        symbol,
                        function: None,
                        foreign: Some(foreign),
                        bind_static,
                    });
                    continue;
                }

                // Constructor bodies are private instance initializers. Their
                // public static factories allocate once before calling them.
                let body_symbol = if method.is_constructor {
                    let key = MethodKey {
                        name: compact_str::format_compact!("<init>{name}"), kind: MethodKind::Method, arity: arity as u8,
                    };
                    let symbol = self.program.intern_method(&key.name, key.kind, key.arity);
                    self.symbols.methods.insert(key, symbol);
                    symbol
                } else {
                    symbol
                };
                let (analysis, diagnostics) =
                    Analyzer::method(method, self.options.warn_shadowing);
                self.diagnostics.extend(diagnostics);

                self.compile_closure_descendants(
                    module,
                    &analysis,
                    FunctionNodeId(0),
                    Some(MethodContextSpec {
                        class: class_id,
                        class_span: class.name.span,
                        method_symbol: body_symbol,
                        static_method: method.is_static,
                    }),
                );

                let function_kind = if method.is_constructor {
                    FunctionKind::Constructor
                } else if method.is_static {
                    FunctionKind::StaticMethod
                } else {
                    FunctionKind::Method
                };
                let spec = FunctionSpec {
                    name: format!("{}.{}", class.name.value, display_method_signature(&method.signature)),
                    kind: function_kind,
                    class: Some(class_id),
                    class_span: Some(class.name.span),
                    method_symbol: Some(body_symbol),
                    constructor: method.is_constructor,
                    static_method: method.is_static,
                    is_async: method.is_async,
                    is_concurrent: false,
                };
                if let Some(function) = self.compile_function_node(module, &analysis, FunctionNodeId(0), spec) {
                    self.method_functions.insert(method.span, function);
                    // A getter whose class declares the matching hidden fields
                    // is the body of a `computed` property.
                    if let (MethodSignatureAst::Getter { name }, false) = (&method.signature, method.is_static) {
                        use crate::napalm_front_main::{computed_hidden_field_name, COMPUTED_HIDDEN_FIELDS};
                        let slots = COMPUTED_HIDDEN_FIELDS.map(|kind| {
                            self.class_plans[&class.name.span].fields.get(computed_hidden_field_name(kind, &name.value).as_str()).map(|slot| slot.0)
                        });
                        if let [Some(cache), epoch, state] = slots {
                            // The VM addresses all three from the cache slot.
                            if epoch == cache.checked_add(1) && state == cache.checked_add(2) {
                                if let Some(function) = self.program.function_mut(function) {
                                    function.memoization = ir::MemoizationKind::Reactive { cache_slot: cache };
                                }
                            } else {
                                self.error(
                                    "NAPALM-L900",
                                    format!("internal error: storage of computed property '{}' is not contiguous", name.value),
                                    method.span,
                                );
                            }
                        }
                    }
                    // Trailing defaulted parameters may be omitted. Dispatch is
                    // by (name, arity), so every shorter arity gets an adapter
                    // that pads with null (selecting the defaults) and forwards,
                    // unless the class declares that arity explicitly.
                    let required = if kind == MethodKind::Method {
                        arity - method_formal_params(&method.signature).rev()
                            .take_while(|param| param.value.starts_with(front::DEFAULT_PARAMETER_PREFIX))
                            .count()
                    } else {
                        arity
                    };
                    let declared = |shorter: usize| class.methods.iter().any(|other| {
                        other.is_static == method.is_static
                            && method_signature_key(&other.signature) == Some((name.clone(), kind, shorter))
                    });
                    if method.is_constructor {
                        plans.push(MethodPlan {
                            symbol: body_symbol,
                            function: Some(function),
                            foreign: None,
                            bind_static: false,
                        });
                        let factory = self.compile_constructor_factory(module, class, class_id, &name, arity, Some(function));
                        plans.push(MethodPlan {
                            symbol, function: Some(factory), foreign: None, bind_static: true,
                        });
                        for shorter in (required..arity).filter(|&shorter| !declared(shorter)) {
                            let receiver = Type::Instance(ClassSet::singleton(class_id));
                            let label = format!("{}.<init>{name}/{shorter}<defaults>", class.name.value);
                            let initializer = self.compile_default_arity_adapter(
                                module, label, FunctionKind::Method, receiver, shorter, arity,
                                DefaultArityTarget::Initializer(function),
                            );
                            let init_symbol = self.program.intern_method(
                                &compact_str::format_compact!("<init>{name}"), MethodKind::Method, shorter as u8,
                            );
                            plans.push(MethodPlan {
                                symbol: init_symbol, function: Some(initializer), foreign: None, bind_static: false,
                            });
                            let factory =
                                self.compile_constructor_factory(module, class, class_id, &name, shorter, Some(initializer));
                            let symbol = self.program.intern_method(&name, MethodKind::Method, shorter as u8);
                            plans.push(MethodPlan {
                                symbol, function: Some(factory), foreign: None, bind_static: true,
                            });
                        }
                        continue;
                    }
                    for shorter in (required..arity).filter(|&shorter| !declared(shorter)) {
                        let (function_kind, receiver) = if method.is_static {
                            (FunctionKind::StaticMethod, Type::Class(ClassSet::singleton(class_id)))
                        } else {
                            (FunctionKind::Method, Type::Instance(ClassSet::singleton(class_id)))
                        };
                        let label = format!("{}.{name}/{shorter}<defaults>", class.name.value);
                        let adapter = self.compile_default_arity_adapter(
                            module, label, function_kind, receiver, shorter, arity,
                            DefaultArityTarget::Method(function),
                        );
                        plans.push(MethodPlan {
                            symbol: self.program.intern_method(&name, kind, shorter as u8),
                            function: Some(adapter),
                            foreign: None,
                            bind_static,
                        });
                    }
                    plans.push(MethodPlan {
                        symbol,
                        function: Some(function),
                        foreign: None,
                        bind_static,
                    });
                }
            }
            // A class without declared constructors inherits its superclass's
            // constructors (a root class gets an empty `new()`), so `new C(...)`
            // and `super(...)` always reach the same initializers they would
            // with an explicit `constructor(...args) { super(...args); }`.
            // Do not replace an explicitly defined static new().
            if !class.is_foreign && !class.methods.iter().any(|method| method.is_constructor) {
                let explicit_static = |arity: usize| class.methods.iter().any(|method| method.is_static
                    && method_signature_key(&method.signature) == Some(("new".into(), MethodKind::Method, arity)));
                let fields = class
                    .methods
                    .iter()
                    .find(|method| !method.is_static
                        && method_signature_key(&method.signature)
                            == Some((INHERITED_FIELD_INITIALIZER.into(), MethodKind::Method, 0)))
                    .and_then(|method| self.method_functions.get(&method.span).copied());
                // (own arity, superclass initializer arity to forward to)
                let forwards: Vec<(usize, Option<usize>)> = if class.superclass.is_none() {
                    crate::scratch_vec![(0, None)]
                } else {
                    match self.superclass_constructor_arities(class) {
                        // Statically known: fewer arguments are padded with null,
                        // like omitted JavaScript constructor arguments.
                        Some(parent) => {
                            let max = parent.iter().copied().max().unwrap_or(0);
                            (0..=max)
                                .filter_map(|arity| {
                                    parent.iter().copied().filter(|&p| p >= arity).min()
                                        .map(|target| (arity, Some(target)))
                                })
                                .collect()
                        }
                        // Dynamic or imported superclass: forward every arity and
                        // let dispatch report a missing superclass constructor.
                        None => (0..=MAX_NAPALM_ARITY).map(|arity| (arity, Some(arity))).collect(),
                    }
                };
                for (arity, target) in forwards {
                    let initializer =
                        self.compile_inherited_initializer(module, class, class_id, arity, target, fields);
                    let key = MethodKey {
                        name: "<init>new".into(), kind: MethodKind::Method, arity: arity as u8,
                    };
                    let init_symbol = self.program.intern_method(&key.name, key.kind, key.arity);
                    self.symbols.methods.insert(key, init_symbol);
                    plans.push(MethodPlan {
                        symbol: init_symbol, function: Some(initializer), foreign: None, bind_static: false,
                    });
                    if !explicit_static(arity) {
                        let symbol = self.program.intern_method("new", MethodKind::Method, arity as u8);
                        let factory =
                            self.compile_constructor_factory(module, class, class_id, "new", arity, Some(initializer));
                        plans.push(MethodPlan {
                            symbol, function: Some(factory), foreign: None, bind_static: true,
                        });
                    }
                }
            }
            self.class_plans.get_mut(&class.name.span).unwrap().methods = plans.into();
        }
    }

    fn compile_constructor_factory(
        &mut self,
        module: ModuleId,
        class: &ClassDecl,
        class_id: ClassId,
        name: &str,
        arity: usize,
        initializer: Option<FuncId>,
    ) -> FuncId {
        let mut params = OwnedVec::with_capacity(arity + 1);
        params.push(Type::Class(ClassSet::singleton(class_id)));
        params.extend((0..arity).map(|_| Type::Top));
        let mut builder = Builder::new(
            self.program, module, format!("{}.{name}<factory>", class.name.value),
            FunctionKind::StaticMethod, params, Type::Instance(ClassSet::singleton(class_id)),
        );
        let instance = builder.alloc_instance(class_id);
        if let Some(callee) = initializer {
            let mut args = OwnedVec::with_capacity(arity + 1);
            args.push(instance);
            args.extend((1..=arity).map(|index| builder.param(index)));
            builder.emit1(Inst::CallDirect { conv: ir::CallConv::Napalm, callee, args }, Type::Top);
        }
        builder.ret(instance);
        builder.finish()
    }

    /// `name/arity` of a method whose omitted trailing parameters have
    /// defaults: pad the missing arguments with null (which selects each
    /// default) and call this class's own full-arity implementation directly.
    /// A direct call (rather than dynamic dispatch) keeps `super.m()` inside an
    /// override of `m(x = ...)` from re-entering the override.
    fn compile_default_arity_adapter(
        &mut self,
        module: ModuleId,
        label: String,
        kind: FunctionKind,
        receiver: Type,
        arity: usize,
        target_arity: usize,
        target: DefaultArityTarget,
    ) -> FuncId {
        let mut params = OwnedVec::with_capacity(arity + 1);
        params.push(receiver.clone());
        params.extend((0..arity).map(|_| Type::Top));
        let (callee, returns_receiver) = match target {
            DefaultArityTarget::Initializer(callee) => (callee, true),
            DefaultArityTarget::Method(callee) => (callee, false),
        };
        let result = if returns_receiver { receiver } else { Type::Top };
        let mut builder = Builder::new(self.program, module, label, kind, params, result);
        let this = builder.param(0);
        let mut args = OwnedVec::with_capacity(target_arity + 1);
        args.push(this);
        args.extend((1..=arity).map(|index| builder.param(index)));
        while args.len() <= target_arity {
            args.push(builder.const_null());
        }
        let value = builder.emit1(Inst::CallDirect { conv: ir::CallConv::Napalm, callee, args }, Type::Top);
        builder.ret(if returns_receiver { this } else { value });
        builder.finish()
    }

    /// Constructor arities a class without explicit constructors inherits from
    /// its superclass chain, or `None` when the chain is not statically known
    /// in this module (dynamic superclass expressions, imported classes).
    fn superclass_constructor_arities(&self, class: &ClassDecl) -> Option<Vec<usize>> {
        let mut current = class;
        let mut visited = HashSet::<Span>::default();
        loop {
            let ExprKind::Name(name) = &current.superclass.as_ref()?.kind else { return None };
            let id = *self.top_level_classes.get(&name.value)?;
            let (parent, _) = find_class_by_id(self.program, id, self.ast)?;
            if !visited.insert(parent.name.span) {
                return None; // Cycles are diagnosed elsewhere.
            }
            let mut arities: Vec<usize> = parent
                .methods
                .iter()
                .filter(|method| method.is_constructor)
                .filter_map(|method| method_signature_key(&method.signature).map(|(_, _, arity)| arity))
                .collect();
            if !arities.is_empty() {
                arities.sort_unstable();
                arities.dedup();
                return Some(arities);
            }
            if parent.superclass.is_none() {
                return Some(crate::scratch_vec![0]); // Root without constructors: empty new().
            }
            current = parent;
        }
    }

    /// `<init>new/arity` for a class without explicit constructors: forward the
    /// arguments to the superclass initializer of arity `target` (padding the
    /// missing ones with null), then run the class's own field initializers.
    fn compile_inherited_initializer(
        &mut self,
        module: ModuleId,
        class: &ClassDecl,
        class_id: ClassId,
        arity: usize,
        target: Option<usize>,
        fields: Option<FuncId>,
    ) -> FuncId {
        let mut params = OwnedVec::with_capacity(arity + 1);
        params.push(Type::Instance(ClassSet::singleton(class_id)));
        params.extend((0..arity).map(|_| Type::Top));
        let mut builder = Builder::new(
            self.program, module, format!("{}.new/{arity}<inherited>", class.name.value),
            FunctionKind::Method, params, Type::Instance(ClassSet::singleton(class_id)),
        );
        let this = builder.param(0);
        if let Some(target) = target {
            let mut args = OwnedVec::with_capacity(target);
            args.extend((1..=arity).map(|index| builder.param(index)));
            while args.len() < target {
                args.push(builder.const_null());
            }
            let symbol = builder.intern_method("<init>new", MethodKind::Method, target as u8);
            builder.invoke_super(class_id, this, symbol, args);
        }
        if let Some(fields) = fields {
            builder.emit1(Inst::CallDirect { conv: ir::CallConv::Napalm, callee: fields, args: std::vec![this] }, Type::Top);
        }
        builder.ret(this);
        builder.finish()
    }

    fn compile_closure_descendants(
        &mut self,
        module: ModuleId,
        analysis: &RootAnalysis,
        parent: FunctionNodeId,
        method_context: Option<MethodContextSpec>,
    ) {
        for &child in analysis.children(parent) {
            self.compile_closure_descendants(module, analysis, child, method_context);
            let span = analysis.nodes[child.0]
                .closure_span
                .expect("non-root function nodes are closures");
            let spec = FunctionSpec {
                name: format!("<closure@{}>", span.start),
                kind: FunctionKind::Closure,
                class: method_context.as_ref().map(|context| context.class),
                class_span: method_context.as_ref().map(|context| context.class_span),
                method_symbol: method_context.as_ref().map(|context| context.method_symbol),
                constructor: false,
                static_method: method_context
                    .as_ref()
                    .map(|context| context.static_method)
                    .unwrap_or(false),
                is_async: analysis.nodes[child.0].is_async,
                is_concurrent: analysis.nodes[child.0].is_concurrent,
            };
            if let Some(function) = self.compile_function_node(module, analysis, child, spec) {
                self.closure_functions
                    .insert((analysis as *const _ as usize, child.0), function);
            }
        }
    }

    fn install_worker_function_bindings(&mut self, module: ModuleId, analysis: &RootAnalysis<'_>) {
        let analysis_key = analysis as *const _ as usize;
        let mut bindings = Vec::new();

        for statement in &self.ast.statements {
            let StmtKind::Variable {
                name,
                initializer: Some(Expr { kind: ExprKind::Closure(body), .. }),
                ..
            } = &statement.kind
            else {
                continue;
            };

            if !self.worker_function_names.contains(&name.value) {
                continue;
            }
            let Some(slot) = self.module_layout.get(&name.value) else {
                continue;
            };
            let Some(node_id) = analysis.closure_map.get(&body.span).copied() else {
                self.diagnostics.push(Diagnostic::error(
                    "NAPALM-L105",
                    format!("missing function metadata for worker-callable function '{}'", name.value),
                    name.span,
                ));
                continue;
            };
            let Some(function) = self
                .closure_functions
                .get(&(analysis_key, node_id.0))
                .copied()
            else {
                self.diagnostics.push(Diagnostic::error(
                    "NAPALM-L105",
                    format!("worker-callable function '{}' was not compiled", name.value),
                    name.span,
                ));
                continue;
            };

            // A code-only worker binding must never carry a closure environment.
            // Module globals are deliberately not lexical captures; attempts to
            // read them are rejected at worker runtime instead.
            if analysis.nodes[node_id.0].captures.is_empty() {
                bindings.push(WorkerFunctionBinding { slot, function });
            }
        }

        self.program
            .set_module_worker_function_bindings(module, bindings.into_vec());
    }

    fn compile_function_node(
        &mut self,
        module: ModuleId,
        analysis: &RootAnalysis,
        node_id: FunctionNodeId,
        spec: FunctionSpec,
    ) -> Option<FuncId> {
        let node = &analysis.nodes[node_id.0];
        let has_receiver = spec.class.is_some() && spec.kind != FunctionKind::Closure;
        let receiver_type = if has_receiver {
            spec.class.map(|class| {
                if spec.static_method {
                    Type::Class(ClassSet::singleton(class))
                } else {
                    Type::Instance(ClassSet::singleton(class))
                }
            })
        } else {
            None
        };
        // These types become the function signature; build its owned buffer
        // directly rather than copying it out of the scratch arena afterwards.
        let mut param_types = OwnedVec::with_capacity(node.parameter_count + usize::from(has_receiver));
        if let Some(receiver_type) = receiver_type {
            param_types.push(receiver_type);
        }
        param_types.extend((0..node.parameter_count).map(|_| Type::Top));

        // A declared result type becomes the function's signature result. The
        // lowering below validates every return path against it, so the
        // signature is a sound guarantee rather than a hint. `never`/unparsed
        // annotations resolve to Bottom and `void`/generics to Top: neither
        // constrains returns, so both are treated as "no contract".
        let return_contract = match &node.ast {
            FunctionAst::Body(body) if !spec.constructor => {
                body.return_type.as_ref().and_then(|annotation| {
                    if invalid_structural_annotation(annotation, &self.interface_types) {
                        self.diagnostics.push(Diagnostic::error(
                            "NAPALM-T002",
                            "unsupported field type in object interface",
                            annotation.span,
                        ));
                        return None;
                    }
                    let expected = resolve_type_annotation(
                        annotation,
                        &self.top_level_class_sets,
                        &self.interface_types,
                    );
                    // Async returns adopt Promises without awaiting them inside
                    // the body (which would change catch/finally semantics).
                    // Check immediate values and persist the same contract on
                    // adopted Promises until they settle.
                    let expected = if spec.is_async {
                        let inner = match expected {
                            Type::Builtin(BuiltinId::Promise, inner) => inner.map_or(Type::Top, |inner| *inner),
                            other => other,
                        };
                        if matches!(inner, Type::Top | Type::Bottom) {
                            inner
                        } else {
                            Type::flow_join_many([inner.clone(), Type::Builtin(BuiltinId::Promise, Some(Box::new(inner)))])
                        }
                    } else {
                        expected
                    };
                    (!matches!(expected, Type::Top | Type::Bottom)).then(|| StaticBindingType {
                        expected,
                        origin: annotation.span,
                        display: display_type_annotation(annotation),
                    })
                })
            }
            _ => None,
        };
        let result_type = return_contract
            .as_ref()
            .map_or(Type::Top, |contract| contract.expected.clone());

        let mut builder = Builder::new(
            self.program,
            module,
            &spec.name,
            spec.kind,
            param_types,
            result_type,
        );
        if let Some(contract) = &return_contract {
            let _ = builder.intern_structural_layout(&contract.expected);
        }
        builder.set_async(spec.is_async);
        builder.set_concurrent(spec.is_concurrent);
        if let Some(class) = spec.class {
            // Methods and closures nested inside them use field slots local to
            // this declaring class. The runtime relocates them exactly once when
            // CreateClass knows the actual superclass layout.
            builder.set_field_owner(class);
        }

        // Concurrent closures capture only explicitly shared collection identities.
        // Shared bindings travel by value; no mutable lexical cell crosses threads.
        if spec.is_concurrent && node.captures.iter().any(|id| !analysis.binding(*id).shared) {
            let span = node.closure_span.unwrap_or_else(|| function_node_span(node));
            self.diagnostics.push(
                Diagnostic::error(
                    "NAPALM-L041",
                    "a concurrent function can only capture shared Map/Set bindings",
                    span,
                )
                .with_primary_label(span, "pass captured values explicitly as `launch` arguments")
                .with_note("Only shared concurrent collections can cross the lexical capture boundary."),
            );
            return None;
        }

        // Captures must be declared before *any* emitted instruction.
        let mut capture_values = Env::default();
        for binding in &node.captures {
            let info = analysis.binding(*binding);
            let mode = if info.mutated && !info.shared {
                CaptureMode::ByCell
            } else {
                CaptureMode::ByValue
            };
            let ty = if mode == CaptureMode::ByCell {
                Type::Cell(Box::new(Type::Top))
            } else if info.shared {
                info.source_type.as_ref().map(|a| resolve_type_annotation(a, &self.top_level_class_sets, &self.interface_types)).unwrap_or(Type::Top)
            } else {
                Type::Top
            };
            let value = builder.add_capture(ty, mode);
            capture_values.insert(*binding, Storage::from_capture(value, mode));
        }

        let method_context = spec.class.map(|class| {
            let plan = self
                .class_plans
                .get(&spec.class_span.expect("method class has a source declaration"))
                .expect("class plan must exist for method function");
            MethodContext {
                class,
                class_slot: plan.class_slot,
                method_symbol: spec.method_symbol,
                constructor: spec.constructor,
                static_method: spec.static_method,
                fields: &plan.fields,
                field_types: &plan.field_types,
                static_fields: &plan.static_fields,
                static_field_types: &plan.static_field_types,
            }
        });

        let binding_types = analysis.resolved_binding_types(&self.top_level_class_sets, &self.interface_types);

        let context = FunctionCompilerContext {
            source_name: self.source_name,
            source: self.source,
            line_starts: &self.line_starts,
            source_file: self.source_file,
            module,
            module_layout: &self.module_layout,
            module_binding_types: &self.module_binding_types,
            worker_function_names: &self.worker_function_names,
            interface_types: &self.interface_types,
            top_level_classes: &self.top_level_classes,
            top_level_class_sets: &self.top_level_class_sets,
            implicit_this: self.ast.exports.is_none(),
            symbols: &self.symbols,
            class_plans: &self.class_plans,
            string_ids: &self.string_ids,
            import_ids: &self.import_ids,
            analysis,
            node_id,
            closure_functions: &self.closure_functions,
            method_context,
            has_receiver,
            is_concurrent: spec.is_concurrent,
            allows_await: node.is_async || node.is_concurrent || (node_id.0 == 0 && spec.kind == FunctionKind::ModuleBody),
            return_contract,
        };
        let diagnostics = &mut self.diagnostics;
        let mut compiler = FunctionCompiler::new(builder, context, diagnostics, capture_values, binding_types);
        compiler.initialize_parameters();
        compiler.lower_body();
        let function_id = compiler.finish();

        if let Some(function) = self.program.function(function_id) {
            if let Err(errors) = ir::verify_function(function) {
                let span = function_node_span(&analysis.nodes[node_id.0]);
                for error in errors {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "NAPALM-L900",
                            format!("generated invalid WIR: {error}"),
                            span,
                        )
                        .with_note("This indicates a lowering bug, not a Napalm source error."),
                    );
                }
            }
        }
        Some(function_id)
    }
}

// =============================================================================
// Function lowering
// =============================================================================

#[derive(Clone, Debug)]
struct FunctionSpec {
    name: String,
    kind: FunctionKind,
    class: Option<ClassId>,
    class_span: Option<Span>,
    method_symbol: Option<MethodSymbol>,
    constructor: bool,
    static_method: bool,
    is_async: bool,
    is_concurrent: bool,
}

/// Enclosing-method identity for closures nested in a method body. Closures
/// only need the class/symbol identity; field tables come from `ClassPlan`.
#[derive(Clone, Copy, Debug)]
struct MethodContextSpec {
    class: ClassId,
    class_span: Span,
    method_symbol: MethodSymbol,
    static_method: bool,
}

/// Borrows the class tables from the module's `ClassPlan` (immutable while
/// functions lower), so it is `Copy`: field accesses used to clone four
/// HashMaps per `this.x` / `super` / static-field expression.
#[derive(Clone, Copy, Debug)]
struct MethodContext<'a> {
    class: ClassId,
    class_slot: ModuleSlot,
    method_symbol: Option<MethodSymbol>,
    constructor: bool,
    static_method: bool,
    fields: &'a HashMap<CompactString, FieldSlot>,
    field_types: &'a HashMap<CompactString, Type>,
    static_fields: &'a HashMap<CompactString, StaticFieldSlot>,
    static_field_types: &'a HashMap<CompactString, Type>,
}

/// Lowering environment: binding -> current storage. Cloned at every branch
/// and join, and usually holds a function's few live locals, so it is inline.
/// Inline iteration follows insertion order, which keeps join block-parameter
/// order deterministic for typical functions.
type Env = SmallMap<BindingId, Storage>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Storage {
    Value(ValueId),
    Cell(ValueId),
}

impl Storage {
    fn from_capture(value: ValueId, mode: CaptureMode) -> Self {
        match mode {
            CaptureMode::ByValue => Storage::Value(value),
            CaptureMode::ByCell => Storage::Cell(value),
        }
    }
}

type ExceptionRegionId = usize;

#[derive(Clone, Debug)]
struct ExceptionRegionBuild {
    handler: ir::BlockId,
    error: ValueId,
    depth: u16,
    protected_blocks: Vec<ir::BlockId>,
}

#[derive(Clone, Debug)]
enum ExitAction {
    IteratorClose {
        sequence: ValueId,
        region: ExceptionRegionId,
    },
    Defer {
        body: Box<Stmt>,
        region: ExceptionRegionId,
        error_only: bool,
    },
    Finally {
        body: Box<Stmt>,
        region: ExceptionRegionId,
    },
}

#[derive(Clone, Copy, Debug)]
struct CleanupScope {
    action_start: usize,
    region_start: usize,
}

#[derive(Clone, Debug)]
struct LoopContext {
    continue_target: ir::BlockId,
    break_target: ir::BlockId,
    carried: Vec<BindingId>,
    continue_prefix: Vec<ValueId>,
    exit_action_depth: usize,
}

struct FunctionCompilerContext<'a> {
    source_name: &'a str,
    source: &'a str,
    line_starts: &'a [usize],
    source_file: ir::StringId,
    module: ModuleId,
    module_layout: &'a ModuleLayout,
    module_binding_types: &'a HashMap<CompactString, StaticBindingType>,
    worker_function_names: &'a HashSet<CompactString>,
    top_level_classes: &'a HashMap<CompactString, ClassId>,
    top_level_class_sets: &'a HashMap<CompactString, ClassSet>,
    interface_types: &'a HashMap<CompactString, Type>,
    implicit_this: bool,
    symbols: &'a SymbolTable,
    class_plans: &'a HashMap<Span, ClassPlan>,
    string_ids: &'a HashMap<CompactString, ir::StringId>,
    import_ids: &'a HashMap<CompactString, ir::StringId>,
    analysis: &'a RootAnalysis<'a>,
    node_id: FunctionNodeId,
    /// Already-compiled closures keyed by (analysis address, node index).
    /// Children are compiled before their parent, so every nested closure this
    /// function creates is present.
    closure_functions: &'a HashMap<(usize, usize), FuncId>,
    method_context: Option<MethodContext<'a>>,
    has_receiver: bool,
    is_concurrent: bool,
    allows_await: bool,
    /// Declared result contract (`function f(): T`). Every `return` validates
    /// against it, which makes `Signature::result` a guarantee callers can use.
    return_contract: Option<StaticBindingType>,
}

struct FunctionCompiler<'p, 'a, 'd> {
    builder: Builder<'p>,
    context: FunctionCompilerContext<'a>,
    diagnostics: &'d mut std::vec::Vec<Diagnostic>,
    env: Env,
    binding_types: BindingTypes<'a>,
    loops: Vec<LoopContext>,
    constructor_this: Option<ValueId>,
    cleanup_scopes: Vec<CleanupScope>,
    exit_actions: Vec<ExitAction>,
    exception_regions: Vec<ExceptionRegionBuild>,
    active_regions: Vec<ExceptionRegionId>,
    suppressed_regions: HashSet<ExceptionRegionId>,
    in_cleanup: usize,
}

impl<'p, 'a, 'd> FunctionCompiler<'p, 'a, 'd> {
    fn new(
        builder: Builder<'p>,
        context: FunctionCompilerContext<'a>,
        diagnostics: &'d mut std::vec::Vec<Diagnostic>,
        env: Env,
        shared_binding_types: &'a HashMap<BindingId, StaticBindingType>,
    ) -> Self {
        Self {
            builder,
            context,
            diagnostics,
            env,
            binding_types: BindingTypes { shared: shared_binding_types, local: HashMap::default() },
            loops: Vec::new(),
            constructor_this: None,
            cleanup_scopes: Vec::new(),
            exit_actions: Vec::new(),
            exception_regions: Vec::new(),
            active_regions: Vec::new(),
            suppressed_regions: HashSet::default(),
            in_cleanup: 0,
        }
    }

    fn initialize_parameters(&mut self) {
        let node = &self.context.analysis.nodes[self.context.node_id.0];
        let mut param_offset = 0usize;

        if self.context.has_receiver {
            if let Some(method) = &self.context.method_context {
                let receiver = self.builder.param(0);
                param_offset = 1;
                if let Some(this_binding) = node.this_binding {
                    let this_value = if method.constructor {
                        self.constructor_this = Some(receiver);
                        receiver
                    } else {
                        receiver
                    };
                    self.env.insert(this_binding, Storage::Value(this_value));
                }
            }
        }

        for (index, binding) in node.param_bindings.iter().copied().enumerate() {
            let mut value = self.builder.param(param_offset + index);
            if let Some(binding_type) = self.binding_types.get(&binding).cloned() {
                value = self.bind_interface(value, &binding_type.expected);
            }
            self.bind_initial(binding, value);
        }
    }

    fn common_value_type(&self, values: &[ValueId]) -> Type {
        if values.is_empty() {
            return Type::Top;
        }
        Type::flow_join_many(
            values
                .iter()
                .map(|value| self.builder.value_type(*value).clone()),
        )
    }

    /// Preserve a declared non-`any` type across loop backedges once the current
    /// SSA value satisfies it. All writes to typed bindings pass through
    /// `check_binding_assignment`, which inserts a runtime validation when the
    /// incoming value is dynamic, so the annotation is a real CFG invariant.
    fn binding_flow_type(
        &self,
        binding: BindingId,
        env: &Env,
    ) -> Type {
        match env.get(&binding).copied() {
            // Captured mutable bindings carry the Cell itself through CFG edges;
            // their source-level annotation describes the cell payload instead.
            Some(Storage::Cell(cell)) => return self.builder.value_type(cell).clone(),
            Some(Storage::Value(_)) | None => {}
        }
        if let Some(binding_type) = self.binding_types.get(&binding) {
            if !matches!(binding_type.expected, Type::Top)
                && matches!(env.get(&binding), Some(Storage::Value(value))
                    if binding_type.expected.accepts(self.builder.value_type(*value)))
            {
                return binding_type.expected.clone();
            }
        }
        Type::Top
    }

    fn merged_binding_type(&self, binding: BindingId, values: &[ValueId]) -> Type {
        if let Some(binding_type) = self.binding_types.get(&binding) {
            if !matches!(binding_type.expected, Type::Top)
                && values.iter().all(|value| {
                    binding_type
                        .expected
                        .accepts(self.builder.value_type(*value))
                })
            {
                return binding_type.expected.clone();
            }
        }
        self.common_value_type(values)
    }

    fn register_binding_type(
        &mut self,
        binding: BindingId,
        annotation: Option<&TypeAnnotation>,
        initializer: Option<&Expr>,
        value: ValueId,
    ) {
        if let Some(annotation) = annotation {
            if invalid_structural_annotation(annotation, self.context.interface_types) {
                self.error("NAPALM-T002", "unsupported field type in object interface", annotation.span);
            }
        }
        let expected = if let Some(annotation) = annotation {
            resolve_type_annotation(annotation, self.context.top_level_class_sets, self.context.interface_types)
        } else if initializer.is_some() {
            let actual = semantic_source_type(self.builder.value_type(value));
            if matches!(actual, Type::Null) {
                // `let x = null` is a placeholder for a value assigned later,
                // not a `null`-only binding: without an annotation it is `any`.
                Type::Top
            } else if matches!(actual, Type::Top) {
                self.context
                    .analysis
                    .binding(binding)
                    .source_type
                    .as_ref()
                    .map(|annotation| {
                        resolve_type_annotation(annotation, self.context.top_level_class_sets, self.context.interface_types)
                    })
                    .unwrap_or(Type::Top)
            } else {
                actual
            }
        } else {
            Type::Top
        };
        let _ = self.builder.intern_structural_layout(&expected);
        let origin = annotation
            .map(|annotation| annotation.span)
            .or_else(|| initializer.map(|initializer| initializer.span))
            .unwrap_or_else(|| self.context.analysis.binding(binding).declaration);
        let display = annotation
            .map(display_type_annotation)
            .unwrap_or_else(|| display_source_type(&expected));
        self.binding_types.insert(
            binding,
            StaticBindingType {
                expected,
                origin,
                display,
            },
        );
    }

    fn bind_interface(&mut self, value: ValueId, expected: &Type) -> ValueId {
        if matches!(expected, Type::Top) {
            return value;
        }

        let actual = self.builder.value_type(value).clone();
        let needs_validation = requires_runtime_contract(expected) || !expected.accepts(&actual);
        if !needs_validation {
            return value;
        }

        // BindInterface is also the checked source-language type boundary. For
        // heap structural types it installs the persistent write contract; for
        // scalar types it validates the tagged value and returns the same value
        // with a refined WIR type. This is intentionally not a speculative guard.
        let layout = self.builder.intern_structural_layout(expected);
        // A generic-instance contract (`Holder<number>`) lives on the object;
        // the SSA value stays an ordinary instance so field fast paths apply.
        let result_type = match expected {
            Type::GenericInstance { class, .. } => Type::Instance(ClassSet::singleton(*class)),
            _ => expected.clone(),
        };
        self.builder.emit1(
            Inst::BindInterface { value, expected: expected.clone(), layout },
            result_type,
        )
    }

    fn check_binding_assignment(&mut self, binding: BindingId, value: ValueId, span: Span) -> ValueId {
        let Some(binding_type) = self.binding_types.get(&binding).cloned() else {
            return value;
        };
        let actual = self.builder.value_type(value).clone();
        if assignment_is_known_incompatible(&binding_type.expected, &actual) {
            let name = self.context.analysis.binding(binding).name.clone();
            self.report_type_mismatch(&name, &binding_type, &actual, span);
        }
        self.bind_interface(value, &binding_type.expected)
    }

    /// Validate a returned value against the declared result contract.
    ///
    /// Statically incompatible explicit returns are compile errors. Dynamic
    /// values are checked by `BindInterface`, so the function's signature result
    /// is guaranteed on every normal exit. Implicit fall-through returns (`null`)
    /// are only checked at runtime: the lowering cannot always prove that the
    /// end of a body is unreachable, and a false compile error would reject
    /// valid programs.
    fn check_return(&mut self, value: ValueId, span: Span, explicit: bool) -> ValueId {
        let Some(contract) = self.context.return_contract.clone() else {
            return value;
        };
        let actual = self.builder.value_type(value).clone();
        if explicit && assignment_is_known_incompatible(&contract.expected, &actual) {
            let actual = display_source_type(&semantic_source_type(&actual));
            let expected = contract.display.clone();
            self.diagnostics.push(
                Diagnostic::error(
                    "NAPALM-T007",
                    format!("cannot return `{actual}` from a function declared to return `{expected}`"),
                    span,
                )
                .with_primary_label(span, format!("this value has type `{actual}`"))
                .with_secondary_label(
                    contract.origin,
                    format!("the result is declared as `{expected}` here"),
                ),
            );
        }
        self.bind_interface(value, &contract.expected)
    }

    fn check_module_assignment(&mut self, name: &str, value: ValueId, span: Span) -> ValueId {
        let shared_type = self.context.module_binding_types.get(name).map(|t| &t.expected)
            .filter(|t| matches!(t, Type::Builtin(BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet, _)))
            .cloned().unwrap_or_else(|| semantic_source_type(self.builder.value_type(value)));
        if self.context.module_layout.shared.contains(name) && !matches!(shared_type, Type::Builtin(BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet, _)) {
            self.error("NAPALM-L107", "shared requires a Map/Set value (stored as ConcurrentMap/ConcurrentSet)", span);
        }
        let Some(binding_type) = self.context.module_binding_types.get(name).cloned() else {
            return value;
        };
        let actual = self.builder.value_type(value).clone();
        if assignment_is_known_incompatible(&binding_type.expected, &actual) {
            self.report_type_mismatch(name, &binding_type, &actual, span);
        }
        self.bind_interface(value, &binding_type.expected)
    }

    fn report_type_mismatch(
        &mut self,
        name: &str,
        binding_type: &StaticBindingType,
        actual: &Type,
        span: Span,
    ) {
        let expected = binding_type.display.clone();
        let actual = display_source_type(&semantic_source_type(actual));
        self.diagnostics.push(
            Diagnostic::error(
                "NAPALM-T001",
                format!("cannot assign `{actual}` to variable '{name}' of type `{expected}`"),
                span,
            )
            .with_primary_label(span, format!("this value has type `{actual}`"))
            .with_secondary_label(
                binding_type.origin,
                format!("'{name}' is constrained to `{expected}` here"),
            )
            .with_note(
                "Use `any` explicitly when this binding is intentionally allowed to hold values of unrelated types.",
            ),
        );
    }

    fn bind_initial(&mut self, binding: BindingId, value: ValueId) {
        let info = self.context.analysis.binding(binding);
        if info.mutated && !info.shared
            && (info.captured
                || self.context.analysis.nodes[self.context.node_id.0].has_structured_exceptions)
        {
            let cell = self.builder.alloc_cell(value, Type::Top);
            self.env.insert(binding, Storage::Cell(cell));
        } else {
            self.env.insert(binding, Storage::Value(value));
        }
    }

    fn lower_body(&mut self) {
        let analysis = self.context.analysis;
        let node = &analysis.nodes[self.context.node_id.0];
        match &node.ast {
            FunctionAst::Statements(statements) => {
                self.lower_statements(&statements, self.context.node_id.0 == 0 && self.context.method_context.is_none());
                self.emit_default_return();
            }
            FunctionAst::Body(body) => match &body.kind {
                FunctionBodyKind::Expression(expr) => {
                    let value = self.lower_expr(&expr);
                    if !self.current_terminated() {
                        if let Some(instance) = self.constructor_this {
                            self.builder.ret(instance);
                        } else {
                            let value = self.check_return(value, expr.span, true);
                            if !self.current_terminated() {
                                self.builder.ret(value);
                            }
                        }
                    }
                }
                FunctionBodyKind::Statements(statements) => {
                    self.lower_statements(&statements, false);
                    self.emit_default_return();
                }
            },
        }
    }

    fn emit_default_return(&mut self) {
        if self.current_terminated() {
            return;
        }
        if let Some(instance) = self.constructor_this {
            self.builder.ret(instance);
        } else {
            let null = self.builder.const_null();
            let span = self.default_return_span();
            let null = self.check_return(null, span, false);
            if !self.current_terminated() {
                self.builder.ret(null);
            }
        }
    }

    fn default_return_span(&self) -> Span {
        let node = &self.context.analysis.nodes[self.context.node_id.0];
        match &node.ast {
            FunctionAst::Body(body) => Span::empty(body.span.end),
            FunctionAst::Statements(_) => function_node_span(node),
        }
    }

    fn finish(mut self) -> FuncId {
        for region in self.exception_regions {
            self.builder.add_exception_region(
                region.protected_blocks.into_vec(),
                region.handler,
                region.error,
                region.depth,
            );
        }
        self.builder.finish()
    }

    fn current_terminated(&self) -> bool {
        self.builder.block_terminated(self.builder.current_block())
    }

    fn set_source(&mut self, span: Span) {
        self.builder
            .set_source(Some(source_span(self.context.source, self.context.line_starts,
                self.context.source_file, span)));
    }

    fn error(&mut self, code: &'static str, message: impl Into<String>, span: Span) {
        self.diagnostics.push(Diagnostic::error(code, message, span));
    }

    fn new_block(&mut self, param_types: &[Type]) -> ir::BlockId {
        let block = self.builder.new_block(param_types);
        let active = self.active_regions.clone();
        for region in active {
            if !self.suppressed_regions.contains(&region) {
                self.exception_regions[region].protected_blocks.push(block);
            }
        }
        block
    }

    fn begin_cleanup_scope(&mut self) {
        self.cleanup_scopes.push(CleanupScope {
            action_start: self.exit_actions.len(),
            region_start: self.active_regions.len(),
        });
    }

    fn end_cleanup_scope(&mut self) {
        let scope = self
            .cleanup_scopes
            .pop()
            .expect("cleanup scope stack cannot be empty");
        if !self.current_terminated() {
            self.emit_exit_actions_from(scope.action_start);
        }
        self.exit_actions.truncate(scope.action_start);
        self.active_regions.truncate(scope.region_start);
    }

    fn split_cleanup_path(&mut self) {
        if self.current_terminated() {
            return;
        }
        let next = self.new_block(&[]);
        self.builder.jump(next, Vec::new());
        self.builder.seal_block(next);
        self.builder.position_at(next);
    }

    fn lower_cleanup_body(&mut self, body: &Stmt) {
        self.in_cleanup += 1;
        self.lower_scoped_stmt(body);
        self.in_cleanup -= 1;
    }

    fn emit_exit_actions_from(&mut self, depth: usize) {
        if depth >= self.exit_actions.len() || self.current_terminated() {
            return;
        }
        let saved_actions = self.exit_actions.clone();
        let actions = self.exit_actions[depth..].to_vec();
        let saved_suppressed = self.suppressed_regions.clone();

        for (offset, action) in actions.into_iter().enumerate().rev() {
            // A resumed return in cleanup must not execute that cleanup again.
            self.exit_actions.truncate(depth + offset);
            match action {
                ExitAction::IteratorClose { sequence, region } => {
                    self.suppressed_regions.insert(region);
                    self.split_cleanup_path();
                    self.close_generator_iterator(sequence);
                }
                ExitAction::Defer {
                    body,
                    region,
                    error_only,
                } => {
                    // Once this lexical scope is being left, its own exception
                    // region must not catch failures from cleanup code.
                    self.suppressed_regions.insert(region);
                    if error_only {
                        continue;
                    }
                    if self.current_terminated() {
                        break;
                    }
                    self.split_cleanup_path();
                    self.lower_cleanup_body(&body);
                }
                ExitAction::Finally { body, region } => {
                    // A finally block is outside the protected region it closes.
                    // Exceptions raised by finally must continue unwinding instead
                    // of being caught by the associated catch/rethrow handler.
                    self.suppressed_regions.insert(region);
                    if self.current_terminated() {
                        break;
                    }
                    self.split_cleanup_path();
                    self.lower_cleanup_body(&body);
                }
            }
        }

        self.exit_actions = saved_actions;
        self.suppressed_regions = saved_suppressed;
    }

    fn lower_scoped_stmt(&mut self, stmt: &Stmt) {
        if matches!(&stmt.kind, StmtKind::Block(_)) {
            self.lower_stmt(stmt, false);
            return;
        }
        self.begin_cleanup_scope();
        self.lower_stmt(stmt, false);
        self.end_cleanup_scope();
    }

    fn create_exception_region(&mut self, handler: ir::BlockId, error: ValueId) -> ExceptionRegionId {
        let id = self.exception_regions.len();
        let depth = u16::try_from(self.active_regions.len() + 1).unwrap_or(u16::MAX);
        self.exception_regions.push(ExceptionRegionBuild {
            handler,
            error,
            depth,
            protected_blocks: Vec::new(),
        });
        id
    }

    fn lower_defer(&mut self, body: &Stmt, error_only: bool, error_binding: Option<&Ident>) {
        let saved_env = self.env.clone();
        let handler = self.new_block(&[Type::Top]);
        let error = self.builder.block_param(handler, 0);
        let region = self.create_exception_region(handler, error);
        self.active_regions.push(region);

        // Split at the declaration so instructions before `defer` are not covered.
        let continuation = self.new_block(&[]);
        self.builder.jump(continuation, Vec::new());

        // Emit the exceptional cleanup out of line immediately. The handler is
        // protected by outer regions, but never by its own region.
        self.builder.position_at(handler);
        self.env = saved_env.clone();
        if let Some(binding) = error_binding {
            if let Some(id) = self.context.analysis.declaration_map.get(&binding.span).copied() {
                self.bind_initial(id, error);
            }
        }
        self.suppressed_regions.insert(region);
        self.lower_cleanup_body(body);
        self.suppressed_regions.remove(&region);
        if !self.current_terminated() {
            self.builder.emit0(Inst::FiberAbort { error });
        }

        self.builder.position_at(continuation);
        self.env = saved_env;
        self.exit_actions.push(ExitAction::Defer {
            body: Box::new(body.clone()),
            region,
            error_only,
        });
    }

    fn lower_try(
        &mut self,
        body: &Stmt,
        catch: Option<&front::CatchClause>,
        finally_branch: Option<&Stmt>,
    ) {
        let incoming_env = self.env.clone();
        let handler = self.new_block(&[Type::Top]);
        let handler_error = self.builder.block_param(handler, 0);
        let try_region = self.create_exception_region(handler, handler_error);
        self.active_regions.push(try_region);

        let try_entry = self.new_block(&[]);
        self.builder.jump(try_entry, Vec::new());
        self.builder.position_at(try_entry);
        self.env = incoming_env.clone();

        let finally_action_depth = self.exit_actions.len();
        if let Some(finally_branch) = finally_branch {
            self.exit_actions.push(ExitAction::Finally {
                body: Box::new(finally_branch.clone()),
                region: try_region,
            });
        }
        self.lower_scoped_stmt(body);
        self.exit_actions.truncate(finally_action_depth);
        self.active_regions.pop();

        let mut predecessors = Vec::new();
        if !self.current_terminated() {
            if let Some(finally_branch) = finally_branch {
                // The normal finally path must begin outside the try region.
                // Otherwise an exception raised by finally would be caught by
                // the catch belonging to the try it is currently closing.
                self.split_cleanup_path();
                self.lower_cleanup_body(finally_branch);
            }
            if !self.current_terminated() {
                predecessors.push(self.builder.current_block());
            }
        }

        // Exceptional path starts at the out-of-line handler.
        self.builder.position_at(handler);
        self.env = incoming_env.clone();

        if let Some(catch) = catch {
            if let Some(finally_branch) = finally_branch {
                // Exceptions raised by catch must execute finally and then continue
                // unwinding. A second region covers catch, not finally itself.
                let rethrow_handler = self.new_block(&[Type::Top]);
                let rethrow_error = self.builder.block_param(rethrow_handler, 0);
                let catch_region = self.create_exception_region(rethrow_handler, rethrow_error);
                self.active_regions.push(catch_region);

                let catch_entry = self.new_block(&[Type::Top]);
                let catch_error = self.builder.block_param(catch_entry, 0);
                self.builder.jump(catch_entry, crate::scratch_vec![handler_error]);
                self.builder.position_at(catch_entry);
                self.env = incoming_env.clone();
                if let Some(binding) = &catch.binding {
                    if let Some(id) = self.context.analysis.declaration_map.get(&binding.span).copied() {
                        self.bind_initial(id, catch_error);
                    }
                }

                let action_depth = self.exit_actions.len();
                self.exit_actions.push(ExitAction::Finally {
                    body: Box::new(finally_branch.clone()),
                    region: catch_region,
                });
                self.lower_scoped_stmt(&catch.body);
                self.exit_actions.truncate(action_depth);
                self.active_regions.pop();

                if !self.current_terminated() {
                    // Leave the catch region before executing finally on the
                    // handled path, for the same non-recapture guarantee.
                    self.split_cleanup_path();
                    self.lower_cleanup_body(finally_branch);
                    if !self.current_terminated() {
                        predecessors.push(self.builder.current_block());
                    }
                }

                self.builder.position_at(rethrow_handler);
                self.env = incoming_env.clone();
                self.lower_cleanup_body(finally_branch);
                if !self.current_terminated() {
                    self.builder.emit0(Inst::FiberAbort { error: rethrow_error });
                }
            } else {
                if let Some(binding) = &catch.binding {
                    if let Some(id) = self.context.analysis.declaration_map.get(&binding.span).copied() {
                        self.bind_initial(id, handler_error);
                    }
                }
                self.lower_scoped_stmt(&catch.body);
                if !self.current_terminated() {
                    predecessors.push(self.builder.current_block());
                }
            }
        } else {
            // `try/finally`: run finally and resume unwinding with the original value.
            if let Some(finally_branch) = finally_branch {
                self.lower_cleanup_body(finally_branch);
            }
            if !self.current_terminated() {
                self.builder.emit0(Inst::FiberAbort { error: handler_error });
            }
        }

        if predecessors.is_empty() {
            self.env = incoming_env;
            return;
        }

        let join = self.new_block(&[]);
        for predecessor in predecessors {
            self.builder.position_at(predecessor);
            self.builder.jump(join, Vec::new());
        }
        self.builder.seal_block(join);
        self.builder.position_at(join);
        self.env = incoming_env;
    }

    fn lower_statements(&mut self, statements: &[Stmt], module_level: bool) {
        self.begin_cleanup_scope();
        for statement in statements {
            if self.current_terminated() {
                break;
            }
            self.lower_stmt(statement, module_level);
        }
        self.end_cleanup_scope();
    }

    fn lower_stmt(&mut self, stmt: &Stmt, module_level: bool) {
        self.set_source(stmt.span);
        match &stmt.kind {
            StmtKind::Variable {
                shared,
                name,
                annotation,
                initializer,
            } => {
                let binding = if module_level {
                    None
                } else {
                    self.context.analysis.declaration_map.get(&name.span).copied()
                };
                let early_binding = binding.filter(|binding| {
                    let info = self.context.analysis.binding(*binding);
                    info.captured && info.mutated && !info.shared
                });
                if let Some(binding) = early_binding {
                    let empty = self.builder.const_null();
                    self.bind_initial(binding, empty);
                }

                let explicit_expected = annotation.as_ref().map(|annotation| {
                    resolve_type_annotation(
                        annotation,
                        self.context.top_level_class_sets,
                        self.context.interface_types,
                    )
                });
                if let Some(expected) = explicit_expected.as_ref() {
                    let _ = self.builder.intern_structural_layout(expected);
                }
                let value = initializer
                    .as_ref()
                    .map(|expr| match (&expr.kind, explicit_expected.as_ref()) {
                        (ExprKind::Map(entries), Some(expected @ (Type::Interface(_) | Type::Record(_)))) => {
                            self.lower_structural_map(entries, expected)
                        }
                        _ => self.lower_expr(expr),
                    })
                    .unwrap_or_else(|| self.builder.const_null());
                let shared_type = explicit_expected.as_ref().filter(|t| matches!(t, Type::Builtin(BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet, _)))
                    .cloned().unwrap_or_else(|| semantic_source_type(self.builder.value_type(value)));
                if *shared && !matches!(shared_type, Type::Builtin(BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet, _)) {
                    self.error("NAPALM-L107", "shared requires a `new Map()`/`new Set()` (or ConcurrentMap/ConcurrentSet) initializer", name.span);
                }
                let value_span = initializer.as_ref().map_or(name.span, |expr| expr.span);

                if module_level {
                    let value = if initializer.is_some() {
                        self.check_module_assignment(&name.value, value, value_span)
                    } else { value };
                    if let Some(slot) = self.context.module_layout.get(&name.value) {
                        self.builder.emit0(Inst::StoreModuleVar {
                            module: self.context.module,
                            slot,
                            value,
                        });
                    } else {
                        self.error("NAPALM-L010", "missing module slot for variable", name.span);
                    }
                } else if let Some(binding) = binding {
                    self.register_binding_type(binding, annotation.as_ref(), initializer.as_ref(), value);
                    let value = if initializer.is_some() {
                        self.check_binding_assignment(binding, value, value_span)
                    } else { value };
                    if early_binding.is_some() {
                        self.write_binding_unchecked(binding, value);
                    } else {
                        self.bind_initial(binding, value);
                    }
                }
            }
            StmtKind::Class(class) => self.lower_class_stmt(class, module_level),
            StmtKind::Import(import) => self.lower_import(import, module_level),
            StmtKind::Block(statements) => self.lower_statements(statements, false),
            StmtKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.lower_if(condition, then_branch, else_branch.as_deref()),
            StmtKind::While { condition, body, increment } => self.lower_while(condition, body, increment.as_ref()),
            StmtKind::DoWhile { body, condition } => self.lower_do_while(body, condition),
            StmtKind::For {
                name,
                iterable,
                body,
            } => self.lower_for(name, iterable, body),
            StmtKind::Defer { body, error_only, error_binding } => {
                self.lower_defer(body, *error_only, error_binding.as_ref())
            },
            StmtKind::Try {
                body,
                catch,
                finally_branch,
            } => self.lower_try(body, catch.as_ref(), finally_branch.as_deref()),
            StmtKind::Throw(value) => {
                let error = self.lower_expr(value);
                self.builder.emit0(Inst::FiberAbort { error });
            }
            StmtKind::Break => self.lower_break(stmt.span),
            StmtKind::Continue => self.lower_continue(stmt.span),
            StmtKind::Return(value) => self.lower_return(value.as_ref(), stmt.span),
            StmtKind::Expression(expr) => {
                let _ = self.lower_expr(expr);
            }
        }
    }

    fn lower_class_stmt(&mut self, class: &ClassDecl, module_level: bool) {
        let class_plans = self.context.class_plans;
        let Some(plan) = class_plans.get(&class.name.span) else {
            self.error("NAPALM-L011", "class was not planned", class.name.span);
            return;
        };
        let superclass = class.superclass.as_ref().map(|expr| self.lower_expr(expr));
        let class_value = self.builder.emit1(
            Inst::CreateClass {
                class: plan.id,
                superclass,
            },
            Type::Class(ClassSet::singleton(plan.id)),
        );

        // Bind methods before publishing the class into a module slot. The
        // bytecode compiler may now emit a single atomic Define*Class opcode
        // with the complete statically known method table. Publication happens
        // only after the class has been fully initialized.
        for method in &plan.methods {
            if let Some(function) = method.function {
                self.builder.emit0(Inst::BindMethod {
                    class: class_value,
                    method: method.symbol,
                    function,
                    is_static: method.bind_static,
                });
            } else if let Some(foreign) = method.foreign {
                self.builder.emit0(Inst::BindForeignMethod {
                    class: class_value,
                    method: method.symbol,
                    foreign,
                    is_static: method.bind_static,
                });
            }
        }

        self.builder.emit0(Inst::StoreModuleVar {
            module: self.context.module,
            slot: plan.class_slot,
            value: class_value,
        });

        if module_level {
            if let Some(slot) = self.context.module_layout.get(&class.name.value) {
                self.builder.emit0(Inst::StoreModuleVar {
                    module: self.context.module,
                    slot,
                    value: class_value,
                });
            }
        } else if let Some(binding) = self
            .context
            .analysis
            .declaration_map
            .get(&class.name.span)
            .copied()
        {
            self.bind_initial(binding, class_value);
        }


    }

    fn lower_import(&mut self, import: &ImportDecl, module_level: bool) {
        let module_name = match std::str::from_utf8(&import.module) {
            Ok(name) => name,
            Err(_) => {
                self.error(
                    "NAPALM-L012",
                    "module import names must be valid UTF-8 for the current WIR string table",
                    Span::empty(0),
                );
                return;
            }
        };
        let module_name = self.builder.emit1(
            Inst::ImportModule {
                // Resolved graphs use import_ids; standalone lower_module()
                // falls back to the literal source module name for compatibility.
                module_name: self
                    .context
                    .import_ids
                    .get(module_name)
                    .copied()
                    .or_else(|| self.context.string_ids.get(module_name).copied())
                    .expect("import module name must be preinterned"),
            },
            Type::Module,
        );

        for binding in &import.bindings {
            let Some(name_id) = self.context.string_ids.get(binding.imported.value.as_str()).copied() else {
                self.error("NAPALM-L013", "imported name was not preinterned", binding.imported.span);
                continue;
            };
            let value = self.builder.emit1(
                Inst::ImportVariable {
                    module: module_name,
                    variable_name: name_id,
                },
                Type::Top,
            );
            if module_level {
                if let Some(slot) = self.context.module_layout.get(&binding.local.value) {
                    self.builder.emit0(Inst::StoreModuleVar {
                        module: self.context.module,
                        slot,
                        value,
                    });
                }
            } else if let Some(local) = self
                .context
                .analysis
                .declaration_map
                .get(&binding.local.span)
                .copied()
            {
                self.bind_initial(local, value);
            }
        }
    }

    fn lower_if(&mut self, condition: &Expr, then_stmt: &Stmt, else_stmt: Option<&Stmt>) {
        let condition = self.lower_expr(condition);
        let then_block = self.new_block(&[]);
        let else_block = self.new_block(&[]);
        self.builder
            .branch(condition, then_block, Vec::new(), else_block, Vec::new());

        // `self.env` already equals `incoming` on entry to the then-branch, and
        // every branch env is moved out (join_predecessors reassigns self.env).
        let incoming = self.env.clone();
        let mut predecessors = Vec::new();

        self.builder.position_at(then_block);
        self.lower_scoped_stmt(then_stmt);
        let then_env = std::mem::replace(&mut self.env, incoming.clone());
        if !self.current_terminated() {
            predecessors.push((self.builder.current_block(), then_env));
        }

        self.builder.position_at(else_block);
        if let Some(else_stmt) = else_stmt {
            self.lower_scoped_stmt(else_stmt);
        }
        if !self.current_terminated() {
            predecessors.push((self.builder.current_block(), std::mem::take(&mut self.env)));
        }

        self.join_predecessors(predecessors, incoming);
    }

    fn join_predecessors(
        &mut self,
        predecessors: Vec<(ir::BlockId, Env)>,
        fallback: Env,
    ) {
        match predecessors.len() {
            0 => {
                self.env = fallback;
            }
            1 => {
                let (block, env) = predecessors.into_iter().next().unwrap();
                let join = self.new_block(&[]);
                self.builder.position_at(block);
                self.builder.jump(join, Vec::new());
                self.builder.seal_block(join);
                self.builder.position_at(join);
                self.env = env;
            }
            _ => {
                let join = self.new_block(&[]);
                let keys: Vec<_> = fallback.keys().copied().collect();
                let mut merged = fallback;
                let mut params = Vec::new();

                for binding in keys {
                    let values: Vec<_> = predecessors
                        .iter()
                        .filter_map(|(_, env)| env.get(&binding).copied())
                        .collect();
                    if values.len() != predecessors.len() || values.is_empty() {
                        continue;
                    }
                    if values.iter().all(|value| *value == values[0]) {
                        merged.insert(binding, values[0]);
                        continue;
                    }
                    if values.iter().all(|value| matches!(value, Storage::Value(_))) {
                        let ids = values
                            .iter()
                            .map(|value| match value {
                                Storage::Value(value) => *value,
                                Storage::Cell(_) => unreachable!(),
                            })
                            .collect::<Vec<_>>();
                        let param_type = self.merged_binding_type(binding, &ids);
                        let param = self.builder.add_block_param(join, param_type);
                        merged.insert(binding, Storage::Value(param));
                        params.push(binding);
                    }
                }

                for (block, env) in predecessors {
                    let args = params
                        .iter()
                        .map(|binding| match env[binding] {
                            Storage::Value(value) => value,
                            Storage::Cell(_) => unreachable!(),
                        })
                        .collect::<Vec<_>>();
                    self.builder.position_at(block);
                    self.builder.jump(join, args);
                }
                self.builder.seal_block(join);
                self.builder.position_at(join);
                self.env = merged;
            }
        }
    }

    fn lower_while(&mut self, condition: &Expr, body: &Stmt, increment: Option<&Expr>) {
        let carried = self.loop_carried_bindings(condition, body, increment);
        let preheader_env = self.env.clone();

        let header = self.new_block(&[]);
        let mut header_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &preheader_env);
            let param = self.builder.add_block_param(header, ty);
            header_params.insert(*binding, param);
        }
        let body_block = self.new_block(&[]);
        let step = increment.map(|_| self.new_block(&[]));
        let step_params: Vec<_> = carried
            .iter()
            .filter_map(|binding| {
                step.map(|block| {
                    let ty = self.binding_flow_type(*binding, &preheader_env);
                    (*binding, self.builder.add_block_param(block, ty))
                })
            })
            .collect();
        let exit = self.new_block(&[]);
        let mut exit_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &preheader_env);
            let param = self.builder.add_block_param(exit, ty);
            exit_params.insert(*binding, param);
        }

        let args = self.values_for_bindings(&carried, &preheader_env);
        self.builder.jump(header, args);
        self.builder.seal_block(header);
        self.builder.position_at(header);
        self.env = preheader_env.clone();
        for binding in &carried {
            self.env.insert(*binding, Storage::Value(header_params[binding]));
        }

        let cond = self.lower_expr(condition);
        let false_args = self.values_for_bindings(&carried, &self.env);
        self.builder
            .branch(cond, body_block, Vec::new(), exit, false_args);

        self.builder.position_at(body_block);
        let body_env = self.env.clone();
        self.env = body_env;
        self.loops.push(LoopContext {
            continue_target: step.unwrap_or(header),
            break_target: exit,
            carried: carried.clone().into(),
            continue_prefix: Vec::new(),
            exit_action_depth: self.exit_actions.len(),
        });
        self.lower_scoped_stmt(body);
        self.loops.pop();
        if !self.current_terminated() {
            let back_args = self.values_for_bindings(&carried, &self.env);
            self.builder.jump(step.unwrap_or(header), back_args);
        }
        if let (Some(step), Some(increment)) = (step, increment) {
            self.builder.seal_block(step);
            self.builder.position_at(step);
            self.env = preheader_env.clone();
            for (binding, value) in step_params { self.env.insert(binding, Storage::Value(value)); }
            self.lower_expr(increment);
            let back_args = self.values_for_bindings(&carried, &self.env);
            self.builder.jump(header, back_args);
        }

        self.builder.seal_block(exit);
        self.builder.position_at(exit);
        self.env = preheader_env;
        for binding in &carried {
            self.env.insert(*binding, Storage::Value(exit_params[binding]));
        }
    }

    fn lower_do_while(&mut self, body: &Stmt, condition: &Expr) {
        let carried = self.loop_carried_bindings(condition, body, None);
        let preheader_env = self.env.clone();

        let body_block = self.new_block(&[]);
        let mut body_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &preheader_env);
            body_params.insert(*binding, self.builder.add_block_param(body_block, ty));
        }

        let condition_block = self.new_block(&[]);
        let mut condition_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &preheader_env);
            condition_params.insert(
                *binding,
                self.builder.add_block_param(condition_block, ty),
            );
        }

        let exit = self.new_block(&[]);
        let mut exit_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &preheader_env);
            exit_params.insert(*binding, self.builder.add_block_param(exit, ty));
        }

        let entry_args = self.values_for_bindings(&carried, &preheader_env);
        self.builder.jump(body_block, entry_args);

        self.builder.position_at(body_block);
        self.env = preheader_env.clone();
        for binding in &carried {
            self.env
                .insert(*binding, Storage::Value(body_params[binding]));
        }

        self.loops.push(LoopContext {
            continue_target: condition_block,
            break_target: exit,
            carried: carried.clone().into(),
            continue_prefix: Vec::new(),
            exit_action_depth: self.exit_actions.len(),
        });
        self.lower_scoped_stmt(body);
        self.loops.pop();

        if !self.current_terminated() {
            let args = self.values_for_bindings(&carried, &self.env);
            self.builder.jump(condition_block, args);
        }

        self.builder.seal_block(condition_block);
        self.builder.position_at(condition_block);
        self.env = preheader_env.clone();
        for binding in &carried {
            self.env
                .insert(*binding, Storage::Value(condition_params[binding]));
        }

        let cond = self.lower_expr(condition);
        let carried_args = self.values_for_bindings(&carried, &self.env);
        self.builder.branch(
            cond,
            body_block,
            carried_args.clone(),
            exit,
            carried_args,
        );

        self.builder.seal_block(body_block);
        self.builder.seal_block(exit);
        self.builder.position_at(exit);
        self.env = preheader_env;
        for binding in &carried {
            self.env
                .insert(*binding, Storage::Value(exit_params[binding]));
        }
    }

    fn lower_for(&mut self, name: &Ident, iterable: &Expr, body: &Stmt) {
        let sequence = self.lower_expr(iterable);
        let action_depth = self.exit_actions.len();
        // Only a Generator needs IteratorClose. A protecting region disables
        // deforestation/loop fusion for the whole body, so statically known
        // Lists, Ranges, Maps... keep exactly the pre-generator lowering.
        let close = may_be_generator(self.builder.value_type(sequence)).then(|| {
            let handler = self.new_block(&[Type::Top]);
            let error = self.builder.block_param(handler, 0);
            let region = self.create_exception_region(handler, error);
            self.active_regions.push(region);
            self.exit_actions.push(ExitAction::IteratorClose { sequence, region });
            (handler, error)
        });
        let carried = self.loop_carried_bindings(iterable, body, None);
        let base_env = self.env.clone();
        let iterator_initial = self.builder.const_null();

        let header = self.new_block(&[]);
        let iterator_param = self.builder.add_block_param(header, Type::Top);
        let mut header_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &base_env);
            header_params.insert(*binding, self.builder.add_block_param(header, ty));
        }
        let body_block = self.new_block(&[]);
        let exit = self.new_block(&[]);
        let mut exit_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &base_env);
            exit_params.insert(*binding, self.builder.add_block_param(exit, ty));
        }

        let mut entry_args = crate::scratch_vec![iterator_initial];
        entry_args.extend(self.values_for_bindings(&carried, &base_env));
        self.builder.jump(header, entry_args);
        self.builder.seal_block(header);
        self.builder.position_at(header);
        self.env = base_env.clone();
        for binding in &carried {
            self.env.insert(*binding, Storage::Value(header_params[binding]));
        }

        let iterate = self.context.symbols.expect("iterate", MethodKind::Method, 1);
        let iterator = self.builder.invoke(sequence, iterate, std::vec![iterator_param]);
        let false_args = self.values_for_bindings(&carried, &self.env);
        self.builder
            .branch(iterator, body_block, Vec::new(), exit, false_args);

        self.builder.position_at(body_block);
        let iterator_value_symbol = self
            .context
            .symbols
            .expect("iteratorValue", MethodKind::Method, 1);
        let item = self
            .builder
            .invoke(sequence, iterator_value_symbol, std::vec![iterator]);
        if let Some(binding) = self
            .context
            .analysis
            .declaration_map
            .get(&name.span)
            .copied()
        {
            self.bind_initial(binding, item);
        }

        self.loops.push(LoopContext {
            continue_target: header,
            break_target: exit,
            carried: carried.clone().into(),
            continue_prefix: crate::scratch_vec![iterator],
            exit_action_depth: self.exit_actions.len(),
        });
        self.lower_scoped_stmt(body);
        self.loops.pop();
        if !self.current_terminated() {
            let mut back = crate::scratch_vec![iterator];
            back.extend(self.values_for_bindings(&carried, &self.env));
            self.builder.jump(header, back);
        }

        if let Some((handler, error)) = close {
            self.exit_actions.truncate(action_depth);
            self.active_regions.pop();
            self.builder.position_at(handler);
            self.close_generator_iterator(sequence);
            self.builder.emit0(Inst::FiberAbort { error });
        }

        self.builder.seal_block(exit);
        self.builder.position_at(exit);
        if close.is_some() {
            self.split_cleanup_path();
            self.close_generator_iterator(sequence);
        }
        self.env = base_env;
        for binding in &carried {
            self.env.insert(*binding, Storage::Value(exit_params[binding]));
        }
    }

    fn close_generator_iterator(&mut self, sequence: ValueId) {
        let builtin = self.builder.intern_method("__close", MethodKind::Method, 1);
        let generator = self.lower_name(&front::Spanned::new("Generator".into(), Span::empty(0)));
        self.builder.invoke(generator, builtin, std::vec![sequence]);
    }

    fn lower_break(&mut self, span: Span) {
        if self.in_cleanup != 0 {
            self.error("NAPALM-L041", "`break` is not allowed inside defer/finally cleanup", span);
            self.builder.emit0(Inst::Unreachable);
            return;
        }
        let Some(loop_context) = self.loops.last().cloned() else {
            self.error("NAPALM-L014", "'break' used outside a loop", span);
            return;
        };
        self.emit_exit_actions_from(loop_context.exit_action_depth);
        if self.current_terminated() {
            return;
        }
        let args = self.values_for_bindings(&loop_context.carried, &self.env);
        self.builder.jump(loop_context.break_target, args);
    }

    fn lower_continue(&mut self, span: Span) {
        if self.in_cleanup != 0 {
            self.error("NAPALM-L042", "`continue` is not allowed inside defer/finally cleanup", span);
            self.builder.emit0(Inst::Unreachable);
            return;
        }
        let Some(loop_context) = self.loops.last().cloned() else {
            self.error("NAPALM-L015", "'continue' used outside a loop", span);
            return;
        };
        self.emit_exit_actions_from(loop_context.exit_action_depth);
        if self.current_terminated() {
            return;
        }
        let mut args = loop_context.continue_prefix;
        args.extend(self.values_for_bindings(&loop_context.carried, &self.env));
        self.builder.jump(loop_context.continue_target, args);
    }

    fn lower_return(&mut self, value: Option<&Expr>, span: Span) {
        if self.in_cleanup != 0 {
            self.error("NAPALM-L043", "`return` is not allowed inside defer/finally cleanup", span);
            self.builder.emit0(Inst::Unreachable);
            return;
        }
        if let Some(instance) = self.constructor_this {
            if value.is_some() {
                self.error(
                    "NAPALM-L016",
                    "constructors cannot return an explicit value",
                    span,
                );
            }
            self.emit_exit_actions_from(0);
            if !self.current_terminated() {
                self.builder.ret(instance);
            }
            return;
        }
        let explicit = value.is_some();
        let value_span = value.map_or(span, |expr| expr.span);
        let value = value
            .map(|expr| self.lower_expr(expr))
            .unwrap_or_else(|| self.builder.const_null());
        // Validate before deferred cleanup runs, so a contract violation is
        // raised at the `return` and still flows through finally/errdefer.
        let value = if self.current_terminated() {
            value
        } else {
            self.check_return(value, value_span, explicit)
        };
        self.emit_exit_actions_from(0);
        if !self.current_terminated() {
            self.builder.ret(value);
        }
    }

    fn loop_carried_bindings(&self, condition: &Expr, body: &Stmt, increment: Option<&Expr>) -> Vec<BindingId> {
        let mut writes = HashSet::default();
        collect_written_bindings_expr(condition, self.context.analysis, &mut writes);
        collect_written_bindings_stmt(body, self.context.analysis, &mut writes);
        // A C-style for's increment is a separate AST node. Scan it directly:
        // wrapping it in a synthetic block used to clone the entire loop body.
        if let Some(increment) = increment {
            collect_written_bindings_expr(increment, self.context.analysis, &mut writes);
        }
        let mut result: Vec<_> = writes
            .into_iter()
            .filter(|binding| matches!(self.env.get(binding), Some(Storage::Value(_))))
            .collect();
        result.sort_unstable();
        result
    }

    fn values_for_bindings(
        &self,
        bindings: &[BindingId],
        env: &Env,
    ) -> Vec<ValueId> {
        bindings
            .iter()
            .filter_map(|binding| match env.get(binding).copied() {
                Some(Storage::Value(value)) => Some(value),
                Some(Storage::Cell(_)) | None => None,
            })
            .collect()
    }

    fn lower_expr(&mut self, expr: &Expr) -> ValueId {
        self.set_source(expr.span);
        match &expr.kind {
            ExprKind::Mx(block) => {
                // The schema belongs to the runtime connection. Persist the
                // validated template as an ordinary WIR constant (also in .burning)
                // and capture lexical values now, not when execute is called.
                let Some(body) = self.context.source.get(block.span.as_range()) else {
                    self.error("MX-B001", "MX template span is outside its source", expr.span);
                    return self.builder.const_null();
                };
                let payload = self.builder.const_string(body);
                let captures = crate::napalm_mx_front::parameters(block).into_iter().map(|n|
                    Expr::new(ExprKind::Name(Ident::new(n.value.as_str().into(), n.span)), n.span)
                ).collect::<Vec<_>>();
                // $parameters name lexical bindings, including inside methods;
                // they must not turn into implicit getters on `this`.
                let implicit_this = self.context.implicit_this;
                self.context.implicit_this = false;
                let values = self.lower_list(&captures);
                self.context.implicit_this = implicit_this;
                let receiver = self.builder.emit1(Inst::LoadModuleVar {
                    module: self.context.module,
                    slot: self.context.module_layout.get(BuiltinId::DatabaseQuery.binding_name()).expect("DatabaseQuery builtin is reserved"),
                }, Type::Top);
                let method = self.builder.intern_method("__capture", MethodKind::Method, 2);
                self.builder.invoke_typed(receiver, method, std::vec![payload, values], Type::Builtin(BuiltinId::DatabaseQuery, None))
            }
            ExprKind::Null => self.builder.const_null(),
            ExprKind::Bool(value) => self.builder.const_bool(*value),
            ExprKind::Number(value) => self.builder.const_num(*value),
            ExprKind::String(bytes) => self.lower_string_literal(bytes, expr.span),
            ExprKind::InterpolatedString(parts) => self.lower_interpolated_string(parts, expr.span),
            ExprKind::Name(name) => self.lower_name(name),
            ExprKind::Field(name) => self.lower_field(name),
            ExprKind::StaticField(name) => self.lower_static_field(name),
            ExprKind::This => self.lower_this(expr.span),
            ExprKind::Super(super_expr) => self.lower_super(super_expr, expr.span),
            ExprKind::List(items) => self.lower_list(items),
            ExprKind::ListComprehension { element, clauses } => {
                self.lower_list_comprehension(element, clauses)
            }
            ExprKind::Map(entries) => self.lower_map(entries),
            ExprKind::TypedCollection { expression, annotation } => {
                let value = self.lower_expr(expression);
                let expected = resolve_type_annotation(annotation, self.context.top_level_class_sets, self.context.interface_types);
                self.bind_interface(value, &expected)
            }
            ExprKind::Grouped(inner) => self.lower_expr(inner),
            ExprKind::Unary { operator, operand } => self.lower_unary(*operator, operand),
            ExprKind::Binary {
                left,
                operator,
                right,
            } => self.lower_binary(left, *operator, right),
            ExprKind::Logical {
                left,
                operator,
                right,
            } => self.lower_logical(left, *operator, right),
            ExprKind::Conditional {
                condition,
                then_expr,
                else_expr,
            } => self.lower_conditional(condition, then_expr, else_expr),
            ExprKind::Assign { target, value } => self.lower_assignment(target, value),
            ExprKind::Update { target, operator, value, postfix } => self.lower_update(target, *operator, value, *postfix),
            ExprKind::LogicalAssign { target, operator, value } => {
                self.lower_logical_assignment(target, *operator, value, expr.span)
            }
            ExprKind::Invoke(invoke) => self.lower_invoke(invoke, expr.span),
            ExprKind::Subscript { receiver, args } => self.lower_subscript(receiver, args),
            ExprKind::DestructureCheck { source, is_array } => {
                let source = self.lower_expr(source);
                self.builder.emit1(Inst::DestructureCheck { source, is_array: *is_array }, Type::Top)
            }
            ExprKind::DestructureGet { source, key } | ExprKind::DestructureRest { source, key } => {
                let source = self.lower_expr(source);
                let key = self.lower_expr(key);
                let inst = if matches!(expr.kind, ExprKind::DestructureRest { .. }) {
                    Inst::DestructureRest { source, key }
                } else { Inst::DestructureGet { source, key } };
                self.builder.emit1(inst, Type::Top)
            }
            ExprKind::Spread(value) => {
                self.error(
                    "NAPALM-L100",
                    "spread is only valid in collection literals or call argument lists",
                    expr.span,
                );
                self.lower_expr(value)
            }
            ExprKind::OptionalChain { base, segments } => {
                self.lower_optional_chain(base, segments, expr.span)
            }
            ExprKind::Await(promise) => {
                let promise = self.lower_expr(promise);
                if !self.context.allows_await {
                    self.error(
                        "NAPALM-L040",
                        "`await` is only valid inside an async/concurrent function or at module scope",
                        expr.span,
                    );
                }
                // `Promise<T>` describes what the promise should settle with; the
                // settled value is validated before code relies on it being a T.
                let settled_type = match semantic_source_type(self.builder.value_type(promise)) {
                    Type::Builtin(BuiltinId::Promise, Some(inner)) => *inner,
                    _ => Type::Top,
                };
                let settled = self.builder.emit1(Inst::Await { promise }, Type::Top);
                self.bind_interface(settled, &settled_type)
            }
            ExprKind::Launch(call) => self.lower_launch(call, expr.span),
            ExprKind::GeneratorYield { value, delegated, yield_type, next_type } => {
                self.lower_generator_yield(value, *delegated, yield_type.as_ref(), next_type.as_ref(), expr.span)
            }
            ExprKind::TypeOf(operand) => self.lower_typeof(operand),
            ExprKind::Closure(body) | ExprKind::AsyncClosure(body) | ExprKind::ConcurrentClosure(body) => self.lower_closure(body),
        }
    }

    fn lower_generator_yield(&mut self, expression: &Expr, delegated: bool,
        yielded: Option<&TypeAnnotation>, resumed: Option<&TypeAnnotation>, span: Span) -> ValueId {
        let value = self.lower_expr(expression);
        let packet = if delegated { value } else {
            let expected = yielded.map(|t| resolve_type_annotation(t, self.context.top_level_class_sets,
                self.context.interface_types)).unwrap_or(Type::Top);
            let value = self.bind_interface(value, &expected);
            self.builder.emit1(Inst::FiberYield { value }, Type::List(None))
        };
        let subscript = self.builder.intern_method("[]", MethodKind::SubscriptGetter, 1);
        let zero = self.builder.const_num(0.0);
        let one = self.builder.const_num(1.0);
        let mode = self.builder.invoke(packet, subscript, std::vec![zero]);
        let value = self.builder.invoke(packet, subscript, std::vec![one]);
        let returning = self.new_block(&[]);
        let other = self.new_block(&[]);
        let equal = self.builder.intern_method("==", MethodKind::Method, 1);
        let is_return = self.builder.invoke(mode, equal, std::vec![one]);
        self.builder.branch(is_return, returning, crate::scratch_vec![], other, crate::scratch_vec![]);
        let env = self.env.clone();
        self.builder.position_at(returning);
        let value_return = self.check_return(value, span, true);
        self.emit_exit_actions_from(0);
        if !self.current_terminated() { self.builder.ret(value_return); }
        self.env = env;
        self.builder.position_at(other);
        let throwing = self.new_block(&[]);
        let next = self.new_block(&[]);
        let two = self.builder.const_num(2.0);
        let is_throw = self.builder.invoke(mode, equal, std::vec![two]);
        self.builder.branch(is_throw, throwing, crate::scratch_vec![], next, crate::scratch_vec![]);
        self.builder.position_at(throwing);
        self.builder.emit0(Inst::FiberAbort { error: value });
        self.builder.position_at(next);
        let expected = resumed.map(|t| resolve_type_annotation(t, self.context.top_level_class_sets,
            self.context.interface_types)).unwrap_or(Type::Top);
        self.bind_interface(value, &expected)
    }

    fn lower_string_literal(&mut self, bytes: &[u8], span: Span) -> ValueId {
        match std::str::from_utf8(bytes) {
            Ok(text) => self.builder.const_string(text),
            Err(_) => {
                self.error(
                    "NAPALM-L017",
                    "non-UTF-8 Napalm string literals are not representable by the current WIR StringId table",
                    span,
                );
                self.builder.const_string(String::from_utf8_lossy(bytes))
            }
        }
    }

    fn lower_interpolated_string(&mut self, parts: &[StringPart], span: Span) -> ValueId {
        let mut result = self.builder.const_string("");
        for part in parts {
            let piece = match part {
                StringPart::Bytes(bytes) => self.lower_string_literal(bytes, span),
                StringPart::Expression(expr) => {
                    let value = self.lower_expr(expr);
                    self.lower_to_string_value(value)
                }
            };
            result = self.builder.emit1(
                Inst::StringConcat {
                    left: result,
                    right: piece,
                },
                Type::String,
            );
        }
        result
    }

    /// Lower the one canonical Napalm string-conversion protocol. String values
    /// are already in canonical representation and need no dispatch; every other
    /// value uses `toString()` so user-defined class overrides participate in the
    /// same path as template interpolation and implicit string concatenation.
    fn lower_to_string_value(&mut self, value: ValueId) -> ValueId {
        if semantic_source_type(self.builder.value_type(value)) == Type::String {
            return value;
        }
        let to_string = self.context.symbols.expect("toString", MethodKind::Method, 0);
        let site = self.builder.fresh_site();
        self.builder.emit1(
            Inst::Invoke {
                site,
                receiver: value,
                method: to_string,
                args: OwnedVec::new(),
            },
            Type::String,
        )
    }

    fn lower_name(&mut self, name: &Ident) -> ValueId {
        if let Some(binding) = self.context.analysis.use_map.get(&name.span).copied() {
            return self.read_binding(binding);
        }
        if self.context.implicit_this && self.context.method_context.is_some() && is_implicit_receiver_name(&name.value) {
            let receiver = self.lower_this(name.span);
            let method = self.context.symbols.expect(&name.value, MethodKind::Getter, 0);
            return self.builder.invoke(receiver, method, OwnedVec::new());
        }
        if let Some(slot) = self.context.module_layout.get(&name.value) {
            if self.context.is_concurrent
                && !BuiltinId::ALL.iter().any(|builtin| builtin.binding_name() == name.value)
                && !self.context.worker_function_names.contains(&name.value)
                && !self.context.module_layout.shared.contains(&name.value)
            {
                self.error(
                    "NAPALM-L045",
                    format!("concurrent function cannot read module global '{}'", name.value),
                    name.span,
                );
                return self.builder.const_null();
            }
            let ty = self
                .context
                .module_binding_types
                .get(&name.value)
                .map(|binding| binding.expected.clone())
                .unwrap_or(Type::Top);
            return self.builder.emit1(
                Inst::LoadModuleVar {
                    module: self.context.module,
                    slot,
                },
                ty,
            );
        }
        if let Some(builtin) = BuiltinId::ALL
            .into_iter()
            .find(|builtin| builtin.binding_name() != builtin.name() && builtin.name() == name.value)
        {
            if let Some(slot) = self.context.module_layout.get(builtin.binding_name()) {
                return self.builder.emit1(
                    Inst::LoadModuleVar {
                        module: self.context.module,
                        slot,
                    },
                    Type::Top,
                );
            }
        }
        // JS-style global numeric constants (aliases of Num.nan/Num.infinity);
        // any user binding with the same name shadows them above.
        match name.value.as_str() {
            "NaN" => return self.builder.const_num(f64::NAN),
            "Infinity" => return self.builder.const_num(f64::INFINITY),
            _ => {}
        }
        self.error(
            "NAPALM-L018",
            format!("undefined variable '{}'", name.value),
            name.span,
        );
        self.builder.const_null()
    }

    fn lower_this(&mut self, span: Span) -> ValueId {
        let node = &self.context.analysis.nodes[self.context.node_id.0];
        let binding = node.this_binding.or_else(|| {
            node.captures.iter().copied().find(|binding| {
                self.context.analysis.binding(*binding).synthetic_this
            })
        });
        if let Some(binding) = binding {
            return self.read_binding(binding);
        }
        self.error("NAPALM-L019", "'this' used outside a method", span);
        self.builder.const_null()
    }

    fn lower_field(&mut self, name: &Ident) -> ValueId {
        let Some(method) = self.context.method_context else {
            self.error("NAPALM-L020", "instance field used outside a class method", name.span);
            return self.builder.const_null();
        };
        if method.static_method {
            self.error("NAPALM-L039", "instance fields cannot be used in static methods", name.span);
            return self.builder.const_null();
        }
        let Some(slot) = method.fields.get(&name.value).copied() else {
            self.error(
                "NAPALM-L021",
                format!("unknown instance field '{}'", name.value),
                name.span,
            );
            return self.builder.const_null();
        };
        let ty = method.field_types.get(&name.value).cloned().unwrap_or(Type::Top);
        let this = self.lower_this(name.span);
        self.builder.load_field(this, slot, ty)
    }

    fn lower_static_field(&mut self, name: &Ident) -> ValueId {
        let Some(method) = self.context.method_context else {
            self.error("NAPALM-L022", "static field used outside a class method", name.span);
            return self.builder.const_null();
        };
        let Some(slot) = method.static_fields.get(&name.value).copied() else {
            self.error(
                "NAPALM-L023",
                format!("unknown static field '{}'", name.value),
                name.span,
            );
            return self.builder.const_null();
        };
        let ty = method.static_field_types.get(&name.value).cloned().unwrap_or(Type::Top);
        let class = self.lower_lexical_class(method);
        self.builder
            .emit1(Inst::LoadStaticField { class, slot }, ty)
    }

    fn lower_lexical_class(&mut self, method: MethodContext<'_>) -> ValueId {
        self.builder.emit1(
            Inst::LoadModuleVar { module: self.context.module, slot: method.class_slot },
            Type::Class(ClassSet::singleton(method.class)),
        )
    }

    fn lower_super(&mut self, super_expr: &front::SuperExpr, span: Span) -> ValueId {
        let Some(method) = self.context.method_context else {
            self.error("NAPALM-L025", "'super' used outside a method", span);
            return self.builder.const_null();
        };
        let receiver = self.lower_this(span);
        let (name, kind, _arity) = if let Some(name) = &super_expr.method {
            (
                name.value.clone(),
                match super_expr.syntax {
                    InvokeSyntax::Getter => MethodKind::Getter,
                    InvokeSyntax::Method => MethodKind::Method,
                },
                super_expr.args.len(),
            )
        } else if let Some(symbol) = method.method_symbol {
            let Some(signature) = self.context_symbol_signature(symbol) else {
                self.error("NAPALM-L026", "cannot resolve enclosing method signature", span);
                return self.builder.const_null();
            };
            (signature.0, signature.1, super_expr.args.len())
        } else {
            self.error("NAPALM-L027", "unnamed super call has no enclosing method", span);
            return self.builder.const_null();
        };
        // A missing superclass implementation is a runtime dispatch error, not
        // a missing-symbol panic in the compiler (including changed arities).
        self.lower_call(receiver, &name, kind, &super_expr.args, Some(method.class), span)
    }

    fn context_symbol_signature(&self, symbol: MethodSymbol) -> Option<(CompactString, MethodKind)> {
        self.context
            .symbols
            .methods
            .iter()
            .find_map(|(key, value)| (*value == symbol).then(|| (key.name.clone(), key.kind)))
    }

    fn lower_list(&mut self, items: &[Expr]) -> ValueId {
        let fixed = items
            .iter()
            .filter(|item| !matches!(&item.kind, ExprKind::Spread(_)))
            .count();
        let capacity = self.builder.const_i32(fixed.min(i32::MAX as usize) as i32);
        let list = self.builder.emit1(
            Inst::AllocList {
                capacity: Some(capacity),
            },
            Type::List(None),
        );

        let mut element_types = Vec::<Type>::new();
        let mut element_type_known = true;
        for item in items {
            match &item.kind {
                ExprKind::Spread(iterable) => {
                    let sequence = self.lower_expr(iterable);
                    match semantic_source_type(self.builder.value_type(sequence)) {
                        Type::List(Some(element)) if !type_is_unknown(&element) => {
                            if !element_types.contains(&element) {
                                element_types.push(*element);
                            }
                        }
                        _ => element_type_known = false,
                    }
                    self.append_iterable_to_list(list, sequence);
                }
                _ => {
                    let value = self.lower_expr(item);
                    let ty = semantic_source_type(self.builder.value_type(value));
                    if type_is_unknown(&ty) {
                        element_type_known = false;
                    } else if !element_types.contains(&ty) {
                        element_types.push(ty);
                    }
                    self.builder.emit0(Inst::ListAppend { list, value });
                }
            }
        }

        if element_type_known && !element_types.is_empty() {
            let element = if element_types.len() == 1 {
                element_types.remove(0)
            } else {
                Type::Union(element_types.into_vec())
            };
            self.builder
                .refine_value_type(list, Type::List(Some(Box::new(element))));
        }
        list
    }

    fn lower_list_comprehension(
        &mut self,
        element: &Expr,
        clauses: &[front::ListComprehensionClause],
    ) -> ValueId {
        let list = self.builder.emit1(
            Inst::AllocList { capacity: None },
            Type::List(None),
        );

        // The parser always produces at least one clause, but keeping this path
        // total makes synthesized ASTs and future transforms safe.
        if clauses.is_empty() {
            let value = self.lower_expr(element);
            let ty = semantic_source_type(self.builder.value_type(value));
            self.builder.emit0(Inst::ListAppend { list, value });
            if !type_is_unknown(&ty) {
                self.builder
                    .refine_value_type(list, Type::List(Some(Box::new(ty))));
            }
            return list;
        }

        if let Some(element_type) =
            self.lower_list_comprehension_clause(list, element, clauses, 0)
        {
            if !type_is_unknown(&element_type) {
                self.builder.refine_value_type(
                    list,
                    Type::List(Some(Box::new(element_type))),
                );
            }
        }
        list
    }

    /// Lower one comprehension clause as an ordinary iterator-protocol loop.
    /// Nested clauses recurse from the current loop body, which means their
    /// iterable expression is re-evaluated once per enclosing item exactly as
    /// source semantics require. No closure or temporary collection is created.
    fn lower_list_comprehension_clause(
        &mut self,
        list: ValueId,
        element: &Expr,
        clauses: &[front::ListComprehensionClause],
        clause_index: usize,
    ) -> Option<Type> {
        let clause = &clauses[clause_index];
        let sequence = self.lower_expr(&clause.iterable);
        let base_env = self.env.clone();
        let carried = self.comprehension_carried_bindings(element, clauses, clause_index);
        let iterator_initial = self.builder.const_null();

        let header = self.new_block(&[]);
        let iterator_param = self.builder.add_block_param(header, Type::Top);
        let mut header_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &base_env);
            header_params.insert(*binding, self.builder.add_block_param(header, ty));
        }

        let body = self.new_block(&[]);
        let exit = self.new_block(&[]);
        let mut exit_params = SmallMap::default();
        for binding in &carried {
            let ty = self.binding_flow_type(*binding, &base_env);
            exit_params.insert(*binding, self.builder.add_block_param(exit, ty));
        }

        let mut entry_args = crate::scratch_vec![iterator_initial];
        entry_args.extend(self.values_for_bindings(&carried, &base_env));
        self.builder.jump(header, entry_args);
        self.builder.seal_block(header);
        self.builder.position_at(header);
        self.env = base_env.clone();
        for binding in &carried {
            self.env
                .insert(*binding, Storage::Value(header_params[binding]));
        }

        let iterate = self.context.symbols.expect("iterate", MethodKind::Method, 1);
        let iterator = self.builder.invoke(sequence, iterate, std::vec![iterator_param]);
        let false_args = self.values_for_bindings(&carried, &self.env);
        self.builder
            .branch(iterator, body, Vec::new(), exit, false_args);

        self.builder.position_at(body);
        let iterator_value = self
            .context
            .symbols
            .expect("iteratorValue", MethodKind::Method, 1);
        let item = self
            .builder
            .invoke(sequence, iterator_value, std::vec![iterator]);
        if let Some(binding) = self
            .context
            .analysis
            .declaration_map
            .get(&clause.binding.span)
            .copied()
        {
            // When the iterable has a retained element annotation (for example
            // `Person[]`), make the comprehension variable a real typed boundary.
            // Module globals are also loaded with their retained type, so this
            // remains true for top-level comprehensions over typed collections.
            if !self.binding_types.contains_key(&binding) {
                if let Type::List(Some(element)) =
                    semantic_source_type(self.builder.value_type(sequence))
                {
                    self.binding_types.insert(
                        binding,
                        StaticBindingType {
                            expected: (*element).clone(),
                            origin: clause.binding.span,
                            display: display_source_type(&element),
                        },
                    );
                }
            }
            // The guard both protects untyped/custom iterators and refines the SSA
            // value seen by property access and the JIT inside the comprehension.
            let item = self.check_binding_assignment(binding, item, clause.binding.span);
            self.bind_initial(binding, item);
        }

        // Every filter is a short-circuiting guard. A rejected item jumps
        // directly to the current loop's next iteration while preserving any
        // outer SSA locals mutated while evaluating the filter itself.
        for filter in &clause.filters {
            let condition = self.lower_expr(filter);
            let accepted = self.new_block(&[]);
            let rejected = self.new_block(&[]);
            self.builder
                .branch(condition, accepted, Vec::new(), rejected, Vec::new());

            let filter_env = self.env.clone();
            self.builder.position_at(rejected);
            self.env = filter_env.clone();
            let mut back = crate::scratch_vec![iterator];
            back.extend(self.values_for_bindings(&carried, &self.env));
            self.builder.jump(header, back);

            self.builder.position_at(accepted);
            self.env = filter_env;
        }

        let element_type = if clause_index + 1 < clauses.len() {
            self.lower_list_comprehension_clause(
                list,
                element,
                clauses,
                clause_index + 1,
            )
        } else {
            let value = self.lower_expr(element);
            let ty = semantic_source_type(self.builder.value_type(value));
            self.builder.emit0(Inst::ListAppend { list, value });
            Some(ty)
        };

        if !self.current_terminated() {
            let mut back = crate::scratch_vec![iterator];
            back.extend(self.values_for_bindings(&carried, &self.env));
            self.builder.jump(header, back);
        }

        self.builder.seal_block(exit);
        self.builder.position_at(exit);
        self.env = base_env;
        for binding in &carried {
            self.env
                .insert(*binding, Storage::Value(exit_params[binding]));
        }

        element_type
    }

    fn comprehension_carried_bindings(
        &self,
        element: &Expr,
        clauses: &[front::ListComprehensionClause],
        clause_index: usize,
    ) -> Vec<BindingId> {
        let mut writes = HashSet::default();

        // The current iterable has already run before entering its loop. Its
        // filters, every nested iterable/filter, and the element expression all
        // execute inside this loop and therefore can create loop-carried locals.
        for filter in &clauses[clause_index].filters {
            collect_written_bindings_expr(filter, self.context.analysis, &mut writes);
        }
        for clause in clauses.iter().skip(clause_index + 1) {
            collect_written_bindings_expr(&clause.iterable, self.context.analysis, &mut writes);
            for filter in &clause.filters {
                collect_written_bindings_expr(filter, self.context.analysis, &mut writes);
            }
        }
        collect_written_bindings_expr(element, self.context.analysis, &mut writes);

        let mut result: Vec<_> = writes
            .into_iter()
            .filter(|binding| matches!(self.env.get(binding), Some(Storage::Value(_))))
            .collect();
        result.sort_unstable();
        result
    }

    fn append_iterable_to_list(&mut self, list: ValueId, sequence: ValueId) {
        // Lists use one bulk bytecode. Other iterables keep the language's
        // ordinary protocol, so custom iterators, strings and ranges still work.
        let saved_env = self.env.clone();
        let initial = self.builder.const_null();
        let header = self.new_block(&[]);
        let iter_param = self.builder.add_block_param(header, Type::Top);
        let body = self.new_block(&[]);
        let exit = self.new_block(&[]);

        let fallback = self.new_block(&[]);
        let handled = self.builder.emit1(Inst::ListSpread { list, source: sequence }, Type::Bool);
        self.builder.branch(handled, exit, Vec::new(), fallback, Vec::new());
        self.builder.position_at(fallback);
        self.builder.jump(header, crate::scratch_vec![initial]);
        self.builder.seal_block(header);
        self.builder.position_at(header);
        self.env = saved_env.clone();

        let iterate = self.context.symbols.expect("iterate", MethodKind::Method, 1);
        let iter = self.builder.invoke(sequence, iterate, std::vec![iter_param]);
        self.builder.branch(iter, body, Vec::new(), exit, Vec::new());

        self.builder.position_at(body);
        self.env = saved_env.clone();
        let value_symbol = self
            .context
            .symbols
            .expect("iteratorValue", MethodKind::Method, 1);
        let value = self.builder.invoke(sequence, value_symbol, std::vec![iter]);
        self.builder.emit0(Inst::ListAppend { list, value });
        self.builder.jump(header, crate::scratch_vec![iter]);

        self.builder.seal_block(exit);
        self.builder.position_at(exit);
        self.env = saved_env;
    }

    fn lower_map(&mut self, entries: &[front::MapEntry]) -> ValueId {
        // Fixed string-key object literals have no observable access to the map
        // until construction finishes. Evaluate their values first, then allocate
        // and initialize the map in one contiguous instruction run. Besides
        // shortening the lifetime of partially-built parents in recursive code,
        // this deliberately exposes `AllocMap; MapSet...` to the baseline VM's
        // small-literal superinstruction. Computed keys and spreads retain the
        // exact source evaluation order below.
        let fixed_string_literal = !entries.is_empty()
            && entries.iter().all(|entry| {
                !entry.spread && matches!(entry.key.kind, ExprKind::String(_))
            });
        if fixed_string_literal {
            let mut lowered = Vec::with_capacity(entries.len());
            for entry in entries {
                let value = self.lower_expr(&entry.value);
                // String literal keys are side-effect free, so delaying their
                // materialization cannot change source-visible evaluation order.
                let key = self.lower_expr(&entry.key);
                lowered.push((key, value));
            }
            let map = self.builder.emit1(Inst::AllocMap, Type::Map);
            for (key, value) in lowered {
                self.builder.emit0(Inst::MapSet { map, key, value });
            }
            return map;
        }

        let map = self.builder.emit1(Inst::AllocMap, Type::Map);
        for entry in entries {
            if entry.spread {
                let source = self.lower_expr(&entry.value);
                self.copy_map_entries(map, source);
            } else {
                let key = self.lower_expr(&entry.key);
                let value = self.lower_expr(&entry.value);
                self.builder.emit0(Inst::MapSet { map, key, value });
            }
        }
        map
    }

    /// Contextual structural literal lowering. Declared properties receive a
    /// logical layout slot before the runtime contract is installed. Hidden
    /// shapes remain free to choose a different physical slot.
    fn lower_structural_map(&mut self, entries: &[front::MapEntry], contract: &Type) -> ValueId {
        let Some(layout) = self
            .builder
            .structural_layout_id(contract)
            .or_else(|| self.builder.intern_structural_layout(contract))
        else {
            return self.lower_map(entries);
        };
        let fields = match contract {
            Type::Interface(fields) | Type::Record(fields) => fields.clone(),
            _ => return self.lower_map(entries),
        };
        // Pure, statically valid structural literals may defer property
        // installation until all constant values have been evaluated. There
        // can be no observable intermediate object or failing field check.
        // This forms a contiguous AllocMap + StoreProperty + BindInterface
        // sequence that the bytecode compiler can replace with one shape
        // factory. It MUST stay StoreProperty (not MapSet): WIR escape analysis
        // scalar-replaces structural objects only through layout-slot stores.
        let can_fuse_literal = fields.len() == entries.len()
            && fields.iter().zip(entries).all(|(field, entry)| {
                if field.optional || field.readonly || entry.spread { return false; }
                let key_matches = matches!(&entry.key.kind,
                    ExprKind::String(bytes) if bytes.as_slice() == field.name.as_bytes());
                let value_matches = matches!(
                    (&field.ty, &entry.value.kind),
                    (Type::Num, ExprKind::Number(_))
                        | (Type::Bool, ExprKind::Bool(_))
                        | (Type::Null, ExprKind::Null)
                        | (Type::String, ExprKind::String(_))
                );
                key_matches && value_matches
            });
        if can_fuse_literal {
            let mut initialized = Vec::with_capacity(entries.len());
            for (index, (field, entry)) in fields.iter().zip(entries).enumerate() {
                let value = self.lower_expr(&entry.value);
                let key = self.builder.const_string(&field.name);
                initialized.push((key, value, ir::PropertySlotId(index as u16)));
            }
            let map = self.builder.emit1(Inst::AllocMap, Type::Map);
            for (key, value, slot) in initialized {
                self.builder.emit0(Inst::StoreProperty { object: map, key, value, layout, slot });
            }
            return map;
        }

        let map = self.builder.emit1(Inst::AllocMap, Type::Map);
        for entry in entries {
            if entry.spread {
                let source = self.lower_expr(&entry.value);
                self.copy_map_entries(map, source);
                continue;
            }
            let structural = match &entry.key.kind {
                ExprKind::String(bytes) => std::str::from_utf8(bytes).ok().and_then(|name| {
                    fields.iter().position(|field| field.name == name).map(|index| {
                        (name.to_owned(), ir::PropertySlotId(index as u16))
                    })
                }),
                _ => None,
            };
            if let Some((name, slot)) = structural {
                let key = self.builder.const_string(&name);
                let value = self.lower_expr(&entry.value);
                self.builder.emit0(Inst::StoreProperty {
                    object: map, key, value, layout, slot,
                });
            } else {
                let key = self.lower_expr(&entry.key);
                let value = self.lower_expr(&entry.value);
                self.builder.emit0(Inst::MapSet { map, key, value });
            }
        }
        map
    }

    fn copy_map_entries(&mut self, map: ValueId, source: ValueId) {
        let source_type = semantic_source_type(self.builder.value_type(source));
        if matches!(source_type, Type::Map | Type::Interface(_) | Type::Record(_)) {
            self.builder.emit0(Inst::MapSpread { map, source });
            return;
        }
        // As in JavaScript, spreading `null` into an object literal adds nothing.
        if matches!(source_type, Type::Null) {
            return;
        }

        // Dynamic sources may be Proxies. Let runtime dispatch decide whether this
        // is a plain Map fast copy or a Proxy enumeration honoring ownKeys/get.
        let method = self.context.symbols.expect("__spreadInto", MethodKind::Method, 1);
        let site = self.builder.fresh_site();
        let _ = self.builder.emit1(
            Inst::Invoke {
                site,
                receiver: source,
                method,
                args: std::vec![map],
            },
            Type::Map,
        );
    }

    fn lower_unary(&mut self, operator: UnaryOp, operand: &Expr) -> ValueId {
        let receiver = self.lower_expr(operand);
        let receiver_type = semantic_source_type(self.builder.value_type(receiver));
        let name = match operator {
            UnaryOp::Negate => "-",
            UnaryOp::Not => "!",
            UnaryOp::Complement => "~",
        };
        let result_type = match (operator, receiver_type) {
            (UnaryOp::Negate | UnaryOp::Complement, Type::Num) => Type::Num,
            (UnaryOp::Not, Type::Num | Type::Bool | Type::Null | Type::String) => Type::Bool,
            _ => Type::Top,
        };
        let method = self.context.symbols.expect(name, MethodKind::Method, 0);
        let site = self.builder.fresh_site();
        self.builder.emit1(
            Inst::Invoke {
                site,
                receiver,
                method,
                args: OwnedVec::new(),
            },
            result_type,
        )
    }

    fn lower_binary(&mut self, left: &Expr, operator: BinaryOp, right: &Expr) -> ValueId {
        if operator == BinaryOp::Pipeline {
            return self.lower_pipeline(left, right);
        }
        if operator == BinaryOp::Implements {
            let value = self.lower_expr(left);
            let Some(layout) = self.contract_layout_operand(right) else {
                self.error(
                    "NAPALM-L047",
                    "`implements` expects an interface or object type name on its right-hand side",
                    right.span,
                );
                return self.builder.const_bool(false);
            };
            return self.lower_contract_check(value, layout, true);
        }
        if operator == BinaryOp::Is {
            if matches!(&right.kind, ExprKind::Name(name) if name.value == "Generator") {
                let value = self.lower_expr(left);
                let generator = self.lower_expr(right);
                let method = self.builder.intern_method("__is", MethodKind::Method, 1);
                return self.builder.invoke(generator, method, std::vec![value]);
            }
            if let Some(layout) = self.contract_layout_operand(right) {
                let value = self.lower_expr(left);
                return self.lower_contract_check(value, layout, false);
            }
        }

        let left = self.lower_expr(left);
        let right = self.lower_expr(right);
        if operator == BinaryOp::Inherits {
            let system = self.load_system_builtin();
            let method = self.context.symbols.expect("__inherits", MethodKind::Method, 2);
            let site = self.builder.fresh_site();
            return self.builder.emit1(
                Inst::Invoke { site, receiver: system, method, args: std::vec![left, right] },
                Type::Bool,
            );
        }
        if operator == BinaryOp::Is {
            return self
                .builder
                .emit1(Inst::IsInstance { value: left, class: right }, Type::Bool);
        }
        if operator == BinaryOp::In {
            let method = self.context.symbols.expect("__has", MethodKind::Method, 1);
            let site = self.builder.fresh_site();
            return self.builder.emit1(
                Inst::Invoke {
                    site,
                    receiver: right,
                    method,
                    args: std::vec![left],
                },
                Type::Bool,
            );
        }

        let left_type = semantic_source_type(self.builder.value_type(left));
        let right_type = semantic_source_type(self.builder.value_type(right));

        // TypeScript/JavaScript-compatible `+` keeps the direct StringConcat fast
        // path only when the left operand is known not to be a user instance (or
        // an unknown value that may become one). User-defined `operator +` must
        // get first refusal; the interpreter falls back to String coercion only
        // when dynamic method lookup proves that no overload exists.
        let left_may_overload = matches!(
            left_type,
            Type::Top | Type::Instance(_) | Type::Union(_) | Type::Interface(_) | Type::Record(_)
        );
        if operator == BinaryOp::Add
            && (left_type == Type::String || (right_type == Type::String && !left_may_overload))
        {
            let left = self.lower_to_string_value(left);
            let right = self.lower_to_string_value(right);
            return self.builder.emit1(
                Inst::StringConcat { left, right },
                Type::String,
            );
        }

        // Keep source-level operators as semantic Invoke nodes even when static
        // analysis proves both operands are Number. The baseline VM requires
        // Napalm-visible numeric values to remain tagged across bytecode and
        // deoptimization boundaries; the tracing JIT already specializes the
        // stock Num Invoke target to raw F64 internally and boxes the result before
        // publishing it back to an architectural GPR. Keeping representation
        // lowering inside the JIT prevents raw/internal numeric state from leaking
        // into baseline execution while retaining the precise result type below.

        let result_type = match operator {
            BinaryOp::Less
            | BinaryOp::LessEqual
            | BinaryOp::Greater
            | BinaryOp::GreaterEqual
            | BinaryOp::Equal
            | BinaryOp::NotEqual
                if matches!(left_type, Type::Num | Type::String | Type::Bool | Type::Null) =>
            {
                Type::Bool
            }
            BinaryOp::InclusiveRange | BinaryOp::ExclusiveRange
                if left_type == Type::Num && right_type == Type::Num =>
            {
                Type::Range
            }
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
                if left_type == Type::Num && right_type == Type::Num =>
            {
                Type::Num
            }
            _ => Type::Top,
        };

        let name = binary_operator_name(operator);
        let method = self.context.symbols.expect(name, MethodKind::Method, 1);
        let site = self.builder.fresh_site();
        self.builder.emit1(
            Inst::Invoke {
                site,
                receiver: left,
                method,
                args: std::vec![right],
            },
            result_type,
        )
    }

    /// Structural layout of a bare interface/type name used as an operand of
    /// `implements`/`instanceof`. Names bound to a value (classes, variables)
    /// never qualify, so `x instanceof SomeClass` keeps its class semantics.
    fn contract_layout_operand(&mut self, operand: &Expr) -> Option<ir::StructuralLayoutId> {
        let ExprKind::Name(name) = &operand.kind else {
            return None;
        };
        if self.context.analysis.use_map.contains_key(&name.span)
            || self.context.module_layout.get(&name.value).is_some()
        {
            return None;
        }
        let contract = self.context.interface_types.get(&name.value)?.clone();
        self.builder
            .structural_layout_id(&contract)
            .or_else(|| self.builder.intern_structural_layout(&contract))
    }

    /// `typeof operand`. A bare interface/type name is not a value, so it is
    /// answered at compile time; everything else asks the runtime.
    fn lower_typeof(&mut self, operand: &Expr) -> ValueId {
        if let ExprKind::Name(name) = &operand.kind {
            let is_value = self.context.analysis.use_map.contains_key(&name.span)
                || self.context.module_layout.get(&name.value).is_some();
            if !is_value {
                if let Some(contract) = self.context.interface_types.get(&name.value) {
                    let kind = if matches!(contract, Type::Interface(_)) { "Interface" } else { "Type" };
                    return self.builder.const_string(kind);
                }
            }
        }
        let value = self.lower_expr(operand);
        let system = self.load_system_builtin();
        let method = self.context.symbols.expect("__typeof", MethodKind::Method, 1);
        let site = self.builder.fresh_site();
        self.builder.emit1(
            Inst::Invoke { site, receiver: system, method, args: std::vec![value] },
            Type::String,
        )
    }

    fn load_system_builtin(&mut self) -> ValueId {
        let slot = self
            .context
            .module_layout
            .get(BuiltinId::System.binding_name())
            .expect("System builtin is always reserved in the module layout");
        self.builder.emit1(Inst::LoadModuleVar { module: self.context.module, slot }, Type::Top)
    }

    fn lower_contract_check(&mut self, value: ValueId, layout: ir::StructuralLayoutId, class_objects: bool) -> ValueId {
        let system = self.load_system_builtin();
        let layout = self.builder.const_num(layout.0 as f64);
        let class_objects = self.builder.const_bool(class_objects);
        let method = self.context.symbols.expect("__implements", MethodKind::Method, 3);
        let site = self.builder.fresh_site();
        self.builder.emit1(
            Inst::Invoke { site, receiver: system, method, args: std::vec![value, layout, class_objects] },
            Type::Bool,
        )
    }

    /// Lower Napalm's thread-first pipeline while preserving source evaluation order.
    ///
    ///     value |> f          => f(value)
    ///     value |> f(a, b)    => f(value, a, b)
    ///     value |> obj.m(a)   => obj.m(value, a)
    ///
    /// The input is always evaluated exactly once and before the pipeline target.
    /// After this lowering there is no pipeline-specific WIR: ordinary Invoke /
    /// InvokeSpread nodes let all existing call optimizations apply unchanged.
    fn lower_pipeline(&mut self, input: &Expr, target: &Expr) -> ValueId {
        let input = self.lower_expr(input);

        let mut semantic_target = target;
        while let ExprKind::Grouped(inner) = &semantic_target.kind {
            semantic_target = inner;
        }

        match &semantic_target.kind {
            ExprKind::Invoke(invoke) if invoke.syntax == InvokeSyntax::Method => {
                self.lower_pipeline_invoke(input, invoke, semantic_target.span)
            }
            ExprKind::Super(super_expr) if super_expr.syntax == InvokeSyntax::Method => {
                self.lower_pipeline_super(input, super_expr, semantic_target.span)
            }
            _ => {
                let callee = self.lower_expr(target);
                let method = self.builder.intern_method("call", MethodKind::Method, 1);
                self.builder.invoke_typed(callee, method, std::vec![input], Type::Top)
            }
        }
    }

    fn lower_pipeline_super(
        &mut self,
        input: ValueId,
        super_expr: &front::SuperExpr,
        span: Span,
    ) -> ValueId {
        let Some(method_context) = self.context.method_context else {
            self.error("NAPALM-L025", "'super' used outside a method", span);
            return self.builder.const_null();
        };

        let receiver = self.lower_this(span);
        let name = if let Some(name) = &super_expr.method {
            name.value.clone()
        } else if let Some(symbol) = method_context.method_symbol {
            let Some((name, _)) = self.context_symbol_signature(symbol) else {
                self.error("NAPALM-L026", "cannot resolve enclosing method signature", span);
                return self.builder.const_null();
            };
            name
        } else {
            self.error("NAPALM-L027", "unnamed super call has no enclosing method", span);
            return self.builder.const_null();
        };

        if super_expr
            .args
            .iter()
            .any(|argument| matches!(argument.kind, ExprKind::Spread(_)))
        {
            let arguments = self.lower_pipeline_argument_list(input, &super_expr.args);
            for arity in 0..=MAX_NAPALM_ARITY {
                self.builder
                    .intern_method(&name, MethodKind::Method, arity as u8);
            }
            let method = self.builder.intern_method(&name, MethodKind::Method, 0);
            return self.builder.emit1(
                Inst::InvokeSpread {
                    receiver,
                    method,
                    arguments,
                    home_class: Some(method_context.class),
                },
                Type::Top,
            );
        }

        let mut args = OwnedVec::with_capacity(super_expr.args.len() + 1);
        args.push(input);
        self.append_call_args(&mut args, &super_expr.args, span);
        if args.len() > MAX_NAPALM_ARITY {
            self.error(
                "NAPALM-L104",
                format!(
                    "pipeline super call expands to {} arguments; calls currently support at most {MAX_NAPALM_ARITY}",
                    args.len()
                ),
                span,
            );
        }

        let method = self
            .builder
            .intern_method(&name, MethodKind::Method, args.len() as u8);
        self.builder
            .invoke_super(method_context.class, receiver, method, args)
    }

    fn lower_pipeline_invoke(
        &mut self,
        mut input: ValueId,
        invoke: &front::InvokeExpr,
        span: Span,
    ) -> ValueId {
        // Evaluate the receiver/callee after the input. A parser-only rewrite to
        // `f(input, ...)` would reverse this order for side-effectful callees.
        let receiver = invoke
            .receiver
            .as_ref()
            .map(|expression| self.lower_expr(expression))
            .unwrap_or_else(|| self.lower_this(span));

        let receiver_type = semantic_source_type(self.builder.value_type(receiver));

        // Preserve the persistent payload contracts of typed native endpoints when
        // their mutating operation is reached through a pipeline.
        if invoke.args.is_empty() {
            if let Type::Builtin(builtin, Some(expected)) = &receiver_type {
                if matches!((*builtin, invoke.name.value.as_str()), (BuiltinId::Emitter, "emit")) {
                    let actual = self.builder.value_type(input).clone();
                    if assignment_is_known_incompatible(expected, &actual) {
                        self.diagnostics.push(Diagnostic::error(
                            "NAPALM-T006",
                            format!(
                                "{}<{}>.{} expects {}, got {}",
                                builtin.name(),
                                display_source_type(expected),
                                invoke.name.value,
                                display_source_type(expected),
                                display_source_type(&semantic_source_type(&actual)),
                            ),
                            span,
                        ));
                    }
                    input = self.bind_interface(input, expected);
                }
            }
        }

        let result_type = self.pipeline_method_result_type(
            &receiver_type,
            invoke.name.value.as_str(),
            invoke.args.len() + 1,
        );

        if invoke
            .args
            .iter()
            .any(|argument| matches!(argument.kind, ExprKind::Spread(_)))
        {
            let arguments = self.lower_pipeline_argument_list(input, &invoke.args);
            for arity in 0..=MAX_NAPALM_ARITY {
                self.builder
                    .intern_method(&invoke.name.value, MethodKind::Method, arity as u8);
            }
            let method = self
                .builder
                .intern_method(&invoke.name.value, MethodKind::Method, 0);
            return self.builder.emit1(
                Inst::InvokeSpread {
                    receiver,
                    method,
                    arguments,
                    home_class: None,
                },
                result_type,
            );
        }

        let mut args = OwnedVec::with_capacity(invoke.args.len() + 1);
        args.push(input);
        self.append_call_args(&mut args, &invoke.args, span);

        if args.len() > MAX_NAPALM_ARITY {
            self.error(
                "NAPALM-L104",
                format!(
                    "pipeline call expands to {} arguments; calls currently support at most {MAX_NAPALM_ARITY}",
                    args.len()
                ),
                span,
            );
        }

        let method = self.builder.intern_method(
            &invoke.name.value,
            MethodKind::Method,
            args.len() as u8,
        );
        self.builder.invoke_typed(receiver, method, args, result_type)
    }

    fn lower_pipeline_argument_list(&mut self, input: ValueId, args: &[Expr]) -> ValueId {
        let fixed = 1 + args
            .iter()
            .filter(|argument| !matches!(argument.kind, ExprKind::Spread(_)))
            .count();
        let capacity = self.builder.const_i32(fixed.min(i32::MAX as usize) as i32);
        let list = self.builder.emit1(
            Inst::AllocList {
                capacity: Some(capacity),
            },
            Type::List(None),
        );

        self.builder.emit0(Inst::ListAppend { list, value: input });

        for argument in args {
            match &argument.kind {
                ExprKind::Spread(iterable) => {
                    let iterable = self.lower_expr(iterable);
                    self.append_iterable_to_list(list, iterable);
                }
                _ => {
                    let value = self.lower_expr(argument);
                    self.builder.emit0(Inst::ListAppend { list, value });
                }
            }
        }

        list
    }

    fn pipeline_method_result_type(
        &self,
        receiver_type: &Type,
        name: &str,
        arity: usize,
    ) -> Type {
        let Type::Builtin(builtin, element) = receiver_type else {
            return Type::Top;
        };

        match (*builtin, name, arity) {
            (BuiltinId::Emitter, "emit", 1) => Type::Builtin(BuiltinId::Event, element.clone()),
            (BuiltinId::Emitter, "publish_to" | "publishTo", 1)
            | (BuiltinId::Receiver, "subscribe_from" | "subscribeFrom", 2) => receiver_type.clone(),
            (BuiltinId::Emitter, "unpublish_from" | "unpublishFrom", 1)
            | (BuiltinId::Receiver, "unsubscribe_from" | "unsubscribeFrom", 1) => Type::Bool,
            _ => Type::Top,
        }
    }

    fn lower_logical(&mut self, left: &Expr, operator: LogicalOp, right: &Expr) -> ValueId {
        let left_value = self.lower_expr(left);
        self.lower_logical_value(left_value, operator, right)
    }

    fn lower_logical_value(&mut self, left_value: ValueId, operator: LogicalOp, right: &Expr) -> ValueId {
        let rhs_block = self.new_block(&[]);
        let short_block = self.new_block(&[]);
        let join = self.new_block(&[]);
        let result_param = self.builder.add_block_param(join, Type::Top);
        let incoming = self.env.clone();

        match operator {
            LogicalOp::And => self.builder.branch(
                left_value,
                rhs_block,
                Vec::new(),
                short_block,
                Vec::new(),
            ),
            LogicalOp::Or => self.builder.branch(
                left_value,
                short_block,
                Vec::new(),
                rhs_block,
                Vec::new(),
            ),
            LogicalOp::Nullish => {
                let is_null = self.emit_is_null(left_value);
                self.builder.branch(
                    is_null,
                    rhs_block,
                    Vec::new(),
                    short_block,
                    Vec::new(),
                )
            }
        }

        // The short-circuit edge lowers nothing, so its env *is* `incoming`;
        // `self.env` still equals it when the rhs starts, and the rhs env is
        // moved out because `self.env` is reassigned to the merge below.
        self.builder.position_at(short_block);
        let short_end = self.builder.current_block();
        let short_env = &incoming;

        self.builder.position_at(rhs_block);
        let rhs_value = self.lower_expr(right);
        let rhs_end = self.builder.current_block();
        let rhs_env = std::mem::take(&mut self.env);
        let result_type = self.common_value_type(&[left_value, rhs_value]);
        self.builder.refine_value_type(result_param, result_type);

        let mut merged_env = incoming.clone();
        let mut env_params = Vec::new();
        for binding in incoming.keys().copied().collect::<Vec<_>>() {
            match (short_env.get(&binding).copied(), rhs_env.get(&binding).copied()) {
                (Some(Storage::Value(a)), Some(Storage::Value(b))) if a != b => {
                    let param_type = self.merged_binding_type(binding, &[a, b]);
                    let param = self.builder.add_block_param(join, param_type);
                    merged_env.insert(binding, Storage::Value(param));
                    env_params.push(binding);
                }
                (Some(value), Some(_)) => {
                    merged_env.insert(binding, value);
                }
                _ => {}
            }
        }

        self.builder.position_at(short_end);
        let mut short_args = crate::scratch_vec![left_value];
        short_args.extend(env_params.iter().map(|binding| match short_env[binding] {
            Storage::Value(value) => value,
            Storage::Cell(_) => unreachable!(),
        }));
        self.builder.jump(join, short_args);

        self.builder.position_at(rhs_end);
        let mut rhs_args = crate::scratch_vec![rhs_value];
        rhs_args.extend(env_params.iter().map(|binding| match rhs_env[binding] {
            Storage::Value(value) => value,
            Storage::Cell(_) => unreachable!(),
        }));
        self.builder.jump(join, rhs_args);

        self.builder.seal_block(join);
        self.builder.position_at(join);
        self.env = merged_env;
        result_param
    }

    fn lower_conditional(&mut self, condition: &Expr, then_expr: &Expr, else_expr: &Expr) -> ValueId {
        let condition = self.lower_expr(condition);
        let then_block = self.new_block(&[]);
        let else_block = self.new_block(&[]);
        let join = self.new_block(&[]);
        let result_param = self.builder.add_block_param(join, Type::Top);
        self.builder
            .branch(condition, then_block, Vec::new(), else_block, Vec::new());
        // `self.env` equals `incoming` when the then-arm starts; both arm envs
        // are moved out because `self.env` is reassigned to the merge below.
        let incoming = self.env.clone();

        self.builder.position_at(then_block);
        let then_value = self.lower_expr(then_expr);
        let then_end = self.builder.current_block();
        let then_env = std::mem::replace(&mut self.env, incoming.clone());

        self.builder.position_at(else_block);
        let else_value = self.lower_expr(else_expr);
        let else_end = self.builder.current_block();
        let else_env = std::mem::take(&mut self.env);
        let result_type = self.common_value_type(&[then_value, else_value]);
        self.builder.refine_value_type(result_param, result_type);

        let keys = incoming.keys().copied().collect::<Vec<_>>();
        let mut merged_env = incoming;
        let mut env_params = Vec::new();
        for binding in keys {
            match (then_env.get(&binding).copied(), else_env.get(&binding).copied()) {
                (Some(Storage::Value(a)), Some(Storage::Value(b))) if a != b => {
                    let param_type = self.merged_binding_type(binding, &[a, b]);
                    let param = self.builder.add_block_param(join, param_type);
                    merged_env.insert(binding, Storage::Value(param));
                    env_params.push(binding);
                }
                (Some(value), Some(_)) => {
                    merged_env.insert(binding, value);
                }
                _ => {}
            }
        }

        self.builder.position_at(then_end);
        let mut then_args = crate::scratch_vec![then_value];
        then_args.extend(env_params.iter().map(|binding| match then_env[binding] {
            Storage::Value(value) => value,
            Storage::Cell(_) => unreachable!(),
        }));
        self.builder.jump(join, then_args);

        self.builder.position_at(else_end);
        let mut else_args = crate::scratch_vec![else_value];
        else_args.extend(env_params.iter().map(|binding| match else_env[binding] {
            Storage::Value(value) => value,
            Storage::Cell(_) => unreachable!(),
        }));
        self.builder.jump(join, else_args);

        self.builder.seal_block(join);
        self.builder.position_at(join);
        self.env = merged_env;
        result_param
    }

    fn lower_destructure_assignment(&mut self, target: &Expr, source: ValueId) {
        match &target.kind {
            ExprKind::List(items) => {
                let source = self.builder.emit1(Inst::DestructureCheck { source, is_array: true }, Type::Top);
                for (index, item) in items.iter().enumerate() {
                    if matches!(item.kind, ExprKind::Null) && item.span.start == item.span.end { continue; }
                    let key = self.builder.const_num(index as f64);
                    let (target, inst) = match &item.kind {
                        ExprKind::Spread(inner) => (inner.as_ref(), Inst::DestructureRest { source, key }),
                        _ => (item, Inst::DestructureGet { source, key }),
                    };
                    let value = self.builder.emit1(inst, Type::Top);
                    self.lower_destructure_assignment(target, value);
                }
            }
            ExprKind::Map(entries) => {
                let source = self.builder.emit1(Inst::DestructureCheck { source, is_array: false }, Type::Top);
                let excluded = self.builder.emit1(Inst::AllocList { capacity: None }, Type::List(None));
                for entry in entries {
                    let value = if entry.spread {
                        self.builder.emit1(Inst::DestructureRest { source, key: excluded }, Type::Map)
                    } else {
                        let key = self.lower_expr(&entry.key);
                        self.builder.emit0(Inst::ListAppend { list: excluded, value: key });
                        self.builder.emit1(Inst::DestructureGet { source, key }, Type::Top)
                    };
                    self.lower_destructure_assignment(&entry.value, value);
                }
            }
            ExprKind::Assign { target, value } => {
                if matches!(target.kind, ExprKind::List(_) | ExprKind::Map(_)) {
                    let value = self.lower_logical_value(source, LogicalOp::Nullish, value);
                    self.lower_destructure_assignment(target, value);
                } else {
                    let location = self.prepare_assignment(target);
                    let value = self.lower_logical_value(source, LogicalOp::Nullish, value);
                    self.store_assignment(target, value, location);
                }
            }
            _ => {
                let location = self.prepare_assignment(target);
                self.store_assignment(target, source, location);
            }
        }
    }

    fn lower_assignment(&mut self, target: &Expr, value: &Expr) -> ValueId {
        if matches!(target.kind, ExprKind::List(_) | ExprKind::Map(_)) {
            let source = self.lower_expr(value);
            self.lower_destructure_assignment(target, source);
            return source;
        }
        let location = self.prepare_assignment(target);
        let expected = self.assignment_expected_type(target, location.as_ref());
        let value = match (&value.kind, expected.as_ref()) {
            (ExprKind::Map(entries), Some(expected @ (Type::Interface(_) | Type::Record(_)))) => {
                self.lower_structural_map(entries, expected)
            }
            _ => self.lower_expr(value),
        };
        self.store_assignment(target, value, location)
    }

    /// Source-level type expected by an assignment destination. This is used only
    /// for contextual object-literal lowering; `store_assignment` remains the
    /// authoritative checker and still emits the final BindInterface/diagnostic.
    fn assignment_expected_type(
        &self,
        target: &Expr,
        location: Option<&(ValueId, Vec<ValueId>)>,
    ) -> Option<Type> {
        match &target.kind {
            ExprKind::Name(name) => {
                if let Some(binding) = self.context.analysis.use_map.get(&name.span).copied() {
                    self.binding_types.get(&binding).map(|binding| binding.expected.clone())
                } else if self.context.implicit_this
                    && self.context.method_context.is_some()
                    && is_implicit_receiver_name(&name.value)
                {
                    None
                } else {
                    self.context
                        .module_binding_types
                        .get(&name.value)
                        .map(|binding| binding.expected.clone())
                }
            }
            ExprKind::Field(name) => self
                .context
                .method_context
                .as_ref()?
                .field_types
                .get(&name.value)
                .cloned(),
            ExprKind::StaticField(name) => self
                .context
                .method_context
                .as_ref()?
                .static_field_types
                .get(&name.value)
                .cloned(),
            ExprKind::Invoke(invoke) if invoke.syntax == InvokeSyntax::Getter => {
                let (receiver, _) = location?;
                let fields = match self.builder.value_type(*receiver) {
                    Type::Interface(fields) | Type::Record(fields) => fields,
                    _ => return None,
                };
                fields
                    .iter()
                    .find(|field| field.name == invoke.name.value)
                    .map(|field| field.ty.clone())
            }
            ExprKind::Subscript { args, .. } => {
                let (receiver, _) = location?;
                let [Expr { kind: ExprKind::String(name), .. }] = args.as_slice() else {
                    return None;
                };
                let name = std::str::from_utf8(name).ok()?;
                let fields = match self.builder.value_type(*receiver) {
                    Type::Interface(fields) | Type::Record(fields) => fields,
                    _ => return None,
                };
                fields
                    .iter()
                    .find(|field| field.name == name)
                    .map(|field| field.ty.clone())
            }
            _ => None,
        }
    }

    fn prepare_assignment(&mut self, target: &Expr) -> Option<(ValueId, Vec<ValueId>)> {
        match &target.kind {
            ExprKind::Invoke(invoke) => Some((invoke.receiver.as_ref()
                .map(|e| self.lower_expr(e)).unwrap_or_else(|| self.lower_this(target.span)), Vec::new())),
            ExprKind::Subscript { receiver, args } => {
                let receiver = self.lower_expr(receiver);
                let args = args.iter().map(|e| self.lower_expr(e)).collect();
                Some((receiver, args))
            }
            _ => None,
        }
    }

    fn structural_field(
        &mut self,
        receiver: ValueId,
        name: &str,
    ) -> Option<(ir::InterfaceFieldType, ir::StructuralLayoutId, ir::PropertySlotId)> {
        let contract = self.builder.value_type(receiver).clone();
        let fields = match &contract {
            Type::Interface(fields) | Type::Record(fields) => fields,
            _ => return None,
        };
        let index = fields.iter().position(|field| field.name == name)?;
        let field = fields[index].clone();
        let layout = self
            .builder
            .structural_layout_id(&contract)
            .or_else(|| self.builder.intern_structural_layout(&contract))?;
        Some((field, layout, ir::PropertySlotId(index as u16)))
    }

    fn structural_object_is_closed(&self, receiver: ValueId) -> bool {
        matches!(self.builder.value_type(receiver), Type::Record(_))
    }

    fn prepared_structural_read(
        &mut self,
        target: &Expr,
        location: &Option<(ValueId, Vec<ValueId>)>,
    ) -> Option<ValueId> {
        let (receiver, _) = location.as_ref()?;
        let name = match &target.kind {
            ExprKind::Invoke(invoke) if invoke.syntax == InvokeSyntax::Getter => {
                invoke.name.value.as_str()
            }
            ExprKind::Subscript { args, .. } => match args.as_slice() {
                [Expr { kind: ExprKind::String(name), .. }] => std::str::from_utf8(name).ok()?,
                _ => return None,
            },
            _ => return None,
        };
        let (field, layout, slot) = self.structural_field(*receiver, name)?;
        let ty = if field.optional && !field.ty.accepts(&Type::Null) {
            Type::Union(std::vec![field.ty.clone(), Type::Null])
        } else {
            field.ty.clone()
        };
        let key = self.builder.const_string(name);
        Some(self.builder.emit1(
            Inst::LoadProperty { object: *receiver, key, layout, slot },
            ty,
        ))
    }

    fn store_structural_field(
        &mut self,
        receiver: ValueId,
        name: &str,
        value: ValueId,
        span: Span,
    ) -> bool {
        let Some((field, layout, slot)) = self.structural_field(receiver, name) else {
            return false;
        };
        if field.readonly {
            self.diagnostics.push(Diagnostic::error(
                "NAPALM-T003",
                format!("field '{name}' is readonly"),
                span,
            ));
        }
        let actual = self.builder.value_type(value).clone();
        if assignment_is_known_incompatible(&field.ty, &actual) {
            self.diagnostics.push(Diagnostic::error(
                "NAPALM-T001",
                format!(
                    "field '{name}' expects {}, got {}",
                    display_source_type(&field.ty),
                    display_source_type(&semantic_source_type(&actual)),
                ),
                span,
            ));
        }
        let value = self.bind_interface(value, &field.ty);
        let key = self.builder.const_string(name);
        self.builder.emit0(Inst::StoreProperty {
            object: receiver, key, value, layout, slot,
        });
        true
    }

    fn lower_logical_assignment(
        &mut self,
        target: &Expr,
        operator: LogicalOp,
        rhs: &Expr,
        _span: Span,
    ) -> ValueId {
        let location = self.prepare_assignment(target);
        let old = if let Some(value) = self.prepared_structural_read(target, &location) {
            value
        } else {
            match (&target.kind, &location) {
                (ExprKind::Invoke(invoke), Some((receiver, _))) => {
                    let getter = self
                        .context
                        .symbols
                        .expect(&invoke.name.value, MethodKind::Getter, 0);
                    self.builder.invoke(*receiver, getter, OwnedVec::new())
                }
                (ExprKind::Subscript { .. }, Some((receiver, args))) => {
                    let getter = self
                        .context
                        .symbols
                        .expect("[]", MethodKind::SubscriptGetter, args.len());
                    self.builder.invoke(*receiver, getter, args.to_vec())
                }
                _ => self.lower_expr(target),
            }
        };

        let rhs_block = self.new_block(&[]);
        let short_block = self.new_block(&[]);
        let join = self.new_block(&[]);
        let result_param = self.builder.add_block_param(join, Type::Top);
        let incoming = self.env.clone();

        match operator {
            LogicalOp::And => self.builder.branch(
                old,
                rhs_block,
                Vec::new(),
                short_block,
                Vec::new(),
            ),
            LogicalOp::Or => self.builder.branch(
                old,
                short_block,
                Vec::new(),
                rhs_block,
                Vec::new(),
            ),
            LogicalOp::Nullish => {
                let is_null = self.emit_is_null(old);
                self.builder.branch(
                    is_null,
                    rhs_block,
                    Vec::new(),
                    short_block,
                    Vec::new(),
                );
            }
        }

        self.builder.position_at(short_block);
        self.env = incoming.clone();
        let short_end = self.builder.current_block();
        let short_env = self.env.clone();

        self.builder.position_at(rhs_block);
        self.env = incoming.clone();
        let rhs_value = self.lower_expr(rhs);
        let rhs_result = self.store_assignment(target, rhs_value, location.clone());
        let rhs_end = self.builder.current_block();
        let rhs_env = self.env.clone();

        let mut merged_env = incoming.clone();
        let mut env_params = Vec::new();
        for binding in incoming.keys().copied().collect::<Vec<_>>() {
            match (short_env.get(&binding).copied(), rhs_env.get(&binding).copied()) {
                (Some(Storage::Value(a)), Some(Storage::Value(b))) if a != b => {
                    let param_type = self.merged_binding_type(binding, &[a, b]);
                    let param = self.builder.add_block_param(join, param_type);
                    merged_env.insert(binding, Storage::Value(param));
                    env_params.push(binding);
                }
                (Some(value), Some(_)) => {
                    merged_env.insert(binding, value);
                }
                _ => {}
            }
        }

        self.builder.position_at(short_end);
        let mut short_args = crate::scratch_vec![old];
        short_args.extend(env_params.iter().map(|binding| match short_env[binding] {
            Storage::Value(value) => value,
            Storage::Cell(_) => unreachable!(),
        }));
        self.builder.jump(join, short_args);

        self.builder.position_at(rhs_end);
        let mut rhs_args = crate::scratch_vec![rhs_result];
        rhs_args.extend(env_params.iter().map(|binding| match rhs_env[binding] {
            Storage::Value(value) => value,
            Storage::Cell(_) => unreachable!(),
        }));
        self.builder.jump(join, rhs_args);

        self.builder.seal_block(join);
        self.builder.position_at(join);
        self.env = merged_env;
        result_param
    }

    fn lower_update(&mut self, target: &Expr, operator: BinaryOp, rhs: &Expr, postfix: bool) -> ValueId {
        let location = self.prepare_assignment(target);
        let old = if let Some(value) = self.prepared_structural_read(target, &location) {
            value
        } else {
            match (&target.kind, &location) {
                (ExprKind::Invoke(i), Some((receiver, _))) => {
                    let symbol = self.context.symbols.expect(&i.name.value, MethodKind::Getter, 0);
                    self.builder.invoke(*receiver, symbol, OwnedVec::new())
                }
                (ExprKind::Subscript { .. }, Some((receiver, args))) => {
                    let symbol = self.context.symbols.expect("[]", MethodKind::SubscriptGetter, args.len());
                    self.builder.invoke(*receiver, symbol, args.to_vec())
                }
                _ => self.lower_expr(target),
            }
        };
        let rhs = self.lower_expr(rhs);
        let symbol = self.context.symbols.expect(binary_operator_name(operator), MethodKind::Method, 1);
        let value = self.builder.invoke(old, symbol, std::vec![rhs]);
        self.store_assignment(target, value, location);
        if postfix { old } else { value }
    }

    fn store_assignment(&mut self, target: &Expr, value: ValueId, location: Option<(ValueId, Vec<ValueId>)>) -> ValueId {
        match &target.kind {
            ExprKind::Name(name) => {
                if let Some(binding) = self.context.analysis.use_map.get(&name.span).copied() {
                    self.write_binding(binding, value, name.span);
                } else if self.context.implicit_this && self.context.method_context.is_some() && is_implicit_receiver_name(&name.value) {
                    let receiver = self.lower_this(name.span);
                    let setter = self.context.symbols.expect(&name.value, MethodKind::Setter, 1);
                    let _ = self.builder.invoke(receiver, setter, std::vec![value]);
                } else if let Some(slot) = self.context.module_layout.get(&name.value) {
                    if BuiltinId::ALL.iter().any(|builtin| builtin.binding_name() == name.value) {
                        self.error(
                            "NAPALM-L038",
                            format!("cannot assign to core global '{}'", name.value),
                            name.span,
                        );
                    } else if self.context.is_concurrent {
                        self.error(
                            "NAPALM-L046",
                            format!("concurrent function cannot write module global '{}'", name.value),
                            name.span,
                        );
                    } else {
                        let value = self.check_module_assignment(&name.value, value, name.span);
                        self.builder.emit0(Inst::StoreModuleVar {
                            module: self.context.module,
                            slot,
                            value,
                        });
                    }
                } else {
                    self.error(
                        "NAPALM-L028",
                        format!("assignment to undefined variable '{}'", name.value),
                        name.span,
                    );
                }
            }
            ExprKind::Field(name) => {
                let Some(method) = self.context.method_context else {
                    self.error("NAPALM-L029", "field assignment outside a method", name.span);
                    return value;
                };
                if method.static_method {
                    self.error("NAPALM-L039", "instance fields cannot be used in static methods", name.span);
                    return value;
                }
                if let Some(slot) = method.fields.get(&name.value).copied() {
                    let expected = method
                        .field_types
                        .get(&name.value)
                        .cloned()
                        .unwrap_or(Type::Top);
                    let actual = self.builder.value_type(value).clone();
                    if assignment_is_known_incompatible(&expected, &actual) {
                        self.diagnostics.push(Diagnostic::error(
                            "NAPALM-T001",
                            format!(
                                "field '{}' expects {}, got {}",
                                source_field_name(&name.value, false),
                                display_source_type(&expected),
                                display_source_type(&semantic_source_type(&actual))
                            ),
                            name.span,
                        ));
                    }
                    let value = self.bind_interface(value, &expected);
                    let this = self.lower_this(name.span);
                    self.builder.store_field(this, slot, value);
                } else {
                    self.error("NAPALM-L030", "unknown instance field", name.span);
                }
            }
            ExprKind::StaticField(name) => {
                let Some(method) = self.context.method_context else {
                    self.error("NAPALM-L031", "static field assignment outside a method", name.span);
                    return value;
                };
                if let Some(slot) = method.static_fields.get(&name.value).copied() {
                    let expected = method
                        .static_field_types
                        .get(&name.value)
                        .cloned()
                        .unwrap_or(Type::Top);
                    let actual = self.builder.value_type(value).clone();
                    if assignment_is_known_incompatible(&expected, &actual) {
                        self.diagnostics.push(Diagnostic::error(
                            "NAPALM-T001",
                            format!(
                                "static field '{}' expects {}, got {}",
                                source_field_name(&name.value, true),
                                display_source_type(&expected),
                                display_source_type(&semantic_source_type(&actual))
                            ),
                            name.span,
                        ));
                    }
                    let value = self.bind_interface(value, &expected);
                    let class = self.lower_lexical_class(method);
                    self.builder.emit0(Inst::StoreStaticField { class, slot, value });
                } else {
                    self.error("NAPALM-L033", "unknown static field", name.span);
                }
            }
            ExprKind::Invoke(invoke) => {
                let (receiver, _) = location.expect("prepared property assignment");

                // Mirror lower_invoke's fixed-field fast path for JS/TS-style
                // `this.name = value` properties inferred during class planning.
                if invoke.syntax == InvokeSyntax::Getter
                    && invoke.args.is_empty()
                    && invoke.receiver.as_deref().is_some_and(|expr| matches!(expr.kind, ExprKind::This))
                {
                    if let Some(method) = self.context.method_context.as_ref() {
                        if !method.static_method {
                            if let Some(slot) = method.fields.get(&invoke.name.value).copied() {
                                let expected = method
                                    .field_types
                                    .get(&invoke.name.value)
                                    .cloned()
                                    .unwrap_or(Type::Top);
                                let actual = self.builder.value_type(value).clone();
                                if assignment_is_known_incompatible(&expected, &actual) {
                                    self.diagnostics.push(Diagnostic::error(
                                        "NAPALM-T001",
                                        format!(
                                            "field '{}' expects {}, got {}",
                                            invoke.name.value,
                                            display_source_type(&expected),
                                            display_source_type(&semantic_source_type(&actual))
                                        ),
                                        invoke.name.span,
                                    ));
                                }
                                let value = self.bind_interface(value, &expected);
                                self.builder.store_field(receiver, slot, value);
                                return value;
                            }
                        }
                    }
                }

                if !self.store_structural_field(receiver, &invoke.name.value, value, invoke.name.span) {
                    if self.structural_object_is_closed(receiver) {
                        self.diagnostics.push(Diagnostic::error(
                            "NAPALM-T004",
                            format!("cannot add property '{}' to a closed type", invoke.name.value),
                            invoke.name.span,
                        ));
                    }
                    let setter = self
                        .context
                        .symbols
                        .expect(&invoke.name.value, MethodKind::Setter, 1);
                    let _ = self.builder.invoke(receiver, setter, std::vec![value]);
                }
            }
            ExprKind::Subscript { receiver: _, args } => {
                let (receiver, mut lowered) = location.expect("prepared subscript assignment");
                let literal_name = match args.as_slice() {
                    [Expr { kind: ExprKind::String(name), span }] => {
                        std::str::from_utf8(name).ok().map(|name| (name.to_owned(), *span))
                    }
                    _ => None,
                };
                if let Some((name, span)) = literal_name {
                    if self.store_structural_field(receiver, &name, value, span) {
                        return value;
                    }
                    if self.structural_object_is_closed(receiver) {
                        self.diagnostics.push(Diagnostic::error(
                            "NAPALM-T004",
                            format!("cannot add property '{name}' to a closed type"),
                            span,
                        ));
                    }
                }
                if lowered.len() == 1 {
                    if let Type::List(Some(expected)) = semantic_source_type(self.builder.value_type(receiver)) {
                        let actual = self.builder.value_type(value).clone();
                        if assignment_is_known_incompatible(&expected, &actual) {
                            self.diagnostics.push(Diagnostic::error(
                                "NAPALM-T001",
                                format!(
                                    "array element expects {}, got {}",
                                    display_source_type(&expected),
                                    display_source_type(&semantic_source_type(&actual))
                                ),
                                target.span,
                            ));
                        }
                    }
                }
                lowered.push(value);
                let method = self.context.symbols.expect(
                    "[]=",
                    MethodKind::SubscriptSetter,
                    lowered.len(),
                );
                let _ = self.builder.invoke(receiver, method, lowered.into_vec());
            }
            _ => {
                self.error("NAPALM-L034", "invalid assignment target", target.span);
            }
        }
        value
    }

    fn lower_launch(&mut self, call: &Expr, span: Span) -> ValueId {
        let ExprKind::Invoke(invoke) = &call.kind else {
            self.error(
                "NAPALM-L042",
                "`launch` must be followed by a function call",
                span,
            );
            return self.builder.const_null();
        };

        // Ordinary function-value calls are represented as `<callee>.call(args)`
        // by the TypeScript frontend. Launch deliberately does not support method
        // receivers because that would imply transferring `this` implicitly.
        if invoke.name.value != "call" || invoke.syntax != InvokeSyntax::Method {
            self.error(
                "NAPALM-L043",
                "`launch` only accepts a direct function-value call",
                call.span,
            );
            return self.builder.const_null();
        }
        let Some(callee) = invoke.receiver.as_deref() else {
            self.error(
                "NAPALM-L043",
                "`launch` requires an explicit concurrent function value",
                call.span,
            );
            return self.builder.const_null();
        };
        if invoke.args.iter().any(|arg| matches!(arg.kind, ExprKind::Spread(_))) {
            self.error(
                "NAPALM-L044",
                "spread arguments are not supported at a concurrent launch boundary",
                call.span,
            );
            return self.builder.const_null();
        }
        let closure = self.lower_expr(callee);
        let args = self.lower_call_args(&invoke.args, call.span);
        self.builder.emit1(Inst::Launch { closure, args }, Type::Top)
    }

    fn lower_call(&mut self, receiver: ValueId, name: &str, kind: MethodKind,
        args: &[Expr], home_class: Option<ClassId>, span: Span) -> ValueId {
        if args.iter().any(|arg| matches!(arg.kind, ExprKind::Spread(_))) {
            let arguments = self.lower_list(args);
            // The runtime selects a pre-interned signature by the expanded arity.
            for arity in 0..=MAX_NAPALM_ARITY { self.builder.intern_method(name, kind, arity as u8); }
            let method = self.builder.intern_method(name, kind, 0);
            self.builder.emit1(Inst::InvokeSpread { receiver, method, arguments, home_class }, Type::Top)
        } else {
            let args = self.lower_call_args(args, span);
            let symbol = self.builder.intern_method(name, kind, args.len() as u8);
            if let Some(home) = home_class { self.builder.invoke_super(home, receiver, symbol, args) }
            else { self.builder.invoke(receiver, symbol, args) }
        }
    }

    fn lower_invoke(&mut self, invoke: &front::InvokeExpr, span: Span) -> ValueId {
        // `new Array(...)` is surface syntax over the List builtin. Preserve the
        // precise semantic List type here so ordinary variable inference and typed
        // subscript stores can see it instead of losing the information to Top.
        let sized_array_type = invoke.receiver.as_deref().and_then(|receiver| {
            let ExprKind::Name(name) = &receiver.kind else { return None; };
            if name.value != "List" || invoke.syntax != InvokeSyntax::Method {
                return None;
            }
            match invoke.name.value.as_str() {
                "new" => Some(Type::List(None)),
                "__newNumberArray" => Some(Type::List(Some(Box::new(Type::Num)))),
                _ => None,
            }
        });
        let builtin_result_type = invoke.receiver.as_deref().and_then(|receiver| {
            let ExprKind::Name(name) = &receiver.kind else { return None; };
            if invoke.syntax != InvokeSyntax::Method {
                return None;
            }
            match (name.value.as_str(), invoke.name.value.as_str()) {
                ("Bytes", "empty" | "alloc" | "fromUtf8" | "fromArray") => Some(Type::Builtin(BuiltinId::Bytes, None)),
                ("ByteBuffer", "new") => Some(Type::Builtin(BuiltinId::ByteBuffer, None)),
                ("JSON", "stringify") => Some(Type::String),
                ("Fs", "readText" | "realPath") => Some(Type::String),
                ("Fs", "readBytes") => Some(Type::Builtin(BuiltinId::Bytes, None)),
                ("Fs", "exists") => Some(Type::Bool),
                ("Fs", "stat") => Some(Type::Builtin(BuiltinId::FileInfo, None)),
                ("Fs", "open") => Some(Type::Builtin(BuiltinId::File, None)),
                ("Fs", "readDir") => Some(Type::List(None)),
                ("Process", "cwd") => Some(Type::String),
                ("Process", "args") => Some(Type::List(None)),
                ("Process", "getenv") => Some(Type::Union(std::vec![Type::String, Type::Null])),
                ("Package", "package") => Some(Type::Builtin(BuiltinId::Package, None)),
                ("Package", "unpackage") => Some(Type::List(None)),
                ("Regex", "new") => Some(Type::Builtin(BuiltinId::Regex, None)),
                ("RegexBuilder", "new") | ("Regex", "builder") => Some(Type::Builtin(BuiltinId::RegexBuilder, None)),
                ("Regex", "escape") => Some(Type::String),
                ("Path", "isAbsolute") => Some(Type::Bool),
                ("Path", "join" | "resolve" | "normalize" | "dirname" | "basename" | "extension" | "relative") => Some(Type::String),
                ("Uri", "fromFilePath" | "toFilePath") => Some(Type::String),
                ("Uri", "parse") => Some(Type::Map),
                ("ConcurrentMap", "new") => Some(Type::Builtin(BuiltinId::ConcurrentMap, None)),
                ("ConcurrentSet", "new") => Some(Type::Builtin(BuiltinId::ConcurrentSet, None)),
                ("Map", "new") => Some(Type::Map),
                ("Set", "new") => Some(Type::Set(None)),
                ("Event", "new") => Some(Type::Builtin(BuiltinId::Event, None)),
                ("Emitter", "new") => Some(Type::Builtin(BuiltinId::Emitter, None)),
                ("Channel", "new") => Some(Type::Builtin(BuiltinId::Channel, None)),
                ("Receiver", "new") => Some(Type::Builtin(BuiltinId::Receiver, None)),
                _ => None,
            }
        });

        let receiver = invoke.receiver.as_ref().map(|e| self.lower_expr(e))
            .unwrap_or_else(|| self.lower_this(span));
        let kind = match invoke.syntax {
            InvokeSyntax::Getter => MethodKind::Getter,
            InvokeSyntax::Method => MethodKind::Method,
        };

        // Undeclared JS/TS-style properties first assigned through `this.name`
        // are planned as fixed instance fields. Access them directly here rather
        // than looking for a getter method that does not exist.
        if kind == MethodKind::Getter
            && invoke.args.is_empty()
            && invoke.receiver.as_deref().is_some_and(|expr| matches!(expr.kind, ExprKind::This))
        {
            if let Some(method) = self.context.method_context.as_ref() {
                if !method.static_method {
                    if let Some(slot) = method.fields.get(&invoke.name.value).copied() {
                        let ty = method
                            .field_types
                            .get(&invoke.name.value)
                            .cloned()
                            .unwrap_or(Type::Top);
                        return self.builder.load_field(receiver, slot, ty);
                    }
                }
            }
        }

        // Dot syntax preserves builtin Map getter precedence. Brackets always
        // address the property, even for these reserved member names.
        if kind == MethodKind::Getter && !matches!(invoke.name.value.as_str(), "count" | "size" | "isEmpty" | "keys" | "toString") {
            if let Some((ty, layout, slot)) = self.structural_property_info(receiver, &invoke.name.value) {
                let key = self.builder.const_string(&invoke.name.value);
                return self.builder.emit1(
                    Inst::LoadProperty { object: receiver, key, layout, slot },
                    ty,
                );
            }
        }
        let receiver_type = semantic_source_type(self.builder.value_type(receiver));
        if kind == MethodKind::Method && invoke.name.value == "set_if_not_exists"
            && matches!(receiver_type, Type::Map | Type::GenericMap(_, _) | Type::Set(_) | Type::Builtin(BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet, _))
        {
            let is_set = matches!(receiver_type, Type::Set(_) | Type::Builtin(BuiltinId::ConcurrentSet, _));
            let arity = if is_set { 1 } else { 2 };
            if invoke.args.len() != arity || invoke.args.iter().any(|a| matches!(a.kind, ExprKind::Spread(_))) {
                self.error("NAPALM-L106", "invalid set_if_not_exists arguments", span);
                return self.builder.const_null();
            }
            let key = self.lower_expr(&invoke.args[0]);
            let value = if is_set { key } else { self.lower_expr(&invoke.args[1]) };
            return self.builder.emit1(Inst::MapLookupOrInsert {
                map: receiver, key, value,
            }, Type::Top);
        }
        if let Some(value) = self.lower_native_endpoint_invoke(
            receiver,
            &receiver_type,
            invoke,
            kind,
            span,
        ) {
            return value;
        }
        if let Some(result_type) = builtin_result_type.or(sized_array_type) {
            if invoke.args.iter().any(|arg| matches!(arg.kind, ExprKind::Spread(_))) {
                return self.lower_call(receiver, &invoke.name.value, kind, &invoke.args, None, span);
            }
            let args = self.lower_call_args(&invoke.args, span);
            let symbol = self.builder.intern_method(&invoke.name.value, kind, args.len() as u8);
            return self.builder.invoke_typed(receiver, symbol, args, result_type);
        }
        if invoke.name.value == "toString"
            && invoke.args.is_empty()
            && matches!(kind, MethodKind::Getter | MethodKind::Method)
        {
            let symbol = self.builder.intern_method("toString", kind, 0);
            return self.builder.invoke_typed(receiver, symbol, OwnedVec::new(), Type::String);
        }
        self.lower_call(receiver, &invoke.name.value, kind, &invoke.args, None, span)
    }

    fn lower_native_endpoint_invoke(
        &mut self,
        receiver: ValueId,
        receiver_type: &Type,
        invoke: &front::InvokeExpr,
        kind: MethodKind,
        span: Span,
    ) -> Option<ValueId> {
        let Type::Builtin(builtin, element) = receiver_type else {
            return None;
        };

        let name = invoke.name.value.as_str();
        let arity = invoke.args.len();
        let typed_payload = element.as_deref();

        let event_type = Type::Builtin(BuiltinId::Event, element.clone());
        let result_type = match (*builtin, kind, name, arity) {
            (BuiltinId::Event, MethodKind::Getter, "data", 0) => match element {
                Some(element) => (**element).clone(),
                None => Type::Top,
            },

            (BuiltinId::Emitter, MethodKind::Method, "publish_to" | "publishTo", 1)
            | (BuiltinId::Receiver, MethodKind::Method, "subscribe_from" | "subscribeFrom", 2) => {
                receiver_type.clone()
            }
            (BuiltinId::Receiver, MethodKind::Method, "subscribe_from" | "subscribeFrom", 1) => {
                self.diagnostics.push(Diagnostic::error(
                    "NAPALM-T006",
                    format!("Receiver.{name}(channel, handler) requires a handler for that channel"),
                    span,
                ));
                receiver_type.clone()
            }
            (BuiltinId::Emitter, MethodKind::Method, "unpublish_from" | "unpublishFrom", 1)
            | (BuiltinId::Receiver, MethodKind::Method, "unsubscribe_from" | "unsubscribeFrom", 1) => Type::Bool,
            (BuiltinId::Emitter, MethodKind::Method, "emit", 0 | 1) => event_type,
            (BuiltinId::Emitter | BuiltinId::Receiver, MethodKind::Getter, "channelCount", 0)
            | (BuiltinId::Channel, MethodKind::Getter, "emitterCount" | "receiverCount", 0) => Type::Num,
            (BuiltinId::Emitter | BuiltinId::Channel | BuiltinId::Receiver, MethodKind::Method, "close", 0)
            | (BuiltinId::Emitter | BuiltinId::Channel | BuiltinId::Receiver, MethodKind::Getter, "closed", 0) => Type::Bool,

            _ => return None,
        };

        if invoke.args.iter().any(|arg| matches!(arg.kind, ExprKind::Spread(_))) {
            return None;
        }

        let args = self.lower_call_args(&invoke.args, span);
        if let Some(message) = self.endpoint_connection_mismatch(receiver_type, name, args.first().copied()) {
            self.diagnostics.push(Diagnostic::error("NAPALM-T006", message, invoke.args[0].span));
        }
        self.finish_native_endpoint_invoke(receiver, *builtin, typed_payload, invoke, kind, args, result_type)
    }

    /// Connections are only legal between endpoints with the same payload type.
    /// Report it statically when both sides are known to be typed differently.
    fn endpoint_connection_mismatch(&self, receiver_type: &Type, name: &str, channel: Option<ValueId>) -> Option<String> {
        let Type::Builtin(owner @ (BuiltinId::Emitter | BuiltinId::Receiver), owner_element) = receiver_type else {
            return None;
        };
        let connecting = match owner {
            BuiltinId::Emitter => matches!(name, "publish_to" | "publishTo"),
            _ => matches!(name, "subscribe_from" | "subscribeFrom"),
        };
        if !connecting { return None; }
        let channel_type = semantic_source_type(self.builder.value_type(channel?));
        // Interfaces and class instances display structurally; recover the
        // declared name so the message reads `Emitter<Noded>`, not `Emitter<interface>`.
        let payload_name = |ty: &Type| -> String {
            let declared = match ty {
                Type::Instance(classes) => match classes.as_slice() {
                    [class] => self.context.top_level_classes
                        .iter().find(|(_, id)| *id == class).map(|(name, _)| name.to_string()),
                    _ => None,
                },
                Type::Interface(_) | Type::Record(_) => self.context.interface_types
                    .iter().find(|(_, contract)| *contract == ty).map(|(name, _)| name.to_string()),
                _ => None,
            };
            declared.unwrap_or_else(|| display_source_type(ty))
        };
        let display = |builtin: BuiltinId, element: &Option<Box<Type>>| match element {
            Some(element) => format!("{}<{}>", builtin.name(), payload_name(element)),
            None => builtin.name().to_string(),
        };
        match &channel_type {
            Type::Builtin(BuiltinId::Channel, channel_element) => {
                // An untyped static type may still hold a typed endpoint at runtime,
                // so only two known, different payload types are a static error.
                match (owner_element, channel_element) {
                    (Some(a), Some(b)) if a != b => Some(format!(
                        "cannot connect {} to {}: payload types must match",
                        display(*owner, owner_element), display(BuiltinId::Channel, channel_element),
                    )),
                    _ => None,
                }
            }
            Type::Builtin(other, element) => Some(format!(
                "{}.{name} expects a Channel, got {}", owner.name(), display(*other, element),
            )),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_native_endpoint_invoke(
        &mut self,
        receiver: ValueId,
        builtin: BuiltinId,
        typed_payload: Option<&Type>,
        invoke: &front::InvokeExpr,
        kind: MethodKind,
        mut args: OwnedVec<ValueId>,
        result_type: Type,
    ) -> Option<ValueId> {
        let name = invoke.name.value.as_str();
        if matches!((builtin, kind, name), (BuiltinId::Emitter, MethodKind::Method, "emit")) {
            if let (Some(expected), Some(value)) = (typed_payload, args.first().copied()) {
                let actual = self.builder.value_type(value).clone();
                if assignment_is_known_incompatible(expected, &actual) {
                    self.diagnostics.push(Diagnostic::error(
                        "NAPALM-T006",
                        format!(
                            "{}<{}>.{} expects {}, got {}",
                            builtin.name(),
                            display_source_type(expected),
                            name,
                            display_source_type(expected),
                            display_source_type(&semantic_source_type(&actual)),
                        ),
                        invoke.args[0].span,
                    ));
                }
                args[0] = self.bind_interface(value, expected);
            }
        }

        let symbol = self.builder.intern_method(name, kind, args.len() as u8);
        Some(self.builder.invoke_typed(receiver, symbol, args, result_type))
    }

    fn structural_property_info(
        &mut self,
        receiver: ValueId,
        name: &str,
    ) -> Option<(Type, ir::StructuralLayoutId, ir::PropertySlotId)> {
        let (field, layout, slot) = self.structural_field(receiver, name)?;
        let ty = if field.optional && !field.ty.accepts(&Type::Null) {
            Type::Union(std::vec![field.ty.clone(), Type::Null])
        } else {
            field.ty.clone()
        };
        Some((ty, layout, slot))
    }

    fn lower_subscript(&mut self, receiver: &Expr, args: &[Expr]) -> ValueId {
        let receiver = self.lower_expr(receiver);
        if let [Expr { kind: ExprKind::String(name), .. }] = args {
            let name = String::from_utf8_lossy(name);
            if let Some((ty, layout, slot)) = self.structural_property_info(receiver, &name) {
                let key = self.builder.const_string(&name);
                return self.builder.emit1(
                    Inst::LoadProperty { object: receiver, key, layout, slot },
                    ty,
                );
            }
        }
        let args: OwnedVec<_> = args.iter().map(|arg| self.lower_expr(arg)).collect();
        let symbol = self
            .context
            .symbols
            .expect("[]", MethodKind::SubscriptGetter, args.len());
        self.builder.invoke(receiver, symbol, args)
    }

    fn emit_is_null(&mut self, value: ValueId) -> ValueId {
        let null = self.builder.const_null();
        self.builder.emit1(Inst::RefEq { left: value, right: null }, Type::Bool)
    }

    fn lower_optional_chain(
        &mut self,
        base: &Expr,
        segments: &[front::OptionalChainSegment],
        span: Span,
    ) -> ValueId {
        let base_value = self.lower_expr(base);
        let join = self.new_block(&[]);
        let result_param = self.builder.add_block_param(join, Type::Top);
        let mut exits: Vec<(BlockId, ValueId, Env)> = Vec::new();

        self.lower_optional_chain_path(base_value, segments, 0, span, &mut exits);

        if exits.is_empty() {
            self.error("NAPALM-L102", "optional chain produced no exit path", span);
            return self.builder.const_null();
        }

        let result_type = Type::flow_join_many(
            exits
                .iter()
                .map(|(_, value, _)| self.builder.value_type(*value).clone()),
        );
        self.builder.refine_value_type(result_param, result_type);

        // Merge SSA locals from every possible short-circuit point exactly like
        // conditional expressions do. Captured mutable locals are cells and keep
        // the same storage identity across every path.
        let first_env = exits[0].2.clone();
        let mut merged_env = first_env.clone();
        let mut env_params = Vec::new();

        for binding in first_env.keys().copied().collect::<Vec<_>>() {
            let mut values = Vec::with_capacity(exits.len());
            let mut complete = true;
            for (_, _, env) in &exits {
                if let Some(storage) = env.get(&binding).copied() {
                    values.push(storage);
                } else {
                    complete = false;
                    break;
                }
            }
            if !complete || values.is_empty() {
                continue;
            }
            if values.iter().all(|value| *value == values[0]) {
                merged_env.insert(binding, values[0]);
                continue;
            }
            if values.iter().all(|value| matches!(value, Storage::Value(_))) {
                let ids = values
                    .iter()
                    .map(|value| match value {
                        Storage::Value(value) => *value,
                        Storage::Cell(_) => unreachable!(),
                    })
                    .collect::<Vec<_>>();
                let ty = self.merged_binding_type(binding, &ids);
                let param = self.builder.add_block_param(join, ty);
                merged_env.insert(binding, Storage::Value(param));
                env_params.push(binding);
            }
        }

        for (block, value, env) in exits {
            self.builder.position_at(block);
            let mut args = crate::scratch_vec![value];
            args.extend(env_params.iter().map(|binding| match env[binding] {
                Storage::Value(value) => value,
                Storage::Cell(_) => unreachable!("cell identity must not require a merge parameter"),
            }));
            self.builder.jump(join, args);
        }

        self.builder.seal_block(join);
        self.builder.position_at(join);
        self.env = merged_env;
        result_param
    }

    fn lower_optional_chain_path(
        &mut self,
        current: ValueId,
        segments: &[front::OptionalChainSegment],
        index: usize,
        span: Span,
        exits: &mut Vec<(BlockId, ValueId, Env)>,
    ) {
        if index == segments.len() {
            exits.push((self.builder.current_block(), current, self.env.clone()));
            return;
        }

        let segment = &segments[index];
        let optional = match segment {
            front::OptionalChainSegment::Property { optional, .. }
            | front::OptionalChainSegment::Subscript { optional, .. }
            | front::OptionalChainSegment::Call { optional, .. } => *optional,
        };

        if optional {
            let is_null = self.emit_is_null(current);
            let null_block = self.new_block(&[]);
            let continue_block = self.new_block(&[]);
            let incoming = self.env.clone();
            self.builder
                .branch(is_null, null_block, Vec::new(), continue_block, Vec::new());

            self.builder.position_at(null_block);
            self.env = incoming.clone();
            let null = self.builder.const_null();
            exits.push((self.builder.current_block(), null, self.env.clone()));

            self.builder.position_at(continue_block);
            self.env = incoming;
        }

        let next = match segment {
            front::OptionalChainSegment::Property {
                name,
                call_args,
                ..
            } => {
                if let Some(args) = call_args {
                    self.lower_call(current, &name.value, MethodKind::Method, args, None, span)
                } else {
                    let getter = self
                        .context
                        .symbols
                        .expect(&name.value, MethodKind::Getter, 0);
                    self.builder.invoke(current, getter, OwnedVec::new())
                }
            }
            front::OptionalChainSegment::Subscript { key, .. } => {
                let key = self.lower_expr(key);
                let getter = self
                    .context
                    .symbols
                    .expect("[]", MethodKind::SubscriptGetter, 1);
                self.builder.invoke(current, getter, std::vec![key])
            }
            front::OptionalChainSegment::Call { args, .. } => {
                self.lower_call(current, "call", MethodKind::Method, args, None, span)
            }
        };

        self.lower_optional_chain_path(next, segments, index + 1, span, exits);
    }

    fn lower_call_args(&mut self, args: &[Expr], span: Span) -> OwnedVec<ValueId> {
        // Call operands are published in the HIR, unlike temporary analysis data.
        let mut lowered = OwnedVec::with_capacity(args.len());
        self.append_call_args(&mut lowered, args, span);
        lowered
    }

    fn append_call_args(&mut self, lowered: &mut OwnedVec<ValueId>, args: &[Expr], span: Span) {
        for arg in args {
            match &arg.kind {
                ExprKind::DestructureCheck { source: value, .. } | ExprKind::Spread(value) => {
                    // Dynamic call-spread needs a variable-arity invoke ABI. Do
                    // not silently turn it into one list argument.
                    self.error(
                        "NAPALM-L103",
                        "call spread (`fn(...args)`) needs the pending variable-arity call ABI",
                        arg.span,
                    );
                    // Preserve source side effects so diagnostics do not hide
                    // unrelated lowering issues in the spread operand.
                    let _ = self.lower_expr(value);
                    lowered.push(self.builder.const_null());
                }
                _ => lowered.push(self.lower_expr(arg)),
            }
        }
        if args.len() > MAX_NAPALM_ARITY {
            self.error(
                "NAPALM-L104",
                format!("calls currently support at most {MAX_NAPALM_ARITY} arguments"),
                span,
            );
        }
    }

    fn lower_closure(&mut self, body: &FunctionBody) -> ValueId {
        let Some(node_id) = self.context.analysis.closure_map.get(&body.span).copied() else {
            self.error("NAPALM-L035", "closure was not discovered during capture analysis", body.span);
            return self.builder.const_null();
        };
        let analysis_key = self.context.analysis as *const _ as usize;
        let Some(function) = self.context.closure_functions.get(&(analysis_key, node_id.0)).copied() else {
            self.error("NAPALM-L036", "closure function was not compiled", body.span);
            return self.builder.const_null();
        };
        let captures = self.context.analysis.nodes[node_id.0]
            .captures
            .iter()
            .map(|binding| self.capture_operand(*binding))
            .collect();
        self.builder.make_closure(function, captures)
    }

    fn read_binding(&mut self, binding: BindingId) -> ValueId {
        match self.env.get(&binding).copied() {
            Some(Storage::Value(value)) => value,
            Some(Storage::Cell(cell)) => self.builder.load_cell(cell, Type::Top),
            None => {
                let info = self.context.analysis.binding(binding);
                self.error(
                    "NAPALM-L037",
                    format!("internal lowering error: binding '{}' is unavailable", info.name),
                    info.declaration,
                );
                self.builder.const_null()
            }
        }
    }

    fn write_binding(&mut self, binding: BindingId, value: ValueId, span: Span) {
        let shared_type = self.binding_types.get(&binding).map(|t| &t.expected)
            .filter(|t| matches!(t, Type::Builtin(BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet, _)))
            .cloned().unwrap_or_else(|| semantic_source_type(self.builder.value_type(value)));
        if self.context.analysis.binding(binding).shared && !matches!(shared_type, Type::Builtin(BuiltinId::ConcurrentMap | BuiltinId::ConcurrentSet, _)) {
            self.error("NAPALM-L107", "shared requires a Map/Set value (stored as ConcurrentMap/ConcurrentSet)", span);
        }
        let value = self.check_binding_assignment(binding, value, span);
        self.write_binding_unchecked(binding, value);
    }

    fn write_binding_unchecked(&mut self, binding: BindingId, value: ValueId) {
        match self.env.get(&binding).copied() {
            Some(Storage::Cell(cell)) => self.builder.store_cell(cell, value),
            Some(Storage::Value(_)) => {
                self.env.insert(binding, Storage::Value(value));
            }
            None => {
                let info = self.context.analysis.binding(binding);
                self.error(
                    "NAPALM-L038",
                    format!("internal lowering error: binding '{}' is unavailable", info.name),
                    info.declaration,
                );
            }
        }
    }

    fn capture_operand(&mut self, binding: BindingId) -> ValueId {
        match self.env.get(&binding).copied() {
            Some(Storage::Cell(cell)) => cell,
            Some(Storage::Value(value)) => value,
            None => self.read_binding(binding),
        }
    }
}

// =============================================================================
// Collection / planning helpers
// =============================================================================

fn is_implicit_receiver_name(name: &str) -> bool {
    name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
}

fn function_node_span(node: &FunctionNode) -> Span {
    match &node.ast {
        FunctionAst::Statements(statements) => statements
            .first()
            .zip(statements.last())
            .map(|(first, last)| first.span.join(last.span))
            .unwrap_or_default(),
        FunctionAst::Body(body) => body.span,
    }
}

fn source_line_starts(source: &str) -> Vec<usize> {
    // Index once per module, instead of rescanning the source prefix for every
    // emitted IR instruction (quadratic in the size of a multiline module).
    std::iter::once(0)
        .chain(source.bytes().enumerate().filter_map(|(index, byte)| {
            (byte == b'\n').then_some(index + 1)
        }))
        .collect()
}

fn source_span(source: &str, line_starts: &[usize], file: ir::StringId, span: Span) -> SourceSpan {
    let start = span.start.min(source.len());
    let line_index = line_starts.partition_point(|&offset| offset <= start) - 1;
    let line = line_index as u32 + 1;
    let line_start = line_starts[line_index];
    let column = source[line_start..start].chars().count() as u32 + 1;
    SourceSpan {
        file: Some(file),
        line,
        column,
        length: span.len().min(u32::MAX as usize) as u32,
    }
}

fn method_formal_params(signature: &MethodSignatureAst) -> impl DoubleEndedIterator<Item = &Ident> + Clone {
    let (params, value): (&[Ident], Option<&Ident>) = match signature {
        MethodSignatureAst::Getter { .. } | MethodSignatureAst::PrefixOperator { .. } => (&[], None),
        MethodSignatureAst::Method { params, .. }
        | MethodSignatureAst::SubscriptGetter { params } => (params, None),
        MethodSignatureAst::Setter { param, .. }
        | MethodSignatureAst::InfixOperator { param, .. } => (std::slice::from_ref(param), None),
        MethodSignatureAst::SubscriptSetter { params, value } => (params, Some(value)),
    };
    params.iter().chain(value)
}

fn method_signature_key(signature: &MethodSignatureAst) -> Option<(CompactString, MethodKind, usize)> {
    Some(match signature {
        MethodSignatureAst::Getter { name } => (name.value.clone(), MethodKind::Getter, 0),
        MethodSignatureAst::Method { name, params } => {
            (name.value.clone(), MethodKind::Method, params.len())
        }
        MethodSignatureAst::Setter { name, .. } => (name.value.clone(), MethodKind::Setter, 1),
        MethodSignatureAst::PrefixOperator { operator } => {
            (operator.as_str().into(), MethodKind::Method, 0)
        }
        MethodSignatureAst::InfixOperator { operator, .. } => {
            (operator.as_str().into(), MethodKind::Method, 1)
        }
        MethodSignatureAst::SubscriptGetter { params } => {
            ("[]".into(), MethodKind::SubscriptGetter, params.len())
        }
        MethodSignatureAst::SubscriptSetter { params, .. } => (
            "[]=".into(),
            MethodKind::SubscriptSetter,
            params.len() + 1,
        ),
    })
}

fn display_method_signature(signature: &MethodSignatureAst) -> String {
    let (name, _, arity) = method_signature_key(signature).unwrap();
    if arity == 0 {
        name.into_string()
    } else {
        format!("{}({})", name, (0..arity).map(|_| "_").collect::<Vec<_>>().join(","))
    }
}

fn binary_operator_name(operator: BinaryOp) -> &'static str {
    match operator {
        BinaryOp::Pipeline => "|>",
        BinaryOp::Power => "**",
        BinaryOp::Multiply => "*",
        BinaryOp::Divide => "/",
        BinaryOp::Modulo => "%",
        BinaryOp::Add => "+",
        BinaryOp::Subtract => "-",
        BinaryOp::InclusiveRange => "..",
        BinaryOp::ExclusiveRange => "...",
        BinaryOp::ShiftLeft => "<<",
        BinaryOp::ShiftRight => ">>",
        BinaryOp::BitAnd => "&",
        BinaryOp::BitXor => "^",
        BinaryOp::BitOr => "|",
        BinaryOp::Less => "<",
        BinaryOp::LessEqual => "<=",
        BinaryOp::Greater => ">",
        BinaryOp::GreaterEqual => ">=",
        BinaryOp::In => "__has",
        BinaryOp::Is => "is",
        BinaryOp::Inherits => "__inherits",
        BinaryOp::Implements => "__implements",
        BinaryOp::Equal => "==",
        BinaryOp::NotEqual => "!=",
    }
}

fn collect_class_declarations<'a>(statements: &'a [Stmt], out: &mut Vec<(&'a ClassDecl, bool)>) {
    fn walk<'a>(statements: &'a [Stmt], out: &mut Vec<(&'a ClassDecl, bool)>, top: bool) {
        for statement in statements {
            match &statement.kind {
                StmtKind::Class(class) => {
                    out.push((class, top));
                    for method in &class.methods {
                        if let Some(body) = &method.body {
                            if let FunctionBodyKind::Statements(statements) = &body.kind {
                                walk(statements, out, false);
                            }
                        }
                    }
                }
                StmtKind::Block(statements) => walk(statements, out, false),
                StmtKind::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    walk(std::slice::from_ref(then_branch.as_ref()), out, false);
                    if let Some(else_branch) = else_branch {
                        walk(std::slice::from_ref(else_branch.as_ref()), out, false);
                    }
                }
                StmtKind::While { body, .. } | StmtKind::DoWhile { body, .. }
                | StmtKind::For { body, .. } | StmtKind::Defer { body, .. } => {
                    walk(std::slice::from_ref(body.as_ref()), out, false)
                }
                StmtKind::Try { body, catch, finally_branch } => {
                    walk(std::slice::from_ref(body.as_ref()), out, false);
                    if let Some(catch) = catch {
                        walk(std::slice::from_ref(catch.body.as_ref()), out, false);
                    }
                    if let Some(finally_branch) = finally_branch {
                        walk(std::slice::from_ref(finally_branch.as_ref()), out, false);
                    }
                }
                _ => {}
            }
        }
    }
    walk(statements, out, true)
}

fn find_class_by_id<'a>(
    program: &ir::Program,
    id: ClassId,
    module: &'a ModuleAst,
) -> Option<(&'a ClassDecl, bool)> {
    let info = program.class(id)?;
    let name = program.string(info.name)?;
    let mut declarations = Vec::new();
    collect_class_declarations(&module.statements, &mut declarations);
    declarations
        .into_iter()
        .find(|(class, top)| *top && class.name.value == name)
}

fn collect_fields_in_body<'a>(body: &'a FunctionBody, instance: &mut SmallVec<[&'a str; 8]>, statics: &mut SmallVec<[&'a str; 8]>) {
    match &body.kind {
        FunctionBodyKind::Expression(expr) => collect_fields_expr(expr, instance, statics),
        FunctionBodyKind::Statements(statements) => {
            for statement in statements {
                collect_fields_stmt(statement, instance, statics);
            }
        }
    }
}

fn collect_fields_stmt<'a>(stmt: &'a Stmt, instance: &mut SmallVec<[&'a str; 8]>, statics: &mut SmallVec<[&'a str; 8]>) {
    match &stmt.kind {
        StmtKind::Variable { initializer, .. } => {
            if let Some(expr) = initializer {
                collect_fields_expr(expr, instance, statics)
            }
        }
        StmtKind::Class(_) | StmtKind::Import(_) | StmtKind::Break | StmtKind::Continue => {}
        StmtKind::Defer { body, .. } => collect_fields_stmt(body, instance, statics),
        StmtKind::Try { body, catch, finally_branch } => {
            collect_fields_stmt(body, instance, statics);
            if let Some(catch) = catch { collect_fields_stmt(&catch.body, instance, statics); }
            if let Some(finally_branch) = finally_branch { collect_fields_stmt(finally_branch, instance, statics); }
        }
        StmtKind::Throw(value) => collect_fields_expr(value, instance, statics),
        StmtKind::Block(statements) => {
            for statement in statements {
                collect_fields_stmt(statement, instance, statics)
            }
        }
        StmtKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_fields_expr(condition, instance, statics);
            collect_fields_stmt(then_branch, instance, statics);
            if let Some(else_branch) = else_branch {
                collect_fields_stmt(else_branch, instance, statics)
            }
        }
        StmtKind::While { condition, body, increment } => {
            collect_fields_expr(condition, instance, statics);
            collect_fields_stmt(body, instance, statics);
            if let Some(e) = increment { collect_fields_expr(e, instance, statics); }
        }
        StmtKind::DoWhile { body, condition } => {
            collect_fields_stmt(body, instance, statics);
            collect_fields_expr(condition, instance, statics);
        }
        StmtKind::For { iterable, body, .. } => {
            collect_fields_expr(iterable, instance, statics);
            collect_fields_stmt(body, instance, statics)
        }
        StmtKind::Return(value) => {
            if let Some(value) = value {
                collect_fields_expr(value, instance, statics)
            }
        }
        StmtKind::Expression(expr) => collect_fields_expr(expr, instance, statics),
    }
}

fn collect_fields_expr<'a>(expr: &'a Expr, instance: &mut SmallVec<[&'a str; 8]>, statics: &mut SmallVec<[&'a str; 8]>) {
    match &expr.kind {
        ExprKind::Field(name) => instance.push(name.value.as_str()),
        ExprKind::StaticField(name) => statics.push(name.value.as_str()),
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expression(expr) = part {
                    collect_fields_expr(expr, instance, statics)
                }
            }
        }
        ExprKind::List(items) => {
            for item in items {
                collect_fields_expr(item, instance, statics)
            }
        }
        ExprKind::ListComprehension { element, clauses } => {
            collect_fields_expr(element, instance, statics);
            for clause in clauses {
                collect_fields_expr(&clause.iterable, instance, statics);
                for filter in &clause.filters {
                    collect_fields_expr(filter, instance, statics);
                }
            }
        }
        ExprKind::Map(entries) => {
            for entry in entries {
                collect_fields_expr(&entry.key, instance, statics);
                collect_fields_expr(&entry.value, instance, statics);
            }
        }
        ExprKind::TypedCollection { expression: inner, .. } | ExprKind::Grouped(inner) => collect_fields_expr(inner, instance, statics),
        ExprKind::Unary { operand, .. } => collect_fields_expr(operand, instance, statics),
        ExprKind::DestructureGet { source: left, key: right }
            | ExprKind::DestructureRest { source: left, key: right }
            | ExprKind::Binary { left, right, .. } | ExprKind::Logical { left, right, .. } => {
            collect_fields_expr(left, instance, statics);
            collect_fields_expr(right, instance, statics);
        }
        ExprKind::Conditional {
            condition,
            then_expr,
            else_expr,
        } => {
            collect_fields_expr(condition, instance, statics);
            collect_fields_expr(then_expr, instance, statics);
            collect_fields_expr(else_expr, instance, statics);
        }
        ExprKind::Assign { target, value }
        | ExprKind::Update { target, value, .. }
        | ExprKind::LogicalAssign { target, value, .. } => {
            // TypeScript/JavaScript permits creating an instance property with
            // `this.name = value` even when no class field declaration exists.
            // Treat those direct writes as fixed-layout fields so subsequent
            // `this.name` reads/writes compile to LoadField/StoreField instead of
            // paying dynamic method dispatch. Plain reads do not create fields.
            if let ExprKind::Invoke(invoke) = &target.kind {
                if invoke.syntax == InvokeSyntax::Getter
                    && invoke.args.is_empty()
                    && invoke.receiver.as_deref().is_some_and(|receiver| matches!(receiver.kind, ExprKind::This))
                {
                    instance.push(invoke.name.value.as_str());
                }
            }
            collect_fields_expr(target, instance, statics);
            collect_fields_expr(value, instance, statics);
        }
        ExprKind::Invoke(invoke) => {
            if let Some(receiver) = &invoke.receiver {
                collect_fields_expr(receiver, instance, statics)
            }
            for arg in &invoke.args {
                collect_fields_expr(arg, instance, statics)
            }
        }
        ExprKind::Subscript { receiver, args } => {
            collect_fields_expr(receiver, instance, statics);
            for arg in args {
                collect_fields_expr(arg, instance, statics)
            }
        }
        ExprKind::DestructureCheck { source: value, .. } | ExprKind::Spread(value) => collect_fields_expr(value, instance, statics),
        ExprKind::OptionalChain { base, segments } => {
            collect_fields_expr(base, instance, statics);
            for segment in segments {
                match segment {
                    front::OptionalChainSegment::Property { call_args, .. } => {
                        if let Some(args) = call_args {
                            for arg in args { collect_fields_expr(arg, instance, statics); }
                        }
                    }
                    front::OptionalChainSegment::Subscript { key, .. } => {
                        collect_fields_expr(key, instance, statics)
                    }
                    front::OptionalChainSegment::Call { args, .. } => {
                        for arg in args { collect_fields_expr(arg, instance, statics); }
                    }
                }
            }
        }
        ExprKind::GeneratorYield { value, .. } | ExprKind::Await(value) | ExprKind::Launch(value) | ExprKind::TypeOf(value) => collect_fields_expr(value, instance, statics),
        ExprKind::Closure(body) | ExprKind::AsyncClosure(body) | ExprKind::ConcurrentClosure(body) => collect_fields_in_body(body, instance, statics),
        ExprKind::Super(super_expr) => {
            for arg in &super_expr.args {
                collect_fields_expr(arg, instance, statics)
            }
        }
        ExprKind::Mx(_) | ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Number(_)
        | ExprKind::String(_)
        | ExprKind::Name(_)
        | ExprKind::This => {}
    }
}

fn dedup_preserve_order(values: &mut SmallVec<[&str; 8]>) {
    let mut seen = HashSet::default();
    values.retain(|value| seen.insert(*value));
}

fn collect_method_keys_in_statements(statements: &[Stmt], out: &mut HashSet<MethodKey>) {
    for statement in statements {
        collect_method_keys_stmt(statement, out)
    }
}

fn collect_method_keys_stmt(stmt: &Stmt, out: &mut HashSet<MethodKey>) {
    match &stmt.kind {
        StmtKind::Variable { initializer, .. } => {
            if let Some(expr) = initializer {
                collect_method_keys_expr(expr, out)
            }
        }
        StmtKind::Class(class) => {
            if let Some(superclass) = &class.superclass {
                collect_method_keys_expr(superclass, out)
            }
            for method in &class.methods {
                if let Some((name, kind, arity)) = method_signature_key(&method.signature) {
                    out.insert(MethodKey {
                        name,
                        kind,
                        arity: arity as u8,
                    });
                }
                // Setter symbols may be needed by assignment syntax even when
                // only a getter-shaped AST invocation exists.
                if let Some(body) = &method.body {
                    collect_method_keys_body(body, out)
                }
            }
        }
        StmtKind::Import(_) | StmtKind::Break | StmtKind::Continue => {}
        StmtKind::Defer { body, .. } => collect_method_keys_stmt(body, out),
        StmtKind::Try { body, catch, finally_branch } => {
            collect_method_keys_stmt(body, out);
            if let Some(catch) = catch { collect_method_keys_stmt(&catch.body, out); }
            if let Some(finally_branch) = finally_branch { collect_method_keys_stmt(finally_branch, out); }
        }
        StmtKind::Throw(value) => collect_method_keys_expr(value, out),
        StmtKind::Block(statements) => collect_method_keys_in_statements(statements, out),
        StmtKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_method_keys_expr(condition, out);
            collect_method_keys_stmt(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_method_keys_stmt(else_branch, out)
            }
        }
        StmtKind::While { condition, body, increment } => {
            collect_method_keys_expr(condition, out);
            collect_method_keys_stmt(body, out);
            if let Some(e) = increment { collect_method_keys_expr(e, out); }
        }
        StmtKind::DoWhile { body, condition } => {
            collect_method_keys_stmt(body, out);
            collect_method_keys_expr(condition, out);
        }
        StmtKind::For { iterable, body, .. } => {
            collect_method_keys_expr(iterable, out);
            collect_method_keys_stmt(body, out)
        }
        StmtKind::Return(value) => {
            if let Some(value) = value {
                collect_method_keys_expr(value, out)
            }
        }
        StmtKind::Expression(expr) => collect_method_keys_expr(expr, out),
    }
}

fn collect_method_keys_body(body: &FunctionBody, out: &mut HashSet<MethodKey>) {
    match &body.kind {
        FunctionBodyKind::Expression(expr) => collect_method_keys_expr(expr, out),
        FunctionBodyKind::Statements(statements) => collect_method_keys_in_statements(statements, out),
    }
}

fn collect_method_keys_expr(expr: &Expr, out: &mut HashSet<MethodKey>) {
    match &expr.kind {
        ExprKind::Unary { operator, operand } => {
            let name = match operator {
                UnaryOp::Negate => "-",
                UnaryOp::Not => "!",
                UnaryOp::Complement => "~",
            };
            out.insert(MethodKey {
                name: name.into(),
                kind: MethodKind::Method,
                arity: 0,
            });
            collect_method_keys_expr(operand, out)
        }
        ExprKind::DestructureGet { source, key } | ExprKind::DestructureRest { source, key } => {
            collect_method_keys_expr(source, out);
            collect_method_keys_expr(key, out);
        }
        ExprKind::Binary { left, operator, right } => {
            if !matches!(
                *operator,
                BinaryOp::Is | BinaryOp::Pipeline | BinaryOp::Inherits | BinaryOp::Implements
            ) {
                out.insert(MethodKey {
                    name: binary_operator_name(*operator).into(),
                    kind: MethodKind::Method,
                    arity: 1,
                });
            }
            collect_method_keys_expr(left, out);
            collect_method_keys_expr(right, out);
        }
        ExprKind::Invoke(invoke) => {
            let kind = match invoke.syntax {
                InvokeSyntax::Getter => MethodKind::Getter,
                InvokeSyntax::Method => MethodKind::Method,
            };
            out.insert(MethodKey {
                name: invoke.name.value.clone(),
                kind,
                arity: invoke.args.len() as u8,
            });
            out.insert(MethodKey {
                name: invoke.name.value.clone(),
                kind: MethodKind::Setter,
                arity: 1,
            });
            if let Some(receiver) = &invoke.receiver {
                collect_method_keys_expr(receiver, out)
            }
            for arg in &invoke.args {
                collect_method_keys_expr(arg, out)
            }
        }
        ExprKind::Subscript { receiver, args } => {
            out.insert(MethodKey {
                name: "[]".into(),
                kind: MethodKind::SubscriptGetter,
                arity: args.len() as u8,
            });
            // A maximum-arity getter is valid even though a corresponding
            // setter would exceed the argument limit once its value is added.
            if args.len() < MAX_NAPALM_ARITY {
                out.insert(MethodKey {
                    name: "[]=".into(),
                    kind: MethodKind::SubscriptSetter,
                    arity: (args.len() + 1) as u8,
                });
            }
            collect_method_keys_expr(receiver, out);
            for arg in args {
                collect_method_keys_expr(arg, out)
            }
        }
        ExprKind::DestructureCheck { source: value, .. } | ExprKind::Spread(value) => collect_method_keys_expr(value, out),
        ExprKind::OptionalChain { base, segments } => {
            collect_method_keys_expr(base, out);
            for segment in segments {
                match segment {
                    front::OptionalChainSegment::Property { name, call_args, .. } => {
                        let (kind, arity) = match call_args {
                            Some(args) => (MethodKind::Method, args.len() as u8),
                            None => (MethodKind::Getter, 0),
                        };
                        out.insert(MethodKey {
                            name: name.value.clone(),
                            kind,
                            arity,
                        });
                        if let Some(args) = call_args {
                            for arg in args { collect_method_keys_expr(arg, out); }
                        }
                    }
                    front::OptionalChainSegment::Subscript { key, .. } => {
                        out.insert(MethodKey {
                            name: "[]".into(),
                            kind: MethodKind::SubscriptGetter,
                            arity: 1,
                        });
                        collect_method_keys_expr(key, out);
                    }
                    front::OptionalChainSegment::Call { args, .. } => {
                        out.insert(MethodKey {
                            name: "call".into(),
                            kind: MethodKind::Method,
                            arity: args.len() as u8,
                        });
                        for arg in args { collect_method_keys_expr(arg, out); }
                    }
                }
            }
        }
        ExprKind::Assign { target, value }
        | ExprKind::Update { target, value, .. }
        | ExprKind::LogicalAssign { target, value, .. } => {
            if let ExprKind::Update { operator, .. } = &expr.kind {
                out.insert(MethodKey { name: binary_operator_name(*operator).into(), kind: MethodKind::Method, arity: 1 });
            }
            if let ExprKind::Name(name) = &target.kind {
                out.insert(MethodKey {
                    name: name.value.clone(),
                    kind: MethodKind::Setter,
                    arity: 1,
                });
            }
            collect_method_keys_expr(target, out);
            collect_method_keys_expr(value, out)
        }
        ExprKind::Super(super_expr) => {
            if let Some(method) = &super_expr.method {
                out.insert(MethodKey {
                    name: method.value.clone(),
                    kind: match super_expr.syntax {
                        InvokeSyntax::Getter => MethodKind::Getter,
                        InvokeSyntax::Method => MethodKind::Method,
                    },
                    arity: super_expr.args.len() as u8,
                });
            }
            for arg in &super_expr.args {
                collect_method_keys_expr(arg, out)
            }
        }
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expression(expr) = part {
                    collect_method_keys_expr(expr, out)
                }
            }
        }
        ExprKind::List(items) => {
            for item in items {
                collect_method_keys_expr(item, out)
            }
        }
        ExprKind::ListComprehension { element, clauses } => {
            collect_method_keys_expr(element, out);
            for clause in clauses {
                collect_method_keys_expr(&clause.iterable, out);
                for filter in &clause.filters {
                    collect_method_keys_expr(filter, out);
                }
            }
        }
        ExprKind::Map(entries) => {
            for entry in entries {
                collect_method_keys_expr(&entry.key, out);
                collect_method_keys_expr(&entry.value, out);
            }
        }
        ExprKind::TypedCollection { expression: inner, .. } | ExprKind::Grouped(inner) => collect_method_keys_expr(inner, out),
        ExprKind::Logical { left, right, .. } => {
            collect_method_keys_expr(left, out);
            collect_method_keys_expr(right, out)
        }
        ExprKind::Conditional {
            condition,
            then_expr,
            else_expr,
        } => {
            collect_method_keys_expr(condition, out);
            collect_method_keys_expr(then_expr, out);
            collect_method_keys_expr(else_expr, out)
        }
        ExprKind::GeneratorYield { value, .. } | ExprKind::Await(value) | ExprKind::Launch(value) | ExprKind::TypeOf(value) => collect_method_keys_expr(value, out),
        ExprKind::Closure(body) | ExprKind::AsyncClosure(body) | ExprKind::ConcurrentClosure(body) => collect_method_keys_body(body, out),
        ExprKind::Name(name) => {
            out.insert(MethodKey {
                name: name.value.clone(),
                kind: MethodKind::Getter,
                arity: 0,
            });
            out.insert(MethodKey {
                name: name.value.clone(),
                kind: MethodKind::Setter,
                arity: 1,
            });
        }
        ExprKind::Mx(_) | ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Number(_)
        | ExprKind::String(_)
        | ExprKind::Field(_)
        | ExprKind::StaticField(_)
        | ExprKind::This => {}
    }
}

fn collect_strings_in_statements<'ast>(statements: &'ast [Stmt], out: &mut BumpVec<'_, &'ast [u8]>) {
    for statement in statements {
        collect_strings_stmt(statement, out)
    }
}

fn collect_strings_stmt<'ast>(stmt: &'ast Stmt, out: &mut BumpVec<'_, &'ast [u8]>) {
    match &stmt.kind {
        StmtKind::Variable { initializer, .. } => {
            if let Some(expr) = initializer {
                collect_strings_expr(expr, out)
            }
        }
        StmtKind::Class(class) => {
            if let Some(superclass) = &class.superclass {
                collect_strings_expr(superclass, out)
            }
            for method in &class.methods {
                if let Some(body) = &method.body {
                    match &body.kind {
                        FunctionBodyKind::Expression(expr) => collect_strings_expr(expr, out),
                        FunctionBodyKind::Statements(statements) => collect_strings_in_statements(statements, out),
                    }
                }
            }
        }
        StmtKind::Import(_) | StmtKind::Break | StmtKind::Continue => {}
        StmtKind::Defer { body, .. } => collect_strings_stmt(body, out),
        StmtKind::Try { body, catch, finally_branch } => {
            collect_strings_stmt(body, out);
            if let Some(catch) = catch { collect_strings_stmt(&catch.body, out); }
            if let Some(finally_branch) = finally_branch { collect_strings_stmt(finally_branch, out); }
        }
        StmtKind::Throw(value) => collect_strings_expr(value, out),
        StmtKind::Block(statements) => collect_strings_in_statements(statements, out),
        StmtKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_strings_expr(condition, out);
            collect_strings_stmt(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_strings_stmt(else_branch, out)
            }
        }
        StmtKind::While { condition, body, increment } => {
            collect_strings_expr(condition, out);
            collect_strings_stmt(body, out);
            if let Some(e) = increment { collect_strings_expr(e, out); }
        }
        StmtKind::DoWhile { body, condition } => {
            collect_strings_stmt(body, out);
            collect_strings_expr(condition, out);
        }
        StmtKind::For { iterable, body, .. } => {
            collect_strings_expr(iterable, out);
            collect_strings_stmt(body, out)
        }
        StmtKind::Return(value) => {
            if let Some(value) = value {
                collect_strings_expr(value, out)
            }
        }
        StmtKind::Expression(expr) => collect_strings_expr(expr, out),
    }
}

fn collect_strings_expr<'ast>(expr: &'ast Expr, out: &mut BumpVec<'_, &'ast [u8]>) {
    match &expr.kind {
        ExprKind::String(bytes) => out.push(bytes.as_slice()),
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                match part {
                    StringPart::Bytes(bytes) => out.push(bytes.as_slice()),
                    StringPart::Expression(expr) => collect_strings_expr(expr, out),
                }
            }
        }
        ExprKind::List(items) => {
            for item in items {
                collect_strings_expr(item, out)
            }
        }
        ExprKind::ListComprehension { element, clauses } => {
            collect_strings_expr(element, out);
            for clause in clauses {
                collect_strings_expr(&clause.iterable, out);
                for filter in &clause.filters {
                    collect_strings_expr(filter, out);
                }
            }
        }
        ExprKind::Map(entries) => {
            for entry in entries {
                collect_strings_expr(&entry.key, out);
                collect_strings_expr(&entry.value, out)
            }
        }
        ExprKind::TypedCollection { expression: inner, .. } | ExprKind::Grouped(inner) => collect_strings_expr(inner, out),
        ExprKind::Unary { operand, .. } => collect_strings_expr(operand, out),
        ExprKind::DestructureGet { source: left, key: right }
            | ExprKind::DestructureRest { source: left, key: right }
            | ExprKind::Binary { left, right, .. } | ExprKind::Logical { left, right, .. } => {
            collect_strings_expr(left, out);
            collect_strings_expr(right, out)
        }
        ExprKind::Conditional {
            condition,
            then_expr,
            else_expr,
        } => {
            collect_strings_expr(condition, out);
            collect_strings_expr(then_expr, out);
            collect_strings_expr(else_expr, out)
        }
        ExprKind::Assign { target, value }
        | ExprKind::Update { target, value, .. }
        | ExprKind::LogicalAssign { target, value, .. } => {
            collect_strings_expr(target, out);
            collect_strings_expr(value, out)
        }
        ExprKind::Invoke(invoke) => {
            if let Some(receiver) = &invoke.receiver {
                collect_strings_expr(receiver, out)
            }
            for arg in &invoke.args {
                collect_strings_expr(arg, out)
            }
        }
        ExprKind::Subscript { receiver, args } => {
            collect_strings_expr(receiver, out);
            for arg in args {
                collect_strings_expr(arg, out)
            }
        }
        ExprKind::DestructureCheck { source: value, .. } | ExprKind::Spread(value) => collect_strings_expr(value, out),
        ExprKind::OptionalChain { base, segments } => {
            collect_strings_expr(base, out);
            for segment in segments {
                match segment {
                    front::OptionalChainSegment::Property { call_args, .. } => {
                        if let Some(args) = call_args {
                            for arg in args { collect_strings_expr(arg, out); }
                        }
                    }
                    front::OptionalChainSegment::Subscript { key, .. } => collect_strings_expr(key, out),
                    front::OptionalChainSegment::Call { args, .. } => {
                        for arg in args { collect_strings_expr(arg, out); }
                    }
                }
            }
        }
        ExprKind::GeneratorYield { value, .. } | ExprKind::Await(value) | ExprKind::Launch(value) | ExprKind::TypeOf(value) => collect_strings_expr(value, out),
        ExprKind::Closure(body) | ExprKind::AsyncClosure(body) | ExprKind::ConcurrentClosure(body) => match &body.kind {
            FunctionBodyKind::Expression(expr) => collect_strings_expr(expr, out),
            FunctionBodyKind::Statements(statements) => collect_strings_in_statements(statements, out),
        },
        ExprKind::Super(super_expr) => {
            for arg in &super_expr.args {
                collect_strings_expr(arg, out)
            }
        }
        ExprKind::Mx(_) | ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Number(_)
        | ExprKind::Name(_)
        | ExprKind::Field(_)
        | ExprKind::StaticField(_)
        | ExprKind::This => {}
    }
}

fn collect_written_bindings_stmt(
    stmt: &Stmt,
    analysis: &RootAnalysis,
    out: &mut HashSet<BindingId>,
) {
    match &stmt.kind {
        StmtKind::Variable { initializer, .. } => {
            if let Some(initializer) = initializer {
                collect_written_bindings_expr(initializer, analysis, out)
            }
        }
        StmtKind::Class(class) => {
            if let Some(superclass) = &class.superclass {
                collect_written_bindings_expr(superclass, analysis, out)
            }
        }
        StmtKind::Import(_) | StmtKind::Break | StmtKind::Continue => {}
        StmtKind::Defer { body, .. } => collect_written_bindings_stmt(body, analysis, out),
        StmtKind::Try { body, catch, finally_branch } => {
            collect_written_bindings_stmt(body, analysis, out);
            if let Some(catch) = catch { collect_written_bindings_stmt(&catch.body, analysis, out); }
            if let Some(finally_branch) = finally_branch { collect_written_bindings_stmt(finally_branch, analysis, out); }
        }
        StmtKind::Throw(value) => collect_written_bindings_expr(value, analysis, out),
        StmtKind::Block(statements) => {
            for statement in statements {
                collect_written_bindings_stmt(statement, analysis, out)
            }
        }
        StmtKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_written_bindings_expr(condition, analysis, out);
            collect_written_bindings_stmt(then_branch, analysis, out);
            if let Some(else_branch) = else_branch {
                collect_written_bindings_stmt(else_branch, analysis, out)
            }
        }
        StmtKind::While { condition, body, increment } => {
            collect_written_bindings_expr(condition, analysis, out);
            collect_written_bindings_stmt(body, analysis, out);
            if let Some(e) = increment { collect_written_bindings_expr(e, analysis, out); }
        }
        StmtKind::DoWhile { body, condition } => {
            collect_written_bindings_stmt(body, analysis, out);
            collect_written_bindings_expr(condition, analysis, out);
        }
        StmtKind::For { iterable, body, .. } => {
            collect_written_bindings_expr(iterable, analysis, out);
            collect_written_bindings_stmt(body, analysis, out)
        }
        StmtKind::Return(value) => {
            if let Some(value) = value {
                collect_written_bindings_expr(value, analysis, out)
            }
        }
        StmtKind::Expression(expr) => collect_written_bindings_expr(expr, analysis, out),
    }
}

fn collect_assignment_bindings(target: &Expr, analysis: &RootAnalysis, out: &mut HashSet<BindingId>) {
    match &target.kind {
        ExprKind::Name(name) => if let Some(binding) = analysis.use_map.get(&name.span) { out.insert(*binding); },
        ExprKind::List(items) => for item in items { collect_assignment_bindings(item, analysis, out); },
        ExprKind::Map(entries) => for entry in entries { collect_assignment_bindings(&entry.value, analysis, out); },
        ExprKind::Spread(inner) | ExprKind::Assign { target: inner, .. } => collect_assignment_bindings(inner, analysis, out),
        _ => {}
    }
}

fn collect_written_bindings_expr(
    expr: &Expr,
    analysis: &RootAnalysis,
    out: &mut HashSet<BindingId>,
) {
    match &expr.kind {
        ExprKind::Assign { target, value }
        | ExprKind::Update { target, value, .. }
        | ExprKind::LogicalAssign { target, value, .. } => {
            collect_assignment_bindings(target, analysis, out);
            if let ExprKind::Name(name) = &target.kind {
                if let Some(binding) = analysis.use_map.get(&name.span).copied() {
                    out.insert(binding);
                }
            }
            collect_written_bindings_expr(target, analysis, out);
            collect_written_bindings_expr(value, analysis, out)
        }
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expression(expr) = part {
                    collect_written_bindings_expr(expr, analysis, out)
                }
            }
        }
        ExprKind::List(items) => {
            for item in items {
                collect_written_bindings_expr(item, analysis, out)
            }
        }
        ExprKind::ListComprehension { element, clauses } => {
            for clause in clauses {
                collect_written_bindings_expr(&clause.iterable, analysis, out);
                for filter in &clause.filters {
                    collect_written_bindings_expr(filter, analysis, out);
                }
            }
            collect_written_bindings_expr(element, analysis, out);
        }
        ExprKind::Map(entries) => {
            for entry in entries {
                collect_written_bindings_expr(&entry.key, analysis, out);
                collect_written_bindings_expr(&entry.value, analysis, out)
            }
        }
        ExprKind::TypedCollection { expression: inner, .. } | ExprKind::Grouped(inner) => collect_written_bindings_expr(inner, analysis, out),
        ExprKind::Unary { operand, .. } => collect_written_bindings_expr(operand, analysis, out),
        ExprKind::DestructureGet { source: left, key: right }
            | ExprKind::DestructureRest { source: left, key: right }
            | ExprKind::Binary { left, right, .. } | ExprKind::Logical { left, right, .. } => {
            collect_written_bindings_expr(left, analysis, out);
            collect_written_bindings_expr(right, analysis, out)
        }
        ExprKind::Conditional {
            condition,
            then_expr,
            else_expr,
        } => {
            collect_written_bindings_expr(condition, analysis, out);
            collect_written_bindings_expr(then_expr, analysis, out);
            collect_written_bindings_expr(else_expr, analysis, out)
        }
        ExprKind::Invoke(invoke) => {
            if let Some(receiver) = &invoke.receiver {
                collect_written_bindings_expr(receiver, analysis, out)
            }
            for arg in &invoke.args {
                collect_written_bindings_expr(arg, analysis, out)
            }
        }
        ExprKind::Subscript { receiver, args } => {
            collect_written_bindings_expr(receiver, analysis, out);
            for arg in args {
                collect_written_bindings_expr(arg, analysis, out)
            }
        }
        ExprKind::DestructureCheck { source: value, .. } | ExprKind::Spread(value) => collect_written_bindings_expr(value, analysis, out),
        ExprKind::OptionalChain { base, segments } => {
            collect_written_bindings_expr(base, analysis, out);
            for segment in segments {
                match segment {
                    front::OptionalChainSegment::Property { call_args, .. } => {
                        if let Some(args) = call_args {
                            for arg in args {
                                collect_written_bindings_expr(arg, analysis, out);
                            }
                        }
                    }
                    front::OptionalChainSegment::Subscript { key, .. } => {
                        collect_written_bindings_expr(key, analysis, out)
                    }
                    front::OptionalChainSegment::Call { args, .. } => {
                        for arg in args {
                            collect_written_bindings_expr(arg, analysis, out);
                        }
                    }
                }
            }
        }
        ExprKind::Super(super_expr) => {
            for arg in &super_expr.args {
                collect_written_bindings_expr(arg, analysis, out)
            }
        }
        // Do not descend into closures: their writes happen when the closure is
        // invoked, and captured mutable bindings are cells already.
        ExprKind::GeneratorYield { value, .. } | ExprKind::Await(value) | ExprKind::Launch(value) | ExprKind::TypeOf(value) => collect_written_bindings_expr(value, analysis, out),
        ExprKind::Closure(_)
        | ExprKind::AsyncClosure(_)
        | ExprKind::ConcurrentClosure(_)
        | ExprKind::Mx(_)
        | ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Number(_)
        | ExprKind::String(_)
        | ExprKind::Name(_)
        | ExprKind::Field(_)
        | ExprKind::StaticField(_)
        | ExprKind::This => {}
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_and_bytebuffer_are_implicitly_bound_in_every_module() {
        let source = r#"
            const data: Bytes = Bytes.fromUtf8("Hello");
            const zero: Bytes = Bytes.empty();
            const buffer: ByteBuffer = new ByteBuffer(16);
            buffer.append(data);
            buffer.append(zero);
            const result = buffer.length;
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("bytes-globals.napalm", source, "bytes-globals", &module);
        assert!(
            !output.has_errors(),
            "core binary types must be in the module's global scope: {:#?}",
            output.diagnostics,
        );

        let lowered = output.lowered.expect("lowered module");
        let info = output.program.module(lowered.module).expect("module metadata");
        for builtin in [BuiltinId::Bytes, BuiltinId::ByteBuffer] {
            assert_eq!(builtin.binding_name(), builtin.name());
            assert!(BuiltinId::ALL.contains(&builtin));
            let bindings = info.builtin_bindings.iter()
                .filter(|binding| binding.builtin == builtin)
                .collect::<Vec<_>>();
            assert_eq!(bindings.len(), 1, "missing or duplicate {builtin:?} binding");
            assert!(bindings[0].slot.0 < info.variable_count);
        }
    }

    #[test]
    fn json_is_bound_and_stringify_has_string_result_type() {
        let source = r#"
            const document = JSON.parse("{\"ok\":true}");
            const serialized: String = JSON.stringify(document);
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("json-globals.napalm", source, "json-globals", &module);
        assert!(
            !output.has_errors(),
            "JSON must be present as an implicit global: {:#?}",
            output.diagnostics,
        );
        let lowered = output.lowered.expect("lowered JSON module");
        let info = output.program.module(lowered.module).expect("module metadata");
        let bindings = info.builtin_bindings.iter()
            .filter(|binding| binding.builtin == BuiltinId::JSON)
            .collect::<Vec<_>>();
        assert_eq!(bindings.len(), 1);
        assert!(bindings[0].slot.0 < info.variable_count);
    }

    #[test]
    fn filesystem_is_bound_as_native_global() {
        let source = r#"
            const text: String = Fs.readText("example.txt");
            const bytes: Bytes = Fs.readBytes("example.dat");
            const entries = Fs.readDir(".");
            const metadata: FileInfo = Fs.stat(".");
            const file: File = Fs.open("example.txt", "r");
            const exists: Bool = Fs.exists(".");
            const path: String = Fs.realPath(".");
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("fs-globals.napalm", source, "fs-globals", &module);
        assert!(
            !output.has_errors(),
            "Fs must be available in every module: {:#?}",
            output.diagnostics,
        );
        let lowered = output.lowered.expect("lowered Fs module");
        let module = output.program.module(lowered.module).expect("module metadata");
        let bindings = module.builtin_bindings.iter()
            .filter(|binding| binding.builtin == BuiltinId::Fs)
            .collect::<Vec<_>>();
        assert_eq!(bindings.len(), 1, "Fs must be registered exactly once");
        assert!(bindings[0].slot.0 < module.variable_count);
    }

    #[test]
    fn path_and_uri_are_implicitly_bound_globals() {
        let source = r#"
            const joined: String = Path.join("a", "b");
            const absolute: Bool = Path.isAbsolute("C:\\work");
            const uri: String = Uri.fromFilePath("C:\\work\\test.napalm");
            const value = Uri.parse(uri);
            const back: String = Uri.toFilePath(value);
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("path-uri.napalm", source, "path-uri", &module);
        assert!(!output.has_errors(), "Path and Uri lowering diagnostics: {:#?}", output.diagnostics);
        let lowered = output.lowered.expect("lowered module");
        let info = output.program.module(lowered.module).expect("module metadata");
        for builtin in [BuiltinId::Path, BuiltinId::Uri] {
            let bindings = info.builtin_bindings.iter()
                .filter(|binding| binding.builtin == builtin)
                .collect::<Vec<_>>();
            assert_eq!(bindings.len(), 1, "missing or duplicate {builtin:?} registration");
            assert!(bindings[0].slot.0 < info.variable_count);
        }
    }

    #[test]
    fn lowers_pipeline_to_ordinary_invoke_without_pipeline_ir() {
        let source = r#"
            function double(value: number): number {
                return value * 2;
            }

            function add(value: number, amount: number): number {
                return value + amount;
            }

            const a = 21 |> double;
            const b = 20 |> add(2);
            const c = 5 |> double |> add(1);
        "#;

        let module = parse_typescript(source);
        let output = lower_new_program("pipeline.napalm", source, "pipeline", &module);
        assert!(
            !output.has_errors(),
            "pipeline lowering diagnostics: {:?}",
            output.diagnostics
        );

        let invoke_count = output
            .program
            .functions
            .iter()
            .flat_map(|function| function.nodes.iter())
            .filter(|node| matches!(node.kind, Inst::Invoke { .. }))
            .count();
        assert!(invoke_count >= 3);
    }

    #[test]
    fn pipeline_preserves_thread_first_call_arity() {
        let source = r#"
            function add3(a: number, b: number, c: number): number {
                return a + b + c;
            }

            const result = 1 |> add3(2, 3);
        "#;

        let module = parse_typescript(source);
        let output = lower_new_program("pipeline-arity.napalm", source, "pipeline-arity", &module);
        assert!(
            !output.has_errors(),
            "pipeline lowering diagnostics: {:?}",
            output.diagnostics
        );

        let call_arities = output
            .program
            .functions
            .iter()
            .flat_map(|function| function.nodes.iter())
            .filter_map(|node| match &node.kind {
                Inst::Invoke { args, .. } => Some(args.len()),
                _ => None,
            })
            .collect::<Vec<_>>();

        assert!(
            call_arities.contains(&3),
            "expected pipeline to prepend its input, saw arities {call_arities:?}"
        );
    }

    #[test]
    fn indexed_source_positions_preserve_unicode_crlf_and_eof() {
        let source = "a\r\nñ🙂\n";
        let lines = source_line_starts(source);
        for (offset, line, column) in [(0, 1, 1), (2, 1, 3), (3, 2, 1),
            (5, 2, 2), (9, 2, 3), (10, 3, 1), (99, 3, 1)] {
            let span = source_span(source, &lines, ir::StringId(7), Span::empty(offset));
            assert_eq!((span.line, span.column), (line, column));
            assert_eq!(span.file, Some(ir::StringId(7)));
        }
        let empty = source_span("", &source_line_starts(""), ir::StringId(0), Span::empty(0));
        assert_eq!((empty.line, empty.column), (1, 1));
    }

    fn parse(source: &str) -> ModuleAst {
        let parsed = front::parse("test.napalm", source);
        assert!(
            !parsed.has_errors(),
            "frontend diagnostics: {:#?}",
            parsed.diagnostics
        );
        parsed.module
    }

    #[test]
    fn mutable_captured_local_becomes_cell() {
        let source = r#"
var f = null
{
  var x = 1
  f = { x = x + 1 }
}
"#;
        let module = parse(source);
        let (analysis, diagnostics) = Analyzer::module(&module, false);
        assert!(diagnostics.is_empty());
        assert!(analysis.bindings.iter().any(|binding| {
            binding.name == "x" && binding.captured && binding.mutated
        }));
    }

    #[test]
    fn immutable_capture_stays_by_value() {
        let source = r#"
{
  var x = 1
  var f = { x }
}
"#;
        let module = parse(source);
        let (analysis, diagnostics) = Analyzer::module(&module, false);
        assert!(diagnostics.is_empty());
        assert!(analysis.bindings.iter().any(|binding| {
            binding.name == "x" && binding.captured && !binding.mutated
        }));
    }

    #[test]
    fn nested_closures_deduplicate_small_and_large_capture_lists() {
        for count in [1, 15, 16, 17, 33] {
            let mut source = String::from("function outer(delta) {\n");
            for index in 0..count {
                source.push_str(&format!("let v{index} = {index};\n"));
            }
            let sum = (0..count).map(|index| format!("v{index}")).collect::<std::vec::Vec<_>>().join(" + ");
            let expected = count * (count - 1) / 2 + count / 2 + count - 1 + 14;
            source.push_str(&format!(r#"
                const first = () => {{
                    const second = () => {sum} + v0 + v{} + v{} + delta + delta;
                    return second();
                }};
                return first();
            }}
            if (outer(7) != {expected}) {{ throw "wrong closure result"; }}
            "#, count / 2, count - 1));
            let module = parse_typescript(&source);
            let mut program = ir::Program::new();
            let manifest = crate::napalm_builtin::install_hir_builtins(&mut program);
            let lowered = lower_module(&mut program, "captures.napalm", &source, "captures", &module);
            assert!(!lowered.has_errors(), "{count}: {:?}", lowered.diagnostics);
            let lowered_module = lowered.lowered.unwrap();
            let captures: std::vec::Vec<_> = program.functions.iter()
                .filter(|f| f.module == lowered_module.module && f.kind == FunctionKind::Closure && !f.captures.is_empty())
                .map(|f| f.captures.len()).collect();
            assert_eq!(captures, vec![count + 1, count + 1], "{count}");
            let entry = lowered_module.entry;
            let bytecode = crate::napalm_pipeline::compile_program(&mut program).unwrap();
            let host = crate::napalm_builtin::BuiltinHost::new(manifest.clone());
            let mut vm = crate::napalm_interpreter::Interpreter::with_host(&bytecode, Box::new(host)).unwrap();
            crate::napalm_builtin::install_vm_builtins(&mut vm, &manifest);
            vm.set_jit_options(None);
            assert!(matches!(vm.run_module(entry).unwrap(), crate::napalm_interpreter::ExecutionResult::Returned(_)));
        }
    }

    #[test]
    fn lowers_simple_module_control_flow() {
        let source = r#"
var a = 1
var b = 2
if (a < b) {
  a = b
}
"#;
        let module = parse(source);
        let output = lower_new_program("test.napalm", source, "test", &module);
        assert!(
            !output.has_errors(),
            "lower diagnostics: {:#?}",
            output.diagnostics
        );
        assert!(output.lowered.is_some());
    }

    #[test]
    fn class_method_and_closure_are_lowered() {
        let source = r#"
class Counter {
  construct new(v) { _v = v }
  inc() {
    var add = { |n| _v = _v + n }
    add.call(1)
    return _v
  }
}
"#;
        let module = parse(source);
        let output = lower_new_program("test.napalm", source, "test", &module);
        assert!(
            !output.has_errors(),
            "lower diagnostics: {:#?}",
            output.diagnostics
        );
        assert!(output.program.functions.len() >= 3);
    }
    #[test]
    fn instance_field_slots_are_local_to_declaring_class() {
        let source = r#"
class Parent {
  parent { _parent }
}

class Child is Parent {
  construct new(v) { _child = v }
  child { _child }
}
"#;
        let module = parse(source);
        let output = lower_new_program("test.napalm", source, "test", &module);
        assert!(
            !output.has_errors(),
            "lower diagnostics: {:#?}",
            output.diagnostics
        );

        let child = output
            .program
            .classes
            .iter()
            .find(|class| output.program.string(class.name) == Some("Child"))
            .expect("Child class");
        assert_eq!(child.own_instance_field_count, 1);

        let mut saw_child_field = false;
        for function in &output.program.functions {
            if function.field_owner != Some(child.id) {
                continue;
            }
            for node in &function.nodes {
                match &node.kind {
                    Inst::LoadField { slot, .. } | Inst::StoreField { slot, .. } => {
                        assert_eq!(
                            *slot,
                            FieldSlot(0),
                            "Child's own field must stay class-local before runtime relocation"
                        );
                        saw_child_field = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_child_field);
    }

    fn parse_typescript(source: &str) -> ModuleAst {
        let parsed = crate::napalm_front_main::parse("types.nap", source);
        assert!(
            !parsed.has_errors(),
            "TypeScript frontend diagnostics: {:#?}",
            parsed.diagnostics
        );
        parsed.module
    }

    #[test]
    fn typed_function_parameters_are_retained_and_refined() {
        let source = r#"
            function multiply(value: Number, factor: Number): Number {
                let state: Number = value;
                return state * factor;
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("typed-params.nap", source, "typed-params", &module);
        assert!(
            !output.has_errors(),
            "lower diagnostics: {:#?}",
            output.diagnostics
        );

        let multiply = output
            .program
            .functions
            .iter()
            .find(|function| {
                function.signature.params.len() == 2
                    && function.nodes.iter().filter(|node| {
                        matches!(&node.kind, Inst::BindInterface { expected: Type::Num, .. })
                    }).count() == 2
            })
            .expect("typed multiply closure");

        let num_bindings = multiply
            .nodes
            .iter()
            .filter(|node| matches!(&node.kind, Inst::BindInterface { expected: Type::Num, .. }))
            .count();
        assert_eq!(num_bindings, 2, "both dynamic call-boundary parameters must be validated");
    }

    #[test]
    fn typed_numeric_loop_binding_keeps_number_flow_type() {
        let source = r#"
            function heavyLoad(seed: Number, iterations: Number): Number {
                let state: Number = seed;
                let accumulator: Number = 0;
                for (let i: Number = 0; i < iterations; i = i + 1) {
                    state = (state * 48271 + 1) % 2147483647;
                    accumulator = accumulator + (state % 1009);
                }
                return accumulator + state;
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("typed-loop.nap", source, "typed-loop", &module);
        assert!(
            !output.has_errors(),
            "lower diagnostics: {:#?}",
            output.diagnostics
        );

        let function = output
            .program
            .functions
            .iter()
            .find(|function| {
                function.signature.params.len() == 2
                    && function.nodes.iter().any(|node| matches!(&node.kind, Inst::BindInterface { expected: Type::Num, .. }))
            })
            .expect("heavyLoad closure");
        assert!(
            function
                .blocks
                .iter()
                .flat_map(|block| &block.params)
                .filter_map(|value| function.value(*value))
                .any(|value| value.ty == Type::Num),
            "typed numeric loop-carried values must not degrade to Top"
        );
        assert!(
            function.nodes.iter().all(|node| !matches!(
                &node.kind,
                Inst::NumToF64 { .. }
                    | Inst::F64ToNum { .. }
                    | Inst::F64Bin { .. }
                    | Inst::CmpF64 { .. }
            )),
            "source Number operators must stay semantic Invoke nodes; representation lowering belongs to the JIT"
        );
    }

    #[test]
    fn concurrent_function_can_reference_synchronous_module_functions_as_code() {
        let source = r#"
            function double(value) { return value * 2; }
            function addOne(value) { return double(value) + 1; }
            concurrent function compute(value) { return addOne(value); }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("concurrent-code.nap", source, "concurrent-code", &module);
        assert!(
            !output.has_errors(),
            "lower diagnostics: {:#?}",
            output.diagnostics
        );

        let module = output
            .program
            .modules
            .iter()
            .find(|module| output.program.string(module.name) == Some("concurrent-code"))
            .expect("lowered module metadata");
        assert_eq!(module.worker_function_bindings.len(), 2);
        for binding in &module.worker_function_bindings {
            let function = output.program.function(binding.function).expect("worker function");
            assert!(!function.is_async);
            assert!(!function.is_concurrent);
            assert!(function.captures.is_empty());
        }
    }

    #[test]
    fn explicit_variable_type_rejects_incompatible_assignment() {
        let source = r#"
            let count: number = 1;
            count = "wrong";
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(output.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "NAPALM-T001"
                && diagnostic.message.contains("count")
                && diagnostic.message.contains("number")
                && diagnostic.message.contains("string")
        }));
    }

    #[test]
    fn inferred_variable_type_is_sticky_after_initialization() {
        let source = r#"
            {
                let count = 1;
                count = false;
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(output
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "NAPALM-T001"));
    }

    #[test]
    fn null_initialized_bindings_default_to_any() {
        let source = r#"
            let topLevel = null;
            topLevel = "text";
            {
                let directory = null;
                directory = "parent";
                directory = 1;
                directory = null;
            }
            function find() {
                let found = null;
                for (const item of [1, 2]) { found = `item ${item}`; }
                found = [found];
                return found;
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(
            output.diagnostics.iter().all(|diagnostic| diagnostic.code != "NAPALM-T001"),
            "unexpected type diagnostics: {:#?}",
            output.diagnostics
        );
    }

    #[test]
    fn any_bindings_remain_dynamic_and_uninitialized_bindings_are_rejected() {
        let source = r#"
            {
                let explicit: any = 1;
                explicit = "text";
                explicit = true;

                let nullable: any = null;
                nullable = 1;
                nullable = "text";
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(
            output
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.code != "NAPALM-T001"),
            "unexpected type diagnostics: {:#?}",
            output.diagnostics
        );

        // Bindings need an initializer; only class properties may start empty.
        let parsed = crate::napalm_front_main::parse("types.nap", "let implicit;\nimplicit = 1;\n");
        assert!(
            parsed.diagnostics.iter().any(|diagnostic| diagnostic.code == "NAPALM-P001"),
            "{:#?}",
            parsed.diagnostics
        );
    }

    #[test]
    fn generic_structural_alias_erases_parameters_without_becoming_unresolved() {
        let source = r#"
            type Pair<A, B> = { first: A; second: B };
            let pair: Pair<number, string> = { first: 1, second: "ok" };
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("generic_alias.napalm", source, "generic_alias", &module);
        assert!(
            !output.has_errors(),
            "generic alias lowering diagnostics: {:#?}",
            output.diagnostics
        );
        assert!(matches!(output.program.functions.first(), Some(_)));
    }

    #[test]
    fn structural_interfaces_and_types_lower_to_typed_map_accesses() {
        let source = r#"
            interface OpenPoint {
                x: number;
                payload: any;
            }

            type ClosedPoint = {
                x: number;
                payload: any;
            };

            let open: OpenPoint = {x: 1, payload: null};
            let closed: ClosedPoint = {x: 1, payload: null};

            open.x = open.x + 1;
            open.payload = "dynamic";
            open.extra = 7;

            closed.x = closed.x + 1;
            closed.payload = true;
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(
            !output.has_errors(),
            "typed structural lowering diagnostics: {:#?}",
            output.diagnostics
        );

        let mut saw_open_contract = false;
        let mut saw_closed_contract = false;
        let mut typed_num_gets = 0usize;
        let mut direct_map_sets = 0usize;
        for function in &output.program.functions {
            for node in &function.nodes {
                match &node.kind {
                    Inst::BindInterface { expected, .. } => match expected {
                        Type::Interface(_) => saw_open_contract = true,
                        Type::Record(_) => saw_closed_contract = true,
                        _ => {}
                    },
                    Inst::LoadProperty { .. } => {
                        if node.results.iter().any(|result| {
                            function
                                .value(*result)
                                .is_some_and(|value| value.ty == Type::Num)
                        }) {
                            typed_num_gets += 1;
                        }
                    }
                    Inst::StoreProperty { .. } => direct_map_sets += 1,
                    _ => {}
                }
            }
        }
        assert!(saw_open_contract, "interface binding must stay open");
        assert!(saw_closed_contract, "type alias binding must become a closed record");
        assert!(typed_num_gets >= 2, "typed property reads should expose Number in WIR");
        assert!(direct_map_sets >= 4, "known structural writes should lower directly to StoreProperty");
    }

    #[test]
    fn loop_carried_dynamic_values_execute_without_invalid_ssa_edges() {
        let cases = [
            r#"
                function id(value) { return value; }
                function run() {
                    let total: number = id(0);
                    let i = 0;
                    while (i < 4) {
                        total = total + id(i);
                        i = i + 1;
                    }
                    return total == 6;
                }
            "#,
            r#"
                function id(value) { return value; }
                function run() {
                    let total = 0;
                    for (let i = 0; i < 8; i = id(i + 1)) {
                        total = id(total + i);
                        if (i == 1) continue;
                        if (i == 4) break;
                    }
                    return total == 10;
                }
            "#,
            r#"
                function id(value) { return value; }
                function run() {
                    let total: number = 0;
                    let i = 0;
                    do {
                        i = id(i + 1);
                        if (i == 1) continue;
                        total = id(total + i);
                        if (i == 4) break;
                    } while (i < 8);
                    return total == 9;
                }
            "#,
            r#"
                function id(value) { return value; }
                function run() {
                    let total = 0;
                    for (const value of [1, 2, 3, 4, 5]) {
                        total = id(total + value);
                        if (value == 1) continue;
                        if (value == 4) break;
                    }
                    return total == 10;
                }
            "#,
            r#"
                function run() {
                    let value: any = 0;
                    let pending: any = null;
                    let i = 0;
                    while (i < 3) {
                        if (i == 0) { value = "text"; pending = 1; }
                        else { value = true; pending = "done"; }
                        i = i + 1;
                    }
                    return value == true && pending == "done";
                }
            "#,
            r#"
                function id(value) { return value; }
                class Point { x: number = 1; }
                function run() {
                    let point = new Point();
                    let i = 0;
                    while (i < 2) {
                        point = id({x: 7});
                        i = i + 1;
                    }
                    return point.x == 7;
                }
            "#,
        ];
        for (index, case) in cases.iter().enumerate() {
            let source = format!("{case}\nif (!run()) {{ throw \"wrong loop result\"; }}");
            let module = parse_typescript(&source);
            let mut program = ir::Program::new();
            let manifest = crate::napalm_builtin::install_hir_builtins(&mut program);
            let output = lower_module(&mut program, "loops.nap", &source, "loops", &module);
            assert!(!output.has_errors(), "case {index}: {:#?}", output.diagnostics);
            for function in &program.functions {
                ir::verify_function(function).unwrap();
            }
            let entry = output.lowered.unwrap().entry;
            let bytecode = crate::napalm_pipeline::compile_program(&mut program).unwrap();
            let host = crate::napalm_builtin::BuiltinHost::new(manifest.clone());
            let mut vm = crate::napalm_interpreter::Interpreter::with_host(&bytecode, Box::new(host))
                .unwrap();
            crate::napalm_builtin::install_vm_builtins(&mut vm, &manifest);
            vm.set_jit_options(None);
            assert!(matches!(
                vm.run_module(entry).unwrap_or_else(|error| panic!("case {index}: {error}")),
                crate::napalm_interpreter::ExecutionResult::Returned(_)
            ));
        }
    }

    #[test]
    fn list_comprehensions_lower_to_ssa_loops_and_execute_without_closures() {
        let source = r#"
            function run() {
                const values = [1, 2, 3, 4];
                const doubled = [x * 2 for x in values if x >= 3];
                const nested = [x * 10 + y for x in [1, 2] for y in [3, 4] if y == 4];
                const people = [
                    { name: "Alice", age: 22 },
                    { name: "Bob", age: 40 },
                    { name: "Charlie", age: 55 },
                    { name: "Dave", age: 14 }
                ];
                const above30 = [
                    { name: person.name, age: person.age }
                    for person in people
                    if person.age >= 30
                ];
                return doubled.length == 2
                    && doubled[0] == 6
                    && doubled[1] == 8
                    && nested.length == 2
                    && nested[0] == 14
                    && nested[1] == 24
                    && above30.length == 2
                    && above30[0].name == "Bob"
                    && above30[1].name == "Charlie";
            }
            if (!run()) { throw "wrong comprehension result"; }
        "#;
        let module = parse_typescript(source);
        let mut program = ir::Program::new();
        let manifest = crate::napalm_builtin::install_hir_builtins(&mut program);
        // Builtins (e.g. native decorator wrappers) may install closures of
        // their own; only count the ones produced by lowering this module.
        let builtin_functions = program.functions.len();
        let output = lower_module(&mut program, "comprehensions.napalm", source, "comprehensions", &module);
        assert!(!output.has_errors(), "{:#?}", output.diagnostics);
        for function in &program.functions {
            ir::verify_function(function).unwrap();
        }

        // A comprehension lowers directly to iterator/ListAppend control flow;
        // it does not synthesize callback closures or map/filter intermediates.
        let closure_count = program.functions[builtin_functions..].iter()
            .filter(|function| matches!(function.kind, FunctionKind::Closure))
            .count();
        // The source-declared `run` function is itself one closure; the
        // comprehensions must not add any more.
        assert_eq!(closure_count, 1);

        let entry = output.lowered.unwrap().entry;
        let bytecode = crate::napalm_pipeline::compile_program(&mut program).unwrap();
        let host = crate::napalm_builtin::BuiltinHost::new(manifest.clone());
        let mut vm = crate::napalm_interpreter::Interpreter::with_host(&bytecode, Box::new(host)).unwrap();
        crate::napalm_builtin::install_vm_builtins(&mut vm, &manifest);
        vm.set_jit_options(None);
        assert!(matches!(
            vm.run_module(entry).unwrap(),
            crate::napalm_interpreter::ExecutionResult::Returned(_)
        ));
    }

    #[test]
    fn jit_benchmark_scripts_lower_with_valid_ssa_edges() {
        for source in [
            include_str!("../scripts/jit.napalm"),
            include_str!("../scripts/jit_entries.napalm"),
        ] {
            let module = parse_typescript(source);
            let output = lower_new_program("jit.nap", source, "jit", &module);
            assert!(!output.has_errors(), "{:#?}", output.diagnostics);
            for function in &output.program.functions {
                ir::verify_function(function).unwrap();
            }
        }
    }

    #[test]
    fn typed_lists_emit_persistent_runtime_contracts() {
        let source = r#"
            let numbers: number[] = [1, 2, 3];
            let alias: any = numbers;
            alias[0] = 4;
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("typed_list.nap", source, "typed_list", &module);
        assert!(
            !output.has_errors(),
            "typed-list lowering diagnostics: {:#?}",
            output.diagnostics
        );

        let saw_typed_list_contract = output.program.functions.iter().any(|function| {
            function.nodes.iter().any(|node| {
                matches!(
                    &node.kind,
                    Inst::BindInterface {
                        expected: Type::List(Some(element)),
                        ..
                    } if element.as_ref() == &Type::Num
                )
            })
        });
        assert!(
            saw_typed_list_contract,
            "number[] must install a persistent list-element contract before aliases can escape"
        );
    }

    #[test]
    fn structural_contract_survives_loop_carried_ssa_merges() {
        let source = r#"
            type Point = { x: number; y: number };

            function accumulate(limit: number): number {
                let point: Point = {x: 1, y: 2};
                let sum: number = 0;
                let i: number = 0;
                while (i < limit) {
                    if ((i % 8) == 0) {
                        point = {x: point.x, y: point.y};
                    }
                    sum = sum + point.x + point.y;
                    i = i + 1;
                }
                return sum;
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(
            !output.has_errors(),
            "loop-carried typed lowering diagnostics: {:#?}",
            output.diagnostics
        );

        let mut saw_record_param = false;
        let mut typed_number_gets = 0usize;
        let mut structural_stores = 0usize;
        for function in &output.program.functions {
            for block in &function.blocks {
                saw_record_param |= block.params.iter().any(|param| {
                    function
                        .value(*param)
                        .is_some_and(|value| matches!(&value.ty, Type::Record(_)))
                });
            }
            for node in &function.nodes {
                if matches!(node.kind, Inst::LoadProperty { .. })
                    && node.results.iter().any(|result| {
                        function
                            .value(*result)
                            .is_some_and(|value| value.ty == Type::Num)
                    })
                {
                    typed_number_gets += 1;
                }
                if matches!(node.kind, Inst::StoreProperty { .. }) {
                    structural_stores += 1;
                }
            }
        }
        assert!(saw_record_param, "loop-carried Point must keep its closed record contract");
        assert!(
            typed_number_gets >= 4,
            "Point property reads after loop merges must stay direct typed LoadProperty operations"
        );
        assert!(
            structural_stores >= 4,
            "contextually typed Point literals in declarations and assignments must use StoreProperty"
        );
    }

    #[test]
    fn exact_class_is_recovered_after_loop_backedges_are_known() {
        let source = r#"
            class Point {
                x: number = 1;
                y: number = 2;
            }

            function accumulate(limit: number): number {
                let point = new Point();
                let sum: number = 0;
                let i: number = 0;
                while (i < limit) {
                    if ((i % 8) == 0) {
                        point = new Point();
                    }
                    sum = sum + point.x + point.y;
                    i = i + 1;
                }
                return sum;
            }
        "#;
        let module = parse_typescript(source);
        let mut output = lower_new_program("classes.nap", source, "classes", &module);
        assert!(
            !output.has_errors(),
            "loop-carried class lowering diagnostics: {:#?}",
            output.diagnostics
        );

        use crate::napalm_ir_optimizer::FunctionOptimization;
        for function in &mut output.program.functions {
            ir::verify_function(function).unwrap();
            crate::napalm_ir_optimizing::TypedObjectSpecialization
                .optimize_function(function);
            ir::verify_function(function).unwrap();
        }
        let mut saw_exact_class_param = false;
        for function in &output.program.functions {
            for block in &function.blocks {
                saw_exact_class_param |= block.params.iter().any(|param| {
                    function.value(*param).is_some_and(|value| {
                        matches!(&value.ty, Type::Instance(classes) if !classes.is_unknown())
                    })
                });
            }
        }
        assert!(
            saw_exact_class_param,
            "SSA propagation must recover Point's exact class set from all incoming values"
        );
    }

    #[test]
    fn closed_type_rejects_a_new_property_during_lowering() {
        let source = r#"
            type Closed = { x: number };
            let value: Closed = {x: 1};
            value.extra = 2;
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(output.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "NAPALM-T004"
                && diagnostic.message.contains("extra")
                && diagnostic.message.contains("closed type")
        }));
    }

    #[test]
    fn uninitialized_typed_class_fields_do_not_synthesize_null_assignments() {
        let source = r#"
            class Rect {
                name: string;
                width: number;
                height: number;
                constructor(width: number, height: number) {
                    this.name = "rect";
                    this.width = width;
                    this.height = height;
                }
                function area(): number { return this.width * this.height; }
            }
            var rect = new Rect(2, 3);
            var result = rect.area();
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(
            !output.has_errors(),
            "uninitialized class fields must be populated by constructors without null type errors: {:#?}",
            output.diagnostics
        );
    }

    #[test]
    fn typed_class_field_diagnostics_use_source_property_names() {
        let source = r#"
            class Bad {
                height: number = "wrong";
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        let diagnostic = output
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.code == "NAPALM-T001")
            .expect("typed field mismatch diagnostic");
        assert!(diagnostic.message.contains("field 'height'"), "{}", diagnostic.message);
        assert!(!diagnostic.message.contains("'_height'"), "{}", diagnostic.message);
    }

    #[test]
    fn class_field_annotations_become_fixed_slot_type_metadata() {
        let source = r#"
            class Point {
                x: number = 1;
                payload: any = null;
                static count: number = 0;

                bump(): number {
                    this.x = this.x + 1;
                    return this.x;
                }
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("types.nap", source, "types", &module);
        assert!(
            !output.has_errors(),
            "typed class lowering diagnostics: {:#?}",
            output.diagnostics
        );
        let class = output
            .program
            .classes
            .iter()
            .find(|class| output.program.string(class.name) == Some("Point"))
            .expect("Point class metadata");
        assert!(class.own_instance_field_types.contains(&Type::Num));
        assert!(class.own_instance_field_types.contains(&Type::Top));
        assert_eq!(class.static_field_types, vec![Type::Num]);

        let mut saw_typed_load = false;
        for function in &output.program.functions {
            if function.field_owner != Some(class.id) {
                continue;
            }
            for node in &function.nodes {
                if !matches!(&node.kind, Inst::LoadField { .. }) {
                    continue;
                }
                saw_typed_load |= node.results.iter().any(|result| {
                    function
                        .value(*result)
                        .is_some_and(|value| value.ty == Type::Num)
                });
            }
        }
        assert!(saw_typed_load, "class Number field loads should be typed in WIR");
    }

    #[test]
    fn undeclared_constructor_property_becomes_public_fixed_instance_field() {
        let source = r#"
            class Counter {
                constructor() {
                    this.value = 0;
                }

                inc() {
                    this.value = this.value + 1;
                }

                getValue() {
                    return this.value;
                }
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("other.napalm", source, "other", &module);
        assert!(
            !output.has_errors(),
            "JS-style instance property lowering diagnostics: {:#?}",
            output.diagnostics
        );

        let class = output
            .program
            .classes
            .iter()
            .find(|class| output.program.string(class.name) == Some("Counter"))
            .expect("Counter class metadata");

        assert_eq!(
            class.own_instance_field_count, 1,
            "this.value assignment should reserve one fixed instance slot"
        );

        let mut loads = 0usize;
        let mut stores = 0usize;
        for function in &output.program.functions {
            if function.field_owner != Some(class.id) {
                continue;
            }
            for node in &function.nodes {
                match &node.kind {
                    Inst::LoadField { .. } => loads += 1,
                    Inst::StoreField { .. } => stores += 1,
                    _ => {}
                }
            }
        }

        // Like explicit class fields, constructor properties now expose accessor
        // methods over one fixed slot. Their bodies own the raw loads/stores;
        // callers use normal property dispatch, including subclass overrides.
        assert!(loads >= 1, "the property getter should load its fixed field");
        assert!(stores >= 1, "the property setter should store its fixed field");
        for kind in [MethodKind::Getter, MethodKind::Setter] {
            assert!(output.program.functions.iter().flat_map(|function| &function.nodes).any(|node| {
                let Inst::BindMethod { method, .. } = &node.kind else { return false };
                output.program.method(*method).is_some_and(|signature| {
                    signature.kind == kind && output.program.string(signature.name) == Some("value")
                })
            }), "constructor property must bind a public {kind:?}");
        }
    }

    #[test]
    fn dynamic_superclass_with_fields_no_longer_requires_static_layout() {
        let source = r#"
class Parent {
  parent { _parent }
}

var Alias = Parent

class Child is Alias {
  construct new(v) { _child = v }
  child { _child }
}
"#;
        let module = parse(source);
        let output = lower_new_program("test.napalm", source, "test", &module);
        assert!(
            !output.has_errors(),
            "dynamic superclass field layout should be relocated at runtime: {:#?}",
            output.diagnostics
        );

        let child = output
            .program
            .classes
            .iter()
            .find(|class| output.program.string(class.name) == Some("Child"))
            .expect("Child class");
        assert_eq!(child.own_instance_field_count, 1);
        assert_eq!(
            child.superclass, None,
            "Alias is intentionally dynamic from the lowerer's point of view"
        );
    }


    #[test]
    fn sized_array_constructors_preserve_list_element_type() {
        let source = r#"
            function build(size: number) {
                const genericNew = new Array(size);
                const genericCall = Array(size);
                const numbersNew = new Array<Number>(size);
                const numbersCall = Array<Number>(size);
                numbersNew[0] = 1;
                numbersCall[0] = 2;
                return numbersCall;
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("arrays.nap", source, "arrays", &module);
        assert!(
            !output.has_errors(),
            "array constructor lowering diagnostics: {:#?}",
            output.diagnostics
        );

        let mut saw_generic = false;
        let mut saw_numbers = false;
        for function in &output.program.functions {
            for value in &function.values {
                match &value.ty {
                    Type::List(None) => saw_generic = true,
                    Type::List(Some(element)) if **element == Type::Num => saw_numbers = true,
                    _ => {}
                }
            }
        }
        assert!(saw_generic, "Array(size) and new Array(size) must infer List<any>");
        assert!(saw_numbers, "Array<Number>(size) and new Array<Number>(size) must infer List<Number>");
    }


    #[test]
    fn sized_number_array_rejects_known_non_number_store() {
        let source = r#"
            function build(size: number) {
                const numbers = Array<Number>(size);
                numbers[0] = "wrong";
                return numbers;
            }
        "#;
        let module = parse_typescript(source);
        let output = lower_new_program("arrays.nap", source, "arrays", &module);
        assert!(output.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "NAPALM-T001"
                && diagnostic.message.contains("array element expects number")
        }));
    }

}
