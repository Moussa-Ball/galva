//! Human-friendly compiler diagnostics.
//!
//! Every message the compiler produces follows the same contract (see SPEC.md §16):
//! one plain-English headline, the exact code it points at, an explanation of *why*,
//! and a likely *fix* when one exists. This crate owns the data model and the renderer.

pub mod render;
pub mod span;

pub use render::{ColorChoice, Rendered, render};
pub use span::{LineIndex, Span, Spanned};

/// How serious a diagnostic is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// Something is wrong; compilation cannot continue past checking.
    Error,
    /// Legal but suspicious; compilation continues.
    Warning,
}

impl Severity {
    fn word(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
        }
    }
}

/// A region of source code with a message, part of a [`Diagnostic`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub span: Span,
    pub message: String,
    /// The primary label is the place where things go wrong; secondary labels
    /// point at related code (where a conflicting value came from, …).
    pub primary: bool,
}

impl Label {
    /// Primary label at `span`.
    pub fn primary(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
            primary: true,
        }
    }

    /// Secondary label at `span`.
    pub fn secondary(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
            primary: false,
        }
    }
}

/// A note attached under the code excerpt. `Why` explains where the conflict
/// comes from, `Fix` proposes what to write instead (SPEC.md §16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Note {
    Why(String),
    Fix(String),
    Info(String),
}

/// One compiler diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// Stable code such as `E0001`; documented one page per code.
    pub code: Option<&'static str>,
    pub severity: Severity,
    /// Plain-English headline, one line, no jargon when avoidable.
    pub message: String,
    pub labels: Vec<Label>,
    pub notes: Vec<Note>,
}

impl Diagnostic {
    /// Start an error diagnostic with the given headline.
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            code: None,
            severity: Severity::Error,
            message: message.into(),
            labels: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// Start a warning diagnostic with the given headline.
    pub fn warning(message: impl Into<String>) -> Self {
        Self {
            code: None,
            severity: Severity::Warning,
            message: message.into(),
            labels: Vec::new(),
            notes: Vec::new(),
        }
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub fn with_label(mut self, label: Label) -> Self {
        self.labels.push(label);
        self
    }

    pub fn with_note(mut self, note: Note) -> Self {
        self.notes.push(note);
        self
    }

    /// `why: …` line, rendered under the excerpt.
    pub fn why(self, text: impl Into<String>) -> Self {
        self.with_note(Note::Why(text.into()))
    }

    /// `fix: …` line, rendered under the excerpt.
    pub fn fix(self, text: impl Into<String>) -> Self {
        self.with_note(Note::Fix(text.into()))
    }

    /// Headline with severity word and code, e.g. `error[E0001]: these shapes don't fit together`.
    pub fn headline(&self) -> String {
        match self.code {
            Some(code) => format!("{}[{}]: {}", self.severity.word(), code, self.message),
            None => format!("{}: {}", self.severity.word(), self.message),
        }
    }
}

/// A collection of diagnostics for one compilation unit.
#[derive(Debug, Default, Clone)]
pub struct Diagnostics {
    pub items: Vec<Diagnostic>,
}

impl Diagnostics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, diagnostic: Diagnostic) {
        self.items.push(diagnostic);
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Whether any error (not just warnings) was emitted.
    pub fn has_errors(&self) -> bool {
        self.items.iter().any(|d| d.severity == Severity::Error)
    }

    pub fn error_count(&self) -> usize {
        self.items
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.items
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_errors_and_warnings() {
        let mut d = Diagnostics::new();
        assert!(!d.has_errors());
        d.push(Diagnostic::warning("unused variable"));
        assert!(!d.has_errors());
        d.push(Diagnostic::error("these shapes don't fit together"));
        assert!(d.has_errors());
        assert_eq!(d.error_count(), 1);
        assert_eq!(d.warning_count(), 1);
    }

    #[test]
    fn headline_includes_code() {
        let d = Diagnostic::error("unexpected token").with_code("E0001");
        assert_eq!(d.headline(), "error[E0001]: unexpected token");
    }
}
