//! Text renderer producing the diagnostic format of SPEC.md §16.
//!
//! ```text
//! error[E0001]: these shapes don't fit together
//!   --> example.gva:12:17
//!     |
//!  12 |   q, k = rope(q, k)
//!     |                 ^^^^^^^^^ rope expects headDim = 64
//!   9 |   q, k, v = qkv(...).split(...)
//!     |             ---------- k comes from here
//!     |
//!   why: k comes from `qkv.split` on line 9
//!   fix: check `headDim` in your config
//! ```

use std::io::IsTerminal;

use crate::span::LineIndex;
use crate::{Diagnostic, Note, Severity};

/// Whether to emit ANSI colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorChoice {
    Auto,
    Always,
    Never,
}

impl ColorChoice {
    fn enabled(self) -> bool {
        match self {
            ColorChoice::Auto => std::io::stderr().is_terminal(),
            ColorChoice::Always => true,
            ColorChoice::Never => false,
        }
    }
}

/// Rendered output of one or more diagnostics.
pub struct Rendered {
    pub text: String,
}

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const RED: &str = "\x1b[31m";
const YELLOW: &str = "\x1b[33m";
const BLUE: &str = "\x1b[34m";
const CYAN: &str = "\x1b[36m";

fn paint(color: bool, code: &str, text: &str) -> String {
    if color {
        format!("{code}{text}{RESET}")
    } else {
        text.to_string()
    }
}

/// Render one diagnostic against `source` (named `file_name`).
pub fn render(
    diagnostic: &Diagnostic,
    source: &str,
    file_name: &str,
    colors: ColorChoice,
) -> Rendered {
    let color = colors.enabled();
    let index = LineIndex::new(source);
    let mut out = String::new();

    let severity_color = match diagnostic.severity {
        Severity::Error => RED,
        Severity::Warning => YELLOW,
    };
    out.push_str(&paint(
        color,
        &format!("{BOLD}{severity_color}"),
        &diagnostic.headline(),
    ));
    out.push('\n');

    // Location line, from the first primary label if any. Spans that point
    // outside this source — an error raised inside an imported module, whose
    // spans index the module's own text — degrade to the plain message rather
    // than slicing the wrong file: a crash on any input is a bug.
    let spans_in_bounds = diagnostic
        .labels
        .iter()
        .all(|l| l.span.end <= source.len() && l.span.start <= l.span.end);
    if !spans_in_bounds {
        out.push_str(&paint(
            color,
            BLUE,
            "  = raised inside an imported module — precise location there is not rendered yet
",
        ));
        for note in &diagnostic.notes {
            let (tag, text) = match note {
                Note::Why(text) => (" why", text),
                Note::Fix(text) => (" fix", text),
                Note::Info(text) => ("note", text),
            };
            let tag = paint(color, CYAN, &format!("{tag}:"));
            out.push_str(&format!("{tag} {text}\n"));
        }
        return Rendered { text: out };
    }
    if let Some(label) = diagnostic
        .labels
        .iter()
        .find(|l| l.primary)
        .or(diagnostic.labels.first())
    {
        let line = index.line(label.span.start);
        let column = index.column(source, label.span.start);
        out.push_str(&paint(
            color,
            BLUE,
            &format!("  --> {file_name}:{line}:{column}\n"),
        ));

        let width = line.to_string().len().max(2);
        out.push_str(&paint(
            color,
            BLUE,
            &format!("{:width$} |\n", "", width = width + 1),
        ));

        // Every label, in source order.
        let mut labels: Vec<_> = diagnostic.labels.iter().collect();
        labels.sort_by_key(|l| l.span.start);
        for label in labels {
            render_label(
                &mut out,
                &index,
                source,
                label,
                width + 1,
                color,
                severity_color,
            );
        }
        out.push_str(&paint(
            color,
            BLUE,
            &format!("{:width$} |\n", "", width = width + 1),
        ));
    }

    for note in &diagnostic.notes {
        let (tag, text) = match note {
            Note::Why(text) => (" why", text),
            Note::Fix(text) => (" fix", text),
            Note::Info(text) => ("note", text),
        };
        let tag = paint(color, CYAN, &format!("{tag}:"));
        out.push_str(&format!("{tag} {text}\n"));
    }

    Rendered { text: out }
}

fn render_label(
    out: &mut String,
    index: &LineIndex,
    source: &str,
    label: &crate::Label,
    width: usize,
    color: bool,
    severity_color: &str,
) {
    let line = index.line(label.span.start);
    let text = index.line_text(source, line);
    let line_start = index.line_start(line);

    out.push_str(&paint(
        color,
        BLUE,
        &format!("{line:>width$} | ", width = width),
    ));
    out.push_str(text);
    out.push('\n');

    // Caret/underline row: column is measured in characters, not bytes.
    let col_start = source[line_start..label.span.start.min(line_start + text.len())]
        .chars()
        .count();
    let line_end = line_start + text.len();
    let span_end_on_line = label.span.end.min(line_end.max(label.span.start + 1));
    let underline_len = if label.span.end > line_end && line_end > label.span.start {
        text.chars().count() - col_start
    } else {
        source[label.span.start..span_end_on_line].chars().count()
    }
    .max(1);

    let marker = if label.primary { '^' } else { '-' };
    let padding = " ".repeat(col_start);
    let marks: String = std::iter::repeat_n(marker, underline_len).collect();
    let mut row = format!("{:width$} | {padding}", "", width = width);
    out.push_str(&paint(color, BLUE, &row.clone()));
    row.clear();

    let mut underline = paint(color, &format!("{BOLD}{severity_color}"), &marks);
    if !label.message.is_empty() {
        underline.push(' ');
        underline.push_str(&paint(color, severity_color, &label.message));
    }
    out.push_str(&underline);
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Diagnostic, Label, Span};

    #[test]
    fn renders_spec_shape() {
        // SPEC §16's example: a label with a reason, a `why`, a `fix`.
        let source = "step = lr * 2\n";
        let d = Diagnostic::error("`lr` may be none here — check it before using it")
            .with_code("E0110")
            .with_label(Label::primary(Span::new(7, 9), "arithmetic needs a value"))
            .why("on at least one path to this line, `lr` is still none")
            .fix("check it first with `if lr != none { … }`");
        let out = render(&d, source, "train.gva", ColorChoice::Never).text;
        assert!(out.contains("error[E0110]: `lr` may be none here"));
        assert!(out.contains("--> train.gva:1:8"));
        assert!(out.contains("arithmetic needs a value"));
        assert!(out.contains("why: on at least one path to this line"));
        assert!(out.contains("fix: check it first"));
    }

    #[test]
    fn zero_width_span_gets_one_caret() {
        let source = "x = 1\n";
        let d = Diagnostic::error("unexpected end of file")
            .with_label(Label::primary(Span::at(6), "here"));
        let out = render(&d, source, "a.gva", ColorChoice::Never).text;
        assert!(out.contains('^'));
    }

    #[test]
    fn multibyte_columns_align() {
        let source = "héllo = wörld\n";
        let d = Diagnostic::error("demo").with_label(Label::primary(Span::new(10, 15), "here"));
        let out = render(&d, source, "a.gva", ColorChoice::Never).text;
        let source_row = out.lines().find(|l| l.contains("héllo")).unwrap();
        let underline_row = out.lines().find(|l| l.contains('^')).unwrap();
        // The caret must sit exactly under the spanned character: same column
        // offset after the gutter in both rows.
        let caret_col = underline_row.chars().position(|c| c == '^').unwrap();
        let spanned_col = source_row.chars().position(|c| c == 'ö').unwrap();
        assert_eq!(caret_col, spanned_col);
    }
}
