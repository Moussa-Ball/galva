//! The Galva formatter, v1.
//!
//! Line-based normalization driven by lexer tokens, so braces inside strings and
//! comments never confuse the indentation logic:
//! - consistent two-space indentation by nesting depth
//! - trailing whitespace removed, blank runs collapsed to one empty line
//! - exactly one newline at the end of the file
//!
//! v1 deliberately does not rewrite expressions — it normalizes layout only.

use galva_syntax::lexer::lex;
use galva_syntax::token::TokenKind;

/// Format Galva source. Returns the input unchanged when the file has lexer
/// errors — a formatter must never mangle code it cannot understand.
pub fn format(source: &str) -> String {
    let lexed = lex(source);
    if lexed.diagnostics.has_errors() {
        return source.to_string();
    }

    // Depth at which each token sits (closers dedent before themselves, openers
    // indent after themselves), plus the running depth after each token — used for
    // comment-only lines, which carry no tokens of their own.
    let mut depths: Vec<(usize, usize)> = Vec::new(); // (byte offset, token depth)
    let mut after: Vec<(usize, usize)> = Vec::new(); // (byte offset, depth after token)
    let mut depth = 0usize;
    for token in &lexed.tokens {
        match token.kind {
            TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => {
                depth = depth.saturating_sub(1);
                depths.push((token.span.start, depth));
                after.push((token.span.start, depth));
            }
            TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => {
                depths.push((token.span.start, depth));
                depth += 1;
                after.push((token.span.start, depth));
            }
            TokenKind::Newline | TokenKind::Eof => {}
            _ => {
                depths.push((token.span.start, depth));
                after.push((token.span.start, depth));
            }
        }
    }

    let indent_of = |offset: usize| -> usize {
        depths
            .iter()
            .filter(|(at, _)| *at == offset)
            .map(|(_, d)| *d)
            .next()
            .unwrap_or(0)
    };
    // Depth of the surrounding context at a byte position: the running depth just
    // after the last token that starts before it.
    let depth_at = |offset: usize| -> usize {
        after
            .iter()
            .rev()
            .find(|(at, _)| *at < offset)
            .map(|(_, d)| *d)
            .unwrap_or(0)
    };

    let mut out = String::with_capacity(source.len());
    let mut blank_run = 0usize;
    let lines = source.split('\n');
    let mut offset = 0usize;

    for line in lines {
        let line_start = offset;
        offset += line.len() + 1;
        let trimmed = line.trim_end();
        let content = trimmed.trim_start();

        if content.is_empty() {
            blank_run += 1;
            continue;
        }

        // The indentation of the first token that starts on this line. Comment-only
        // lines carry no tokens: they inherit the surrounding depth.
        let first_token_depth = lexed
            .tokens
            .iter()
            .filter(|t| t.kind != TokenKind::Newline)
            .map(|t| t.span.start)
            .find(|start| *start >= line_start && *start < line_start + line.len() + 1)
            .map(indent_of);
        let current_depth = first_token_depth.unwrap_or_else(|| depth_at(line_start));

        // Collapse blank runs to a single empty line, never at the top of the file.
        if blank_run > 0 && !out.is_empty() {
            out.push('\n');
        }
        blank_run = 0;

        for _ in 0..current_depth {
            out.push_str("  ");
        }
        out.push_str(content);
        out.push('\n');
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indents_blocks() {
        let source = "if x {\nprint(x)\n}\n";
        assert_eq!(format(source), "if x {\n  print(x)\n}\n");
    }

    #[test]
    fn nested_and_objects() {
        let source = "config = {\n  dim: 2880,\n    heads: 64,\n}\n";
        assert_eq!(
            format(source),
            "config = {\n  dim: 2880,\n  heads: 64,\n}\n"
        );
    }

    #[test]
    fn braces_in_strings_do_not_confuse() {
        let source = "print(\"}\")\nif x {\nprint(1)\n}\n";
        assert_eq!(format(source), "print(\"}\")\nif x {\n  print(1)\n}\n");
    }

    #[test]
    fn collapses_blank_lines() {
        let source = "a = 1\n\n\n\nb = 2\n";
        assert_eq!(format(source), "a = 1\n\nb = 2\n");
    }

    #[test]
    fn strips_trailing_whitespace() {
        let source = "a = 1   \n";
        assert_eq!(format(source), "a = 1\n");
    }

    #[test]
    fn comments_follow_depth() {
        let source = "if x {\n// a note\nprint(1)\n}\n";
        assert_eq!(format(source), "if x {\n  // a note\n  print(1)\n}\n");
    }

    #[test]
    fn continuation_lines_indent_deeper() {
        let source = "q, k, v = split(\nq: 1,\n)\n";
        assert_eq!(format(source), "q, k, v = split(\n  q: 1,\n)\n");
    }

    #[test]
    fn idempotent_on_examples() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "gva") {
                let source = std::fs::read_to_string(&path).unwrap();
                let once = format(&source);
                assert_eq!(once, format(&once), "fmt is not idempotent on {path:?}");
            }
        }
    }
}
