//! The lexer: source text → tokens.
//!
//! Follows SPEC.md §3. Notable behaviours:
//!
//! - newlines are tokens, except inside `(`/`[` where they are skipped;
//! - runs of newlines collapse into a single `Newline` token;
//! - a number followed by a unit suffix (`20ms`) or `%` forms a single literal token;
//! - interpolated text is lexed as `TextStart`/`TextMiddle`/`TextEnd` around normal tokens;
//! - every byte of the input is accounted for: unexpected characters produce a diagnostic
//!   but lexing continues.

use galva_diagnostics::{Diagnostic, Diagnostics, Label, Span};

use crate::token::{Token, TokenKind};

/// Result of lexing one file.
pub struct Lexed {
    pub tokens: Vec<Token>,
    pub diagnostics: Diagnostics,
}

/// Lex `source` into tokens. Never panics on user input.
pub fn lex(source: &str) -> Lexed {
    let mut lexer = Lexer {
        src: source,
        pos: 0,
        tokens: Vec::new(),
        diagnostics: Diagnostics::new(),
        paren_depth: 0,
        interpolation: Vec::new(),
    };
    lexer.run();
    Lexed {
        tokens: lexer.tokens,
        diagnostics: lexer.diagnostics,
    }
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    tokens: Vec<Token>,
    diagnostics: Diagnostics,
    /// Open `(`/`[` count: newlines are skipped inside them.
    paren_depth: usize,
    /// Stack of brace counters, one per open interpolation `{` inside text.
    interpolation: Vec<usize>,
}

impl Lexer<'_> {
    fn run(&mut self) {
        while self.pos < self.src.len() {
            let start = self.pos;
            let ch = self.peek_char();

            match ch {
                ' ' | '\t' | '\r' => {
                    self.pos += ch.len_utf8();
                    continue;
                }
                '\n' => {
                    self.newlines();
                    continue;
                }
                '/' if self.peek_nth(1) == '/' => {
                    self.line_comment();
                    continue;
                }
                '/' if self.peek_nth(1) == '*' => {
                    self.block_comment();
                    continue;
                }
                _ => {}
            }

            let kind = if ch == '"' {
                self.string_start()
            } else if ch.is_ascii_digit() {
                self.number()
            } else if is_ident_start(ch) {
                self.ident_or_keyword()
            } else {
                self.operator(ch)
            };

            match kind {
                Some(kind) => self.push(kind, start, self.pos),
                None => continue,
            }
        }
        self.push(TokenKind::Eof, self.src.len(), self.src.len());
    }

    // ---- low-level helpers ----

    fn rest(&self) -> &str {
        &self.src[self.pos..]
    }

    fn peek_char(&self) -> char {
        self.rest().chars().next().unwrap_or('\0')
    }

    fn peek_nth(&self, n: usize) -> char {
        self.rest().chars().nth(n).unwrap_or('\0')
    }

    fn push(&mut self, kind: TokenKind, start: usize, end: usize) {
        self.tokens.push(Token {
            kind,
            span: Span::new(start, end),
        });
    }

    fn error(&mut self, span: Span, message: impl Into<String>, code: &'static str) {
        self.diagnostics.push(
            Diagnostic::error(message)
                .with_code(code)
                .with_label(Label::primary(span, "")),
        );
    }

    // ---- whitespace and comments ----

    /// Consume a run of newlines (and surrounding spaces), emitting at most one token.
    fn newlines(&mut self) {
        let start = self.pos;
        while self.pos < self.src.len() {
            match self.peek_char() {
                '\n' | ' ' | '\t' | '\r' => {
                    self.pos += self.peek_char().len_utf8();
                }
                '/' if self.peek_nth(1) == '/' => self.line_comment(),
                _ => break,
            }
        }
        if self.paren_depth == 0
            && self
                .tokens
                .last()
                .is_none_or(|t| t.kind != TokenKind::Newline)
        {
            // Collapse the whole run to a single newline token.
            self.push(TokenKind::Newline, start, start + 1);
        }
    }

    fn line_comment(&mut self) {
        while self.pos < self.src.len() && self.peek_char() != '\n' {
            self.pos += self.peek_char().len_utf8();
        }
    }

    fn block_comment(&mut self) {
        let start = self.pos;
        self.pos += 2; // `/*`
        while self.pos < self.src.len() {
            if self.peek_char() == '*' && self.peek_nth(1) == '/' {
                self.pos += 2;
                return;
            }
            self.pos += self.peek_char().len_utf8();
        }
        self.error(
            Span::new(start, self.pos),
            "this comment is never closed",
            "E0102",
        );
    }

    // ---- identifiers and keywords ----

    fn ident_or_keyword(&mut self) -> Option<TokenKind> {
        let start = self.pos;
        while is_ident_continue(self.peek_char()) {
            self.pos += self.peek_char().len_utf8();
        }
        let word = &self.src[start..self.pos];
        Some(TokenKind::keyword(word).unwrap_or(TokenKind::Ident))
    }

    // ---- numbers ----

    fn number(&mut self) -> Option<TokenKind> {
        // Radix-prefixed integers.
        if self.peek_char() == '0' && matches!(self.peek_nth(1), 'x' | 'b' | 'o') {
            self.pos += 2;
            while self.peek_char().is_ascii_hexdigit() || self.peek_char() == '_' {
                self.pos += 1;
            }
            return Some(TokenKind::Int);
        }

        while self.peek_char().is_ascii_digit() || self.peek_char() == '_' {
            self.pos += 1;
        }

        let mut float = false;
        // Fractional part, unless this is a `..` range or a member access.
        if self.peek_char() == '.' && self.peek_nth(1).is_ascii_digit() {
            float = true;
            self.pos += 1;
            while self.peek_char().is_ascii_digit() || self.peek_char() == '_' {
                self.pos += 1;
            }
        }

        // Exponent: `e`/`E` followed by digits, or a sign and digits.
        if matches!(self.peek_char(), 'e' | 'E') {
            let next = self.peek_nth(1);
            let exponent = next.is_ascii_digit()
                || ((next == '+' || next == '-') && self.peek_nth(2).is_ascii_digit());
            if exponent {
                float = true;
                self.pos += 1;
                if matches!(self.peek_char(), '+' | '-') {
                    self.pos += 1;
                }
                while self.peek_char().is_ascii_digit() {
                    self.pos += 1;
                }
            }
        }

        // Percentage: `%` directly after the digits.
        if self.peek_char() == '%' {
            self.pos += 1;
            return Some(TokenKind::Percent);
        }

        // Unit suffix: letters directly after the digits.
        if self.peek_char().is_ascii_alphabetic() {
            while self.peek_char().is_ascii_alphabetic() {
                self.pos += 1;
            }
            return Some(TokenKind::UnitNumber);
        }

        Some(if float {
            TokenKind::Float
        } else {
            TokenKind::Int
        })
    }

    // ---- text ----

    /// Scan the opening of a text literal starting at `"`.
    /// Produces `Text` for plain text or `TextStart` up to the first interpolation `{`.
    fn string_start(&mut self) -> Option<TokenKind> {
        let start = self.pos;
        self.pos += 1; // opening quote
        self.scan_string_body(start, true)
    }

    /// Scan string contents after a `"` or after a `}` ending an interpolation.
    /// `opening` distinguishes the first segment (full token kinds) — the returned kind
    /// depends on how the scan ends.
    fn scan_string_body(&mut self, token_start: usize, opening: bool) -> Option<TokenKind> {
        loop {
            if self.pos >= self.src.len() || self.peek_char() == '\n' {
                self.error(
                    Span::new(token_start, self.pos),
                    "this text is never closed",
                    "E0101",
                );
                return Some(if opening {
                    TokenKind::Text
                } else {
                    TokenKind::TextEnd
                });
            }
            match self.peek_char() {
                '"' => {
                    self.pos += 1;
                    return Some(if opening {
                        TokenKind::Text
                    } else {
                        TokenKind::TextEnd
                    });
                }
                '\\' => {
                    self.pos += 1;
                    if self.pos < self.src.len() {
                        self.pos += self.peek_char().len_utf8();
                    }
                }
                '{' => {
                    self.pos += 1;
                    self.interpolation.push(0);
                    return Some(if opening {
                        TokenKind::TextStart
                    } else {
                        TokenKind::TextMiddle
                    });
                }
                _ => {
                    self.pos += self.peek_char().len_utf8();
                }
            }
        }
    }

    // ---- operators and punctuation ----

    fn operator(&mut self, ch: char) -> Option<TokenKind> {
        let start = self.pos;
        let two = |this: &Lexer| this.peek_nth(1);
        let three = |this: &Lexer| this.peek_nth(2);

        macro_rules! take {
            ($kind:expr, $len:expr) => {{
                self.pos += $len;
                Some($kind)
            }};
        }

        match ch {
            '(' => {
                self.paren_depth += 1;
                take!(TokenKind::LParen, 1)
            }
            ')' => {
                self.paren_depth = self.paren_depth.saturating_sub(1);
                take!(TokenKind::RParen, 1)
            }
            '[' => {
                self.paren_depth += 1;
                take!(TokenKind::LBracket, 1)
            }
            ']' => {
                self.paren_depth = self.paren_depth.saturating_sub(1);
                take!(TokenKind::RBracket, 1)
            }
            '{' => {
                if let Some(depth) = self.interpolation.last_mut() {
                    *depth += 1;
                }
                take!(TokenKind::LBrace, 1)
            }
            '}' => {
                // Inside interpolation with no open braces, this `}` resumes the text.
                if let Some(depth) = self.interpolation.last_mut() {
                    if *depth == 0 {
                        self.interpolation.pop();
                        self.pos += 1;
                        return self.scan_string_body(start, false);
                    }
                    *depth -= 1;
                }
                take!(TokenKind::RBrace, 1)
            }
            ',' => take!(TokenKind::Comma, 1),
            ':' => take!(TokenKind::Colon, 1),
            '.' => {
                if two(self) == '.' {
                    if three(self) == '=' {
                        take!(TokenKind::DotDotEq, 3)
                    } else {
                        take!(TokenKind::DotDot, 2)
                    }
                } else {
                    take!(TokenKind::Dot, 1)
                }
            }
            '=' => match two(self) {
                '=' => take!(TokenKind::EqEq, 2),
                '>' => take!(TokenKind::FatArrow, 2),
                _ => take!(TokenKind::Assign, 1),
            },
            '+' => {
                if two(self) == '=' {
                    take!(TokenKind::PlusEq, 2)
                } else {
                    take!(TokenKind::Plus, 1)
                }
            }
            '-' => match two(self) {
                '=' => take!(TokenKind::MinusEq, 2),
                '>' => take!(TokenKind::PipeOp, 2),
                _ => take!(TokenKind::Minus, 1),
            },
            '*' => match two(self) {
                '*' => take!(TokenKind::StarStar, 2),
                '=' => take!(TokenKind::StarEq, 2),
                _ => take!(TokenKind::Star, 1),
            },
            '/' => {
                if two(self) == '=' {
                    take!(TokenKind::SlashEq, 2)
                } else {
                    take!(TokenKind::Slash, 1)
                }
            }
            '%' => take!(TokenKind::PercentOp, 1),
            '!' => {
                if two(self) == '=' {
                    take!(TokenKind::NotEq, 2)
                } else {
                    self.error(
                        Span::new(start, start + 1),
                        "unexpected `!` — in Galva, write `not` instead",
                        "E0103",
                    );
                    self.pos += 1;
                    None
                }
            }
            '<' => {
                if two(self) == '=' {
                    take!(TokenKind::LtEq, 2)
                } else {
                    take!(TokenKind::Lt, 1)
                }
            }
            '>' => {
                if two(self) == '=' {
                    take!(TokenKind::GtEq, 2)
                } else {
                    take!(TokenKind::Gt, 1)
                }
            }
            '?' => {
                if two(self) == '?' {
                    take!(TokenKind::QuestionQuestion, 2)
                } else {
                    take!(TokenKind::Question, 1)
                }
            }
            '@' => take!(TokenKind::At, 1),
            ';' => take!(TokenKind::Semi, 1),
            '&' => {
                self.error(
                    Span::new(start, start + 1),
                    "unexpected `&` — in Galva, write `and` instead",
                    "E0103",
                );
                self.pos += 1;
                None
            }
            '|' => {
                self.error(
                    Span::new(start, start + 1),
                    "unexpected `|` — in Galva, write `or` instead",
                    "E0103",
                );
                self.pos += 1;
                None
            }
            _ => {
                self.error(
                    Span::new(start, start + ch.len_utf8()),
                    format!("unexpected character `{ch}`"),
                    "E0100",
                );
                self.pos += ch.len_utf8();
                None
            }
        }
    }
}

fn is_ident_start(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_'
}

fn is_ident_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(source: &str) -> Vec<TokenKind> {
        lex(source).tokens.iter().map(|t| t.kind).collect()
    }

    #[test]
    fn simple_assignment() {
        assert_eq!(
            kinds("x = 5\n"),
            vec![
                TokenKind::Ident,
                TokenKind::Assign,
                TokenKind::Int,
                TokenKind::Newline,
                TokenKind::Eof
            ]
        );
    }

    #[test]
    fn numbers() {
        assert_eq!(kinds("42")[0], TokenKind::Int);
        assert_eq!(kinds("3.14")[0], TokenKind::Float);
        assert_eq!(kinds("1e-5")[0], TokenKind::Float);
        assert_eq!(kinds("0xff")[0], TokenKind::Int);
        assert_eq!(kinds("20ms")[0], TokenKind::UnitNumber);
        assert_eq!(kinds("-65mV")[1], TokenKind::UnitNumber);
        assert_eq!(kinds("10%")[0], TokenKind::Percent);
    }

    #[test]
    fn range_is_not_float() {
        assert_eq!(
            kinds("1..10"),
            vec![
                TokenKind::Int,
                TokenKind::DotDot,
                TokenKind::Int,
                TokenKind::Eof
            ]
        );
    }

    #[test]
    fn newlines_collapse_and_vanish_in_parens() {
        let ks = kinds("a\n\n\nb");
        assert_eq!(ks.iter().filter(|k| **k == TokenKind::Newline).count(), 1);
        let ks = kinds("f(1,\n2)");
        assert_eq!(ks.iter().filter(|k| **k == TokenKind::Newline).count(), 0);
    }

    #[test]
    fn interpolated_text() {
        let ks = kinds("\"loss {loss} done\"");
        assert_eq!(ks[0], TokenKind::TextStart);
        assert_eq!(ks[1], TokenKind::Ident);
        assert_eq!(ks[2], TokenKind::TextEnd);
    }

    #[test]
    fn interpolation_with_braces_inside() {
        // `{ a: 1 }` inside the interpolation must not end it early.
        let ks = kinds("\"x {f({ a: 1 })} end\"");
        assert_eq!(ks[0], TokenKind::TextStart);
        assert!(ks.contains(&TokenKind::LBrace));
        assert!(ks.contains(&TokenKind::RBrace));
        assert_eq!(ks[ks.len() - 2], TokenKind::TextEnd);
    }

    #[test]
    fn pipe_and_arrow() {
        assert_eq!(kinds("->")[0], TokenKind::PipeOp);
        assert_eq!(kinds("=>")[0], TokenKind::FatArrow);
        assert_eq!(kinds("-5")[0], TokenKind::Minus);
    }

    #[test]
    fn comments_are_skipped() {
        let ks = kinds("a // note\nb");
        assert_eq!(
            ks,
            vec![
                TokenKind::Ident,
                TokenKind::Newline,
                TokenKind::Ident,
                TokenKind::Eof
            ]
        );
        assert!(lex("/* open").diagnostics.has_errors());
    }

    #[test]
    fn bang_and_friends_get_friendly_errors() {
        assert!(lex("!x").diagnostics.has_errors());
        assert!(lex("a && b").diagnostics.has_errors());
    }
}
