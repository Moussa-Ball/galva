//! Token kinds produced by the lexer.

use galva_diagnostics::Span;

/// One lexical token. The text is not stored; slice the source with the span.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl Token {
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        &source[self.span.start..self.span.end]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    // ---- literals ----
    /// `42`, `1_000`, `0xff`, `0b101`
    Int,
    /// `3.14`, `1e-5`
    Float,
    /// Number with a unit suffix: `20ms`, `10MOhm`, `-` never included.
    UnitNumber,
    /// `10%`
    Percent,
    /// `"hello"` — no interpolation inside.
    Text,
    /// Opening of an interpolated text: `"part {` (span includes quote and brace).
    TextStart,
    /// Middle of an interpolated text: `} part {`.
    TextMiddle,
    /// End of an interpolated text: `} part"`.
    TextEnd,

    // ---- identifiers and keywords ----
    Ident,
    KwFn,
    KwLayer,
    KwModel,
    KwNeuron,
    KwAgent,
    KwKernel,
    KwUse,
    KwExport,
    KwConst,
    KwIf,
    KwElse,
    KwFor,
    KwIn,
    KwWhile,
    KwRepeat,
    KwAs,
    KwBreak,
    KwContinue,
    KwReturn,
    KwRun,
    KwEvery,
    KwWhen,
    KwEach,
    KwParallel,
    KwAnd,
    KwOr,
    KwNot,
    KwTrue,
    KwFalse,
    KwNone,

    // ---- punctuation and operators ----
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Dot,
    DotDot,
    DotDotEq,
    Assign,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    EqEq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    PercentOp,
    /// `->` — data flow in expressions, return type after parameter lists.
    PipeOp,
    /// `=>` — lambdas.
    FatArrow,
    Question,
    QuestionQuestion,
    At,
    Semi,

    // ---- layout and end ----
    Newline,
    Eof,
}

impl TokenKind {
    /// Whether this token is a keyword.
    pub fn is_keyword(self) -> bool {
        use TokenKind::*;
        matches!(
            self,
            KwFn | KwLayer
                | KwModel
                | KwNeuron
                | KwAgent
                | KwKernel
                | KwUse
                | KwExport
                | KwConst
                | KwIf
                | KwElse
                | KwFor
                | KwIn
                | KwWhile
                | KwRepeat
                | KwAs
                | KwEvery
                | KwWhen
                | KwEach
                | KwParallel
                | KwRun
                | KwReturn
                | KwBreak
                | KwContinue
                | KwAnd
                | KwOr
                | KwNot
                | KwTrue
                | KwFalse
                | KwNone
        )
    }

    pub fn describe(self) -> &'static str {
        match self {
            TokenKind::Int => "a number",
            TokenKind::Float => "a number",
            TokenKind::UnitNumber => "a number with a unit",
            TokenKind::Percent => "a percentage",
            TokenKind::Text | TokenKind::TextStart => "text",
            TokenKind::TextMiddle | TokenKind::TextEnd => "interpolated text",
            TokenKind::Ident => "a name",
            TokenKind::KwFn => "`fn`",
            TokenKind::KwLayer => "`layer`",
            TokenKind::KwModel => "`model`",
            TokenKind::KwNeuron => "`neuron`",
            TokenKind::KwAgent => "`agent`",
            TokenKind::KwKernel => "`kernel`",
            TokenKind::KwUse => "`use`",
            TokenKind::KwExport => "`export`",
            TokenKind::KwConst => "`const`",
            TokenKind::KwIf => "`if`",
            TokenKind::KwElse => "`else`",
            TokenKind::KwFor => "`for`",
            TokenKind::KwWhile => "`while`",
            TokenKind::KwRepeat => "`repeat`",
            TokenKind::KwIn => "`in`",
            TokenKind::KwAs => "`as`",
            TokenKind::KwBreak => "`break`",
            TokenKind::KwContinue => "`continue`",
            TokenKind::KwReturn => "`return`",
            TokenKind::KwRun => "`run`",
            TokenKind::KwEvery => "`every`",
            TokenKind::KwWhen => "`when`",
            TokenKind::KwEach => "`each`",
            TokenKind::KwParallel => "`parallel`",
            TokenKind::KwAnd => "`and`",
            TokenKind::KwOr => "`or`",
            TokenKind::KwNot => "`not`",
            TokenKind::KwTrue => "`true`",
            TokenKind::KwFalse => "`false`",
            TokenKind::KwNone => "`none`",
            TokenKind::LParen => "`(`",
            TokenKind::RParen => "`)`",
            TokenKind::LBracket => "`[`",
            TokenKind::RBracket => "`]`",
            TokenKind::LBrace => "`{`",
            TokenKind::RBrace => "`}`",
            TokenKind::Comma => "`,`",
            TokenKind::Colon => "`:`",
            TokenKind::Dot => "`.`",
            TokenKind::DotDot => "`..`",
            TokenKind::DotDotEq => "`..=`",
            TokenKind::Assign => "`=`",
            TokenKind::PlusEq => "`+=`",
            TokenKind::MinusEq => "`-=`",
            TokenKind::StarEq => "`*=`",
            TokenKind::SlashEq => "`/=`",
            TokenKind::EqEq => "`==`",
            TokenKind::NotEq => "`!=`",
            TokenKind::Lt => "`<`",
            TokenKind::LtEq => "`<=`",
            TokenKind::Gt => "`>`",
            TokenKind::GtEq => "`>=`",
            TokenKind::Plus => "`+`",
            TokenKind::Minus => "`-`",
            TokenKind::Star => "`*`",
            TokenKind::StarStar => "`**`",
            TokenKind::Slash => "`/`",
            TokenKind::PercentOp => "`%`",
            TokenKind::PipeOp => "`->`",
            TokenKind::FatArrow => "`=>`",
            TokenKind::Question => "`?`",
            TokenKind::QuestionQuestion => "`??`",
            TokenKind::At => "`@`",
            TokenKind::Semi => "`;`",
            TokenKind::Newline => "a new line",
            TokenKind::Eof => "the end of the file",
        }
    }

    /// Keyword for this exact word, if any.
    pub fn keyword(word: &str) -> Option<TokenKind> {
        Some(match word {
            "fn" => TokenKind::KwFn,
            "layer" => TokenKind::KwLayer,
            "model" => TokenKind::KwModel,
            "neuron" => TokenKind::KwNeuron,
            "agent" => TokenKind::KwAgent,
            "kernel" => TokenKind::KwKernel,
            "use" => TokenKind::KwUse,
            "export" => TokenKind::KwExport,
            "const" => TokenKind::KwConst,
            "if" => TokenKind::KwIf,
            "else" => TokenKind::KwElse,
            "for" => TokenKind::KwFor,
            "in" => TokenKind::KwIn,
            "while" => TokenKind::KwWhile,
            "repeat" => TokenKind::KwRepeat,
            "as" => TokenKind::KwAs,
            "break" => TokenKind::KwBreak,
            "continue" => TokenKind::KwContinue,
            "return" => TokenKind::KwReturn,
            "run" => TokenKind::KwRun,
            "every" => TokenKind::KwEvery,
            "when" => TokenKind::KwWhen,
            "each" => TokenKind::KwEach,
            "parallel" => TokenKind::KwParallel,
            "and" => TokenKind::KwAnd,
            "or" => TokenKind::KwOr,
            "not" => TokenKind::KwNot,
            "true" => TokenKind::KwTrue,
            "false" => TokenKind::KwFalse,
            "none" => TokenKind::KwNone,
            _ => return None,
        })
    }
}
