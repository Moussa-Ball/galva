//! The parser: tokens → abstract syntax tree.
//!
//! Hand-written recursive descent with precedence climbing. The parser never fails
//! outright: every problem becomes a diagnostic, the parser synchronises on the next
//! statement boundary and keeps going, so users see several errors per run.

use galva_diagnostics::{Diagnostic, Diagnostics, Label, Span};

use crate::ast::*;
use crate::token::{Token, TokenKind};

/// Result of parsing one file: whatever tree could be built, plus all diagnostics.
pub struct Parsed {
    pub program: Program,
    pub diagnostics: Diagnostics,
}

/// Parse lexed tokens into a [`Program`].
pub fn parse_tokens(tokens: Vec<Token>, source: &str) -> Parsed {
    let mut parser = Parser {
        tokens,
        pos: 0,
        source,
        diagnostics: Diagnostics::new(),
        in_condition: 0,
    };
    let program = parser.program();
    Parsed {
        program,
        diagnostics: parser.diagnostics,
    }
}

/// Convenience: lex and parse in one call.
pub fn parse_str(source: &str) -> Parsed {
    let lexed = crate::lexer::lex(source);
    let mut parsed = parse_tokens(lexed.tokens, source);
    // Lexer diagnostics come first, in source order.
    let mut all = lexed.diagnostics;
    all.items.extend(parsed.diagnostics.items);
    all.items
        .sort_by_key(|d| d.labels.first().map_or(usize::MAX, |l| l.span.start));
    parsed.diagnostics = all;
    parsed
}

struct Parser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    source: &'a str,
    diagnostics: Diagnostics,
    /// Non-zero while parsing a condition (`if`, `while`, `for`, …): a `{` there
    /// opens the statement body, never a trailing block or object literal.
    in_condition: u32,
}

impl Parser<'_> {
    // ---- cursor helpers ----

    fn cur(&self) -> TokenKind {
        self.tokens[self.pos.min(self.tokens.len() - 1)].kind
    }

    fn cur_span(&self) -> Span {
        self.tokens[self.pos.min(self.tokens.len() - 1)].span
    }

    fn nth(&self, n: usize) -> TokenKind {
        self.tokens[(self.pos + n).min(self.tokens.len() - 1)].kind
    }

    fn at(&self, kind: TokenKind) -> bool {
        self.cur() == kind
    }

    fn advance(&mut self) -> Token {
        let token = self.tokens[self.pos.min(self.tokens.len() - 1)].clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        token
    }

    fn eat(&mut self, kind: TokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn skip_newlines(&mut self) {
        while self.at(TokenKind::Newline) {
            self.advance();
        }
    }

    /// Whether the next non-newline token is `kind` (used for line continuations).
    fn continued_with(&self, kind: TokenKind) -> bool {
        let mut n = 0;
        while self.nth(n) == TokenKind::Newline {
            n += 1;
        }
        self.nth(n) == kind && n > 0
    }

    fn error(&mut self, span: Span, message: impl Into<String>) {
        self.diagnostics.push(
            Diagnostic::error(message)
                .with_code("E0010")
                .with_label(Label::primary(span, "")),
        );
    }

    fn expected(&mut self, what: &str) {
        let found = self.cur().describe();
        let span = self.cur_span();
        self.diagnostics.push(
            Diagnostic::error(format!("expected {what}, but found {found}"))
                .with_code("E0011")
                .with_label(Label::primary(span, "here")),
        );
    }

    fn expect(&mut self, kind: TokenKind, what: &str) -> bool {
        if self.eat(kind) {
            true
        } else {
            self.expected(what);
            false
        }
    }

    /// After a statement: a newline, the end of the file, or a closing brace.
    fn end_of_statement(&mut self) {
        match self.cur() {
            TokenKind::Newline | TokenKind::Eof | TokenKind::RBrace => {}
            TokenKind::Semi => {
                let span = self.cur_span();
                self.diagnostics.push(
                    Diagnostic::error("semicolons are not needed in Galva — remove the `;`")
                        .with_code("E0012")
                        .with_label(Label::primary(span, "not needed")),
                );
                self.advance();
            }
            _ => {
                self.expected("a new line");
                self.recover();
            }
        }
    }

    /// Skip tokens to the next statement boundary after an error.
    fn recover(&mut self) {
        loop {
            match self.cur() {
                TokenKind::Eof | TokenKind::RBrace => return,
                TokenKind::Newline => {
                    self.advance();
                    return;
                }
                _ => {
                    self.advance();
                }
            }
        }
    }

    // ---- program and statements ----

    fn program(&mut self) -> Program {
        let start = self.cur_span().start;
        let mut stmts = Vec::new();
        loop {
            self.skip_newlines();
            if self.at(TokenKind::Eof) {
                break;
            }
            let before = self.pos;
            if let Some(stmt) = self.statement() {
                stmts.push(stmt);
            } else {
                self.recover();
            }
            self.end_of_statement();
            if self.pos == before {
                // No progress: never loop forever on malformed input.
                self.advance();
            }
        }
        let end = self.cur_span().end;
        Program {
            stmts,
            span: Span::new(start, end),
        }
    }

    fn statement(&mut self) -> Option<Stmt> {
        let attrs = self.attrs();
        let exported = self.eat(TokenKind::KwExport);

        match self.cur() {
            TokenKind::KwUse => Some(self.use_stmt()),
            TokenKind::KwFn | TokenKind::KwKernel => {
                Some(self.fn_decl(attrs, exported, self.cur() == TokenKind::KwKernel))
            }
            TokenKind::KwLayer | TokenKind::KwModel | TokenKind::KwNeuron | TokenKind::KwAgent
                if self.nth(1) == TokenKind::Ident =>
            {
                Some(self.layer_decl(attrs, exported))
            }
            TokenKind::KwConst => Some(self.const_decl()),
            TokenKind::KwIf => Some(self.if_stmt()),
            TokenKind::KwFor => Some(self.for_stmt()),
            TokenKind::KwWhile => Some(self.while_stmt()),
            TokenKind::KwEvery => Some(self.every_stmt()),
            TokenKind::KwWhen => Some(self.when_stmt()),
            TokenKind::KwEach => Some(self.each_stmt()),
            TokenKind::KwParallel => Some(self.parallel_stmt()),
            TokenKind::KwRun => Some(self.run_def()),
            TokenKind::KwReturn => Some(self.return_stmt()),
            TokenKind::KwBreak => {
                let span = self.advance().span;
                Some(Stmt {
                    kind: StmtKind::Break,
                    span,
                })
            }
            TokenKind::KwContinue => {
                let span = self.advance().span;
                Some(Stmt {
                    kind: StmtKind::Continue,
                    span,
                })
            }
            TokenKind::Ident
                if matches!(self.nth(1), TokenKind::Ident)
                    && matches!(self.nth(2), TokenKind::Colon)
                    && matches!(self.tokens[self.pos].text(self.source), "sense" | "act") =>
            {
                Some(self.interface_decl())
            }
            _ => {
                if exported || !attrs.is_empty() {
                    self.error(
                        self.cur_span(),
                        "`export` and annotations only apply to declarations",
                    );
                }
                self.expr_statement()
            }
        }
    }

    fn attrs(&mut self) -> Vec<Attr> {
        let mut attrs = Vec::new();
        while self.at(TokenKind::At) {
            let start = self.advance().span;
            if self.cur() != TokenKind::Ident {
                self.expected("a name after `@`");
                break;
            }
            let name = self.ident();
            let mut args = Vec::new();
            let mut end = name.span.end;
            if self.at(TokenKind::LParen) {
                self.advance();
                let (parsed, close) = self.args();
                args = parsed;
                end = close.end;
            }
            attrs.push(Attr {
                name,
                args,
                span: Span::new(start.start, end),
            });
        }
        attrs
    }

    fn ident(&mut self) -> Ident {
        let token = self.advance();
        Ident::new(token.text(self.source), token.span)
    }

    /// Whether the cursor is any word — an identifier or a keyword. Keywords can
    /// label arguments (`in:`, `method:`) because nothing else fits that position.
    fn word(&self) -> bool {
        matches!(self.cur(), TokenKind::Ident) || self.cur().is_keyword()
    }

    /// `repeat n { … }` / `repeat n as i { … }` — a loop as a statement, or the
    /// chain-of-layers constructor in member position (the checker decides).
    fn repeat_expr(&mut self) -> Expr {
        let start = self.advance().span; // `repeat`
        let count = self.expr();
        let var = if self.eat(TokenKind::KwAs) {
            Some(self.ident())
        } else {
            None
        };
        let body = self.block();
        let span = start.merge(body.span);
        Expr::new(
            ExprKind::Repeat {
                count: Box::new(count),
                var,
                body,
            },
            span,
        )
    }

    fn use_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `use`
        let path = if self.at(TokenKind::Text) {
            let token = self.advance();
            UsePath::File(unescape(strip_quotes(token.text(self.source))), token.span)
        } else {
            let mut parts = Vec::new();
            while self.at(TokenKind::Ident) {
                parts.push(self.ident());
                if !self.eat(TokenKind::Dot) {
                    break;
                }
            }
            if parts.is_empty() {
                self.expected("a module path after `use`");
            }
            UsePath::Module(parts)
        };
        let end = match &path {
            UsePath::File(_, span) => span.end,
            UsePath::Module(parts) => parts.last().map_or(start.end, |p| p.span.end),
        };
        Stmt {
            kind: StmtKind::Use(path),
            span: Span::new(start.start, end),
        }
    }

    fn const_decl(&mut self) -> Stmt {
        let start = self.advance().span; // `const`
        let name = self.ident();
        let ty = if self.eat(TokenKind::Colon) {
            Some(self.type_expr())
        } else {
            None
        };
        self.expect(TokenKind::Assign, "`=` in a constant");
        let value = self.expr();
        let end = value.span.end;
        Stmt {
            kind: StmtKind::Const { name, ty, value },
            span: Span::new(start.start, end),
        }
    }

    fn fn_decl(&mut self, attrs: Vec<Attr>, exported: bool, kernel: bool) -> Stmt {
        let start = self.advance().span; // `fn` or `kernel`
        let name = self.ident();
        let params = self.params();
        let ret = if self.eat(TokenKind::PipeOp) {
            Some(self.type_expr())
        } else {
            None
        };
        let body = if !kernel && self.eat(TokenKind::Assign) {
            FnBody::Expr(Box::new(self.expr()))
        } else {
            FnBody::Block(self.block())
        };
        let end = match &body {
            FnBody::Block(block) => block.span.end,
            FnBody::Expr(expr) => expr.span.end,
        };
        let decl = FnDecl {
            name,
            params,
            ret,
            body,
            attrs,
            exported,
            span: Span::new(start.start, end),
        };
        Stmt {
            kind: if kernel {
                StmtKind::Kernel(decl)
            } else {
                StmtKind::Fn(decl)
            },
            span: Span::new(start.start, end),
        }
    }

    fn layer_decl(&mut self, attrs: Vec<Attr>, exported: bool) -> Stmt {
        let start = self.advance().span;
        let kind_token = self.tokens[self.pos - 1].kind;
        let name = self.ident();
        // Parameters are optional for layers without any.
        let params = if self.at(TokenKind::LParen) {
            self.params()
        } else {
            Vec::new()
        };
        let body = self.block();
        let end = body.span.end;
        let decl = LayerDecl {
            name,
            params,
            body,
            attrs,
            exported,
            span: Span::new(start.start, end),
        };
        let kind = match kind_token {
            TokenKind::KwModel => StmtKind::Model(decl),
            TokenKind::KwNeuron => StmtKind::Neuron(decl),
            TokenKind::KwAgent => StmtKind::Agent(decl),
            _ => StmtKind::Layer(decl),
        };
        Stmt {
            kind,
            span: Span::new(start.start, end),
        }
    }

    fn params(&mut self) -> Vec<Param> {
        self.expect(TokenKind::LParen, "`(` before the parameters");
        let mut params = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            let before = self.pos;
            if self.cur() != TokenKind::Ident {
                self.expected("a parameter name");
                self.recover_delimited();
                if self.pos == before {
                    // Recovery stopped at a delimiter that is not ours — continuing
                    // would spin forever without consuming anything.
                    break;
                }
                continue;
            }
            let name = self.ident();
            let ty = if self.eat(TokenKind::Colon) {
                Some(self.type_expr())
            } else {
                None
            };
            let default = if self.eat(TokenKind::Assign) {
                Some(self.expr())
            } else {
                None
            };
            let end = default
                .as_ref()
                .map_or_else(|| name.span.end, |e| e.span.end);
            params.push(Param {
                span: Span::new(name.span.start, end),
                name,
                ty,
                default,
            });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen, "`)` after the parameters");
        params
    }

    /// Inside a delimited construct, skip to a comma or the closing delimiter.
    fn recover_delimited(&mut self) {
        loop {
            match self.cur() {
                TokenKind::Eof
                | TokenKind::Comma
                | TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::RBrace => return,
                _ => {
                    self.advance();
                }
            }
        }
    }

    fn block(&mut self) -> Block {
        let start = self.cur_span();
        if !self.expect(TokenKind::LBrace, "`{`") {
            return Block {
                stmts: Vec::new(),
                span: Span::at(start.start),
            };
        }
        let mut stmts = Vec::new();
        loop {
            self.skip_newlines();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            let before = self.pos;
            if let Some(stmt) = self.statement() {
                stmts.push(stmt);
            } else {
                self.recover();
            }
            self.end_of_statement();
            if self.pos == before {
                self.advance();
            }
        }
        let end = self.cur_span();
        self.eat(TokenKind::RBrace);
        Block {
            stmts,
            span: Span::new(start.start, end.end),
        }
    }

    /// A condition: braces are not expressions here, so the `{` that follows is
    /// unambiguously the start of the body, never a trailing block or object literal.
    fn cond(&mut self) -> Expr {
        self.in_condition += 1;
        let expr = self.expr();
        self.in_condition -= 1;
        expr
    }

    fn if_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `if`
        let mut branches = Vec::new();
        let cond = self.cond();
        let body = self.block();
        branches.push((cond, body));
        let mut else_body = None;
        loop {
            // `else` may sit on the next line.
            if self.at(TokenKind::Newline) && !self.continued_with(TokenKind::KwElse) {
                break;
            }
            self.skip_newlines();
            if !self.at(TokenKind::KwElse) {
                break;
            }
            self.advance();
            if self.at(TokenKind::KwIf) {
                self.advance();
                let cond = self.cond();
                let body = self.block();
                branches.push((cond, body));
            } else {
                else_body = Some(self.block());
                break;
            }
        }
        let end = else_body
            .as_ref()
            .or(branches.last().map(|(_, b)| b))
            .map_or(start.end, |b| b.span.end);
        Stmt {
            kind: StmtKind::If {
                branches,
                else_body,
            },
            span: Span::new(start.start, end),
        }
    }

    fn for_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `for`
        let mut vars = Vec::new();
        while self.at(TokenKind::Ident) {
            vars.push(self.ident());
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        if vars.is_empty() {
            self.expected("a name after `for`");
        }
        self.expect(TokenKind::KwIn, "`in` — write `for item in collection`");
        let iter = self.cond();
        let body = self.block();
        let end = body.span.end;
        Stmt {
            kind: StmtKind::For { vars, iter, body },
            span: Span::new(start.start, end),
        }
    }

    fn while_stmt(&mut self) -> Stmt {
        let start = self.advance().span;
        let cond = self.cond();
        let body = self.block();
        let end = body.span.end;
        Stmt {
            kind: StmtKind::While { cond, body },
            span: Span::new(start.start, end),
        }
    }

    fn every_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `every`
        let period = self.cond();
        // `every 100 steps` — the word `steps` is optional context.
        let steps = if self.cur() == TokenKind::Ident
            && self.tokens[self.pos].text(self.source) == "steps"
        {
            self.advance();
            true
        } else {
            false
        };
        let body = self.block();
        let end = body.span.end;
        Stmt {
            kind: StmtKind::Every {
                period,
                steps,
                body,
            },
            span: Span::new(start.start, end),
        }
    }

    fn when_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `when`
        let cond = self.cond();
        let body = self.block();
        let end = body.span.end;
        Stmt {
            kind: StmtKind::When { cond, body },
            span: Span::new(start.start, end),
        }
    }

    fn each_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `each`
        // `each step dt` — the word `step` is required context.
        if self.cur() == TokenKind::Ident && self.tokens[self.pos].text(self.source) == "step" {
            self.advance();
        } else {
            self.expected("`step` — write `each step dt`");
        }
        let var = self.ident();
        let body = self.block();
        let end = body.span.end;
        Stmt {
            kind: StmtKind::EachStep { var, body },
            span: Span::new(start.start, end),
        }
    }

    fn parallel_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `parallel`
        let var = self.ident();
        self.expect(TokenKind::KwIn, "`in` — write `parallel t in tokens`");
        let axis = self.cond();
        let body = self.block();
        let end = body.span.end;
        Stmt {
            kind: StmtKind::Parallel { var, axis, body },
            span: Span::new(start.start, end),
        }
    }

    fn run_def(&mut self) -> Stmt {
        let start = self.advance().span; // `run`
        let params = self.params();
        let body = self.block();
        let end = body.span.end;
        Stmt {
            kind: StmtKind::RunDef { params, body },
            span: Span::new(start.start, end),
        }
    }

    fn interface_decl(&mut self) -> Stmt {
        let start_token = self.advance();
        let which = match start_token.text(self.source) {
            "sense" => InterfaceKind::Sense,
            _ => InterfaceKind::Act,
        };
        let mut fields = Vec::new();
        loop {
            if self.cur() != TokenKind::Ident {
                break;
            }
            let name = self.ident();
            let mut field = InterfaceField {
                span: name.span,
                name,
                ty: None,
                value: None,
            };
            if self.eat(TokenKind::Colon) {
                // `[6] rad` is a type; `-5Nm..5Nm` is an expression. Decide by shape.
                let type_shaped = self.at(TokenKind::LBracket)
                    || (self.at(TokenKind::Ident)
                        && matches!(
                            self.nth(1),
                            TokenKind::Comma | TokenKind::Newline | TokenKind::RBrace
                        ));
                if type_shaped {
                    field.ty = Some(self.type_expr());
                } else {
                    field.value = Some(self.expr());
                }
            }
            let end = field
                .value
                .as_ref()
                .map(|e| e.span.end)
                .or(field.ty.as_ref().map(|t| t.span.end))
                .unwrap_or(field.name.span.end);
            field.span = Span::new(field.name.span.start, end);
            fields.push(field);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        let end = fields.last().map_or(start_token.span.end, |f| f.span.end);
        Stmt {
            kind: StmtKind::Interface { which, fields },
            span: Span::new(start_token.span.start, end),
        }
    }

    fn return_stmt(&mut self) -> Stmt {
        let start = self.advance().span; // `return`
        let value = match self.cur() {
            TokenKind::Newline | TokenKind::RBrace | TokenKind::Eof => None,
            _ => Some(self.expr()),
        };
        let end = value.as_ref().map_or(start.end, |e| e.span.end);
        Stmt {
            kind: StmtKind::Return(value),
            span: Span::new(start.start, end),
        }
    }

    /// Either an assignment (`x = 1`, `a, b = pair()`, `x += 1`) or an expression.
    fn expr_statement(&mut self) -> Option<Stmt> {
        let first = self.expr();
        // Destructuring or simple assignment: expr list, then `=`/`+=`/….
        if matches!(
            self.cur(),
            TokenKind::Comma
                | TokenKind::Assign
                | TokenKind::PlusEq
                | TokenKind::MinusEq
                | TokenKind::StarEq
                | TokenKind::SlashEq
        ) {
            let mut targets = vec![first];
            while self.eat(TokenKind::Comma) {
                targets.push(self.expr());
            }
            let (op, token) = match self.cur() {
                TokenKind::Assign => (AssignOp::Assign, Some(self.advance())),
                TokenKind::PlusEq => (AssignOp::Add, Some(self.advance())),
                TokenKind::MinusEq => (AssignOp::Sub, Some(self.advance())),
                TokenKind::StarEq => (AssignOp::Mul, Some(self.advance())),
                TokenKind::SlashEq => (AssignOp::Div, Some(self.advance())),
                _ => (AssignOp::Assign, None),
            };
            let Some(op_token) = token else {
                self.error(
                    targets[0].span,
                    "commas at the start of a line belong to an assignment like `a, b = pair()`",
                );
                return None;
            };
            let _ = op_token;
            let value = self.expr();
            let start = targets[0].span.start;
            let end = value.span.end;
            return Some(Stmt {
                kind: StmtKind::Assign { targets, op, value },
                span: Span::new(start, end),
            });
        }
        Some(Stmt {
            span: first.span,
            kind: StmtKind::Expr(first),
        })
    }

    // ---- expressions ----

    fn expr(&mut self) -> Expr {
        self.binary(1)
    }

    fn binary(&mut self, min_prec: u8) -> Expr {
        let mut left = self.unary();
        loop {
            // Line continuation: a pipe may start the next line.
            if self.at(TokenKind::Newline) {
                if self.continued_with(TokenKind::PipeOp) {
                    self.skip_newlines();
                } else {
                    break;
                }
            }
            // Ranges: `a..b` / `a..=b` sit between comparisons and arithmetic.
            if matches!(self.cur(), TokenKind::DotDot | TokenKind::DotDotEq) && min_prec <= 5 {
                let inclusive = self.cur() == TokenKind::DotDotEq;
                self.advance();
                let right = self.binary(6);
                let span = left.span.merge(right.span);
                left = Expr::new(
                    ExprKind::Range {
                        start: Box::new(left),
                        end: Box::new(right),
                        inclusive,
                    },
                    span,
                );
                continue;
            }
            let Some((op, prec, right_assoc)) = self.binop() else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.advance();
            let next_min = if right_assoc { prec } else { prec + 1 };
            let right = self.binary(next_min);
            let span = left.span.merge(right.span);
            left = Expr::new(
                ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            );
        }
        // `population at grid(…)` — positioning binds loosest, after the whole
        // binary expression (SPEC §12.2). The spec is a postfix-level call.
        while min_prec == 1
            && self.cur() == TokenKind::Ident
            && self.tokens[self.pos].text(self.source) == "at"
            && self.nth(1) == TokenKind::Ident
        {
            self.advance();
            let spec = self.postfix();
            let span = left.span.merge(spec.span);
            left = Expr::new(
                ExprKind::At {
                    object: Box::new(left),
                    spec: Box::new(spec),
                },
                span,
            );
        }
        left
    }

    /// The operator at the cursor, if it starts a binary operation at this point.
    fn binop(&self) -> Option<(BinOp, u8, bool)> {
        // Ranges are expressions of their own shape, handled in `binary`.
        let (op, prec, right) = match self.cur() {
            TokenKind::PipeOp => (BinOp::Pipe, 1, false),
            TokenKind::QuestionQuestion => (BinOp::NullCoalesce, 2, false),
            TokenKind::KwOr => (BinOp::Or, 3, false),
            TokenKind::KwAnd => (BinOp::And, 4, false),
            TokenKind::EqEq => (BinOp::Eq, 5, false),
            TokenKind::NotEq => (BinOp::NotEq, 5, false),
            TokenKind::Lt => (BinOp::Lt, 5, false),
            TokenKind::LtEq => (BinOp::LtEq, 5, false),
            TokenKind::Gt => (BinOp::Gt, 5, false),
            TokenKind::GtEq => (BinOp::GtEq, 5, false),
            TokenKind::KwIn => (BinOp::In, 5, false),
            TokenKind::Plus => (BinOp::Add, 6, false),
            TokenKind::Minus => (BinOp::Sub, 6, false),
            TokenKind::Star => (BinOp::Mul, 7, false),
            TokenKind::Slash => (BinOp::Div, 7, false),
            TokenKind::PercentOp => (BinOp::Mod, 7, false),
            TokenKind::StarStar => (BinOp::Pow, 8, true),
            _ => return None,
        };
        Some((op, prec, right))
    }

    fn unary(&mut self) -> Expr {
        if self.at(TokenKind::Minus) {
            let start = self.advance().span;
            let operand = self.unary();
            let span = start.merge(operand.span);
            return Expr::new(
                ExprKind::Unary {
                    op: UnOp::Neg,
                    operand: Box::new(operand),
                },
                span,
            );
        }
        if self.at(TokenKind::KwNot) {
            let start = self.advance().span;
            let operand = self.unary();
            let span = start.merge(operand.span);
            return Expr::new(
                ExprKind::Unary {
                    op: UnOp::Not,
                    operand: Box::new(operand),
                },
                span,
            );
        }
        self.postfix()
    }

    fn postfix(&mut self) -> Expr {
        let mut expr = self.primary();
        loop {
            // A line starting with `.` continues the expression (SPEC §3).
            if self.at(TokenKind::Newline) {
                if self.continued_with(TokenKind::Dot) {
                    self.skip_newlines();
                } else {
                    break;
                }
            }
            match self.cur() {
                TokenKind::Dot => {
                    self.advance();
                    let name = self.ident();
                    let span = expr.span.merge(name.span);
                    expr = Expr::new(
                        ExprKind::Member {
                            object: Box::new(expr),
                            name,
                        },
                        span,
                    );
                }
                TokenKind::LParen => {
                    self.advance();
                    let (args, close) = self.args();
                    let mut span = expr.span.merge(close);
                    // A trailing block directly after the call: `sum(d in dim) { … }`.
                    let block = if self.at(TokenKind::LBrace) && self.in_condition == 0 {
                        let block = self.block();
                        span = span.merge(block.span);
                        Some(block)
                    } else {
                        None
                    };
                    expr = Expr::new(
                        ExprKind::Call {
                            callee: Box::new(expr),
                            args,
                            block,
                        },
                        span,
                    );
                }
                TokenKind::LBracket => {
                    self.advance();
                    let mut indices = Vec::new();
                    while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
                        indices.push(self.expr());
                        if !self.eat(TokenKind::Comma) {
                            break;
                        }
                    }
                    let close = self.cur_span();
                    self.expect(TokenKind::RBracket, "`]`");
                    let span = expr.span.merge(close);
                    expr = Expr::new(
                        ExprKind::Index {
                            object: Box::new(expr),
                            indices,
                        },
                        span,
                    );
                }
                _ => break,
            }
        }
        expr
    }

    /// Call arguments, after the opening `(` was consumed. Returns the closing span.
    fn args(&mut self) -> (Vec<Arg>, Span) {
        let mut args = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            let name = if self.word() && self.nth(1) == TokenKind::Colon {
                let token = self.advance();
                let name = Ident::new(token.text(self.source), token.span);
                self.advance(); // `:`
                Some(name)
            } else {
                None
            };
            if self.at(TokenKind::RParen) || self.at(TokenKind::Eof) {
                break;
            }
            let value = self.expr();
            args.push(Arg { name, value });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        let close = self.cur_span();
        self.expect(TokenKind::RParen, "`)`");
        (args, close)
    }

    fn primary(&mut self) -> Expr {
        let token = self.tokens[self.pos.min(self.tokens.len() - 1)].clone();
        match token.kind {
            TokenKind::Int => {
                self.advance();
                Expr::new(
                    ExprKind::Int(token.text(self.source).to_string()),
                    token.span,
                )
            }
            TokenKind::Float => {
                self.advance();
                Expr::new(
                    ExprKind::Float(token.text(self.source).to_string()),
                    token.span,
                )
            }
            TokenKind::UnitNumber => {
                self.advance();
                let raw = token.text(self.source);
                let (amount, unit) = split_unit(raw);
                Expr::new(
                    ExprKind::Unit {
                        amount: amount.to_string(),
                        unit: unit.to_string(),
                        is_float: amount.contains(['.', 'e', 'E']),
                    },
                    token.span,
                )
            }
            TokenKind::Percent => {
                self.advance();
                let raw = token.text(self.source);
                Expr::new(
                    ExprKind::Percent(raw.trim_end_matches('%').to_string()),
                    token.span,
                )
            }
            TokenKind::Text => {
                self.advance();
                let raw = token.text(self.source);
                Expr::new(ExprKind::Text(unescape(strip_quotes(raw))), token.span)
            }
            TokenKind::TextStart => self.text_interp(),
            TokenKind::KwRepeat => self.repeat_expr(),
            // Declaration keywords are contextual: in expression position they are
            // plain names, so users can write `model = GPT(…)`.
            TokenKind::KwLayer
            | TokenKind::KwModel
            | TokenKind::KwNeuron
            | TokenKind::KwAgent
            | TokenKind::KwKernel => {
                self.advance();
                Expr::new(
                    ExprKind::Ident(token.text(self.source).to_string()),
                    token.span,
                )
            }
            TokenKind::KwTrue => {
                self.advance();
                Expr::new(ExprKind::Bool(true), token.span)
            }
            TokenKind::KwFalse => {
                self.advance();
                Expr::new(ExprKind::Bool(false), token.span)
            }
            TokenKind::KwNone => {
                self.advance();
                Expr::new(ExprKind::NoneLit, token.span)
            }
            TokenKind::Ident => {
                // `x => …` — single-parameter lambda.
                if self.nth(1) == TokenKind::FatArrow {
                    let name = self.ident();
                    let arrow = self.advance().span;
                    let body = self.expr();
                    let span = name.span.merge(body.span);
                    let _ = arrow;
                    return Expr::new(
                        ExprKind::Lambda {
                            params: vec![Param {
                                span: name.span,
                                name,
                                ty: None,
                                default: None,
                            }],
                            body: Box::new(body),
                        },
                        span,
                    );
                }
                self.advance();
                Expr::new(
                    ExprKind::Ident(token.text(self.source).to_string()),
                    token.span,
                )
            }
            TokenKind::LParen => {
                // `(x, y) => …` — speculative lambda parse.
                if let Some(lambda) = self.try_lambda() {
                    return lambda;
                }
                self.advance();
                let inner = self.expr();
                let close = self.cur_span();
                self.expect(TokenKind::RParen, "`)`");
                Expr::new(inner.kind, inner.span.merge(close))
            }
            TokenKind::LBracket => self.list_literal(),
            TokenKind::LBrace if self.in_condition == 0 => self.object_literal(),
            TokenKind::Newline => {
                // Statements in operand position skip stray newlines.
                self.advance();
                self.primary()
            }
            _ => {
                self.expected("a value");
                self.advance();
                Expr::new(ExprKind::NoneLit, token.span)
            }
        }
    }

    /// Try to parse `(x, y) => body` starting at `(`. Returns `None` — rewinding —
    /// when the tokens do not have that shape.
    fn try_lambda(&mut self) -> Option<Expr> {
        let save = self.pos;
        let save_diags = self.diagnostics.items.len();
        self.advance(); // `(`
        let mut params = Vec::new();
        let mut ok = true;
        while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
            if self.cur() != TokenKind::Ident {
                ok = false;
                break;
            }
            let name = self.ident();
            let ty = if self.at(TokenKind::Colon) {
                self.pos += 1;
                if !self.typeahead_is_type() {
                    ok = false;
                    break;
                }
                Some(self.type_expr())
            } else {
                None
            };
            params.push(Param {
                span: name.span,
                name,
                ty,
                default: None,
            });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        if ok && self.at(TokenKind::RParen) && self.nth(1) == TokenKind::FatArrow {
            let start = self.tokens[save].span;
            self.advance(); // `)`
            self.advance(); // `=>`
            let body = self.expr();
            let span = start.merge(body.span);
            return Some(Expr::new(
                ExprKind::Lambda {
                    params,
                    body: Box::new(body),
                },
                span,
            ));
        }
        self.pos = save;
        self.diagnostics.items.truncate(save_diags);
        None
    }

    /// Rough check that the tokens ahead can start a type (used only for lambda speculation).
    fn typeahead_is_type(&self) -> bool {
        matches!(self.cur(), TokenKind::Ident | TokenKind::LBracket)
    }

    fn list_literal(&mut self) -> Expr {
        let start = self.advance().span; // `[`
        let mut entries = Vec::new();
        while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
            let label = if self.cur() == TokenKind::Ident && self.nth(1) == TokenKind::Colon {
                let label = self.ident();
                self.advance(); // `:`
                Some(label)
            } else {
                None
            };
            let value = self.expr();
            entries.push(ListEntry { label, value });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        let close = self.cur_span();
        self.expect(TokenKind::RBracket, "`]`");
        Expr::new(ExprKind::List(entries), start.merge(close))
    }

    fn object_literal(&mut self) -> Expr {
        let start = self.advance().span; // `{`
        let mut entries = Vec::new();
        loop {
            self.skip_newlines();
            if self.at(TokenKind::RBrace) || self.at(TokenKind::Eof) {
                break;
            }
            if self.cur() != TokenKind::Ident {
                self.expected("a name in this object");
                self.recover_delimited();
                if self.at(TokenKind::Comma) {
                    self.advance();
                    continue;
                }
                break;
            }
            let key = self.ident();
            let value = if self.eat(TokenKind::Colon) {
                Some(self.expr())
            } else {
                None
            };
            let end = value.as_ref().map_or(key.span.end, |e| e.span.end);
            entries.push(ObjectEntry {
                span: Span::new(key.span.start, end),
                key,
                value,
            });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.skip_newlines();
        let close = self.cur_span();
        self.expect(TokenKind::RBrace, "`}`");
        Expr::new(ExprKind::Object(entries), start.merge(close))
    }

    fn text_interp(&mut self) -> Expr {
        let start_token = self.advance(); // TextStart
        let mut parts = Vec::new();
        let first = strip_text_part(start_token.text(self.source));
        if !first.is_empty() {
            parts.push(InterpPart::Text(first));
        }
        let mut end_span = start_token.span;
        loop {
            let value = self.expr();
            parts.push(InterpPart::Expr(value));
            match self.cur() {
                TokenKind::TextMiddle => {
                    let token = self.advance();
                    end_span = token.span;
                    let text = strip_text_part(token.text(self.source));
                    if !text.is_empty() {
                        parts.push(InterpPart::Text(text));
                    }
                }
                TokenKind::TextEnd => {
                    let token = self.advance();
                    end_span = token.span;
                    let text = strip_text_part(token.text(self.source));
                    if !text.is_empty() {
                        parts.push(InterpPart::Text(text));
                    }
                    break;
                }
                _ => {
                    self.expected("the end of this interpolated text");
                    break;
                }
            }
        }
        Expr::new(
            ExprKind::TextInterp(parts),
            start_token.span.merge(end_span),
        )
    }

    // ---- types ----

    fn type_expr(&mut self) -> TypeExpr {
        let token = self.tokens[self.pos.min(self.tokens.len() - 1)].clone();
        let mut ty = match token.kind {
            TokenKind::LBracket => {
                self.advance();
                let mut axes = Vec::new();
                while !self.at(TokenKind::RBracket) && !self.at(TokenKind::Eof) {
                    let label = if self.cur() == TokenKind::Ident && self.nth(1) == TokenKind::Colon
                    {
                        let label = self.ident();
                        self.advance();
                        Some(label)
                    } else {
                        None
                    };
                    let value = self.expr();
                    axes.push(ListEntry { label, value });
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(TokenKind::RBracket, "`]`");
                let dtype = if self.cur() == TokenKind::Ident {
                    Some(self.ident())
                } else {
                    None
                };
                let end = dtype
                    .as_ref()
                    .map_or_else(|| self.tokens[self.pos - 1].span, |d| d.span);
                TypeExpr {
                    kind: TypeKind::Tensor { axes, dtype },
                    span: Span::new(token.span.start, end.end),
                }
            }
            TokenKind::Ident => {
                let name = self.ident();
                let mut args = Vec::new();
                let mut end = name.span;
                if self.at(TokenKind::Lt) {
                    self.advance();
                    while !self.at(TokenKind::Gt) && !self.at(TokenKind::Eof) {
                        args.push(self.type_expr());
                        if !self.eat(TokenKind::Comma) {
                            break;
                        }
                    }
                    end = self.cur_span();
                    self.expect(TokenKind::Gt, "`>`");
                }
                TypeExpr {
                    kind: TypeKind::Named { name, args },
                    span: Span::new(token.span.start, end.end),
                }
            }
            _ => {
                self.expected("a type");
                self.advance();
                TypeExpr {
                    kind: TypeKind::Named {
                        name: Ident::new("error", token.span),
                        args: Vec::new(),
                    },
                    span: token.span,
                }
            }
        };
        if self.at(TokenKind::Question) {
            let q = self.advance().span;
            ty = TypeExpr {
                span: ty.span.merge(q),
                kind: TypeKind::Optional(Box::new(ty)),
            };
        }
        ty
    }
}

/// Strip the opening and closing delimiter of a text token, defensively:
/// a token from unterminated text can be a single byte, and slicing must
/// never panic — the lexer already reported the real error.
fn strip_quotes(raw: &str) -> &str {
    // `.get` rather than indexing: a degenerate token can end in the middle
    // of a multi-byte character, and slicing must never panic.
    raw.get(1..raw.len().saturating_sub(1)).unwrap_or("")
}

/// Extract and unescape the literal portion of a text token. Every part
/// strips exactly one delimiter byte each side — `"content{`, `}content{`
/// and `}content"` all reduce to their content.
fn strip_text_part(raw: &str) -> String {
    unescape(strip_quotes(raw))
}

/// Resolve `\` escapes in text content.
fn unescape(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('{') => out.push('{'),
            Some('}') => out.push('}'),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// Split a unit literal like `20ms` or `3.5e2mV` into amount and unit.
/// The unit is the trailing run of letters; the lexer only emits `UnitNumber`
/// when letters remain after the digits, so this boundary always exists.
fn split_unit(raw: &str) -> (&str, &str) {
    let unit_start = raw
        .char_indices()
        .rev()
        .find(|(_, c)| !c.is_ascii_alphabetic())
        .map_or(0, |(i, c)| i + c.len_utf8());
    raw.split_at(unit_start)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(source: &str) -> Parsed {
        parse_str(source)
    }

    fn assert_clean(source: &str) -> Program {
        let parsed = parse(source);
        assert!(
            parsed.diagnostics.is_empty(),
            "expected no diagnostics, got: {:?}",
            parsed
                .diagnostics
                .items
                .iter()
                .map(|d| d.headline())
                .collect::<Vec<_>>()
        );
        parsed.program
    }

    #[test]
    fn assignment_and_pipe() {
        let program = assert_clean("x = tokens -> embed -> norm\n");
        assert_eq!(program.stmts.len(), 1);
        let StmtKind::Assign { value, .. } = &program.stmts[0].kind else {
            panic!("expected assignment");
        };
        assert!(matches!(
            value.kind,
            ExprKind::Binary {
                op: BinOp::Pipe,
                ..
            }
        ));
    }

    #[test]
    fn layer_with_run() {
        let source = "layer Attention(dim, heads) {\n  norm = RMSNorm(dim)\n\n  run(x) {\n    return x\n  }\n}\n";
        let program = assert_clean(source);
        let StmtKind::Layer(layer) = &program.stmts[0].kind else {
            panic!("expected layer, got {:?}", program.stmts[0].kind);
        };
        assert_eq!(layer.name.name, "Attention");
        assert_eq!(layer.params.len(), 2);
        assert_eq!(layer.body.stmts.len(), 2);
    }

    #[test]
    fn named_args_and_unit_literals() {
        let program = assert_clean("train(model, data, epochs: 3, device: auto)\n");
        assert_eq!(program.stmts.len(), 1);
        let program2 = assert_clean("brain.simulate(1s, step: 0.1ms)\n");
        assert_eq!(program2.stmts.len(), 1);
    }

    #[test]
    fn object_literal_multiline() {
        let source = "config = {\n  layers: 36,\n  experts: 128,\n}\n";
        let program = assert_clean(source);
        let StmtKind::Assign { value, .. } = &program.stmts[0].kind else {
            panic!("expected assignment");
        };
        assert!(matches!(value.kind, ExprKind::Object(_)));
    }

    #[test]
    fn destructuring() {
        let program = assert_clean("q, k = rope(q, k)\n");
        let StmtKind::Assign { targets, .. } = &program.stmts[0].kind else {
            panic!("expected assignment");
        };
        assert_eq!(targets.len(), 2);
    }

    #[test]
    fn lambda_both_forms() {
        assert_clean("double = x => x * 2\n");
        assert_clean("add = (a, b) => a + b\n");
    }

    #[test]
    fn interpolated_text() {
        let program = assert_clean("print(\"loss {loss} done\")\n");
        let StmtKind::Expr(expr) = &program.stmts[0].kind else {
            panic!();
        };
        let ExprKind::Call { args, .. } = &expr.kind else {
            panic!("expected call");
        };
        assert!(matches!(args[0].value.kind, ExprKind::TextInterp(_)));
    }

    #[test]
    fn sum_trailing_block() {
        let source = "total = sum(d in dim) { x[t, d] ** 2 }\n";
        let program = assert_clean(source);
        let StmtKind::Assign { value, .. } = &program.stmts[0].kind else {
            panic!();
        };
        let ExprKind::Call { block, args, .. } = &value.kind else {
            panic!("expected call, got {:?}", value.kind);
        };
        assert!(block.is_some());
        assert!(matches!(
            args[0].value.kind,
            ExprKind::Binary { op: BinOp::In, .. }
        ));
    }

    #[test]
    fn neuron_definition() {
        let source = "neuron LIF(tau = 20ms) {\n  voltage = rest\n\n  each step dt {\n    voltage += input\n  }\n\n  when voltage >= threshold {\n    spike()\n  }\n}\n";
        let program = assert_clean(source);
        let StmtKind::Neuron(neuron) = &program.stmts[0].kind else {
            panic!("expected neuron");
        };
        assert_eq!(neuron.body.stmts.len(), 3);
    }

    #[test]
    fn agent_definition() {
        let source = "agent Arm {\n  sense joints: [6] rad, camera: [480, 640, 3]\n  act torque: [6] Nm, between: -5Nm..5Nm\n  every 10ms { act(brain(sense)) }\n}\n";
        let program = assert_clean(source);
        let StmtKind::Agent(agent) = &program.stmts[0].kind else {
            panic!("expected agent, got {:?}", program.stmts[0].kind);
        };
        assert_eq!(agent.body.stmts.len(), 3);
    }

    #[test]
    fn semicolon_gets_friendly_error() {
        let parsed = parse("x = 1;\n");
        assert!(
            parsed
                .diagnostics
                .items
                .iter()
                .any(|d| d.code == Some("E0012"))
        );
    }

    #[test]
    fn error_recovery_continues() {
        let parsed = parse("x = \ny = 2\n");
        assert!(parsed.diagnostics.has_errors());
        // The second statement is still parsed.
        assert!(!parsed.program.stmts.is_empty());
    }

    #[test]
    fn model_with_repeat() {
        let source = "model GptOss(config) {\n  embed = Embedding(config.vocab, config.dim)\n  blocks = repeat config.layers as i {\n    Attention(config)\n    Experts(config)\n  }\n\n  run(tokens) {\n    return tokens -> embed -> blocks\n  }\n}\n";
        assert_clean(source);
    }

    #[test]
    fn kernel_definition() {
        let source = "kernel fastNorm(x: [tokens, dim], scale: [dim]) -> [tokens, dim] {\n  parallel t in tokens {\n    total = sum(d in dim) { x[t, d] ** 2 }\n    for d in dim { out[t, d] = x[t, d] }\n  }\n}\n";
        assert_clean(source);
    }

    #[test]
    fn tensor_type_in_annotation() {
        let program = assert_clean(
            "fn norm(x: [tokens, dim] f32, eps: f32 = 1e-5) -> [tokens, dim] f32 {\n  return x\n}\n",
        );
        let StmtKind::Fn(decl) = &program.stmts[0].kind else {
            panic!();
        };
        assert!(matches!(
            decl.params[0].ty.as_ref().unwrap().kind,
            TypeKind::Tensor { .. }
        ));
    }

    #[test]
    fn unit_range_in_act() {
        // `-5Nm..5Nm` parses as a range of unit values.
        let program = assert_clean("agent A {\n  act torque: [6] Nm, between: -5Nm..5Nm\n}\n");
        let StmtKind::Agent(agent) = &program.stmts[0].kind else {
            panic!();
        };
        let StmtKind::Interface { fields, .. } = &agent.body.stmts[0].kind else {
            panic!("expected interface");
        };
        assert_eq!(fields.len(), 2);
    }
}
