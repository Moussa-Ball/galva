//! Lexer, parser and syntax tree for the Galva language.
//!
//! The pipeline is `lexer::lex` then `parser::parse_tokens`, or simply
//! `parser::parse_str` for both at once. Neither ever panics on user input:
//! problems are reported as diagnostics.

pub mod ast;
pub mod lexer;
pub mod parser;
pub mod resolve;
pub mod token;
pub mod units;
