//! Byte-offset spans into a single source file.

/// A half-open byte range `[start, end)` into one source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Self {
        debug_assert!(start <= end);
        Self { start, end }
    }

    /// Zero-width span at `pos`.
    pub fn at(pos: usize) -> Self {
        Self {
            start: pos,
            end: pos,
        }
    }

    /// Smallest span covering both.
    pub fn merge(self, other: Span) -> Span {
        Span {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }

    pub fn len(self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(self) -> bool {
        self.start == self.end
    }
}

/// A value with its source span.
#[derive(Debug, Clone, PartialEq)]
pub struct Spanned<T> {
    pub node: T,
    pub span: Span,
}

impl<T> Spanned<T> {
    pub fn new(node: T, span: Span) -> Self {
        Self { node, span }
    }
}

/// Fast line/column lookup over one source text.
///
/// Line and column numbers are 1-based, matching what users see in editors.
pub struct LineIndex {
    /// Byte offset of the start of each line.
    starts: Vec<usize>,
}

impl LineIndex {
    pub fn new(source: &str) -> Self {
        let mut starts = vec![0];
        for (i, byte) in source.bytes().enumerate() {
            if byte == b'\n' {
                starts.push(i + 1);
            }
        }
        Self { starts }
    }

    /// 1-based line number of a byte offset.
    pub fn line(&self, offset: usize) -> usize {
        match self.starts.binary_search(&offset) {
            Ok(line) => line + 1,
            Err(next) => next,
        }
    }

    /// 1-based column (in characters) of a byte offset on its line.
    pub fn column(&self, source: &str, offset: usize) -> usize {
        let line_start = self.starts[self.line(offset) - 1];
        source[line_start..offset].chars().count() + 1
    }

    /// Byte offset where a 1-based line starts.
    pub fn line_start(&self, line: usize) -> usize {
        self.starts[line - 1]
    }

    pub fn line_count(&self) -> usize {
        self.starts.len()
    }

    /// The text of a 1-based line, without its trailing newline.
    pub fn line_text<'a>(&self, source: &'a str, line: usize) -> &'a str {
        let start = self.line_start(line);
        let end = if line < self.line_count() {
            self.line_start(line + 1)
        } else {
            source.len()
        };
        source[start..end].trim_end_matches(['\n', '\r'])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = "ab\ncde\n\nf";

    #[test]
    fn line_lookup() {
        let idx = LineIndex::new(SRC);
        assert_eq!(idx.line(0), 1); // 'a'
        assert_eq!(idx.line(2), 1); // '\n'
        assert_eq!(idx.line(3), 2); // 'c'
        assert_eq!(idx.line(7), 3); // empty line
        assert_eq!(idx.line(8), 4); // 'f'
        assert_eq!(idx.line_count(), 4);
    }

    #[test]
    fn column_counts_characters() {
        let idx = LineIndex::new("héllo");
        // 'é' is two bytes: byte offset 3 is the first 'l', the 3rd character.
        assert_eq!(idx.column("héllo", 3), 3);
    }

    #[test]
    fn line_text_has_no_newline() {
        let idx = LineIndex::new(SRC);
        assert_eq!(idx.line_text(SRC, 1), "ab");
        assert_eq!(idx.line_text(SRC, 3), "");
        assert_eq!(idx.line_text(SRC, 4), "f");
    }

    #[test]
    fn span_merge() {
        let a = Span::new(2, 5);
        let b = Span::new(4, 9);
        assert_eq!(a.merge(b), Span::new(2, 9));
    }
}
