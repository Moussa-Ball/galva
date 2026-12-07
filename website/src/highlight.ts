// Tiny build-time syntax highlighter for Galva snippets on the landing page.
// The real highlighter for editors is a milestone of its own; this one only
// needs to color small hand-picked examples correctly.

const KEYWORDS = new Set([
  'layer', 'model', 'neuron', 'agent', 'kernel', 'fn', 'use', 'export', 'const',
  'if', 'else', 'for', 'in', 'while', 'repeat', 'as', 'every', 'when', 'each',
  'parallel', 'run', 'return', 'break', 'continue', 'and', 'or', 'not', 'true',
  'false', 'none', 'sense', 'act', 'step',
]);

function escapeHtml(source: string): string {
  return source
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

// Scan the source once, classifying each character, then emit spans per run.
export function highlightGalva(source: string): string {
  const kinds = new Array<string>(source.length).fill('');
  const mark = (start: number, end: number, kind: string) => {
    for (let i = start; i < end; i++) kinds[i] = kinds[i] || kind;
  };

  let i = 0;
  while (i < source.length) {
    const ch = source[i];
    // Comments
    if (ch === '/' && source[i + 1] === '/') {
      let end = source.indexOf('\n', i);
      if (end === -1) end = source.length;
      mark(i, end, 'c');
      i = end;
      continue;
    }
    // Strings (no multiline strings in these snippets)
    if (ch === '"') {
      let end = i + 1;
      while (end < source.length && source[end] !== '"') {
        if (source[end] === '\\') end++;
        end++;
      }
      mark(i, end + 1, 's');
      i = end + 1;
      continue;
    }
    // Numbers, including units (20ms) and percents (10%)
    if (/[0-9]/.test(ch)) {
      let end = i;
      while (end < source.length && /[0-9a-zA-Z_.%]/.test(source[end])) {
        // stop at range dots or a dot followed by a letter (method access)
        if (source[end] === '.' && !/[0-9]/.test(source[end + 1] ?? '')) break;
        end++;
      }
      mark(i, end, 'n');
      i = end;
      continue;
    }
    // Words
    if (/[A-Za-z_]/.test(ch)) {
      let end = i;
      while (end < source.length && /[A-Za-z0-9_]/.test(source[end])) end++;
      const word = source.slice(i, end);
      if (KEYWORDS.has(word)) {
        mark(i, end, 'k');
      } else if (/^[A-Z]/.test(word)) {
        mark(i, end, 't');
      } else {
        // Function call when directly followed by `(`
        let j = end;
        if (source[j] === '(') mark(i, end, 'f');
      }
      i = end;
      continue;
    }
    // Operators of interest
    if (source.startsWith('->', i) || source.startsWith('=>', i)) {
      mark(i, i + 2, 'o');
      i += 2;
      continue;
    }
    i++;
  }

  // Emit spans per run of equal kind.
  let html = '';
  let start = 0;
  for (let p = 1; p <= source.length; p++) {
    if (p === source.length || kinds[p] !== kinds[start]) {
      const text = escapeHtml(source.slice(start, p));
      html += kinds[start] ? `<span class="tk-${kinds[start]}">${text}</span>` : text;
      start = p;
    }
  }
  return html;
}
