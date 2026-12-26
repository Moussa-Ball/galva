// One shiki highlighter for the whole build: the Galva grammar (shared with
// the VS Code extension) and the galva-ink theme are registered once, then
// every page refers to them by name. Never pass the grammar object as `lang`
// to the singleton shorthands — shiki resolves embedded languages from it and
// breaks (4.8+).
import { createHighlighter, type Highlighter } from 'shiki';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

let promise: Promise<Highlighter> | undefined;

export function getGalvaHighlighter(): Promise<Highlighter> {
  if (!promise) {
    const grammar = JSON.parse(
      readFileSync(join(process.cwd(), '..', 'editors', 'vscode', 'syntaxes', 'galva.tmLanguage.json'), 'utf8'),
    );
    const theme = JSON.parse(
      readFileSync(join(process.cwd(), 'src', 'styles', 'galva-ink.json'), 'utf8'),
    );
    promise = createHighlighter({ langs: [grammar], themes: [theme] });
  }
  return promise;
}
