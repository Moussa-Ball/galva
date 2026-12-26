# ADR 0020 — Galva Studio: the editor is a dedicated IDE, not an extension

2026-12-26 · decided with Moussa · amends ADR 0018's "terminal only" product decision

## Context

M8 as written had two parts: a language server, and a VS Code extension. Two facts
changed the ground under it:

- Moussa is building **Galva Studio** — a dedicated deep-learning IDE, native,
  written with his own desktop framework (giru). The design is complete
  (twelve areas, interactive prototype) and public on the website, honestly
  marked as a design. VS Code is out of the picture by his decision.
- ADR 0018 decided the learning debugger is terminal-only. That decision was
  taken before Galva Studio existed; read literally it forbids the debugger's
  future richest client.

## Decision

### 1. No VS Code extension

Removed from the roadmap. If someone outside wants one later, the language
server makes it a small project — but it is not our work.

### 2. The debugger is terminal-first, not terminal-only

ADR 0018 is amended: the terminal remains the debugger's first and complete
surface — every feature lands there first, testable and scriptable. Galva Studio
becomes a client *on top*, consuming the same information structured for machines.
Nothing in the terminal experience waits for the IDE.

### 3. The language server is deferred to Studio construction

A language server's only client here is Galva Studio, which does not exist yet in
code. Writing the server now would build an interface with no user. The LSP
becomes the first brick laid when Studio construction begins — alongside the
structured (machine-readable) output of `watch`, `explain` and `debug`, which the
terminal renders today and the IDE will consume tomorrow.

### 4. M9 comes first

Brain-inspired computation is the research the language exists for. The
reduced M8 (LSP + structured debugger output) is resequenced to Studio
construction time; M9 starts now.

## Consequences

- ROADMAP.md carries the resequencing explicitly — milestone order is never
  deviated silently (AGENTS.md §2.9).
- When Studio construction starts, the LSP and structured debugger output are
  its prerequisites, in the same change as the first Studio feature that
  consumes them.
