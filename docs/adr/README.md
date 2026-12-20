# Architecture Decision Records

Decisions about kana — what we chose, the context, and the consequences we accept. Use these when a future reader would reasonably ask *"why did we do it this way?"*

## Conventions

- **Filename**: `NNNN-kebab-case-title.md`, zero-padded to four digits. Never renumber.
- **One decision per ADR.** If a decision supersedes a prior one, add a new ADR and set the old one's status to `Superseded by NNNN`.
- **Status lifecycle**: `Proposed` → `Accepted` → (optionally) `Superseded` or `Deprecated`.
- Use [`template.md`](template.md) as the starting point.

## ADR vs. architecture note vs. guide

| Kind | Lives in | Answers |
|---|---|---|
| ADR | `docs/adr/` | *Why did we choose X over Y?* |
| Architecture note | `docs/architecture/` | *What non-obvious constraint is true about the code?* |
| Guide | `docs/guides/` | *How do I do X?* |

## Index

| # | Decision | Status |
|---|---|---|
| 0001 | [Direct statevector simulation](../architecture/adr-001-direct-statevector-simulation.md) | Accepted (1.x) |
| 0002 | [Compile-time no-cloning](../architecture/adr-002-no-cloning-type-system.md) | Superseded by 0007 |
| 0003 | [Hermitian eigenvalues](../architecture/adr-003-eigenvalue-computation.md) | Accepted (1.1.1), carried over |
| 0004 | [The port to Cyrius](0004-cyrius-port-rust-spec-accuracy-reference.md) | Accepted |
| 0005 | [One gate: the exact value](0005-truth-gate.md) | Accepted |
| 0006 | [Where the port differs from 1.1.1](0006-port-api-divergences.md) | Accepted |
| 0007 | [No-cloning at run time](0007-no-cloning-at-run-time.md) | Accepted |
| 0008 | [The hisab bridge](0008-hisab-bridge.md) | Accepted |
