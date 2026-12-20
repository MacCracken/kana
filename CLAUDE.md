# Kana — Claude Code Instructions

> This file is preferences, process and procedures. What changes (version, progress, counts) is in
> [`docs/development/state.md`](docs/development/state.md).

## Project Identity

**Kana** (Sanskrit: कण — particle, atom) — Quantum mechanics simulation — state vectors, operators, entanglement, circuits

- **Type**: Flat library (Cyrius), ported from the Rust crate 1.1.1
- **License**: GPL-3.0-only
- **Version**: `VERSION` is the source of truth; `cyrius.cyml` reads it
- **Language**: Cyrius, pinned in `cyrius.cyml` `[package].cyrius`
- **Functional spec**: Rust 1.1.1, frozen in `rust-old/` and read as text: never compiled, run, linked or edited
- **Reference**: accuracy ([ADR 0005](docs/adr/0005-truth-gate.md)). An expected value is never what an implementation printed

## Consumers

joshua (simulation layer), kiran (game engine, via joshua)

**Foundation**: the Cyrius stdlib alone. hisab is the `bridge` bundle's, a test-scope dependency of kana's own tree ([ADR 0008](docs/adr/0008-hisab-bridge.md))

**Modules**: constants, mathx, owned, error, logging, json, linalg, kernels, state, operator, entanglement, dynamics, circuit, safe; and, a
bundle each, parallel, ai, bridge

## Development Process

### P(-1): Hardening (before any new features)

1. Test + benchmark sweep of existing code
2. Every gate: `bash scripts/gates.sh`
3. Get baseline benchmarks (`./scripts/bench-history.sh`)
4. Initial refactor + audit (performance, memory, security, edge cases)
5. The gates again — must be clean after audit
6. Additional tests/benchmarks from observations
7. Post-audit benchmarks — prove the wins
8. Repeat audit if heavy

### Development Loop (continuous)

1. Work phase — new features, roadmap items, bug fixes
2. `cyrius test`, and `cyrius fmt --check`, `cyrius lint`, `cyrius doc --check` on the files touched
3. Test + benchmark additions for new code; for a numeric function, its truth in `scripts/oracle/gen.py`
4. Run benchmarks (`./scripts/bench-history.sh`)
5. Audit phase — review performance, memory, security, throughput, correctness
6. `cyrius distlib --all`, then `bash scripts/gates.sh` — must be clean after audit
7. Deeper tests/benchmarks from audit observations
8. Run benchmarks again — prove the wins
9. If audit heavy → return to step 5
10. Documentation — update CHANGELOG, roadmap, `state.md`, docs
11. Return to step 1

### Key Principles

- **Never skip benchmarks.** Numbers don't lie. The CSV history is the proof. Run them alone, on a quiet machine.
- **Tests + benchmarks are the way.** Minimum 80%+ coverage target.
- **Own the stack.** If an AGNOS library has it, depend on that.
- **No magic.** Every operation is measurable, auditable, traceable.
- **Accuracy wins a conflict** with 1.1.1, and [ADR 0006](docs/adr/0006-port-api-divergences.md) gets a row with both values.
- **Never raise K, or a tolerance,** to make a row pass.
- **Enums are append-only**, never renumbered, matched with an `_ =>` arm
- **`#must_use`** on all pure functions
- **Feature-gate** what needs more of the stdlib than the core: a bundle or a `-D` of its own
- **Events and spans** under `#ifdef KANA_LOGGING`: every error is one

### Cyrius rules

- A fallible function returns a `KANA_ERR_*` code, with `err: *KanaError = 0` last. Results go to `out` records, first
- An `out` record is initialised before, replaced on success and as it was on failure. Build the result apart, then take it
- No abort path in `src/`: no `+?` / `-?` / `*?`, `assert_fatal`, `panic`, `unwrap` or `vec_push`
- Counts, indices and dimensions are signed: check each for being negative, and products for overflow
- The **left** operand types an f64 operator: `2.0 * x`. Every float warning is a bug. No exponent form in literals
- `p + n` on a `*f64` steps n numbers, and on a raw address n bytes
- Transcendentals go through `src/mathx.cyr`, never the builtins
- No `src/` file includes another; the order is `[lib] modules`
- Two `cyrius` commands never share a tree: both write `lib/` and `build/`. Nor do two wine runs overlap

## DO NOT

- **Do not commit or push** — the user handles all git operations (commit, push, tag); this includes anything that stages
- **NEVER use `gh` CLI** — use `curl` to GitHub API only
- Do not add unnecessary dependencies — keep it lean
- **Do not add Rust to the tooling**, and do not touch `rust-old/`: it is the maintainer's to delete
- Do not modify `lib/` (vendored by `cyrius deps`) or `dist/` by hand
- Do not commit `tests/golden/` (generated; its digest is committed) or `build/`
- **Do not update `VERSION` without explicit permission**
- Do not skip benchmarks before claiming performance improvements
