# 0004 — Port to Cyrius: Rust 1.1.1 says what, accuracy says how much

**Status**: Accepted by the maintainer's instruction of 2026-12-20; the decisions below marked † are the family's defaults,
taken without asking and open to change.

## Context

AGNOS libraries are moving from Rust to Cyrius. The maintainer, 2026-12-20: "Rust is taken as functionality and features -
accuracy is the oracle. Moving away from Rust do not make oracles in that language. Bridges can be held until after primary
port process."

## Decision

- **Rust 1.1.1 is the functional spec.** It is frozen in `rust-old/` and read as text: never compiled, run, linked or edited.
- **Accuracy is the reference** ([0005](0005-truth-gate.md)). No expected value is what an implementation printed.
- **No Rust in the tooling.** The oracle is Python's standard library and MPFR through ctypes.
- **Where 1.1.1 is wrong or loses digits, the port does it right**, and [0006](0006-port-api-divergences.md) has a row.

| # | Question | Decision |
|---|---|---|
| D1 | Scope | Every module but `bridge`, the conversions to hisab's types, which is held. It came in 2.1.0: [0008](0008-hisab-bridge.md) |
| D2 † | Names | `kana_*`, `Kana*`, `_kana_*` for what is private, `KANA_*`; a method is `kana_<type>_<method>` |
| D3 † | Precision | f64 only, as 1.1.1 |
| D4 | Features | One core bundle: dead-code elimination drops what is not called. `-D KANA_LOGGING` and `-D KANA_PARALLEL` are 1.1.1's `logging` and the circuits' use of threads; `parallel` and `ai` are bundles of their own, because they need more of the stdlib |
| D5 † | Errors | A code, and a `KanaError` record that may be left out, with 1.1.1's text byte for byte |
| D6 | Memory | Owned records over the freelist, with an allocator of the caller's if it names one. An output is initialised before, replaced on success and as it was on failure, so it may be an operand |
| D7 † | JSON | 1.1.1's serde_json bytes, both ways, and its checks on reading |
| D8 † | Transcendentals | ganita's correctly rounded tier, through `src/mathx.cyr`: the same bits on every target |
| D9 | No-cloning | Found at run time: [0007](0007-no-cloning-at-run-time.md) |
| D10 † | The 2.0 roadmap | None of it folds into the port |

## Consequences

- **Positive** — nothing in the repository needs a Rust toolchain, and results are the same to the last bit on x86_64 ELF,
  x86_64 PE and aarch64.
- **Negative** — a call costs some 6 times what it did at the median, and 10 at most ([benchmarks](../benchmarks-rust-v-cyrius.md)).
- **Neutral** — `rust-old/` can be deleted whenever the maintainer says: the one thing that the tooling needs of it, the names of
  its tests, is recorded in `scripts/oracle/rust_tests.txt`.
