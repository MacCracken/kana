# 0008 — The hisab bridge: a bundle on a released hisab, whose memory kana gives back

**Status**: Accepted
**Date**: 2026-12-20

## Context

1.1.1's `bridge.rs` turned kana's types into hisab's `Complex` and `ComplexMatrix` and back, and called hisab's num module for nine
operations on them. [0004](0004-cyrius-port-rust-spec-accuracy-reference.md) held it until after the port. hisab is now a Cyrius library
too, at 3.5.0, and has the conversions' types and four of the operations: `cmat_kronecker`, `cmat_exp`, `cmat_commutator` and
`cmat_anticommutator`. It does not have `is_unitary`, `is_hermitian` nor `eigen_hermitian` (its audit's D161, demand-gated).

Three facts of hisab's shape the port. Its values are handles from `hisab_alloc`, which with no scope set is the global heap and is never
freed. A matrix holds at most 65,536 entries. And its tree is in work, moving to the toolchain kana pins, by another agent.

## Decision

**The bridge is `dist/kana-bridge.cyr`, a bundle of its own, with 14 of `bridge.rs`'s 17 functions; the other three wait for hisab.**

- **hisab is a test-scope dependency**, `[deps.hisab]` with `scope = "test"`, at a release tag: `3.5.0`, and `3.6.0` from 2.1.1. The core
  still stands on the stdlib alone, and a program that takes the bridge has hisab from a `[deps.hisab]` of its own. hisab's
  tree in work is never read.
- **What a `to` function gives is hisab's**, allocated by `hisab_alloc`: the caller's `hisab_alloc_scope` says where it lives and when it
  goes, as for any hisab value. A `from` function copies, and takes nothing of hisab's.
- **The four operations give kana's types, and free what hisab needed**: hisab's working memory goes to a `KanaRegion` of kana's, made its
  scope for the call and dropped before the call returns. When the caller has set a scope, that one is used and kept.
- **A ComplexMatrix's entries are read and written where hisab's header says they are**, the third word of `{ rows, cols, data }`, by
  `memcpy`. `cmat_get` makes a 16-byte HComplex an entry, on the global heap: a 256 × 256 matrix would leave 1 MB behind. The suite holds
  hisab to that layout.
- **hisab's cap is kana's limit** for the bridge: a matrix past 65,536 entries, more than 8 qubits, is `KANA_ERR_INVALID_PARAMETER`,
  checked before hisab is called, so that a 0 from hisab means a refused allocation, `KANA_ERR_OUT_OF_MEMORY`.
- **The four operations are in the truth gate**, held to their exact values as every numeric function is
  ([0005](0005-truth-gate.md)), with hisab's arithmetic inside them.
- **The exponential refuses a Frobenius norm past 2^52.** hisab squares back as often as the norm asks, up to 64 times, and its rounding
  grows as 2^s ε; past 2^52 the rounding of an entry alone turns e^A's phases by half a radian, and what comes back is no answer: e^(−iZt),
  unitary, came back with |u₀₀|² = 0 at t = 1e17 ([the audit](../audit/2026-12-20-bridge-audit.md)). kana's own e^(−iHt) stays the way to
  evolve by a large t.

## Consequences

- **Positive** — the bridge is in the truth gate and on three targets from its first day. A loop of bridge calls with no scope set keeps the
  memory it had. hisab 3.5.0's `cmat_exp` scales to a Frobenius norm of 1 before its Taylor series, where 1.1.1's hisab 1.4.0 stopped at
  5.37 ([0006](0006-port-api-divergences.md) A12).
- **Negative** — every suite, bench and fuzz compile has hisab in front of it: some 0.85 s more a compile, 11 KB more static data, and the
  13 float warnings hisab 3.5.0 gives under cyrius 6.7.24, which the gate passed for lib/hisab.cyr alone (3.6.0 gives none: 2.1.1). The
  shortest benches, under 150 ns, moved by up to 27 % with it, though kana's code did not change. A scope is
  hisab's state, one for the process: while a bridge operation runs, no other thread may call hisab. And kana reads a layout that hisab
  documents but could change: the suite fails at the next pin if it does.
- **Neutral** — the region keeps hisab's temporaries until the call returns: an exponential of 256 × 256 asked for 74.4 MB and held
  133 MB of the freelist for a result of 1 MB. A caller with a scope of its own takes all of it into that scope.
- **Neutral** — `kana_bridge_is_unitary`, `_is_hermitian` and `_eigenvalues_hermitian` come when hisab has the functions, with the two
  held tests (`scripts/test_ledger.py`). kana's own unitarity check and `kana_density_hermitian_eigenvalues` stand meanwhile.

## Alternatives considered

- **hisab in `[deps]`**, for every build: refused. The core would carry 80,000 lines of source a program that never takes the bridge does
  not need, against "the stdlib alone".
- **The three missing functions in kana**: refused. `is_unitary` is U†U against I in a few lines, but the bridge's point is hisab's
  implementation; a kana one is what kana already has inside. They are on the roadmap for hisab to supply.
- **hisab's working memory on the caller's terms only**, the global heap when no scope is set: refused. The Rust bridge leaked nothing, and a
  loop of `kana_bridge_matrix_exp` on 16 × 16 would leave 276,376 bytes a call behind, in 155 blocks (measured under a counting
  scope).
- **`cmat_get` and `cmat_set`, the accessors**: refused for the heap they take an entry, above. hisab's own raw accessors are file-private.
