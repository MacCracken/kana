# Audit of the hisab bridge, 2026-12-20

Before 2.1.0, `src/bridge.cyr` and its suite were read twice: by their author, and by a second reader who was given the code, hisab
3.5.0 and 1.1.1's `bridge.rs`, and not the author's view of them. The second reader found no crash, no leak and no output that a failure
changes. What was real is repaired in 2.1.0, each with a test that fails without the repair.

## Findings

| # | Where | What the first form did | Kind | Now |
|---|---|---|---|---|
| 1 | `kana_bridge_matrix_exp` | took any norm. hisab squares back up to 64 times, and its rounding grows as 2^s ε: e^(−iZt), which is unitary, came back with \|u₀₀\|² = 1.00028 at t = 1e12, 0.06 at 1e16, 0 at 1e17 and 3e19, and refused as not finite at 1e19. kana's own e^(−iHt) gives 1 at each | accuracy | a Frobenius norm past 2^52, where the rounding of an entry turns e^A's phases by half a radian, is `KANA_ERR_INVALID_PARAMETER` ([0006](../adr/0006-port-api-divergences.md) A13). 10 truth rows up to 9e14 |
| 2 | `tests/bridge.tcyr` | asserted that hisab's scope was put back, and not where hisab's work went: with no scope ever set, all of it on the global heap, the suite passed | test | the global heap's mark is the same after the operations, and a counting scope of the caller's takes the work. The leaking form fails it by 6,952 bytes |
| 3 | the region | keeps every temporary until the call returns. An exponential of 256 × 256 with s = 8 made 163 allocations, asked for 74.4 MB and held 133 MB in 8 blocks of the freelist, for a result of 1 MB, in some 31 s | memory | recorded, in [0008](../adr/0008-hisab-bridge.md) and the threat model |
| 4 | `_KANA_BRIDGE_ENTRIES` | a copy of hisab's cap, which is private to it: a lower cap at a later pin would turn kana's `INVALID_PARAMETER` into `OUT_OF_MEMORY` | contract | the suite asks hisab for 65,536 entries and for one more |
| 5 | messages | the Kronecker product past the cap named an operator conversion of a matrix no one converts; the density matrix's differed from 1.1.1's prefix | text | `kronecker failed: …`, and 1.1.1's `failed to convert density matrix: …` |
| 6 | `tests/bridge.tcyr` | an in-place commutator, the largest Kronecker product and four "as it was" were checked for their code or dimension alone | test | by their values |

## Looked at and left

- `kana_bridge_to_complex` and `_to_complex_vec` read the address they are given, as `kana_state_new` and `kana_operator_new` do; the
  `from` functions refuse 0 because 0 is what hisab gives for a refusal, which a caller passes on. An address with fewer numbers behind it
  than was said is the caller's, as the threat model says of all of kana.

## Found sound

- The scope is put back on every path, and a scope of the caller's is neither replaced nor cleared, so scopes nest. A `KanaRegion`'s
  first five words are what `alloc_via`, `realloc_via`, `free_via` and `reset_via` read, and hisab zeroes what it takes from it.
- Outputs come from their own owner, never from hisab's scope, so they outlive the region; they are as they were after every failure, and
  may be an operand, because the operands are copied to hisab first.
- Sizes are divided and not multiplied, before hisab is called; records with nothing in them are refused.
- The layout read, `{ rows, cols, data }`, is `cmat_new`'s; the steps of a `*f64` are right.
- The commutators' message for operands of two dimensions, and its order, are 1.1.1's.

## What it costs

The bridge's operations cost hisab's: a 16 × 16 commutator 235 µs on an idle machine, nearly all of it hisab's two products and their
difference; hisab's product is 4.3 times kana's own, measured side by side in one program. The region costs nothing measurable beside a
caller's arena: 254.7 µs against 254.8, on a busier machine. kana's own 62 benches are those of 2.0.1 at the median, 1.000.
