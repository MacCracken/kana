# kana — Current State

> `CLAUDE.md` is preferences, process and procedures (durable); this file is **state** (volatile).

## Version

`VERSION` says **2.1.1**: 2.1.0, the hisab bridge ([ADR 0008](../adr/0008-hisab-bridge.md)), moved to hisab 3.6.0.
Before it 2.0.1, the port to Cyrius after its [audit](../audit/2026-12-20-audit.md). 1.1.1 was the last Rust release.

## The port, 2026-12-20

| Part | Status |
|---|---|
| Scaffold, the frozen spec, the oracle | done |
| `error`, `state`, `operator`, `entanglement`, `circuit`, `safe`, `dynamics`, `linalg`, `kernels`, `logging` | done |
| `parallel`, `ai` | done, a bundle each |
| `bridge` (hisab) | 14 of 17 functions, a bundle of its own, on hisab 3.6.0 (2.1.1). `is_unitary`, `is_hermitian` and `eigenvalues_hermitian` wait for hisab, which has none of them in 3.6.0: asked for on 2026-12-21 ([roadmap](roadmap.md), V2.1) |
| Tests: 291 Rust tests | 288 ported, 2 held for hisab, 1 with no counterpart |
| Benches: 62 criterion benches | 62 twins ([figures](../benchmarks-rust-v-cyrius.md)) |
| Examples: 5 | 5, held to closed forms, and a sixth of the bridge |
| The truth gate | 28 functions, 2,186 rows; the worst is the bridge's `matrix_exp`, at 0.50 of its bound |

## Checks

`bash scripts/gates.sh`: 16 suites on x86_64 ELF, the same with `--bounds` and with logging compiled in, aarch64 under qemu and x86_64 PE
under wine; the same digest of every numeric result on all five; 40,000 damaged documents; the bundle and the examples on three targets;
format, lint, documentation, coverage, the lock. aarch64 and Windows were emulated: neither has been run on hardware.

## Open

- **`tests/parallel.tcyr` under `cyrius test --win`, on wine**, seen on 2026-12-20 and not explained. Runs that overlapped another wine run
  hung, or ended early. Once, in the gate with no other wine run, its last lines were missing and its exit status 0. The same suite as a plain program
  was whole 8 times of 8 with four at once, and 10 of 10 alone; so was `cyrius test` 10 of 10 alone; and the stdlib's threads by themselves never failed.
  In the audit of 2.0.0 it did not come back: 32 runs of 32 were whole, two at a time, in prefixes of their own and in one that they shared.
  The gate keeps wine in one lane and fails when a suite has no summary. Not tried on Windows itself.
- **The decisions marked †** in [ADR 0004](../adr/0004-cyrius-port-rust-spec-accuracy-reference.md) are the family's defaults, and nobody has
  been asked.
- `rust-old/` stays until the maintainer deletes it. No tool reads it.
- **Static data**: hisab 3.6.0's globals bring every suite, bench and fuzzer to within 1.9 to 2.3 KB of the compiler's 128 KiB advisory,
  which the gate fails on; `tests/bridge.bcyr` is the nearest, at 129,184 bytes of 131,072. The next hisab pin may pass it. kana's own large
  buffers are on the heap already, and almost all of the rest is stdlib and hisab globals that no suite reaches: `CYRIUS_DCE=1` drops 78 KB
  of them, and the advisory went with them in `tests/kana.bcyr`.
- **`cyrius distlib --all` exits 1**, as it did before the bridge: it compiles each profile bundle without the base bundle that it stands
  on, and so finds `KanaError` and the rest undefined in `kana-parallel`, `kana-ai` and now `kana-bridge`. The bundles are written and
  `distlib --check` passes. Filed for the cyrius agent on 2026-12-20, in the cyrius checkout on anshan:
  `docs/development/issues/2026-12-20-distlib-checks-a-profile-without-its-base-bundle-from-kana.md`.
- **The gate resolves the dependencies alone before its lanes**, because two resolves of hisab at once on a cold `~/.cyrius/deps` (CI's)
  collide: the second calls the first's half-made clone tampered. Filed for the cyrius agent on 2026-12-20, in the cyrius checkout on
  anshan: `docs/development/issues/2026-12-20-two-resolves-of-one-git-dep-race-on-the-shared-cache-from-kana.md`.
- **The bench programs have hisab in front of them**, as every test-scope compile has: the shortest benches, under 150 ns, moved by up to
  27 % with it against 2.0.1, as 2.0.1's own code does with hisab in front. The median over the 62 is 1.000. Read their history across
  2.1.0 with that in mind.

## Consumers

joshua and kiran, on the Rust crate 1.x.
