# kana — Current State

> `CLAUDE.md` is preferences, process and procedures (durable); this file is **state** (volatile).

## Version

`VERSION` says **2.0.1**: 2.0.0, the port to Cyrius, after its [audit](../audit/2026-12-20-audit.md). 1.1.1 was the last Rust release.

## The port, 2026-12-20

| Part | Status |
|---|---|
| Scaffold, the frozen spec, the oracle | done |
| `error`, `state`, `operator`, `entanglement`, `circuit`, `safe`, `dynamics`, `linalg`, `kernels`, `logging` | done |
| `parallel`, `ai` | done, a bundle each |
| `bridge` (hisab) | held until after the port, by the maintainer's word |
| Tests: 291 Rust tests | 280 ported, 10 held with the bridge, 1 with no counterpart |
| Benches: 62 criterion benches | 62 twins ([figures](../benchmarks-rust-v-cyrius.md)) |
| Examples: 5 | 5, held to closed forms |

## Checks

`bash scripts/gates.sh`: 15 suites on x86_64 ELF, the same with `--bounds` and with logging compiled in, aarch64 under qemu and x86_64 PE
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

## Consumers

joshua and kiran, on the Rust crate 1.x.
