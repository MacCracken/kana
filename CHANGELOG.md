# Changelog

All notable changes to kana will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [2.1.1] — 2026-12-21

The bridge's hisab is 3.6.0, on kana's own toolchain. No function of kana's changed, and no result by a bit.

### Changed

- `[deps.hisab]`, the test scope's, is at the tag `3.6.0` (it was `3.5.0`). The matrix code the bridge calls is the same but for the power
  of two that `cmat_exp` scales by, now from the correctly rounded `pow`: the digest of the truth gate's 2,186 rows is 2.1.0's.
  `dist/kana-bridge.cyr` differs from 2.1.0's in a comment and its version, so it goes with hisab 3.5.0 as before; 3.6.0 itself needs cyrius
  6.7.23 or later.
- `scripts/gates.sh` fails on any warning again. 2.1.0's passed the 13 that hisab 3.5.0 gave under cyrius 6.7.24; 3.6.0 gives none.
- `tests/kana.bcyr` keeps its tables of records on the heap: with hisab 3.6.0's globals its static data was 56 bytes past the compiler's
  128 KiB advisory.

### Not yet

- `is_unitary`, `is_hermitian` and `eigenvalues_hermitian` still wait: hisab 3.6.0 has none of them
  ([roadmap](docs/development/roadmap.md), V2.1). Asked of hisab on 2026-12-21.

### Performance

- No change that the benches can tell. Over the 72, taken in turn with 2.1.0 four times each on an idle machine, the median ratio is 1.007,
  where one tree's own rounds differ by 1.034 at the median. The most is 1.063 (`circuit_scale/h_toffoli_chain_12q`); three under 170 ns fell by
  18 to 23 % (`circuit/10_gates_1q_fused` 167 → 128 ns). That is the bench program's, which has another hisab in front of it and its tables
  on the heap: no function of kana's changed.
  The bridge's stand within 5 % of 2.1.0's: an exponential of 4 × 4 68 µs, of 16 × 16 2.92 ms, a 16 × 16 commutator 240 µs.
  [The comparison with 1.1.1](docs/benchmarks-rust-v-cyrius.md) is 5.8 times the crate's at the median, as before.

## [2.1.0] — 2026-12-20

**The hisab bridge**: 1.1.1's `bridge`, on hisab 3.5.0, the Cyrius library ([ADR 0008](docs/adr/0008-hisab-bridge.md)). Read twice before
the release, the second time by a reader who was not told what the first had found: [6 findings](docs/audit/2026-12-20-bridge-audit.md),
none a crash or a leak, all repaired or recorded.

### Added

- `dist/kana-bridge.cyr`, a bundle of its own: kana's complex numbers, vectors, states, operators and density matrices to hisab's
  `HComplex`, vectors and `ComplexMatrix`, and back; and the Kronecker product, the exponential, the commutator and the anticommutator of
  operators, which hisab works out. 14 of `bridge.rs`'s 17 functions, as `kana_bridge_*` ([migration](docs/guides/migration-2.0.md)).
- hisab as a dependency of the test scope alone, `[deps.hisab]` at the tag `3.5.0`: the core still stands on the stdlib. A program that
  takes the bridge has hisab from a `[deps.hisab]` of its own.
- The truth gate holds the four operations: 213 rows more, 2,186 over 28 functions. `matrix_exp`, hisab's `cmat_exp`, uses at most 0.50 of
  its bound, the most of any function, and 49 % of its rows are within one unit; the other three use 0.03.
- 8 of 1.1.1's 10 tests of `bridge.rs`, and a suite of what the port adds: hisab's layout and cap, values hisab refused, refused memory, and
  where hisab's working memory goes. `docs/examples/bridge.cyr`, the sixth example, built and run on three targets as a program takes the
  bundles. `tests/bridge.bcyr`, the bridge's benches beside kana's own tensor product and e^(−iHt).

### Not yet

- `is_unitary`, `is_hermitian` and `eigenvalues_hermitian` wait for hisab to have them ([roadmap](docs/development/roadmap.md), V2.1), with
  their two tests.

### Changed

- What differs from 1.1.1: [ADR 0006](docs/adr/0006-port-api-divergences.md) A12, A13 and B18 to B21. 1.1.1's `matrix_exp`, through
  hisab 1.4.0, stopped its series at ‖A‖_F ≤ 5.37, where e^5.37 is short by 2.6e-7 of itself; hisab 3.5.0 halves to 1. And a Frobenius
  norm past 2^52, where the rounding of an entry leaves no digit of e^A, is `KANA_ERR_INVALID_PARAMETER`: squared back, e^(−iZt) at
  t = 1e17 came back with |u₀₀|² = 0.
- `tests/truth.tcyr` keeps its buffers on the heap: with hisab's globals, which every suite now has, its static data passed the compiler's
  128 KiB advisory.
- `scripts/gates.sh` passes the 13 float warnings hisab 3.5.0 gives under cyrius 6.7.24, in its own code that the bridge does not reach,
  and fails on any other. The results without the bridge are the same to the bit with hisab in front of every suite.
- `scripts/gates.sh` resolves the dependencies once, alone, before its lanes (`cyrius deps --locked`, which writes nothing in the tree).
  The lanes share `~/.cyrius/deps`: on CI's cold cache two of them cloned hisab at once, and the second refused the first's half-made
  checkout as tampered.

### Performance

- The core is unchanged, and so are its benches: over the 62, taken in turn with 2.0.1 six times each on an idle machine, the median ratio
  is 1.000. The bench programs now have hisab in front of them, and the shortest, under 150 ns, moved with it by up to 27 % either way:
  2.0.1's own code with hisab in front moves the same (`state/zero_1q` 72 → 85 ns in both), and two builds of it differ by up to 15 %. A
  program that does not take the bridge does not have hisab. [The comparison with 1.1.1](docs/benchmarks-rust-v-cyrius.md): 5.8 times the
  crate's at the median.
- The bridge costs hisab's arithmetic: a 16 × 16 commutator 235 µs, an exponential 65 µs of 4 × 4, where kana's own e^(−iHt) takes 7.3, and
  2.86 ms of 16 × 16; the Kronecker product of two 4 × 4 10.3 µs, against 2.3 for kana's tensor product. A conversion of 16 × 16 is 1.4 µs
  to hisab and 2.4 back.

## [2.0.1] — 2026-12-20

P(-1), the audit after the port: [17 findings](docs/audit/2026-12-20-audit.md), all repaired, each with a test that fails on 2.0.0. The results
that the truth gate holds are the same to the last bit.

### Security

- A JSON document of 35 bytes could end the process: a noise channel of dimension 2^30 or 2^31 was divided by a product that wraps to 0.
- One of 50 bytes could take all memory: a diagram past 2^28 characters is now `KANA_ERR_OUT_OF_MEMORY` before it is begun.
- A gate's name from JSON no longer brings control characters into a diagram or the text of an error: they are `?`.

### Changed

- `kana_operator_rx`, `_ry`, `_rz`, `_phase` and `_from_zyz`, and what stands on them, refuse an angle that is not finite, with
  `KANA_ERR_INVALID_PARAMETER`. They gave a gate of NaNs.
- `KanaQuantumBuilder` has one field more, ten words and not nine. Code that declares the record needs only to be compiled again; code that
  reserves its words by hand must reserve ten.

### Fixed

- **The builder**: a handle of one circuit was good in the builder's next one. And a circuit whose memory comes from another allocator than the
  builder's was freed through the wrong one.
- **Records that nothing was put in**: copying an empty state crashed, its product with another was a state with no amplitude, and a sample of
  it was 0. The first gives an empty state, and the others an error. Parts of 2^32 × 0 of an empty density matrix crashed.
- **Evolution**: an H whose entries are all below some 1e-308 was refused, and one with an entry whose size is past the f64s was taken for
  Hermitian. One of dimension 0 is refused, as 1.1.1 does.
- **`kana_operator_is_tensor_product_form`** divides by the largest entry, and not by one that may be mostly rounding.
- **Diagrams** draw a CNOT only on two qubits and a Toffoli only on three, as 1.1.1 does.
- A teleportation's correction is added whole or not at all, a client that cannot be made keeps its timeout, and an error in a JSON list of
  Kraus operators or dissipators names the list.

### Tests

- The fuzzer puts sizes that wrap in place of numbers, and writes each circuit that it reads as OpenQASM and as a diagram.

### Performance

- As fast as 2.0.0: over 62 benches, taken in turn with it, the median ratio is 1.00. Making a rotation takes 6 % longer, some 10 ns, for the
  check of its angle.
- [The comparison with 1.1.1](docs/benchmarks-rust-v-cyrius.md) is measured again on an idle machine: a call takes some 6 times the crate's at
  the median, and not 13.

## [2.0.0] — 2026-12-20

**Kana is a Cyrius library.** Every module of the Rust crate 1.1.1 is ported but `bridge`, the conversions to hisab's types, which follows. The
crate stays on crates.io as 1.1.1.

### Breaking

- The whole interface: functions `kana_*` that return a code and write to records the caller owns. [Migration](docs/guides/migration-2.0.md).
- `bridge` is not there yet.
- A qubit that is used twice is found when the program runs, not when it is compiled ([ADR 0007](docs/adr/0007-no-cloning-at-run-time.md)).
- What else a call does differently is listed in [ADR 0006](docs/adr/0006-port-api-divergences.md).

### Added

- The truth gate ([ADR 0005](docs/adr/0005-truth-gate.md)): 24 functions against their exact values in MPFR, 1,973 rows, and one digest of every
  result's bits on x86_64 ELF, x86_64 PE and aarch64.
- Handles of `kana_builder_*` belong to one builder, and `kana_apply_*_par` return why they refused: both were on the roadmap.
- A fuzzer of every type's JSON reader, five examples held to closed forms, and `scripts/gates.sh`, which runs every check.

### Fixed

Results that 1.1.1 got wrong, or lost digits of:

- **Fidelity of nearly pure states.** A purity within 1e-10 of 1 was taken for 1: 0.5 for diag(1 − 5e-11, 5e-11) and I/2, where it is 0.500007071.
  And it is now worked out from singular values, right to ε and not to √ε.
- **Entanglement of formation** lost every digit below a concurrence of some 1e-8, and was 0 below 1e-10. A NaN gave 1.
- **The small eigenvalue of a 2 × 2 matrix** was a difference of nearly equal numbers, so a nearly pure qubit's was noise of 1e-16.
- **Entropy** left out eigenvalues up to 1e-15, and could be below 0.
- **Concurrence** underflowed to 0 for tiny values, and **Pauli expectations** rounded counts past 2^53 before subtracting them.
- **OpenQASM**: a line break in the name of a gate read from JSON could end its comment and add statements.
- **Registration with daimon** goes to `/v1/agents` and reads an integer `id`, which is what daimon serves.

### Performance

A call takes longer than the crate's: [62 benches side by side](docs/benchmarks-rust-v-cyrius.md). Speed is measured in this port, and not gated.

### Removed

- Cargo, criterion and the rest of the Rust tooling. 1.1.1's source is in `rust-old/`, read as text alone.

## [1.1.1] — 2026-12-14

P(-1) audit release: toolchain and dependency refresh, a correctness sweep, and kernel/solver performance work. Every public signature is unchanged. Several results change because the functions were wrong (see **Fixed**); input that used to be accepted and mis-handled is now rejected (see **Changed**).

Each fix is pinned by a regression test, most of them against an independent reference: explicit index arithmetic for the gate kernels, a literal O(d⁴) RK4 integrator for Lindblad, closed forms for qubit fidelity, amplitude damping, e^(−iXt) and the DFT, and gates built as (A⊗B)·exp(i(x·XX+y·YY+z·ZZ))·(C⊗D) for KAK. A second, independent read-only review of the new numerical code (eigen-solver, SVD, kernels, ZYZ/KAK, Lindblad, fidelity, QASM) confirmed the math and found five edge cases in it (unitarity drift of e^(−iHt) at very large ‖Ht‖, an unbounded squaring count, Frobenius-norm overflow in the eigen-solver, a too-tight SVD stopping test, the ZYZ phase at exactly −π/2); all are fixed and tested below.

### Changed

- **MSRV raised to 1.100** (edition 2024 remains the latest edition). The toolchain is stable 1.100.1; CI's MSRV job and the release build run on 1.100.
- Dependencies set to their latest releases: serde 1.0.230, thiserror 2.0.21, tracing 0.1.44, serde_json 1.0.157, rayon 1.12.0, tracing-subscriber 0.3.23, **reqwest 0.13.5** (`default-features = false, features = ["json", "rustls"]`, so native-tls/OpenSSL is no longer pulled in). Dev: criterion 0.8.2 (benches use `std::hint::black_box`).
- `tokio` is no longer a dependency of the `ai` feature; kana never used it directly.
- `hisab` 1.4.0 is built with `default-features = false, features = ["num"]`: the bridge only uses `num`, so `hisab-bridge` consumers no longer compile hisab's transforms, geometry and calculus modules.
- Removed the redundant `package.homepage`, which cargo 1.100 lints because it equals `repository`.
- **Validated deserialization.** `StateVector`, `Operator`, `DensityMatrix`, `NoiseChannel` and `Circuit` deserialize through `try_from` and run the same checks as their constructors, plus `num_qubits` consistency for states and target range/distinctness/arity for circuit gates. Before, JSON such as `{"amplitudes":[[1,0],[0,0]],"num_qubits":5}` deserialized and later gave wrong results or panicked. The serialized form is unchanged.
- **Non-finite values are rejected** by `StateVector::new`, `Operator::new`, `DensityMatrix::new`, `SparseOperator::new` and `NoiseChannel::new`. `DensityMatrix::validate` also requires a real diagonal.
- `Circuit::add_gate` rejects operators that are not 2×2 (they failed later, in `execute`). The gate name `"M"` is reserved for measurement markers in `add_gate`/`add_two_qubit_gate`/`add_three_qubit_gate`.
- `Circuit::execute` and `execute_with_measurement` return an error for circuits with 0 or more than `MAX_QUBITS` qubits instead of panicking.
- `Circuit::optimize` cancels two adjacent gates on the same targets when their **operator product is the identity**, whatever their names. Before, it cancelled any adjacent pair named H/X/Y/Z/CNOT/CZ/SWAP without looking at the matrices, so a mislabeled gate could be dropped. S·S†, CP(θ)·CP(−θ) and similar pairs now cancel. Fused names are built in linear time (they were re-allocated per fusion, quadratic in run length).
- `Circuit::to_qasm` exports from the operator matrix instead of the gate name: `id`/`h`/`x`/`y`/`z`/`s`/`sdg`/`t`/`tdg`, `rx`/`ry`/`rz`/`u1` when the matrix has that form, otherwise `u3(θ,φ,λ)`; `cx`/`cz`/`swap`; any controlled-U (control on either target) as `cu1(φ)` or `cu3(θ,φ,λ)` plus a `u1` on the control that keeps U's global phase; `ccx`/`cswap`. A gate with no `qelib1.inc` equivalent short of synthesis is written as `// unsupported: …` and logged at `warn` (it was `// custom: …`).
- `Circuit`'s `Display` pads each column to its widest label, so multi-character labels (`Rx`, `H+X`) no longer shift the rows out of alignment.
- `zyz_decomposition` and `kak_decomposition` return `NotUnitary` for a non-unitary matrix (‖U†U − I‖ > 1e-8). The ZYZ global phase is now in (−π/2, π/2].
- `StateVector::tensor_product` returns an error above `MAX_QUBITS` or when the allocation fails (it aborted on OOM).
- `StateVector::measure_in_basis` is compiled only with the `operator` feature. It always needed `Operator`; `--no-default-features --features state` did not build.
- `Hamiltonian::evolution_operator` (and `evolve_state`) computes e^(−iHt) from the eigen-decomposition of H when H is Hermitian, so it is unitary to rounding for any t (Z with t = 1e7 stays normalized to 1e-12). A non-Hermitian generator uses scaling and squaring and returns an error when ‖Ht‖₁ > 2⁶⁰.
- `Hamiltonian::evolve_density` returns an error for `steps == 0` (it silently returned ρ), a non-finite time, a dissipator whose dimension differs from H's, or a negative/non-finite rate. Docs: `dt` is the total time, split into `steps` RK4 steps (the docs said Euler and "time step").
- `parallel::apply_{single,two,three}_qubit_par` leave the state unchanged and log at `error!` for out-of-range or repeated targets or a wrong gate size, instead of panicking.
- `SparseOperator::to_dense` sums duplicate `(row, col)` entries, consistent with `apply` and `multiply` (it kept the last one).
- `SparseOperator::multiply` works in O(dim) memory (it built a dim² dense intermediate) and returns an error, instead of panicking, when even that cannot be allocated.
- `DaimonConfig`'s `Debug` redacts `api_key`; a trailing `/` on the endpoint is ignored.
- **Tracing.** The `tracing` dependency was declared but never used. Every error is now built by a `#[cold]` constructor in `error` that emits a `warn!` event (target `kana`). `execute_on`, `execute_on_with_measurement`, `optimize`, `to_qasm`, `kak_decomposition`, `hermitian_eigenvalues`, `state_fidelity`, `schmidt_decomposition`, `evolution_operator` and `evolve_density` carry `trace` spans.
- CI: `actions/checkout` v7, `codecov-action` v7, `action-gh-release` v3; `cargo install --locked`; clippy on each feature set (`""`, `state`, `operator`, `entanglement`, `circuit`, `parallel`, `hisab-bridge`, `ai`, `logging` combinations); `cargo test --no-default-features`.
- cargo-deny: `unused-allowed-license = "allow"`, so the allow-list no longer warns for licenses no current dependency uses.
- Docs: ADR-003 rewritten for the new eigen-solver; architecture overview, threat model, dependency watch, testing guide and roadmap updated. The Y-basis change is H·S† (apply S†, then H); the docs said "S†H".

### Fixed

- **Grover's search panicked for n ≥ 4** data qubits. The multi-controlled-Z cascade used n − 2 ancillas but the circuit allocated n − 3. It now uses a Toffoli V-chain over n − 3 ancillas (returned to |0⟩), as documented. `grover(0, k)` with k > 0 panicked on an index underflow; it now returns an empty circuit.
- **KAK analysis** (`kak_decomposition`). `cnot_count` came from a trace of UᵀU* in the computational basis, which is not a local invariant: SWAP reported 1 CNOT (needs 3), iSWAP 1 (needs 2), and 3 was never returned. `interaction` was `[x, 0, 0]` from the same trace. It now normalizes U to SU(4), takes the spectrum of m = U_Bᵀ U_B in the magic basis (Makhlin's invariants), and reports the canonical Weyl-chamber coefficients π/4 ≥ x ≥ y ≥ |z|. The CNOT count follows Shende, Bullock & Markov (2004): CNOT/CZ (π/4, 0, 0) → 1, iSWAP (π/4, π/4, 0) → 2, controlled-phase → 2, SWAP (π/4, π/4, π/4) → 3, √SWAP → 3.
- **ZYZ decomposition** had a ±π branch ambiguity between the global phase arg(det U)/2 and the half-angle phases; e.g. e^(0.9πi)·I was reconstructed as −U. It now normalizes to SU(2) first, which has no branch to get wrong; 300 random unitaries reconstruct to 1e-12.
- **`state_fidelity` for two mixed states** paired sorted eigenvalues, (Σ√(λᵢμᵢ))², which is an upper bound and ignores the eigenbases: diag(0.7, 0.3) vs diag(0.3, 0.7) gave 1.0 instead of 0.84. It now computes the Uhlmann fidelity (Tr √(√ρ σ √ρ))² exactly.
- **`schmidt_decomposition` / `schmidt_rank` counted rounding noise.** Coefficients were √eig(ρ_A); a zero eigenvalue carries ~1e-17 of rounding, whose square root (~3e-9) passed the 1e-10 cutoff. Random product states reported Schmidt rank 2–4, and a 4×2 split could report rank 4 > min(d_A, d_B). Coefficients are now the singular values of the reshaped amplitude matrix (one-sided Jacobi), where zero stays at ~1e-16. The full (d_A·d_B)² density matrix is no longer built.
- **`evolution_operator` diverged for ‖Ht‖ ≫ 1.** It summed 30 Taylor terms with no scaling: ‖Ht‖ = 100 gave a "unitary" off by 1e27. It now uses the eigen-decomposition for Hermitian H and scaling and squaring otherwise (see **Changed**). (The docs claimed Padé or eigendecomposition.)
- **QASM export**: Rx/Ry with negative angles were exported with a positive angle (2·acos); `controlled_u(X)` was exported as `cu1(0)` (every "CU" was written as `cu1` of U₁₁'s phase); fused and custom single-qubit gates were written as comments, silently dropping them from the program; Rx/Ry/Rz of a deserialized circuit were exported with angle 0.
- `StateVector::new` accepted NaN amplitudes: a NaN norm fails every comparison, so the normalization check passed. `NoiseChannel::new` and `DensityMatrix::validate` had the same hole.
- `measure`, `sample` and `parallel::sample_par` could return an outcome with **zero probability** when the norm was slightly below 1 (the scan fell through to the last index). `measure_qubit` could pick a zero-probability bit at the rounding boundary and then fail. The random value is now scaled by the total probability and zero-probability outcomes are never selected.
- `measure_in_basis` panicked for an out-of-range qubit (shift underflow before validation) and accepted a non-unitary basis gate, whose dagger is not its inverse.
- `bloch_angles` returned θ = NaN for a state with |α| slightly above 1 (within the normalization tolerance), via acos. It now uses θ = 2·atan2(|β|, |α|) and keeps φ in [0, 2π). `bloch_vector` is computed directly from the amplitudes.
- A dissipator whose dimension differs from H's was read with H's stride: silently wrong for a larger operator, an index panic for a smaller one.
- `QuantumBuilder::cswap` returned its target handles exchanged, as if the swap always happened. The swap is conditional on the control, so the handles now stay on their wires (unchanged for the unconditional `swap`).
- `StateVector::memory_bytes` overflowed (a panic in debug builds) for 60 or more qubits; it saturates at `usize::MAX`.
- `estimate_pauli_expectations` overflowed when the two counts of a basis summed past `usize::MAX`; `vqe_ansatz` overflowed on huge parameter counts.
- `scripts/bench-history.sh` exited with SIGPIPE (status 141) once the history held three runs: `grep … | head -1` under `pipefail`. The markdown summary was left stale. It now uses `grep -m1`.
- The default build (without `parallel`) warned `unused variable: use_par`. `cargo clippy --all-features -D warnings` failed on 1.100 (`needless_late_init` in `kak_decomposition`).
- Library code no longer uses `unwrap()`: `from_zyz`, the circuit builders (teleportation, superdense coding, Deutsch–Jozsa, Grover, QFT), `Display`, `trace_distance`, `partial_transpose_a`, `mutual_information`, `expectation_value` and `state_fidelity`.

### Performance

Criterion, `cargo bench --all-features`, 16 threads; first and last of the five runs in `bench-history.csv` (the 1.1.0 code with the new benchmarks added, and the finished 1.1.1). Full three-point table in `benchmarks.md`.

| Benchmark | 1.1.0 | 1.1.1 | Speed-up |
|---|---:|---:|---:|
| `sample_par`, 18 qubits, 10 000 samples (CDF + binary search) | 84.55 ms | 1.02 ms | 82.79× |
| `sample`, 10 qubits, 1 000 samples | 442.23 µs | 12.67 µs | 34.91× |
| Lindblad, 3 qubits, 3 dissipators, 20 RK4 steps | 1.83 ms | 82.60 µs | 22.20× |
| Lindblad, 2 qubits, 100 RK4 steps | 307.62 µs | 83.87 µs | 3.67× |
| rayon 1-qubit gate on qubit 0, 18 qubits | 565.31 µs | 47.83 µs | 11.82× |
| rayon 1-qubit gate on qubit 17, 18 qubits | 557.06 µs | 130.42 µs | 4.27× |
| rayon 2-qubit gate, 18 qubits | 537.91 µs | 233.06 µs | 2.31× |
| rayon 3-qubit gate, 18 qubits | 630.05 µs | 274.17 µs | 2.30× |
| Hermitian eigenvalues, 16×16 | 38.61 µs | 3.37 µs | 11.44× |
| Hermitian eigenvalues, 64×64 | 2.24 ms | 216.12 µs | 10.35× |
| Schmidt decomposition, 10 qubits (32×32) | 1.17 ms | 133.40 µs | 8.79× |
| QFT, 10 qubits | 1.38 ms | 186.57 µs | 7.42× |
| H on all 16 qubits | 4.16 ms | 696.10 µs | 5.98× |
| H layer + CNOT chain, 16 qubits | 7.40 ms | 1.67 ms | 4.43× |
| H layer + Toffoli chain, 12 qubits | 872.74 µs | 237.86 µs | 3.67× |
| e^(−iHt), 4×4 | 1.05 µs | 531.7 ns | 1.98× |
| `bloch_vector` | 38.1 ns | 8.2 ns | 4.65× |
| von Neumann entropy, 2×2 | 60.9 ns | 43.0 ns | 1.42× |
| amplitude damping channel | 80.1 ns | 65.8 ns | 1.22× |
| depolarizing channel | 144.4 ns | 123.6 ns | 1.17× |
| QFT, 3 qubits | 200.1 ns | 182.2 ns | 1.10× |
| `state_fidelity`, two 4×4 mixed states (now exact) | 720.9 ns | 1.58 µs | 0.46× |
| `zyz_decomposition` (now checks unitarity) | 37.4 ns | 78.8 ns | 0.47× |
| `kak_decomposition` (now computes the invariants) | 93.1 ns | 964.3 ns | 0.10× |

The 41 benchmarks that predate this release (all under 300 ns, 1–3 qubits): 14 faster by more than 5%, 18 within ±5%, 9 slower by more than 5%. Two of those are run-to-run noise: `grover_2q` and `cnot_create` measured 210 ns and 258 ns, and 19.3 ns and 24.4 ns, in the last two runs with identical code. The other seven cost 2–8 ns each: `execute` of 1–2 qubit circuits carries ~3 ns more fixed cost, and `measure`/`sample` on a single qubit pay for the total-probability scan and the CDF that make large states 35–84× faster. Bell (52.8 vs 52.3 ns) and Toffoli (79.4 vs 79.3 ns) circuits are at parity. An A/B harness linking 1.1.0 and 1.1.1 into one binary measured mixed H/CNOT/Toffoli circuits of 6–16 qubits 1.22–1.29× faster on the sequential (non-rayon) path.

Slower by design: `state_fidelity` for mixed states, `zyz_decomposition` and `kak_decomposition` now compute the correct result (and validate unitarity), which costs more than the approximations they replace.

### Internal

- New private module `kernels`, shared by `Circuit`, `measure_in_basis` and `parallel`. Single-qubit gates split the slice at the target bit into two lanes walked in lockstep, with no branch, bounds check or integer division (registers of ≤ 64 amplitudes use a direct index loop instead, which has no setup). Two- and three-qubit gates enumerate the 2ⁿ⁻ᵏ groups directly by inserting zero bits at the target positions: branch-free, no setup, gate matrix used in gate order. Lane splitting for 2/3-qubit gates is kept only for the rayon kernels when a target is a high qubit. An A/B harness linking 1.1.0 and 1.1.1 into one binary was used to choose between scan, lane and index-insertion kernels; index insertion was fastest at every size from 6 to 16 qubits, and within a few ns of 1.1.0 on 1–3 qubit circuits.
- New private module `linalg`: complex matmul, A·B† accumulation, determinant, cyclic complex Jacobi eigen-solver with eigenvectors (entries scaled by the largest magnitude, so ‖A‖_F cannot overflow; non-finite input gives NaN eigenvalues; 1×1 and 2×2 eigenvalues in closed form), one-sided Jacobi SVD (stopping test cols·ε, as in Demmel–Veselić).
- `StateVector::new` checks finiteness and normalization in one pass (a NaN or ∞ amplitude makes the norm non-finite). `NoiseChannel::apply` accumulates E·ρ·E† without materializing E†; `process_fidelity` is Σ|Tr Eₖ|²/d² directly instead of building the Choi matrix.
- The dense gate-expansion fallback in `circuit` (≈250 lines) was removed: every gate is validated as 2×2, 4×4 or 8×8 on its 1, 2 or 3 targets, so it was unreachable.
- Tests: 200 → 267 unit tests (plus 24 integration, 3 doc tests). 21 new scale benchmarks, 62 in total (circuits up to 18 qubits, 64×64 eigenvalues, mixed fidelity, 10-qubit Schmidt, Lindblad, expm, ZYZ/KAK, rayon kernels, 10k-sample `sample_par`).

## [1.1.0] — 2026-03-31

### Added

- **circuit**: OpenQASM 2.0 export via `Circuit::to_qasm()` — industry standard interchange format
- **safe**: `QuantumBuilder` with compile-time no-cloning enforcement via move-only `Qubit` type
- **dynamics**: `Hamiltonian`, Schrodinger evolution, Lindblad master equation (RK4), `expectation_value`
- **entanglement**: State fidelity, trace distance, partial transpose, negativity, log-negativity, mutual information, entanglement of formation
- **entanglement**: Choi matrix, process fidelity, average gate fidelity
- **entanglement**: DensityMatrix validation (Hermitian, PSD, trace-1), Kraus completeness validation
- **operator**: ZYZ Euler decomposition, KAK entangling estimation, SparseOperator
- **bridge**: Hisab interop (Complex/ComplexMatrix conversions, eigenvalues, kronecker, matrix_exp, commutator, anticommutator)
- **parallel**: Rayon-parallelized gate application and sampling (feature-gated)
- **circuit**: Direct statevector simulation (10-58x speedup), gate fusion, inverse cancellation, periodic renormalization
- **state**: try_zero (OOM handling), most_probable, support_size, renormalize, measure_in_basis, MAX_QUBITS=28
- Prelude module (`kana::prelude`)
- Send+Sync compile-time trait assertions on all public types
- 5 examples (basic, safe builder, noise, algorithms, time evolution)
- Full docs: architecture overview, 3 ADRs, threat model, dependency watch, testing guide, integration guide
- KanaError now derives Clone
- Serialize/Deserialize on NoiseChannel, Hamiltonian
- PGO build script in Makefile

### Changed

- Eigenvalue algorithm uses 2n×2n real symmetric embedding (correct for complex Hermitian)
- Lindblad integrator upgraded from Euler to RK4
- `operator::apply()` uses direct slice access (no per-element bounds checking)
- `ai::register_agent()` sends api_key as Bearer token, checks HTTP status
- Feature gates: circuit implies state+operator, entanglement implies state, operator implies state
- hisab optional (feature-gated), tokio features trimmed

## [1.0.0] — 2026-03-30

### Added

- **operator**: CNOT, CZ, SWAP, Toffoli (CCX), Fredkin (CSWAP) gates
- **operator**: Controlled-U for arbitrary single-qubit gates
- **operator**: Rotation gates Rx(θ), Ry(θ), Rz(θ), Phase(φ)
- **state**: Projective measurement with state collapse (full and single-qubit)
- **state**: Born rule sampling for statistical measurement
- **state**: Bloch sphere representation (angles and vector)
- **circuit**: Two-qubit gate expansion with SWAP routing for non-adjacent qubits
- **circuit**: Three-qubit gate expansion with permutation routing
- **circuit**: Measurement gates with `execute_with_measurement`
- **circuit**: Text-based circuit visualization via `Display` trait
- **circuit**: Quantum teleportation protocol builder
- **circuit**: Superdense coding protocol builder
- **circuit**: Deutsch-Jozsa algorithm builder
- **circuit**: Grover's search algorithm builder
- **circuit**: Quantum Fourier Transform and inverse QFT
- **circuit**: VQE hardware-efficient ansatz builder
- **entanglement**: Schmidt decomposition and Schmidt rank
- **entanglement**: State tomography from Pauli expectations
- **entanglement**: Noise channels via Kraus operators
- **entanglement**: Depolarizing, amplitude damping, phase damping channels
- **entanglement**: Noise model composition
- **entanglement**: State fidelity, trace distance, partial transpose
- **entanglement**: Negativity, log-negativity, mutual information, entanglement of formation
- **entanglement**: Choi matrix representation, process fidelity, average gate fidelity
- **entanglement**: DensityMatrix::validate (Hermitian, PSD, trace-1 checks)
- **entanglement**: Kraus completeness validation in NoiseChannel::new
- **operator**: ZYZ Euler decomposition and reconstruction
- **operator**: KAK entangling structure estimation for two-qubit gates
- **operator**: SparseOperator (COO format) with apply, multiply, tensor_product
- **operator**: Rotation gates Rx, Ry, Rz, arbitrary Phase
- **safe**: QuantumBuilder — ownership-based circuit builder with compile-time no-cloning enforcement
- **safe**: Qubit (move-only), ClassicalBit types
- **dynamics**: Hamiltonian with optional Lindblad dissipators
- **dynamics**: Schrodinger evolution via matrix exponential
- **dynamics**: Lindblad master equation evolution (RK4 integrator)
- **dynamics**: expectation_value function
- **bridge**: Hisab interop (Complex, ComplexMatrix conversions, kronecker, eigenvalues, matrix_exp, commutator, anticommutator)
- **parallel**: Rayon-parallelized gate application (1/2/3-qubit, auto-threshold)
- **parallel**: Parallel Born-rule sampling
- **circuit**: Direct statevector simulation (10-58x faster than matrix expansion)
- **circuit**: Gate fusion and inverse cancellation in optimize()
- **circuit**: Periodic renormalization during long circuits
- **circuit**: Arbitrary basis measurement
- **state**: try_zero with OOM handling, most_probable, support_size, renormalize
- Prelude module for convenient imports
- Send+Sync compile-time trait assertions on all public types
- NORM_TOLERANCE constant for floating-point comparisons

### Changed

- Von Neumann entropy uses 2n×2n real embedding Jacobi (handles complex Hermitian matrices)
- `operator::apply()` uses direct slice access (no per-element bounds checking)
- `ai::register_agent()` sends api_key as Bearer token, checks HTTP status
- Lindblad integrator upgraded from Euler to RK4
- MAX_QUBITS raised from 24 to 28 (4 GiB state vectors)
- License identifier updated to SPDX `GPL-3.0-only`
- hisab dependency updated to 1.4.0 (optional, feature-gated)
- tokio features trimmed from "full" to "rt-multi-thread, macros"
- Feature gates: circuit implies state+operator, entanglement implies state

## [0.1.0] — 2026-03-24

### Added

- **state**: State vectors, |0⟩/|1⟩/|+⟩/|−⟩ basis states, superposition, tensor products, inner products, normalization validation
- **operator**: Quantum operators, Pauli-X/Y/Z, Hadamard, S/T phase gates, identity, dagger, multiply, tensor product, apply to state
- **entanglement**: Density matrices from pure states, trace, purity, von Neumann entropy, partial trace, Bell states (Φ±, Ψ±), concurrence
- **circuit**: Quantum circuits, gate sequences, single-qubit gate expansion, execution on initial states
- **error**: KanaError with domain-specific variants (DimensionMismatch, NotNormalized, NotUnitary, InvalidQubitIndex, IncompatibleSubsystems)
- **ai**: Daimon/hoosh client integration (feature-gated)
- **logging**: Structured logging via KANA_LOG (feature-gated)
- Infrastructure: CI/CD, deny.toml, codecov, benchmarks, Makefile
