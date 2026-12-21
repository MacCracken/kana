# Kana — Development Roadmap

> Quantum mechanics simulation for AGNOS

## V0.1 — Foundation ✓

- [x] State vectors (computational basis, superposition, tensor products)
- [x] Quantum operators (Pauli, Hadamard, S, T, identity)
- [x] Operator algebra (multiply, dagger, tensor product)
- [x] Entanglement (Bell states, concurrence, density matrices)
- [x] Partial trace for bipartite systems
- [x] Von Neumann entropy
- [x] Quantum circuits (single-qubit gates)
- [x] Error types, logging, AI integration scaffold

## V0.2 — Multi-Qubit Gates & Measurement ✓

- [x] CNOT, CZ, SWAP gates
- [x] Toffoli (CCX), Fredkin (CSWAP) gates
- [x] Controlled-U (arbitrary controlled gate)
- [x] Measurement (projective, computational basis, single-qubit)
- [x] Born rule sampling
- [x] Circuit visualization (text-based)

## V0.3 — Advanced State Operations ✓

- [x] Schmidt decomposition
- [x] Quantum teleportation protocol
- [x] Superdense coding
- [x] Bloch sphere representation (angles + vector)
- [x] State tomography helpers

## V0.4 — Quantum Algorithms ✓

- [x] Deutsch-Jozsa algorithm
- [x] Grover's search
- [x] Quantum Fourier transform
- [x] Inverse QFT
- [x] VQE ansatz (hardware-efficient)
- [x] Rotation gates (Rx, Ry, Rz, Phase)

## V0.5 — Noise & Decoherence ✓

- [x] Kraus operators (general noise channels)
- [x] Depolarizing channel
- [x] Amplitude damping
- [x] Phase damping
- [x] Noise model composition

## V1.0 — Stable Release

- [x] API review and stabilization
- [x] Feature audit
- [x] Complete test coverage (139+ tests)
- [x] Performance benchmarks (35+ benchmarks)
- [x] Cleanliness: fmt, clippy, audit, deny all clean

## Post-V1 — Performance & Scale

- [x] Statevector simulation via index permutation (1/2/3-qubit direct application)
- [x] Parallel operator application (rayon, feature-gated, auto-threshold at 10+ qubits)
- [x] Sparse operator representation (SparseOperator with COO format, apply, multiply, tensor_product)
- [x] Gate fusion / circuit optimization pass (`optimize()` fuses adjacent 1q gates)
- [x] Large state vector support (MAX_QUBITS=28, try_zero with OOM handling, most_probable, support_size)
- [x] Profile-guided optimization (`#[inline]` on hot paths, PGO build script in Makefile, branchless attempted but branch predictor wins at small qubit counts)

## V1.1 — Industry Standard ✓

- [x] OpenQASM 2.0 export (`Circuit::to_qasm()`)
- [x] Prelude module, Send+Sync assertions, full docs/ADRs/examples
- [x] KanaError Clone, Serialize on NoiseChannel/Hamiltonian

## V1.1.1 — P(-1) Audit ✓

- [x] Toolchain 1.100 (MSRV), edition 2024, dependencies at latest; reqwest 0.13 (rustls), tokio dropped, hisab `num` only
- [x] Correctness sweep: Grover n ≥ 4, KAK CNOT count/coefficients, ZYZ branch, exact mixed fidelity, Schmidt rank noise, QASM export, expm for large ‖Ht‖, Lindblad dissipator validation, measurement edge cases, Bloch NaN, cswap handles
- [x] Validated deserialization for all core types; NaN/∞ rejected at every constructor
- [x] Shared statevector kernels (`kernels`: lanes for 1q, zero-bit insertion for 2q/3q) and linear algebra (`linalg`); in-place rayon kernels
- [x] `tracing`: traced error constructors, trace spans on expensive entry points
- [x] Scale benchmarks (circuits to 18 qubits, eigen 64×64, dynamics, sampling)

## V2.0 — The port to Cyrius

- [x] Every module but the hisab bridge, with 280 of 1.1.1's 291 tests ported; 10 wait with the bridge, and one has no counterpart
- [x] The truth gate: 24 functions against their exact values, the same bits on three targets
- [x] Seven results repaired where 1.1.1 lost digits or was wrong ([ADR 0006](../adr/0006-port-api-divergences.md))
- [x] Builder handles that are of one builder; `parallel` functions that return their error
- [x] The release: the tag `2.0.0`
- [x] The audit after it, and its repairs: 2.0.1
- [x] The hisab bridge, as a bundle of its own: V2.1
- [ ] joshua and kiran

## V2.1 — The hisab bridge

1.1.1's `bridge.rs` on hisab 3.5.0, the Cyrius library ([ADR 0008](../adr/0008-hisab-bridge.md)).

- [x] `dist/kana-bridge.cyr`: 14 of its 17 functions. Complex numbers, vectors, states, operators and density matrices to hisab's types
  and back; the Kronecker product, the exponential, the commutator and the anticommutator, which hisab works out
- [x] hisab as a test-scope dependency at the release tag: the core stands on the stdlib alone
- [x] The four operations in the truth gate, 213 rows; 8 of the module's 10 tests; a sixth example, on three targets; `tests/bridge.bcyr`
- [ ] **What is still in Rust only**: hisab 1.4.0, the Rust crate, has these, and the Cyrius hisab does not yet, 3.6.0 included. Asked of
  hisab on 2026-12-21, in its checkout:
  `docs/development/issues/2026-12-21-no-complex-hermitian-eigen-or-unitary-hermitian-checks.md`.
  Its roadmap had the eigenvalues alone, D161, waiting for a consumer to ask. Each comes to the bridge when hisab has it, with its held test:
  - [ ] `is_unitary(op, tol)`: hisab's `ComplexMatrix::is_unitary`, ‖U†U − I‖_F < tol, false for a matrix that is not square.
    `test_is_unitary_hadamard`
  - [ ] `is_hermitian(rho, tol)`: hisab's `ComplexMatrix::is_hermitian`, |a_rc − ā_cr|² ≤ tol² for every r ≤ c
  - [ ] `eigenvalues_hermitian(rho)`: hisab's `eigen_hermitian(m, 1e-12, 1000)`, complex Jacobi rotations, in the truth gate beside kana's
    own. `test_eigenvalues_pure_state`
- [x] The bridge's benches in `bench-history.csv`, run on a quiet machine; kana's 62 the same as 2.0.1's at the median

## V2.1.1 — hisab 3.6.0

hisab 3.6.0, its move to cyrius 6.7.24 and more repairs.

- [x] `[deps.hisab] tag` to 3.6.0
- [x] No hisab warning left for `scripts/gates.sh` to pass: `HISAB_OWN` is gone
- [x] `tests/bridge.tcyr` holds hisab's cap and its ComplexMatrix layout: neither moved
- [x] The gates: the truth gate's rows of the bridge pass, and the digest is 2.1.0's: hisab's arithmetic did not change a bit
- [x] The benches beside 2.1.0's, on a quiet machine: 1.007 at the median, within what one tree differs from itself

## V2.x — Advanced Compilation & Simulation

Each with its own ADR and truth rows.

- [ ] Mixed-state concurrence (Wootters formula)
- [ ] Steady-state Lindblad solver
- [ ] Monte Carlo wave function trajectories
- [ ] POVM / generalized measurement
- [ ] Multi-qubit MLE tomography
- [ ] Full KAK decomposition with local unitaries (1.1.1 computes exact Weyl coordinates and CNOT count, not A₁, A₂, B₁, B₂)
- [ ] Synthesis of general 2-qubit unitaries for QASM export (today: `// unsupported` comment)
- [ ] Commutation analysis in optimizer
- [ ] SIMD-optimized amplitude pair iteration
- [ ] DAG-based circuit IR + pass manager (feature: `compile`)
- [ ] Stabilizer tableau simulator, Gottesman-Knill (feature: `stabilizer`)
- [ ] MPS / tensor network simulation backend (feature: `tensor-sim`)
- [ ] OpenQASM 3.0 parser + importer (feature: `qasm-import`)
- [ ] Auto-differentiation for VQE/QAOA (feature: `autodiff`, via hisab bridge)

## Consumer Mapping

| Consumer | Uses |
|----------|------|
| joshua | Quantum simulation mode, agent quantum states |
| kiran | Quantum-aware game mechanics (via joshua) |

## Boundaries

| Domain | Owned by | NOT kana |
|--------|----------|----------|
| Complex linear algebra | hisab | kana's bridge hands hisab its operators; the core has the few kernels it stands on |
| Quantum simulation scheduling | joshua | kana provides primitives only |
| Quantum chemistry | future crate | kana is general QM, not molecular |
