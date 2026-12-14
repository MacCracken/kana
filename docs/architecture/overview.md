# Kana — Architecture Overview

## Module Tree

```
kana/
  state        — StateVector, measurement, Bloch sphere, Born sampling
  operator     — Operator, gates (Pauli, rotation, controlled), decompositions (ZYZ, KAK)
                 SparseOperator (COO format)
  entanglement — DensityMatrix, Bell states, entanglement measures (negativity, concurrence,
                 mutual information), noise channels (Kraus, depolarizing, damping),
                 Schmidt decomposition, tomography, Choi matrix, fidelity metrics
  circuit      — Circuit, Gate, direct statevector simulation,
                 optimization (fusion, operator-checked cancellation), algorithms
                 (Grover, QFT, VQE), OpenQASM 2.0 export, text visualization
  safe         — QuantumBuilder, Qubit (move-only), ClassicalBit — compile-time no-cloning
  dynamics     — Hamiltonian, Schrodinger evolution, Lindblad master equation (RK4),
                 expectation values
  bridge       — Hisab interop (Complex, ComplexMatrix conversions, kronecker, eigenvalues,
                 matrix_exp, commutator, anticommutator)
  parallel     — Rayon-parallelized gate application and sampling
  error        — KanaError (7 variants, non-exhaustive); traced constructors
  kernels      — (private) 1/2/3-qubit statevector kernels shared by circuit,
                 measurement and parallel
  linalg       — (private) complex matmul, determinant, cyclic complex Jacobi
                 eigen-solver, one-sided Jacobi singular values
  logging      — Structured tracing via KANA_LOG
  ai           — Daimon/hoosh client (feature-gated)
```

## Feature Flags

| Feature | Default | Implies | Description |
|---------|---------|---------|-------------|
| `state` | Yes | — | State vectors, measurement, Bloch sphere |
| `operator` | Yes | `state` | Quantum operators, gates, decompositions |
| `entanglement` | Yes | `state` | Density matrices, noise, entanglement measures |
| `circuit` | Yes | `state`, `operator` | Circuits, algorithms, safe builder |
| `hisab-bridge` | No | — | Hisab linear algebra interop |
| `parallel` | No | — | Rayon parallelism for large systems (module needs `operator`) |
| `ai` | No | — | Daimon/hoosh client |
| `logging` | No | — | Structured tracing |
| `full` | No | all | Everything |

## Design Principles

- **Direct statevector simulation**: Gates applied directly to amplitudes via bit-indexed pairs — O(2^n) per gate, not O(4^n) matrix expansion
- **Compile-time no-cloning**: `safe::Qubit` is move-only; rustc enforces the no-cloning theorem
- **Own the stack**: Complex arithmetic inline, Jacobi eigen-solver and SVD self-contained (`linalg`), hisab optional via bridge
- **Feature isolation**: Modules compile independently; `circuit` does not require `entanglement`. CI runs clippy on each feature set.
- **Numerical discipline**: NORM_TOLERANCE constant, periodic renormalization, RK4 for Lindblad, cyclic complex Jacobi for Hermitian eigenvalues (ADR-003), scaling-and-squaring for e^(−iHt)
- **Validated boundaries**: every public constructor and every `Deserialize` impl rejects non-finite values and inconsistent shapes; errors are emitted as `tracing` events

## Data Flow

```
User code
  |
  v
QuantumBuilder (safe) ──or──> Circuit (index-based)
  |                              |
  v                              v
Circuit                    execute_on / execute_with_measurement
  |                              |
  v                              v
Circuit::apply_gate ───────> StateVector (amplitudes modified in-place)
  |                              |
  kernels:                       |
  1q: split at the target bit,   |
      two lanes in lockstep      |
  2q/3q: enumerate 2^(n-k)       |
      groups by zero-bit         |
      insertion (branch-free)    |
  |                              v
  +──> parallel module ───> rayon over independent chunks (index insertion
                            per chunk); lane splitting only when a target is a
                            high qubit (if dim >= 1024 and feature enabled)
```

## Consumer Mapping

| Consumer | Uses |
|----------|------|
| joshua | Quantum simulation mode, agent quantum states |
| kiran | Quantum-aware game mechanics (via joshua) |

## Boundaries

| Domain | Owned by | NOT kana |
|--------|----------|----------|
| Complex linear algebra | hisab | kana uses via bridge |
| Quantum simulation scheduling | joshua | kana provides primitives |
| Quantum chemistry | future crate | kana is general QM |
