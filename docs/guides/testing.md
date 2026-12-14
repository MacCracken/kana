# Kana — Testing Guide

## Running Tests

```bash
# Full suite (all features)
cargo test --all-features

# Default features only
cargo test

# Specific module
cargo test --all-features state::tests
cargo test --all-features operator::tests
cargo test --all-features entanglement::tests
cargo test --all-features circuit::tests
cargo test --all-features dynamics::tests
cargo test --all-features safe::tests
cargo test --all-features bridge::tests
cargo test --all-features parallel::tests
cargo test --all-features linalg::tests    # eigen-solver, SVD, determinant
cargo test --all-features kernels::tests   # gate kernels vs index-arithmetic reference

# Doc tests (includes compile_fail)
cargo test --all-features --doc

# Integration tests
cargo test --all-features --test integration
```

## Test Categories

### Unit Tests (per module)
- Gate correctness (Pauli algebra, involutions, controlled gates)
- Measurement determinism (fixed random values → predictable outcomes)
- Entanglement measures (Bell states, product states, known analytical values)
- Decomposition roundtrips (ZYZ → reconstruct → compare)
- Noise channel properties (trace preservation, purity reduction)
- Time evolution (unitarity, energy conservation, decay rates)

### Integration Tests (`tests/integration.rs`)
- Cross-module workflows (circuit → state → entanglement)
- Algorithm verification (Deutsch-Jozsa, Grover, QFT roundtrip)
- Noise on circuit outputs
- Bloch sphere ↔ tomography roundtrip

### Compile-Time Tests
- `safe::Qubit` no-cloning: `compile_fail` doctest verifies moved qubit cannot be reused
- Send+Sync assertions on all public types

### Property / Reference Tests (1.1.1)
- Kernels: every 1/2/3-qubit target ordering against explicit index arithmetic; rayon kernels at every parallelization level against the sequential ones
- Eigen-solver: reconstruction V Λ V† = A and orthonormal V for random Hermitian matrices up to 33×33
- ZYZ: 300 random unitaries plus special cases reconstruct exactly; KAK recovers Weyl coordinates under random local unitaries; known gates (CNOT, iSWAP, SWAP, √SWAP, CP) give the right CNOT count
- Fidelity: closed-form qubit formula, symmetry, multiplicativity over ⊗
- Lindblad: against a literal O(d⁴) RK4 reference and analytic amplitude damping
- QFT: equals the DFT matrix
- Validation: every constructor and `Deserialize` impl rejects NaN/∞ and inconsistent shapes

### Feature Matrix
CI runs `cargo clippy --no-default-features --features <set> --all-targets -D warnings` for each feature set (see `.github/workflows/ci.yml`), which catches code that only compiles or is only used under some features.

## Writing New Tests

```rust
#[test]
fn test_gate_preserves_normalization() {
    let gate = Operator::hadamard();
    let state = StateVector::zero(1);
    let result = gate.apply(&state).unwrap();
    assert!((result.norm() - 1.0).abs() < NORM_TOLERANCE);
}
```

## Benchmarks

```bash
# Full benchmark suite
cargo bench --all-features

# Specific group
cargo bench --all-features -- "circuit/"
cargo bench --all-features -- "entanglement/"

# Quick comparison
cargo bench --all-features -- --quick
```

### Benchmark Groups
- `state/` — creation, inner product, tensor product, probabilities
- `operator/` — gate creation, apply, multiply, dagger, tensor product
- `entanglement/` — Bell states, concurrence, density matrix, entropy
- `circuit/` — execution (1-3q), algorithms (QFT, Grover, VQE), fusion
- `noise/` — depolarizing, amplitude damping, phase damping
- `measurement/` — measure, measure_qubit, sample, Bloch vector
- `rotation/` — Rx creation, apply
- `circuit_scale/` — 9–16 qubit H layers, CNOT/Toffoli chains, 10-qubit QFT
- `measurement_scale/` — 1000 samples and single-qubit measurement on 10 qubits
- `entanglement_scale/` — 16×16 and 64×64 eigenvalues, mixed fidelity, 10-qubit Schmidt
- `dynamics/` — e^(−iHt), 2- and 3-qubit Lindblad evolution
- `decomposition/` — ZYZ, KAK
- `parallel/` — 18-qubit rayon kernels (low/high targets) and 10k-sample `sample_par` (needs `parallel`)
