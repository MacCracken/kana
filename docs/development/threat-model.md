# Kana — Threat Model

## Trust Boundaries

Kana is a library crate — all inputs come from calling code (joshua, kiran, or direct consumers). No network I/O in core modules. The `ai` module makes HTTP requests (feature-gated).

## Attack Surface

### Input Validation

- **StateVector::new**: Validates dimension (power of 2), finite amplitudes, normalization (within NORM_TOLERANCE)
- **Operator::new**: Validates dim > 0, element count = dim² (overflow-checked), finite elements
- **DensityMatrix::new**: Validates element count (overflow-checked) and finite elements. Optional `validate()` checks Hermiticity, trace-1, PSD (all NaN-safe)
- **NoiseChannel::new**: Validates finite elements and Kraus completeness (Σ E†E = I), NaN-safe
- **Deserialization**: `StateVector`, `Operator`, `DensityMatrix`, `NoiseChannel` and `Circuit` deserialize through `try_from` and run the same validation as their constructors (plus `num_qubits` consistency and gate-target checks). Before 1.1.1, untrusted JSON could build inconsistent values that panicked or silently mis-indexed later.
- **Circuit gate methods**: Validate qubit indices, target distinctness, operator dimensions (now also for single-qubit gates), and reserve the name `"M"` for measurements
- **Measurement**: Validates random values in [0, 1); never selects a zero-probability outcome
- **try_zero / execute**: Validates num_qubits in 1..=MAX_QUBITS, handles OOM gracefully; `Circuit::execute` no longer panics for 0 or > 28 qubits
- **Hamiltonian::evolve_density**: Validates steps > 0, finite time, dissipator dimensions and rates (a wrong-sized dissipator used to be read with the wrong stride)
- **parallel::apply_*_par**: Invalid targets or gate sizes leave the state unchanged and log `error!` instead of panicking

### Numerical Stability

- **Norm drift**: Periodic renormalization every 100 gates in circuit execution
- **Eigenvalue accuracy**: cyclic complex Jacobi, eigenvalue error ≤ ε·‖A‖_F (ADR-003)
- **Schmidt rank**: singular values by one-sided Jacobi, so rounding noise is not counted as entanglement
- **Matrix exponential**: eigen-decomposition for Hermitian H (unitary to rounding for any t); scaling and squaring otherwise
- **Lindblad integration**: RK4 (4th order) instead of Euler for stability
- **Tolerance**: NORM_TOLERANCE = 1e-10 used consistently across all checks; decompositions require ‖U†U − I‖ ≤ 1e-8
- **State fidelity**: Exact (Uhlmann) for all pairs

### Memory Safety

- No `unsafe` code in the entire crate
- MAX_QUBITS = 28 prevents overflow in 2^n dimension calculations
- `try_reserve_exact` used for large state vector allocation (OOM → Result, not panic)
- `tensor_product` uses `checked_mul` for dimension overflow protection
- SparseOperator bounds-checks all (row, col) entries

### Denial of Service

- Large qubit counts (>20) create multi-GB state vectors — bounded by MAX_QUBITS
- Jacobi eigen-solver and SVD bounded at 64 sweeps
- Matrix exponential: Hermitian H → one eigen-decomposition; otherwise at most 30 Taylor terms plus ≤ 61 squarings, ‖Ht‖₁ > 2⁶⁰ rejected
- No recursion in hot paths

### Dependency Risk

| Dependency | Type | Unsafe | I/O | Risk |
|------------|------|--------|-----|------|
| serde | Serialization | No | No | Low |
| thiserror | Error derive | No | No | Low |
| tracing | Logging | No | No | Low |
| hisab | Math (optional) | No | No | Low |
| rayon | Parallelism (optional) | Yes (internal) | No | Low |
| reqwest | HTTP (optional, rustls) | Yes (TLS) | Yes | Medium |

### AI Module (feature-gated)

- HTTP requests to configurable endpoints — no hardcoded URLs
- API key sent as Bearer token; `DaimonConfig`'s `Debug` redacts it, so it cannot leak through logs
- Response JSON validated before field access
- HTTP status checked before deserialization
- 30-second timeout on client
