# Kana — Quantum Mechanics Simulation

> Sanskrit: कण (kana) — particle, atom

Quantum mechanics simulation for the AGNOS ecosystem. State vectors, Hilbert spaces, unitary operators, entanglement, and quantum circuit primitives.

Built on [hisab](https://crates.io/crates/hisab) for complex linear algebra and tensor products.

## Quick Start

```rust
use kana::state::StateVector;
use kana::operator::Operator;
use kana::entanglement;

// Create |0⟩ and apply Hadamard
let zero = StateVector::zero(1);
let h = Operator::hadamard();
let plus = h.apply(&zero).unwrap();
assert!((plus.probability(0).unwrap() - 0.5).abs() < 1e-10);

// Bell state entanglement
let bell = entanglement::bell_phi_plus();
let c = entanglement::concurrence_pure(&bell);
assert!((c - 1.0).abs() < 1e-10); // maximally entangled
```

## Features

| Feature | Default | Description |
|---------|---------|-------------|
| `state` | Yes | State vectors, measurement, sampling, Bloch sphere |
| `operator` | Yes | Unitary operators, gates, ZYZ/KAK analysis, sparse operators |
| `entanglement` | Yes | Density matrices, entanglement measures, noise channels, fidelity |
| `circuit` | Yes | Circuits, algorithms (Grover, QFT, VQE), OpenQASM 2.0 export, safe builder |
| `hisab-bridge` | No | Conversions to/from hisab `ComplexMatrix` |
| `parallel` | No | Rayon kernels for large statevectors (≥ 10 qubits) |
| `ai` | No | Daimon/hoosh AI integration |
| `logging` | No | Structured logging via `KANA_LOG` |
| `full` | No | All of the above |

## Architecture

```
kana
├── state         — StateVector, measurement, sampling, Bloch sphere
├── operator      — Operator, gates, ZYZ/KAK, SparseOperator
├── entanglement  — DensityMatrix, Bell states, measures, noise channels
├── circuit       — Circuit, Gate, execution, optimization, QASM export
├── safe          — QuantumBuilder (compile-time no-cloning)
├── dynamics      — Hamiltonian, Schrödinger and Lindblad evolution
├── bridge        — hisab interop (optional)
├── parallel      — rayon kernels (optional)
├── error         — KanaError
├── ai            — DaimonClient (optional)
└── logging       — Structured logging (optional)
```

## Consumers

- **joshua** — quantum simulation mode
- **kiran** — quantum-aware game mechanics (via joshua)

## Building

```bash
cargo build                    # default features
cargo build --all-features     # everything
cargo test --all-features      # full test suite
make check                     # fmt + clippy + test + audit
make bench                     # criterion benchmarks with history
```

## License

GPL-3.0 — see [LICENSE](LICENSE).
