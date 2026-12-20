# Kana — Quantum Mechanics Simulation

> Sanskrit: कण (kana) — particle, atom

Quantum mechanics simulation for the AGNOS ecosystem, in [Cyrius](https://github.com/MacCracken/cyrius): state vectors, operators, entanglement,
circuits, noise and time evolution, on the language's standard library alone.

## Quick Start

```cyrius
include "dist/kana.cyr"

fn main(): i64 {
    alloc_init();
    var c: KanaCircuit;
    var s: KanaStateVector;
    kana_circuit_init(&c, 2);
    kana_state_init(&s);
    kana_circuit_hadamard(&c, 0);
    kana_circuit_cnot(&c, 0, 1);
    kana_circuit_execute(&s, &c);                                        # (|00⟩ + |11⟩)/√2
    var e: f64 = kana_concurrence_pure(kana_state_amplitudes(&s), 4);    # 1: as entangled as can be
    kana_state_drop(&s);
    kana_circuit_drop(&c);
    return 0;
}
```

[Getting started](docs/guides/getting-started.md) has the rest, and [`docs/examples/`](docs/examples/) whole programs.

## What it has

| | |
|---|---|
| **States** | products, Born-rule measurement in any basis, sampling, the Bloch sphere |
| **Operators** | the standard gates, ZYZ angles, KAK (Weyl) coordinates and CNOT counts, sparse operators |
| **Entanglement** | density matrices, entropy, fidelity, trace distance, negativity, mutual information, Schmidt coefficients, tomography |
| **Noise** | Kraus channels, depolarizing, amplitude and phase damping, Choi matrices, process fidelity |
| **Circuits** | up to 28 qubits, an optimizer, Deutsch–Jozsa, Grover, the Fourier transform, an ansatz, OpenQASM 2.0, diagrams |
| **Dynamics** | e^(−iHt), and Lindblad's equation |
| **A safe builder** | qubit handles that a gate uses up: no qubit is cloned |
| **JSON** | for every type, as the Rust crate 1.x wrote it |

Three bundles more, for programs that want them: `dist/kana-parallel.cyr` puts large registers on threads, `dist/kana-ai.cyr` registers with
daimon, and `dist/kana-bridge.cyr` hands kana's states and operators to [hisab](https://github.com/MacCracken/hisab) and back.

## Accuracy

Every numeric function is held to its exact value, worked out in 256-bit arithmetic from its definition: 2,186 calls of 28 functions, each within
16 units of what its input determines, and 92 % within one. Results are the same **to the last bit** on x86_64 Linux, x86_64 Windows and aarch64.
[How](docs/adr/0005-truth-gate.md).

## From the Rust crate

Kana was a Rust crate up to 1.1.1, which stays on crates.io. [Migration](docs/guides/migration-2.0.md), [what changed](docs/adr/0006-port-api-divergences.md),
and [what it costs](docs/benchmarks-rust-v-cyrius.md). The conversions to hisab's types came in 2.1.0, but for three functions that hisab
does not have yet.

## Consumers

- **joshua** — quantum simulation mode
- **kiran** — quantum-aware game mechanics (via joshua)

## Building

```bash
cyrius deps                   # vendors the standard library's modules
cyrius test                   # see docs/guides/testing.md for the corpus that the truth gate reads
bash scripts/gates.sh         # every check, on three targets
```

## License

GPL-3.0 — see [LICENSE](LICENSE).
