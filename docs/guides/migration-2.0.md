# Migration from the Rust crate 1.1.1

What a call does differently is in [ADR 0006](../adr/0006-port-api-divergences.md). This is how it is written.

## The shape of a call

| Rust | Cyrius |
|---|---|
| `StateVector::zero(2)` | `var s: KanaStateVector; kana_state_init(&s); kana_state_zero(&s, 2, &err);` |
| `let t = op.apply(&s)?;` | `kana_operator_apply(&t, &op, &s, &err)` returns a code; `t` may be `s` |
| `fn f(..) -> Result<T>` | a code, the result through `out`, and `err`, which may be left out |
| `Option<(f64, f64)>` | 1 and the number at `out`, or 0; a probability is `(there, p)` |
| `Vec<(f64, f64)>`, `&[(f64, f64)]` | KanaComplexes at an address, and how many |
| `Vec<f64>`, `Vec<usize>` results | a `KanaBuf`: `.ptr` and `.len` |
| `drop` | `kana_<type>_drop` |
| `.clone()` | `kana_<type>_clone(&copy, &x)` |
| `serde_json` | `kana_<type>_to_json(&x, &buf)`, `kana_<type>_from_json(&x, bytes, n, &err)`: the same documents |
| `err.to_string()` | `kana_error_display(&err, &buf)`: the same text |

## Types

| Rust | Cyrius | Prefix |
|---|---|---|
| `StateVector` | `KanaStateVector` | `kana_state_` |
| `Operator`, `SparseOperator` | `KanaOperator`, `KanaSparseOperator` | `kana_operator_`, `kana_sparse_` |
| `KakDecomposition` | `KanaKak` (`x`, `y`, `z`, `cnot_count`) | |
| `(α, β, γ, δ)` of `zyz_decomposition` | `KanaZyz` | |
| `DensityMatrix` | `KanaDensityMatrix` | `kana_density_` |
| `NoiseChannel` | `KanaNoiseChannel` | `kana_channel_` |
| `Circuit`, `Gate` | `KanaCircuit`, `KanaGate` | `kana_circuit_`, `kana_gate_` |
| `(usize, usize)` measurements | `KanaMeasurement` (`qubit`, `bit`) | |
| `Hamiltonian` | `KanaHamiltonian` | `kana_hamiltonian_` |
| `QuantumBuilder`, `Qubit`, `ClassicalBit` | `KanaQuantumBuilder`, `KanaQubit`, `KanaClassicalBit` | `kana_builder_` |
| `KanaError` | `KanaError`, with `KANA_ERR_*` in `code` | `kana_error_` |

The free functions of `entanglement` and `dynamics` are `kana_` and their name: `kana_negativity`, `kana_expectation_value`.

## Oracles

```cyrius
fn marks_11(ctx, call: *KanaOracleCall): i64 {
    return kana_circuit_cz(call.circuit, load64(call.qubits), load64(call.qubits + 1));
}
kana_circuit_grover(&c, 2, 1, &marks_11, 0, &err);
```

`call.qubits` is a `*i64`, so `+ 1` is the next qubit. A code other than 0 ends the build and is returned.

## Not carried

`bridge`, until after the port. `zero`'s panic, `Debug`, `prelude`, and the Cargo features: the core bundle has all of them, and a program
pays for what it calls.
