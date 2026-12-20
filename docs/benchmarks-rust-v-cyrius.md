# Benchmarks: Rust 1.1.1 and Cyrius

Every criterion bench of 1.1.1 has a twin with the same inputs in `tests/kana.bcyr` or `tests/parallel.bcyr`. The Rust column is its
last recorded run, and nothing runs Rust again. The Cyrius column is the least of 15 windows over several rounds.

**Speed is measured and not gated**, as in every port of the family. What the ratios come from: the code generator keeps values in
memory where rustc keeps them in registers and uses SIMD; an allocation takes tens of ns; and the transcendentals are correctly rounded.

Take it on an idle machine, with `bash scripts/bench-history.sh`: the first run in `bench-history.csv`, at 11:25 on 2026-12-20, had a load of 20
beside it and says more than twice as much.

<!-- table -->
Run 2026-12-20T22:25:11Z. The median ratio is 5.8, the least 1.0 and the most 10.2.

| Bench | Rust 1.1.1 | Cyrius | Ratio |
|---|---:|---:|---:|
| `state/zero_1q` | 20 ns | 75 ns | 3.8 |
| `state/zero_4q` | 22 ns | 118 ns | 5.4 |
| `state/zero_8q` | 65 ns | 567 ns | 8.7 |
| `state/plus` | 14 ns | 84 ns | 5.9 |
| `state/inner_product_1q` | 8.3 ns | 28 ns | 3.4 |
| `state/probabilities_4q` | 18 ns | 157 ns | 8.8 |
| `state/tensor_product_1q` | 27 ns | 109 ns | 4.0 |
| `operator/hadamard_create` | 14 ns | 96 ns | 6.6 |
| `operator/hadamard_apply_1q` | 24 ns | 140 ns | 5.7 |
| `operator/multiply_2x2` | 19 ns | 141 ns | 7.2 |
| `operator/dagger_2x2` | 11 ns | 108 ns | 9.7 |
| `operator/tensor_product_2x2` | 45 ns | 202 ns | 4.4 |
| `operator/cnot_create` | 24 ns | 135 ns | 5.5 |
| `operator/cnot_apply_2q` | 38 ns | 218 ns | 5.7 |
| `entanglement/bell_phi_plus` | 15 ns | 19 ns | 1.3 |
| `entanglement/concurrence_pure` | 3.0 ns | 24 ns | 8.0 |
| `entanglement/density_matrix_2q` | 31 ns | 221 ns | 7.1 |
| `entanglement/partial_trace_2q` | 20 ns | 150 ns | 7.5 |
| `entanglement/purity_2q` | 8.0 ns | 82 ns | 10.2 |
| `entanglement/von_neumann_entropy_2x2` | 43 ns | 278 ns | 6.5 |
| `entanglement/von_neumann_entropy_4x4` | 147 ns | 734 ns | 5.0 |
| `circuit/execute_1q_1gate` | 35 ns | 173 ns | 4.9 |
| `circuit/execute_2q_2gate` | 46 ns | 253 ns | 5.5 |
| `circuit/execute_3q_3gate` | 71 ns | 408 ns | 5.8 |
| `circuit/bell_circuit_2q` | 53 ns | 405 ns | 7.7 |
| `circuit/cnot_non_adjacent_3q` | 74 ns | 492 ns | 6.6 |
| `circuit/qft_3q` | 182 ns | 1.30 µs | 7.1 |
| `circuit/toffoli_3q` | 79 ns | 599 ns | 7.5 |
| `circuit/10_gates_1q_unfused` | 95 ns | 582 ns | 6.1 |
| `circuit/10_gates_1q_fused` | 28 ns | 129 ns | 4.6 |
| `circuit/grover_2q` | 258 ns | 1.51 µs | 5.8 |
| `circuit/vqe_2q_1layer` | 80 ns | 571 ns | 7.1 |
| `noise/depolarizing_apply` | 124 ns | 588 ns | 4.8 |
| `noise/amplitude_damping_apply` | 66 ns | 336 ns | 5.1 |
| `noise/phase_damping_apply` | 67 ns | 335 ns | 5.0 |
| `measurement/measure_1q` | 18 ns | 112 ns | 6.2 |
| `measurement/measure_qubit_2q` | 18 ns | 127 ns | 6.9 |
| `measurement/sample_1q_100` | 161 ns | 1.45 µs | 9.0 |
| `measurement/bloch_vector` | 8.2 ns | 30 ns | 3.7 |
| `rotation/rx_create` | 25 ns | 186 ns | 7.4 |
| `rotation/rx_apply_1q` | 25 ns | 141 ns | 5.7 |
| `circuit_scale/h_layer_9q` | 5.92 µs | 25.18 µs | 4.3 |
| `circuit_scale/h_layer_16q` | 696.10 µs | 5.54 ms | 8.0 |
| `circuit_scale/h_cnot_chain_16q` | 1.67 ms | 7.44 ms | 4.5 |
| `circuit_scale/h_toffoli_chain_12q` | 237.86 µs | 301.28 µs | 1.3 |
| `circuit_scale/qft_10q` | 186.57 µs | 182.09 µs | 1.0 |
| `measurement_scale/sample_10q_1000` | 12.67 µs | 39.12 µs | 3.1 |
| `measurement_scale/measure_qubit_10q` | 1.08 µs | 9.79 µs | 9.1 |
| `entanglement_scale/eigenvalues_16x16` | 3.37 µs | 17.38 µs | 5.2 |
| `entanglement_scale/eigenvalues_64x64` | 216.12 µs | 1.22 ms | 5.6 |
| `entanglement_scale/state_fidelity_mixed_4x4` | 1.58 µs | 12.09 µs | 7.6 |
| `entanglement_scale/schmidt_10q_32x32` | 133.40 µs | 1.00 ms | 7.5 |
| `dynamics/evolution_operator_4x4` | 532 ns | 2.78 µs | 5.2 |
| `dynamics/lindblad_2q_100steps` | 83.87 µs | 517.26 µs | 6.2 |
| `dynamics/lindblad_3q_20steps` | 82.60 µs | 583.24 µs | 7.1 |
| `decomposition/zyz_hadamard` | 79 ns | 407 ns | 5.2 |
| `decomposition/kak_cnot` | 964 ns | 5.69 µs | 5.9 |
| `parallel/apply_1q_par_18q_low` | 130.42 µs | 662.16 µs | 5.1 |
| `parallel/apply_1q_par_18q_high` | 47.83 µs | 373.56 µs | 7.8 |
| `parallel/apply_2q_par_18q` | 233.06 µs | 253.05 µs | 1.1 |
| `parallel/apply_3q_par_18q` | 274.17 µs | 342.31 µs | 1.2 |
| `parallel/sample_par_18q_10000` | 1.02 ms | 3.37 ms | 3.3 |
<!-- end -->

## What was measured on the way

- **SIMD does not pay for a gate.** The one-qubit kernel as scalars, with an amplitude in an `f64v2` and with two in an `f64v4` gives
  the same bits, at 442, 576 and 500 µs a gate on 16 qubits (`scripts/probes/p1_kernels.bcyr`): building the swapped vector that a
  complex product needs costs more than the wider arithmetic saves.
- **A gate is a pair.** Every controlled gate, SWAP, Toffoli and Fredkin changes at most two amplitudes of a group. Working on those
  alone takes 0.44 of the time of the general kernel on a chain of CNOTs, 0.55 on one of Toffolis, and 0.48 on a transform of ten
  qubits. Up to five qubits finding the pair costs more than it saves, and the general kernel is used.
- **Threads pay late.** Starting one costs about 0.2 ms, so one is started for every 32,768 groups: none below 17 qubits. With all 16
  threads on 16 qubits a gate took twice the time of one thread.
- **Collapse and Kraus operators are mostly 0.** Passing over their zeros takes 0.53 of the time for three qubits with three
  dissipators.

These four were timed old against new in turn, on a host that another program was using; their ratios hold, and not their absolute times.
