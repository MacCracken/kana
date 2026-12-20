# Benchmarks: Rust 1.1.1 and Cyrius

Every criterion bench of 1.1.1 has a twin with the same inputs in `tests/kana.bcyr` or `tests/parallel.bcyr`. The Rust column is its
last recorded run, and nothing runs Rust again. The Cyrius column is the least of 15 windows over several rounds.

**Speed is measured and not gated**, as in every port of the family. What the ratios come from: the code generator keeps values in
memory where rustc keeps them in registers and uses SIMD; an allocation is some 40 ns; and the transcendentals are correctly rounded.

The run of 2026-12-20 was taken while other work kept the machine busy (a load average near 20 on 16 threads), so its Cyrius times are too
high: the same benches gave about half of some of them in a quieter moment. Take it again on an idle machine with
`bash scripts/bench-history.sh`, then delete this paragraph.

<!-- table -->
Run 2026-12-20T11:25:16Z. The median ratio is 13.4, the least 2.3 and the most 38.5.

| Bench | Rust 1.1.1 | Cyrius | Ratio |
|---|---:|---:|---:|
| `state/zero_1q` | 20 ns | 161 ns | 8.1 |
| `state/zero_4q` | 22 ns | 227 ns | 10.3 |
| `state/zero_8q` | 65 ns | 1.40 µs | 21.4 |
| `state/plus` | 14 ns | 181 ns | 12.6 |
| `state/inner_product_1q` | 8.3 ns | 71 ns | 8.6 |
| `state/probabilities_4q` | 18 ns | 380 ns | 21.3 |
| `state/tensor_product_1q` | 27 ns | 255 ns | 9.5 |
| `operator/hadamard_create` | 14 ns | 204 ns | 14.1 |
| `operator/hadamard_apply_1q` | 24 ns | 283 ns | 11.6 |
| `operator/multiply_2x2` | 19 ns | 339 ns | 17.4 |
| `operator/dagger_2x2` | 11 ns | 240 ns | 21.5 |
| `operator/tensor_product_2x2` | 45 ns | 469 ns | 10.3 |
| `operator/cnot_create` | 24 ns | 270 ns | 11.1 |
| `operator/cnot_apply_2q` | 38 ns | 508 ns | 13.4 |
| `entanglement/bell_phi_plus` | 15 ns | 45 ns | 3.0 |
| `entanglement/concurrence_pure` | 3.0 ns | 62 ns | 20.6 |
| `entanglement/density_matrix_2q` | 31 ns | 491 ns | 15.8 |
| `entanglement/partial_trace_2q` | 20 ns | 305 ns | 15.2 |
| `entanglement/purity_2q` | 8.0 ns | 148 ns | 18.5 |
| `entanglement/von_neumann_entropy_2x2` | 43 ns | 625 ns | 14.5 |
| `entanglement/von_neumann_entropy_4x4` | 147 ns | 1.67 µs | 11.3 |
| `circuit/execute_1q_1gate` | 35 ns | 372 ns | 10.5 |
| `circuit/execute_2q_2gate` | 46 ns | 561 ns | 12.1 |
| `circuit/execute_3q_3gate` | 71 ns | 940 ns | 13.3 |
| `circuit/bell_circuit_2q` | 53 ns | 931 ns | 17.6 |
| `circuit/cnot_non_adjacent_3q` | 74 ns | 1.06 µs | 14.3 |
| `circuit/qft_3q` | 182 ns | 3.10 µs | 17.0 |
| `circuit/toffoli_3q` | 79 ns | 1.34 µs | 16.9 |
| `circuit/10_gates_1q_unfused` | 95 ns | 1.31 µs | 13.7 |
| `circuit/10_gates_1q_fused` | 28 ns | 246 ns | 8.8 |
| `circuit/grover_2q` | 258 ns | 3.60 µs | 13.9 |
| `circuit/vqe_2q_1layer` | 80 ns | 1.36 µs | 17.1 |
| `noise/depolarizing_apply` | 124 ns | 1.54 µs | 12.5 |
| `noise/amplitude_damping_apply` | 66 ns | 843 ns | 12.8 |
| `noise/phase_damping_apply` | 67 ns | 838 ns | 12.5 |
| `measurement/measure_1q` | 18 ns | 267 ns | 14.9 |
| `measurement/measure_qubit_2q` | 18 ns | 307 ns | 16.7 |
| `measurement/sample_1q_100` | 161 ns | 3.60 µs | 22.4 |
| `measurement/bloch_vector` | 8.2 ns | 61 ns | 7.5 |
| `rotation/rx_create` | 25 ns | 376 ns | 14.9 |
| `rotation/rx_apply_1q` | 25 ns | 325 ns | 13.1 |
| `circuit_scale/h_layer_9q` | 5.92 µs | 62.92 µs | 10.6 |
| `circuit_scale/h_layer_16q` | 696.10 µs | 13.52 ms | 19.4 |
| `circuit_scale/h_cnot_chain_16q` | 1.67 ms | 17.46 ms | 10.5 |
| `circuit_scale/h_toffoli_chain_12q` | 237.86 µs | 704.93 µs | 3.0 |
| `circuit_scale/qft_10q` | 186.57 µs | 437.40 µs | 2.3 |
| `measurement_scale/sample_10q_1000` | 12.67 µs | 84.04 µs | 6.6 |
| `measurement_scale/measure_qubit_10q` | 1.08 µs | 22.89 µs | 21.2 |
| `entanglement_scale/eigenvalues_16x16` | 3.37 µs | 39.86 µs | 11.8 |
| `entanglement_scale/eigenvalues_64x64` | 216.12 µs | 2.83 ms | 13.1 |
| `entanglement_scale/state_fidelity_mixed_4x4` | 1.58 µs | 26.20 µs | 16.6 |
| `entanglement_scale/schmidt_10q_32x32` | 133.40 µs | 2.02 ms | 15.1 |
| `dynamics/evolution_operator_4x4` | 532 ns | 5.87 µs | 11.0 |
| `dynamics/lindblad_2q_100steps` | 83.87 µs | 1.26 ms | 15.0 |
| `dynamics/lindblad_3q_20steps` | 82.60 µs | 1.41 ms | 17.1 |
| `decomposition/zyz_hadamard` | 79 ns | 910 ns | 11.6 |
| `decomposition/kak_cnot` | 964 ns | 13.48 µs | 14.0 |
| `parallel/apply_1q_par_18q_low` | 130.42 µs | 2.88 ms | 22.1 |
| `parallel/apply_1q_par_18q_high` | 47.83 µs | 1.84 ms | 38.5 |
| `parallel/apply_2q_par_18q` | 233.06 µs | 866.35 µs | 3.7 |
| `parallel/apply_3q_par_18q` | 274.17 µs | 653.21 µs | 2.4 |
| `parallel/sample_par_18q_10000` | 1.02 ms | 7.36 ms | 7.2 |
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
