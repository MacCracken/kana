# Benchmarks: Rust 1.1.1 and Cyrius

Every criterion bench of 1.1.1 has a twin with the same inputs in `tests/kana.bcyr` or `tests/parallel.bcyr`. The Rust column is its
last recorded run, and nothing runs Rust again. The Cyrius column is the least of 15 windows over several rounds.

**Speed is measured and not gated**, as in every port of the family. What the ratios come from: the code generator keeps values in
memory where rustc keeps them in registers and uses SIMD; an allocation takes tens of ns; and the transcendentals are correctly rounded.

Take it on an idle machine, with `bash scripts/bench-history.sh`: the first run in `bench-history.csv`, at 11:25 on 2026-12-20, had a load of 20
beside it and says more than twice as much.

<!-- table -->
Run 2026-12-21T15:43:19Z. The median ratio is 5.8, the least 1.0 and the most 10.4.

| Bench | Rust 1.1.1 | Cyrius | Ratio |
|---|---:|---:|---:|
| `state/zero_1q` | 20 ns | 76 ns | 3.8 |
| `state/zero_4q` | 22 ns | 102 ns | 4.6 |
| `state/zero_8q` | 65 ns | 573 ns | 8.8 |
| `state/plus` | 14 ns | 81 ns | 5.7 |
| `state/inner_product_1q` | 8.3 ns | 30 ns | 3.6 |
| `state/probabilities_4q` | 18 ns | 158 ns | 8.9 |
| `state/tensor_product_1q` | 27 ns | 107 ns | 4.0 |
| `operator/hadamard_create` | 14 ns | 95 ns | 6.6 |
| `operator/hadamard_apply_1q` | 24 ns | 139 ns | 5.7 |
| `operator/multiply_2x2` | 19 ns | 138 ns | 7.1 |
| `operator/dagger_2x2` | 11 ns | 102 ns | 9.1 |
| `operator/tensor_product_2x2` | 45 ns | 208 ns | 4.6 |
| `operator/cnot_create` | 24 ns | 120 ns | 4.9 |
| `operator/cnot_apply_2q` | 38 ns | 225 ns | 5.9 |
| `entanglement/bell_phi_plus` | 15 ns | 19 ns | 1.3 |
| `entanglement/concurrence_pure` | 3.0 ns | 26 ns | 8.6 |
| `entanglement/density_matrix_2q` | 31 ns | 201 ns | 6.5 |
| `entanglement/partial_trace_2q` | 20 ns | 140 ns | 7.0 |
| `entanglement/purity_2q` | 8.0 ns | 83 ns | 10.4 |
| `entanglement/von_neumann_entropy_2x2` | 43 ns | 282 ns | 6.6 |
| `entanglement/von_neumann_entropy_4x4` | 147 ns | 739 ns | 5.0 |
| `circuit/execute_1q_1gate` | 35 ns | 170 ns | 4.8 |
| `circuit/execute_2q_2gate` | 46 ns | 248 ns | 5.3 |
| `circuit/execute_3q_3gate` | 71 ns | 409 ns | 5.8 |
| `circuit/bell_circuit_2q` | 53 ns | 407 ns | 7.7 |
| `circuit/cnot_non_adjacent_3q` | 74 ns | 495 ns | 6.7 |
| `circuit/qft_3q` | 182 ns | 1.32 µs | 7.2 |
| `circuit/toffoli_3q` | 79 ns | 620 ns | 7.8 |
| `circuit/10_gates_1q_unfused` | 95 ns | 585 ns | 6.1 |
| `circuit/10_gates_1q_fused` | 28 ns | 124 ns | 4.4 |
| `circuit/grover_2q` | 258 ns | 1.52 µs | 5.9 |
| `circuit/vqe_2q_1layer` | 80 ns | 578 ns | 7.2 |
| `noise/depolarizing_apply` | 124 ns | 609 ns | 4.9 |
| `noise/amplitude_damping_apply` | 66 ns | 350 ns | 5.3 |
| `noise/phase_damping_apply` | 67 ns | 351 ns | 5.2 |
| `measurement/measure_1q` | 18 ns | 115 ns | 6.4 |
| `measurement/measure_qubit_2q` | 18 ns | 128 ns | 7.0 |
| `measurement/sample_1q_100` | 161 ns | 1.47 µs | 9.1 |
| `measurement/bloch_vector` | 8.2 ns | 31 ns | 3.8 |
| `rotation/rx_create` | 25 ns | 190 ns | 7.5 |
| `rotation/rx_apply_1q` | 25 ns | 145 ns | 5.8 |
| `circuit_scale/h_layer_9q` | 5.92 µs | 26.17 µs | 4.4 |
| `circuit_scale/h_layer_16q` | 696.10 µs | 5.66 ms | 8.1 |
| `circuit_scale/h_cnot_chain_16q` | 1.67 ms | 7.56 ms | 4.5 |
| `circuit_scale/h_toffoli_chain_12q` | 237.86 µs | 305.12 µs | 1.3 |
| `circuit_scale/qft_10q` | 186.57 µs | 179.09 µs | 1.0 |
| `measurement_scale/sample_10q_1000` | 12.67 µs | 39.20 µs | 3.1 |
| `measurement_scale/measure_qubit_10q` | 1.08 µs | 9.33 µs | 8.6 |
| `entanglement_scale/eigenvalues_16x16` | 3.37 µs | 17.13 µs | 5.1 |
| `entanglement_scale/eigenvalues_64x64` | 216.12 µs | 1.22 ms | 5.6 |
| `entanglement_scale/state_fidelity_mixed_4x4` | 1.58 µs | 11.85 µs | 7.5 |
| `entanglement_scale/schmidt_10q_32x32` | 133.40 µs | 996.61 µs | 7.5 |
| `dynamics/evolution_operator_4x4` | 532 ns | 2.77 µs | 5.2 |
| `dynamics/lindblad_2q_100steps` | 83.87 µs | 513.12 µs | 6.1 |
| `dynamics/lindblad_3q_20steps` | 82.60 µs | 582.63 µs | 7.1 |
| `decomposition/zyz_hadamard` | 79 ns | 400 ns | 5.1 |
| `decomposition/kak_cnot` | 964 ns | 5.67 µs | 5.9 |
| `parallel/apply_1q_par_18q_low` | 130.42 µs | 650.27 µs | 5.0 |
| `parallel/apply_1q_par_18q_high` | 47.83 µs | 380.46 µs | 8.0 |
| `parallel/apply_2q_par_18q` | 233.06 µs | 253.35 µs | 1.1 |
| `parallel/apply_3q_par_18q` | 274.17 µs | 338.20 µs | 1.2 |
| `parallel/sample_par_18q_10000` | 1.02 ms | 3.33 ms | 3.3 |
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
