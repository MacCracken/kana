# Benchmarks

Three-point tracking: **baseline** (first run) / **previous** / **latest**

| Point | Date | Commit |
|-------|------|--------|
| Baseline | 2026-12-14T17:17:35Z | `1092b49` |
| Previous | 2026-12-14T18:42:06Z | `1092b49` |
| Latest | 2026-12-14T18:54:58Z | `1092b49` |

## state

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `zero_1q` | 20.30 ns | 19.65 ns | 19.81 ns |
| `zero_4q` | 23.66 ns | 22.31 ns | 21.97 ns |
| `zero_8q` | 70.54 ns | 66.24 ns | 65.28 ns |
| `plus` | 15.28 ns | 14.40 ns | 14.33 ns |
| `inner_product_1q` | 8.74 ns | 8.34 ns | 8.28 ns |
| `probabilities_4q` | 18.88 ns | 17.61 ns | 17.84 ns |
| `tensor_product_1q` | 26.97 ns | 27.47 ns | 26.98 ns |

## operator

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `hadamard_create` | 14.77 ns | 14.48 ns | 14.47 ns |
| `hadamard_apply_1q` | 25.01 ns | 24.51 ns | 24.47 ns |
| `multiply_2x2` | 19.28 ns | 20.03 ns | 19.46 ns |
| `dagger_2x2` | 11.52 ns | 11.01 ns | 11.19 ns |
| `tensor_product_2x2` | 55.82 ns | 40.84 ns | 45.42 ns |
| `cnot_create` | 18.31 ns | 19.29 ns | 24.39 ns |
| `cnot_apply_2q` | 37.78 ns | 38.07 ns | 38.02 ns |

## entanglement

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `bell_phi_plus` | 14.67 ns | 14.65 ns | 14.88 ns |
| `concurrence_pure` | 3.02 ns | 3.01 ns | 3.01 ns |
| `density_matrix_2q` | 28.87 ns | 31.01 ns | 31.03 ns |
| `partial_trace_2q` | 20.25 ns | 19.77 ns | 20.10 ns |
| `purity_2q` | 8.13 ns | 7.92 ns | 8.01 ns |
| `von_neumann_entropy_2x2` | 60.91 ns | 42.99 ns | 43.00 ns |
| `von_neumann_entropy_4x4` | 153.40 ns | 205.69 ns | 147.38 ns |

## circuit

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `execute_1q_1gate` | 32.77 ns | 35.59 ns | 35.47 ns |
| `execute_2q_2gate` | 41.88 ns | 45.38 ns | 46.37 ns |
| `execute_3q_3gate` | 67.34 ns | 69.44 ns | 70.56 ns |
| `bell_circuit_2q` | 52.26 ns | 53.70 ns | 52.77 ns |
| `cnot_non_adjacent_3q` | 78.32 ns | 70.69 ns | 74.30 ns |
| `qft_3q` | 200.08 ns | 181.76 ns | 182.23 ns |
| `toffoli_3q` | 79.33 ns | 80.64 ns | 79.44 ns |
| `10_gates_1q_unfused` | 88.06 ns | 95.25 ns | 95.25 ns |
| `10_gates_1q_fused` | 25.90 ns | 27.79 ns | 28.07 ns |
| `grover_2q` | 206.89 ns | 210.18 ns | 258.05 ns |
| `vqe_2q_1layer` | 78.00 ns | 81.74 ns | 79.93 ns |

## noise

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `depolarizing_apply` | 144.37 ns | 125.02 ns | 123.63 ns |
| `amplitude_damping_apply` | 80.06 ns | 70.08 ns | 65.75 ns |
| `phase_damping_apply` | 80.43 ns | 70.08 ns | 67.22 ns |

## measurement

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `measure_1q` | 16.58 ns | 17.79 ns | 17.95 ns |
| `measure_qubit_2q` | 19.34 ns | 18.36 ns | 18.36 ns |
| `sample_1q_100` | 148.18 ns | 162.48 ns | 160.81 ns |
| `bloch_vector` | 38.07 ns | 8.18 ns | 8.18 ns |

## rotation

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `rx_create` | 24.22 ns | 25.13 ns | 25.23 ns |
| `rx_apply_1q` | 24.85 ns | 24.34 ns | 24.84 ns |

## circuit_scale

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `h_layer_9q` | 6.01 µs | 6.10 µs | 5.92 µs |
| `h_layer_16q` | 4.16 ms | 692.23 µs | 696.10 µs |
| `h_cnot_chain_16q` | 7.40 ms | 1.67 ms | 1.67 ms |
| `h_toffoli_chain_12q` | 872.74 µs | 240.51 µs | 237.86 µs |
| `qft_10q` | 1.38 ms | 168.41 µs | 186.57 µs |

## measurement_scale

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `sample_10q_1000` | 442.23 µs | 12.63 µs | 12.67 µs |
| `measure_qubit_10q` | 1.19 µs | 1.07 µs | 1.08 µs |

## entanglement_scale

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `eigenvalues_16x16` | 38.61 µs | 4.45 µs | 3.37 µs |
| `eigenvalues_64x64` | 2.24 ms | 260.63 µs | 216.12 µs |
| `state_fidelity_mixed_4x4` | 720.86 ns | 1.94 µs | 1.58 µs |
| `schmidt_10q_32x32` | 1.17 ms | 133.79 µs | 133.40 µs |

## dynamics

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `evolution_operator_4x4` | 1.05 µs | 500.12 ns | 531.70 ns |
| `lindblad_2q_100steps` | 307.62 µs | 82.80 µs | 83.87 µs |
| `lindblad_3q_20steps` | 1.83 ms | 82.58 µs | 82.60 µs |

## decomposition

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `zyz_hadamard` | 37.35 ns | 78.74 ns | 78.78 ns |
| `kak_cnot` | 93.14 ns | 1.01 µs | 964.31 ns |

## parallel

| Benchmark | Baseline | Previous | Latest |
|-----------|----------|----------|--------|
| `apply_1q_par_18q_low` | 557.06 µs | 130.93 µs | 130.42 µs |
| `apply_1q_par_18q_high` | 565.31 µs | 48.21 µs | 47.83 µs |
| `apply_2q_par_18q` | 537.91 µs | 232.07 µs | 233.06 µs |
| `apply_3q_par_18q` | 630.05 µs | 254.31 µs | 274.17 µs |
| `sample_par_18q_10000` | 84.55 ms | 1.01 ms | 1.02 ms |

---

Generated by `./scripts/bench-history.sh`. Full history in `bench-history.csv`.
