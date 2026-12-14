use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};

fn state_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("state");

    group.bench_function("zero_1q", |b| {
        b.iter(|| black_box(kana::state::StateVector::zero(1)))
    });

    group.bench_function("zero_4q", |b| {
        b.iter(|| black_box(kana::state::StateVector::zero(4)))
    });

    group.bench_function("zero_8q", |b| {
        b.iter(|| black_box(kana::state::StateVector::zero(8)))
    });

    group.bench_function("plus", |b| {
        b.iter(|| black_box(kana::state::StateVector::plus()))
    });

    let a = kana::state::StateVector::zero(1);
    let b_state = kana::state::StateVector::one();
    group.bench_function("inner_product_1q", |bench| {
        bench.iter(|| black_box(a.inner_product(&b_state)))
    });

    let z4 = kana::state::StateVector::zero(4);
    group.bench_function("probabilities_4q", |bench| {
        bench.iter(|| black_box(z4.probabilities()))
    });

    let z1 = kana::state::StateVector::zero(1);
    let o1 = kana::state::StateVector::one();
    group.bench_function("tensor_product_1q", |bench| {
        bench.iter(|| black_box(z1.tensor_product(&o1).unwrap()))
    });

    group.finish();
}

fn operator_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("operator");

    group.bench_function("hadamard_create", |b| {
        b.iter(|| black_box(kana::operator::Operator::hadamard()))
    });

    let h = kana::operator::Operator::hadamard();
    let state = kana::state::StateVector::zero(1);
    group.bench_function("hadamard_apply_1q", |b| {
        b.iter(|| black_box(h.apply(&state)))
    });

    let x = kana::operator::Operator::pauli_x();
    let y = kana::operator::Operator::pauli_y();
    group.bench_function("multiply_2x2", |b| b.iter(|| black_box(x.multiply(&y))));

    group.bench_function("dagger_2x2", |b| b.iter(|| black_box(h.dagger())));

    let id = kana::operator::Operator::identity(2);
    group.bench_function("tensor_product_2x2", |b| {
        b.iter(|| black_box(x.tensor_product(&id)))
    });

    group.bench_function("cnot_create", |b| {
        b.iter(|| black_box(kana::operator::Operator::cnot()))
    });

    let cnot = kana::operator::Operator::cnot();
    let state_2q = kana::state::StateVector::zero(2);
    group.bench_function("cnot_apply_2q", |b| {
        b.iter(|| black_box(cnot.apply(&state_2q)))
    });

    group.finish();
}

fn entanglement_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("entanglement");

    group.bench_function("bell_phi_plus", |b| {
        b.iter(|| black_box(kana::entanglement::bell_phi_plus()))
    });

    let bell = kana::entanglement::bell_phi_plus();
    group.bench_function("concurrence_pure", |b| {
        b.iter(|| black_box(kana::entanglement::concurrence_pure(&bell)))
    });

    group.bench_function("density_matrix_2q", |b| {
        b.iter(|| black_box(kana::entanglement::DensityMatrix::from_pure_state(&bell)))
    });

    let dm = kana::entanglement::DensityMatrix::from_pure_state(&bell);
    group.bench_function("partial_trace_2q", |b| {
        b.iter(|| black_box(dm.partial_trace_b(2, 2)))
    });

    group.bench_function("purity_2q", |b| b.iter(|| black_box(dm.purity())));

    let reduced = dm.partial_trace_b(2, 2).unwrap();
    group.bench_function("von_neumann_entropy_2x2", |b| {
        b.iter(|| black_box(reduced.von_neumann_entropy()))
    });

    group.bench_function("von_neumann_entropy_4x4", |b| {
        b.iter(|| black_box(dm.von_neumann_entropy()))
    });

    group.finish();
}

fn circuit_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("circuit");

    group.bench_function("execute_1q_1gate", |b| {
        let mut c = kana::circuit::Circuit::new(1);
        c.hadamard(0).unwrap();
        b.iter(|| black_box(c.execute()))
    });

    group.bench_function("execute_2q_2gate", |b| {
        let mut c = kana::circuit::Circuit::new(2);
        c.hadamard(0).unwrap();
        c.pauli_x(1).unwrap();
        b.iter(|| black_box(c.execute()))
    });

    group.bench_function("execute_3q_3gate", |b| {
        let mut c = kana::circuit::Circuit::new(3);
        c.hadamard(0).unwrap();
        c.pauli_x(1).unwrap();
        c.pauli_z(2).unwrap();
        b.iter(|| black_box(c.execute()))
    });

    group.bench_function("bell_circuit_2q", |b| {
        let mut c = kana::circuit::Circuit::new(2);
        c.hadamard(0).unwrap();
        c.cnot(0, 1).unwrap();
        b.iter(|| black_box(c.execute()))
    });

    group.bench_function("cnot_non_adjacent_3q", |b| {
        let mut c = kana::circuit::Circuit::new(3);
        c.hadamard(0).unwrap();
        c.cnot(0, 2).unwrap();
        b.iter(|| black_box(c.execute()))
    });

    group.bench_function("qft_3q", |b| {
        let c = kana::circuit::Circuit::qft(3);
        b.iter(|| black_box(c.execute()))
    });

    group.bench_function("toffoli_3q", |b| {
        let mut c = kana::circuit::Circuit::new(3);
        c.toffoli(0, 1, 2).unwrap();
        b.iter(|| black_box(c.execute()))
    });

    // 10 sequential single-qubit gates on same qubit — shows fusion benefit
    group.bench_function("10_gates_1q_unfused", |b| {
        let mut c = kana::circuit::Circuit::new(1);
        for _ in 0..10 {
            c.hadamard(0).unwrap();
        }
        b.iter(|| black_box(c.execute()))
    });

    group.bench_function("10_gates_1q_fused", |b| {
        let mut c = kana::circuit::Circuit::new(1);
        for _ in 0..10 {
            c.hadamard(0).unwrap();
        }
        let opt = c.optimize();
        b.iter(|| black_box(opt.execute()))
    });

    group.bench_function("grover_2q", |b| {
        let c = kana::circuit::Circuit::grover(2, 1, |circuit, qubits| {
            circuit.cz(qubits[0], qubits[1]).unwrap();
        });
        b.iter(|| black_box(c.execute_with_measurement(&[0.5, 0.5])))
    });

    group.bench_function("vqe_2q_1layer", |b| {
        let c = kana::circuit::Circuit::vqe_ansatz(2, 1, &[0.1; 4]).unwrap();
        b.iter(|| black_box(c.execute()))
    });

    group.finish();
}

fn measurement_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("measurement");

    let plus = kana::state::StateVector::plus();
    group.bench_function("measure_1q", |b| b.iter(|| black_box(plus.measure(0.5))));

    let s = std::f64::consts::FRAC_1_SQRT_2;
    let bell =
        kana::state::StateVector::new(vec![(s, 0.0), (0.0, 0.0), (0.0, 0.0), (s, 0.0)]).unwrap();
    group.bench_function("measure_qubit_2q", |b| {
        b.iter(|| black_box(bell.measure_qubit(0, 0.5)))
    });

    group.bench_function("sample_1q_100", |b| {
        let rs: Vec<f64> = (0..100).map(|i| (i as f64) / 100.0).collect();
        b.iter(|| black_box(plus.sample(&rs)))
    });

    group.bench_function("bloch_vector", |b| {
        b.iter(|| black_box(plus.bloch_vector()))
    });

    group.finish();
}

fn rotation_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("rotation");

    group.bench_function("rx_create", |b| {
        b.iter(|| black_box(kana::operator::Operator::rx(0.5)))
    });

    let rx = kana::operator::Operator::rx(0.5);
    let state = kana::state::StateVector::zero(1);
    group.bench_function("rx_apply_1q", |b| b.iter(|| black_box(rx.apply(&state))));

    group.finish();
}

fn noise_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("noise");

    let dm = kana::entanglement::DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);

    group.bench_function("depolarizing_apply", |b| {
        let ch = kana::entanglement::NoiseChannel::depolarizing(0.1).unwrap();
        b.iter(|| black_box(ch.apply(&dm)))
    });

    group.bench_function("amplitude_damping_apply", |b| {
        let ch = kana::entanglement::NoiseChannel::amplitude_damping(0.1).unwrap();
        b.iter(|| black_box(ch.apply(&dm)))
    });

    group.bench_function("phase_damping_apply", |b| {
        let ch = kana::entanglement::NoiseChannel::phase_damping(0.1).unwrap();
        b.iter(|| black_box(ch.apply(&dm)))
    });

    group.finish();
}

// ---------------------------------------------------------------------------
// Scale benchmarks (P(-1) audit, 1.1.1): larger systems that exercise the
// statevector kernels, eigen-solver, dynamics, and sampling at realistic sizes.
// ---------------------------------------------------------------------------

/// Deterministic mixed state ρ = 0.7 |ψ⟩⟨ψ| + 0.3 I/d with ψ = QFT|5⟩ (complex entries).
fn mixed_state(n_qubits: usize) -> kana::entanglement::DensityMatrix {
    let mut init = vec![(0.0, 0.0); 1 << n_qubits];
    init[5 % (1 << n_qubits)] = (1.0, 0.0);
    let psi = kana::circuit::Circuit::qft(n_qubits)
        .execute_on(kana::state::StateVector::new(init).unwrap())
        .unwrap();
    let pure = kana::entanglement::DensityMatrix::from_pure_state(psi.amplitudes());
    let d = pure.dim();
    let elems: Vec<(f64, f64)> = pure
        .elements()
        .iter()
        .enumerate()
        .map(|(idx, &(re, im))| {
            let diag = if idx / d == idx % d {
                0.3 / d as f64
            } else {
                0.0
            };
            (0.7 * re + diag, 0.7 * im)
        })
        .collect();
    kana::entanglement::DensityMatrix::new(d, elems).unwrap()
}

fn h_layer(n: usize) -> kana::circuit::Circuit {
    let mut c = kana::circuit::Circuit::new(n);
    for q in 0..n {
        c.hadamard(q).unwrap();
    }
    c
}

fn scale_circuit_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("circuit_scale");
    group.sample_size(20);

    let h9 = h_layer(9);
    group.bench_function("h_layer_9q", |b| b.iter(|| black_box(h9.execute())));

    let h16 = h_layer(16);
    group.bench_function("h_layer_16q", |b| b.iter(|| black_box(h16.execute())));

    let mut chain = h_layer(16);
    for q in 0..15 {
        chain.cnot(q, q + 1).unwrap();
    }
    group.bench_function("h_cnot_chain_16q", |b| {
        b.iter(|| black_box(chain.execute()))
    });

    let mut tof = h_layer(12);
    for q in 0..10 {
        tof.toffoli(q, q + 1, q + 2).unwrap();
    }
    group.bench_function("h_toffoli_chain_12q", |b| {
        b.iter(|| black_box(tof.execute()))
    });

    let qft = kana::circuit::Circuit::qft(10);
    group.bench_function("qft_10q", |b| b.iter(|| black_box(qft.execute())));

    group.finish();
}

fn scale_measurement_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("measurement_scale");
    let psi = h_layer(10).execute().unwrap();
    let rs: Vec<f64> = (0..1000).map(|i| (i as f64 + 0.5) / 1000.0).collect();
    group.bench_function("sample_10q_1000", |b| b.iter(|| black_box(psi.sample(&rs))));
    group.bench_function("measure_qubit_10q", |b| {
        b.iter(|| black_box(psi.measure_qubit(3, 0.4)))
    });
    group.finish();
}

fn scale_entanglement_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("entanglement_scale");
    group.sample_size(20);

    let rho4 = mixed_state(4);
    group.bench_function("eigenvalues_16x16", |b| {
        b.iter(|| black_box(rho4.hermitian_eigenvalues()))
    });
    let rho6 = mixed_state(6);
    group.bench_function("eigenvalues_64x64", |b| {
        b.iter(|| black_box(rho6.hermitian_eigenvalues()))
    });

    let rho2 = mixed_state(2);
    let sigma2 = kana::entanglement::NoiseChannel::depolarizing(0.3)
        .unwrap()
        .apply(&kana::entanglement::DensityMatrix::from_pure_state(&[
            (0.6, 0.0),
            (0.0, 0.8),
        ]))
        .unwrap();
    let sigma2 = kana::entanglement::DensityMatrix::new(4, {
        // σ ⊗ I/2 to get a 4×4 mixed state
        let s = sigma2.elements();
        let mut e = vec![(0.0, 0.0); 16];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    e[(i * 2 + k) * 4 + (j * 2 + k)] = (s[i * 2 + j].0 * 0.5, s[i * 2 + j].1 * 0.5);
                }
            }
        }
        e
    })
    .unwrap();
    group.bench_function("state_fidelity_mixed_4x4", |b| {
        b.iter(|| black_box(kana::entanglement::state_fidelity(&rho2, &sigma2)))
    });

    let psi10 = kana::circuit::Circuit::qft(10).execute().unwrap();
    let mut psi10 = psi10.amplitudes().to_vec();
    // Entangle the halves a little so the Schmidt spectrum is non-trivial.
    psi10.swap(1, 1 << 5);
    group.bench_function("schmidt_10q_32x32", |b| {
        b.iter(|| black_box(kana::entanglement::schmidt_decomposition(&psi10, 32, 32)))
    });

    group.finish();
}

fn dynamics_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamics");
    group.sample_size(20);

    // H = Z⊗I + 0.5 X⊗X (2 qubits)
    let zi =
        kana::operator::Operator::pauli_z().tensor_product(&kana::operator::Operator::identity(2));
    let xx =
        kana::operator::Operator::pauli_x().tensor_product(&kana::operator::Operator::pauli_x());
    let h_elems: Vec<(f64, f64)> = zi
        .elements()
        .iter()
        .zip(xx.elements())
        .map(|(a, b)| (a.0 + 0.5 * b.0, a.1 + 0.5 * b.1))
        .collect();
    let h_op = kana::operator::Operator::new(4, h_elems).unwrap();
    let ham = kana::dynamics::Hamiltonian::new(h_op.clone());
    group.bench_function("evolution_operator_4x4", |b| {
        b.iter(|| black_box(ham.evolution_operator(0.1)))
    });

    // Open system: amplitude damping on qubit 0 (σ⁻ ⊗ I)
    let sm = kana::operator::Operator::new(2, vec![(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
        .unwrap()
        .tensor_product(&kana::operator::Operator::identity(2));
    let open = kana::dynamics::Hamiltonian::with_dissipators(h_op, vec![(0.1, sm)]);
    let rho = kana::entanglement::DensityMatrix::from_pure_state(&[
        (0.5, 0.0),
        (0.5, 0.0),
        (0.5, 0.0),
        (0.5, 0.0),
    ]);
    group.bench_function("lindblad_2q_100steps", |b| {
        b.iter(|| black_box(open.evolve_density(&rho, 1.0, 100)))
    });

    // 3-qubit open system (dim 8), dephasing on every qubit.
    let id2 = kana::operator::Operator::identity(2);
    let z = kana::operator::Operator::pauli_z();
    let z0 = z.tensor_product(&id2).tensor_product(&id2);
    let z1 = id2.tensor_product(&z).tensor_product(&id2);
    let z2 = id2.tensor_product(&id2).tensor_product(&z);
    let x_all = kana::operator::Operator::pauli_x()
        .tensor_product(&kana::operator::Operator::pauli_x())
        .tensor_product(&kana::operator::Operator::pauli_x());
    let open3 = kana::dynamics::Hamiltonian::with_dissipators(
        x_all,
        vec![(0.05, z0), (0.05, z1), (0.05, z2)],
    );
    let rho3 = kana::entanglement::DensityMatrix::from_pure_state(&{
        let mut v = vec![(0.0, 0.0); 8];
        v[0] = (std::f64::consts::FRAC_1_SQRT_2, 0.0);
        v[7] = (std::f64::consts::FRAC_1_SQRT_2, 0.0);
        v
    });
    group.bench_function("lindblad_3q_20steps", |b| {
        b.iter(|| black_box(open3.evolve_density(&rho3, 0.5, 20)))
    });

    group.finish();
}

fn decomposition_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("decomposition");
    let h = kana::operator::Operator::hadamard();
    group.bench_function("zyz_hadamard", |b| {
        b.iter(|| black_box(h.zyz_decomposition()))
    });
    let cnot = kana::operator::Operator::cnot();
    group.bench_function("kak_cnot", |b| {
        b.iter(|| black_box(cnot.kak_decomposition()))
    });
    group.finish();
}

#[cfg(feature = "parallel")]
fn parallel_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("parallel");
    group.sample_size(20);
    let n = 18;
    let base = h_layer(n).execute().unwrap();
    let h = kana::operator::Operator::hadamard();
    let cnot = kana::operator::Operator::cnot();
    let tof = kana::operator::Operator::toffoli();
    for (label, target) in [("low", n - 1), ("high", 0)] {
        group.bench_function(format!("apply_1q_par_18q_{label}"), |b| {
            let mut s = base.clone();
            b.iter(|| kana::parallel::apply_single_qubit_par(black_box(&mut s), &h, target))
        });
    }
    group.bench_function("apply_2q_par_18q", |b| {
        let mut s = base.clone();
        b.iter(|| kana::parallel::apply_two_qubit_par(black_box(&mut s), &cnot, 3, 11))
    });
    group.bench_function("apply_3q_par_18q", |b| {
        let mut s = base.clone();
        b.iter(|| kana::parallel::apply_three_qubit_par(black_box(&mut s), &tof, 0, 7, 15))
    });
    let rs: Vec<f64> = (0..10_000).map(|i| (i as f64 + 0.5) / 10_000.0).collect();
    group.bench_function("sample_par_18q_10000", |b| {
        b.iter(|| black_box(kana::parallel::sample_par(&base, &rs)))
    });
    group.finish();
}

#[cfg(not(feature = "parallel"))]
fn parallel_benchmarks(_c: &mut Criterion) {}

criterion_group!(
    benches,
    state_benchmarks,
    operator_benchmarks,
    entanglement_benchmarks,
    circuit_benchmarks,
    noise_benchmarks,
    measurement_benchmarks,
    rotation_benchmarks,
    scale_circuit_benchmarks,
    scale_measurement_benchmarks,
    scale_entanglement_benchmarks,
    dynamics_benchmarks,
    decomposition_benchmarks,
    parallel_benchmarks,
);
criterion_main!(benches);
