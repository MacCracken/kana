//! Parallel quantum operations via rayon.
//!
//! Provides parallel versions of statevector gate application for systems
//! with many qubits (≥ 10). Below that threshold, the sequential version
//! is faster due to lower overhead.
//!
//! The kernels split the amplitude slice at the target bits exactly like the
//! sequential kernels (see `kernels`) and parallelize at the coarsest level
//! that offers enough independent chunks: whole `2·bit` blocks when the targets
//! are low qubits, matching sub-blocks or lane ranges when they are high qubits.
//! Work is done in place; nothing is collected or written back serially.

use rayon::prelude::*;

use crate::error::Result;
use crate::kernels::{self, Layout2, Layout3};
use crate::linalg::C;
use crate::operator::Operator;
use crate::state::StateVector;

/// Minimum dimension (2^n) before parallelism kicks in.
/// Below this, sequential is faster.
pub(crate) const PAR_THRESHOLD: usize = 1024; // 10 qubits

/// Minimum amplitudes per rayon task.
const GRAIN: usize = 4096;

/// Enough independent chunks at one level to keep every thread busy.
fn enough(chunks: usize) -> bool {
    chunks >= 4 * rayon::current_num_threads()
}

/// `with_min_len` for chunks of `chunk_len` amplitudes.
fn min_chunks(chunk_len: usize) -> usize {
    (GRAIN / chunk_len.max(1)).max(1)
}

/// Rayon kernel for a 2×2 gate on bit mask `bit`.
pub(crate) fn par_1q(amps: &mut [C], bit: usize, m: &[C; 4]) {
    let block = 2 * bit;
    if enough(amps.len() / block) {
        amps.par_chunks_mut(block)
            .with_min_len(min_chunks(block))
            .for_each(|chunk| kernels::apply_1q(chunk, bit, m));
    } else {
        for chunk in amps.chunks_exact_mut(block) {
            let (lo, hi) = chunk.split_at_mut(bit);
            lo.par_chunks_mut(GRAIN)
                .zip(hi.par_chunks_mut(GRAIN))
                .for_each(|(l, h)| kernels::lanes_1q(l, h, m));
        }
    }
}

/// Rayon kernel for a 4×4 gate.
pub(crate) fn par_2q(amps: &mut [C], layout: &Layout2<'_>) {
    let (hi, lo) = (layout.hi, layout.lo);
    if enough(amps.len() / (2 * hi)) {
        amps.par_chunks_mut(2 * hi)
            .with_min_len(min_chunks(2 * hi))
            .for_each(|chunk| kernels::apply_indexed::<4>(chunk, &layout.bits, layout.elems));
        return;
    }
    for chunk in amps.chunks_exact_mut(2 * hi) {
        let (h0, h1) = chunk.split_at_mut(hi);
        if enough(hi / (2 * lo)) {
            h0.par_chunks_mut(2 * lo)
                .zip(h1.par_chunks_mut(2 * lo))
                .with_min_len(min_chunks(4 * lo))
                .for_each(|(s0, s1)| {
                    let (a00, a01) = s0.split_at_mut(lo);
                    let (a10, a11) = s1.split_at_mut(lo);
                    kernels::lanes_2q([a00, a01, a10, a11], layout.m.get());
                });
        } else {
            for (s0, s1) in h0.chunks_exact_mut(2 * lo).zip(h1.chunks_exact_mut(2 * lo)) {
                let (a00, a01) = s0.split_at_mut(lo);
                let (a10, a11) = s1.split_at_mut(lo);
                a00.par_chunks_mut(GRAIN)
                    .zip(a01.par_chunks_mut(GRAIN))
                    .zip(a10.par_chunks_mut(GRAIN))
                    .zip(a11.par_chunks_mut(GRAIN))
                    .for_each(|(((x0, x1), x2), x3)| {
                        kernels::lanes_2q([x0, x1, x2, x3], layout.m.get());
                    });
            }
        }
    }
}

/// Rayon kernel for an 8×8 gate.
pub(crate) fn par_3q(amps: &mut [C], layout: &Layout3<'_>) {
    let [hi, mid, lo] = layout.bits;
    if enough(amps.len() / (2 * hi)) {
        amps.par_chunks_mut(2 * hi)
            .with_min_len(min_chunks(2 * hi))
            .for_each(|chunk| kernels::apply_indexed::<8>(chunk, &layout.gate_bits, layout.elems));
        return;
    }
    for chunk in amps.chunks_exact_mut(2 * hi) {
        let (h0, h1) = chunk.split_at_mut(hi);
        if enough(hi / (2 * mid)) {
            h0.par_chunks_mut(2 * mid)
                .zip(h1.par_chunks_mut(2 * mid))
                .with_min_len(min_chunks(4 * mid))
                .for_each(|(s0, s1)| kernels::quarters_3q(s0, s1, layout));
            continue;
        }
        for (s0, s1) in h0
            .chunks_exact_mut(2 * mid)
            .zip(h1.chunks_exact_mut(2 * mid))
        {
            let (q00, q01) = s0.split_at_mut(mid);
            let (q10, q11) = s1.split_at_mut(mid);
            if enough(mid / (2 * lo)) {
                q00.par_chunks_mut(2 * lo)
                    .zip(q01.par_chunks_mut(2 * lo))
                    .zip(q10.par_chunks_mut(2 * lo))
                    .zip(q11.par_chunks_mut(2 * lo))
                    .with_min_len(min_chunks(8 * lo))
                    .for_each(|(((c00, c01), c10), c11)| {
                        let (a0, a1) = c00.split_at_mut(lo);
                        let (a2, a3) = c01.split_at_mut(lo);
                        let (a4, a5) = c10.split_at_mut(lo);
                        let (a6, a7) = c11.split_at_mut(lo);
                        kernels::lanes_3q([a0, a1, a2, a3, a4, a5, a6, a7], layout.m.get());
                    });
                continue;
            }
            for (((c00, c01), c10), c11) in q00
                .chunks_exact_mut(2 * lo)
                .zip(q01.chunks_exact_mut(2 * lo))
                .zip(q10.chunks_exact_mut(2 * lo))
                .zip(q11.chunks_exact_mut(2 * lo))
            {
                let (a0, a1) = c00.split_at_mut(lo);
                let (a2, a3) = c01.split_at_mut(lo);
                let (a4, a5) = c10.split_at_mut(lo);
                let (a6, a7) = c11.split_at_mut(lo);
                a0.par_chunks_mut(GRAIN)
                    .zip(a1.par_chunks_mut(GRAIN))
                    .zip(a2.par_chunks_mut(GRAIN))
                    .zip(a3.par_chunks_mut(GRAIN))
                    .zip(a4.par_chunks_mut(GRAIN))
                    .zip(a5.par_chunks_mut(GRAIN))
                    .zip(a6.par_chunks_mut(GRAIN))
                    .zip(a7.par_chunks_mut(GRAIN))
                    .for_each(|(((((((x0, x1), x2), x3), x4), x5), x6), x7)| {
                        kernels::lanes_3q([x0, x1, x2, x3, x4, x5, x6, x7], layout.m.get());
                    });
            }
        }
    }
}

/// Check gate dimension and targets for the public entry points.
///
/// Invalid input is logged at `error!` and reported as `false`, so the
/// state is left unchanged instead of panicking.
fn valid(state: &StateVector, gate: &Operator, targets: &[usize]) -> bool {
    let n = state.num_qubits();
    let expected = 1usize << targets.len();
    let distinct = targets
        .iter()
        .enumerate()
        .all(|(i, t)| !targets[..i].contains(t));
    let ok = gate.dim() == expected && distinct && targets.iter().all(|&t| t < n);
    if !ok {
        tracing::error!(
            target: "kana",
            num_qubits = n,
            ?targets,
            gate_dim = gate.dim(),
            "parallel gate application rejected: invalid targets or gate dimension; state unchanged"
        );
    }
    ok
}

/// Apply a 2×2 gate to a target qubit in parallel.
///
/// Same semantics as single-qubit gates in [`Circuit`](crate::circuit::Circuit),
/// split across threads for large statevectors (sequential below
/// 1024 amplitudes). If `gate` is not 2×2 or `target` is out of range, the
/// state is left unchanged and an `error!` event is logged.
pub fn apply_single_qubit_par(state: &mut StateVector, gate: &Operator, target: usize) {
    if !valid(state, gate, &[target]) {
        return;
    }
    let bit = kernels::qubit_bit(state.num_qubits(), target);
    let m = kernels::matrix_2x2(gate.elements());
    let amps = state.amplitudes_mut();
    if amps.len() < PAR_THRESHOLD {
        kernels::apply_1q(amps, bit, &m);
    } else {
        par_1q(amps, bit, &m);
    }
}

/// Apply a 4×4 gate to two target qubits in parallel.
///
/// The gate is indexed as |q0 q1⟩. If `gate` is not 4×4 or the targets are
/// out of range or equal, the state is left unchanged and an `error!` event
/// is logged.
pub fn apply_two_qubit_par(state: &mut StateVector, gate: &Operator, q0: usize, q1: usize) {
    if !valid(state, gate, &[q0, q1]) {
        return;
    }
    let n = state.num_qubits();
    let amps = state.amplitudes_mut();
    if amps.len() < PAR_THRESHOLD {
        let bits = [kernels::qubit_bit(n, q0), kernels::qubit_bit(n, q1)];
        kernels::apply_indexed::<4>(amps, &bits, gate.elements());
    } else {
        par_2q(amps, &Layout2::new(n, q0, q1, gate.elements()));
    }
}

/// Apply a 8×8 gate to three target qubits in parallel.
///
/// The gate is indexed as |q0 q1 q2⟩. If `gate` is not 8×8 or the targets are
/// out of range or not distinct, the state is left unchanged and an `error!`
/// event is logged.
pub fn apply_three_qubit_par(
    state: &mut StateVector,
    gate: &Operator,
    q0: usize,
    q1: usize,
    q2: usize,
) {
    if !valid(state, gate, &[q0, q1, q2]) {
        return;
    }
    let n = state.num_qubits();
    let amps = state.amplitudes_mut();
    if amps.len() < PAR_THRESHOLD {
        let bits = [q0, q1, q2].map(|q| kernels::qubit_bit(n, q));
        kernels::apply_indexed::<8>(amps, &bits, gate.elements());
    } else {
        par_3q(amps, &Layout3::new(n, [q0, q1, q2], gate.elements()));
    }
}

/// Parallel Born-rule sampling: generate multiple measurement outcomes.
///
/// Each `r` value must be in \[0, 1). Returns an error for invalid values.
/// Same results as [`StateVector::sample`]: the cumulative distribution is
/// built once and each sample is a binary search, run in parallel.
pub fn sample_par(state: &StateVector, random_values: &[f64]) -> Result<Vec<usize>> {
    crate::state::validate_random_values(random_values)?;
    let cdf = state.cdf();
    Ok(random_values
        .par_iter()
        .with_min_len(1024)
        .map(|&r| cdf.sample(r))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(len: usize, seed: u64) -> Vec<C> {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..len).map(|_| (next(), next())).collect()
    }

    fn random_state(n: usize, seed: u64) -> StateVector {
        let amps = pseudo(1 << n, seed);
        let norm = amps
            .iter()
            .map(|a| a.0 * a.0 + a.1 * a.1)
            .sum::<f64>()
            .sqrt();
        StateVector::new(amps.iter().map(|a| (a.0 / norm, a.1 / norm)).collect()).unwrap()
    }

    fn assert_close(a: &StateVector, b: &StateVector, what: &str) {
        for (x, y) in a.amplitudes().iter().zip(b.amplitudes()) {
            assert!(
                (x.0 - y.0).abs() < 1e-12 && (x.1 - y.1).abs() < 1e-12,
                "{what}: {x:?} vs {y:?}"
            );
        }
    }

    /// Every parallelization level (outer blocks, sub-blocks, lanes) must match
    /// the sequential kernels, for low, high, and mixed targets.
    #[test]
    fn par_kernels_match_sequential_at_every_level() {
        let n = 15;
        let base = random_state(n, 3);
        let m2 = Operator::new(2, pseudo(4, 5)).unwrap();
        let m4 = Operator::new(4, pseudo(16, 7)).unwrap();
        let m8 = Operator::new(8, pseudo(64, 11)).unwrap();

        for t in [0, 1, 2, n / 2, n - 1] {
            let mut seq = base.clone();
            kernels::apply_1q(
                seq.amplitudes_mut(),
                kernels::qubit_bit(n, t),
                &kernels::matrix_2x2(m2.elements()),
            );
            let mut par = base.clone();
            apply_single_qubit_par(&mut par, &m2, t);
            assert_close(&seq, &par, &format!("1q t={t}"));
        }

        for (q0, q1) in [
            (0, 1),
            (1, 0),
            (0, n - 1),
            (n - 1, 0),
            (5, 9),
            (n - 2, n - 1),
            (0, 2),
        ] {
            let mut seq = base.clone();
            kernels::apply_indexed::<4>(
                seq.amplitudes_mut(),
                &[kernels::qubit_bit(n, q0), kernels::qubit_bit(n, q1)],
                m4.elements(),
            );
            let mut par = base.clone();
            apply_two_qubit_par(&mut par, &m4, q0, q1);
            assert_close(&seq, &par, &format!("2q {q0},{q1}"));
        }

        for (q0, q1, q2) in [
            (0, 1, 2),
            (2, 0, 1),
            (0, 7, n - 1),
            (n - 1, n - 2, n - 3),
            (4, 9, 1),
            (0, 1, n - 1),
            (0, 2, 4),
        ] {
            let mut seq = base.clone();
            kernels::apply_indexed::<8>(
                seq.amplitudes_mut(),
                &[q0, q1, q2].map(|q| kernels::qubit_bit(n, q)),
                m8.elements(),
            );
            let mut par = base.clone();
            apply_three_qubit_par(&mut par, &m8, q0, q1, q2);
            assert_close(&seq, &par, &format!("3q {q0},{q1},{q2}"));
        }
    }

    #[test]
    fn small_states_use_sequential_path() {
        let h = Operator::hadamard();
        let mut state = StateVector::zero(1);
        apply_single_qubit_par(&mut state, &h, 0);
        assert!((state.probability(0).unwrap() - 0.5).abs() < 1e-12);

        let cnot = Operator::cnot();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let mut state = StateVector::new(vec![(s, 0.0), (0.0, 0.0), (s, 0.0), (0.0, 0.0)]).unwrap();
        apply_two_qubit_par(&mut state, &cnot, 0, 1);
        assert!((state.probability(3).unwrap() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn invalid_input_leaves_state_unchanged() {
        let base = random_state(4, 9);
        let mut s = base.clone();
        apply_single_qubit_par(&mut s, &Operator::hadamard(), 4); // out of range
        apply_single_qubit_par(&mut s, &Operator::cnot(), 0); // wrong dimension
        apply_two_qubit_par(&mut s, &Operator::cnot(), 1, 1); // repeated target
        apply_three_qubit_par(&mut s, &Operator::toffoli(), 0, 1, 9);
        assert_close(&base, &s, "unchanged");
    }

    #[test]
    fn test_par_sample() {
        let state = StateVector::plus();
        let rs: Vec<f64> = (0..10).map(|i| (i as f64) / 10.0).collect();
        let par_results = sample_par(&state, &rs).unwrap();
        let seq_results = state.sample(&rs).unwrap();
        assert_eq!(par_results, seq_results);

        let big = random_state(12, 1);
        let rs: Vec<f64> = (0..5000).map(|i| (i as f64 + 0.5) / 5000.0).collect();
        assert_eq!(sample_par(&big, &rs).unwrap(), big.sample(&rs).unwrap());
        assert!(sample_par(&big, &[1.0]).is_err());
    }
}
