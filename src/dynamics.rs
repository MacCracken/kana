//! Quantum dynamics — time evolution for closed and open quantum systems.
//!
//! - **Schrödinger equation**: |ψ(t)⟩ = e^(−iHt) |ψ(0)⟩ for closed systems
//! - **Lindblad master equation**: dρ/dt = −i\[H,ρ\] + Σₖ γₖ D\[Lₖ\](ρ) for open systems
//!   where D\[L\](ρ) = LρL† − ½{L†L, ρ}

use crate::entanglement::DensityMatrix;
use serde::{Deserialize, Serialize};

use crate::error::{KanaError, Result};
use crate::linalg::{self, C};
use crate::operator::Operator;
use crate::state::StateVector;

/// A Hamiltonian with optional Lindblad dissipators for open system dynamics.
///
/// Dissipator dimensions and rates are checked when the Hamiltonian is used
/// ([`evolve_density`](Self::evolve_density)), not when it is built.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hamiltonian {
    /// The Hermitian Hamiltonian operator H.
    operator: Operator,
    /// Lindblad dissipators: (rate γₖ, collapse operator Lₖ).
    dissipators: Vec<(f64, Operator)>,
}

/// Lindblad generator in the form used by the integrator:
/// dρ/dt = A ρ + ρ B + Σₖ γₖ Lₖ ρ Lₖ†,
/// with K = Σₖ γₖ Lₖ†Lₖ, A = −iH − K/2 and B = iH − K/2.
/// This is −i\[H,ρ\] − ½{K,ρ} + Σ γ LρL† term for term, with no assumption that
/// H or ρ is Hermitian, at 2 + 2·(#dissipators) matrix products per evaluation.
struct Lindbladian {
    dim: usize,
    /// A = −iH − K/2
    a: Vec<C>,
    /// B = iH − K/2
    b: Vec<C>,
    /// (γₖ, Lₖ, Lₖ†)
    jumps: Vec<(f64, Vec<C>, Vec<C>)>,
}

impl Lindbladian {
    /// dρ/dt into `out`, using `t1`, `t2` as scratch (all n×n).
    fn rhs(&self, rho: &[C], out: &mut [C], t1: &mut [C], t2: &mut [C]) {
        let n = self.dim;
        // A ρ + ρ B
        linalg::matmul_into(&self.a, rho, n, out);
        linalg::matmul_into(rho, &self.b, n, t1);
        for (o, x) in out.iter_mut().zip(t1.iter()) {
            o.0 += x.0;
            o.1 += x.1;
        }
        for (gamma, l, l_dag) in &self.jumps {
            linalg::matmul_into(l, rho, n, t1);
            linalg::matmul_into(t1, l_dag, n, t2);
            for (o, x) in out.iter_mut().zip(t2.iter()) {
                o.0 += gamma * x.0;
                o.1 += gamma * x.1;
            }
        }
    }
}

impl Hamiltonian {
    /// Create a closed-system Hamiltonian (no dissipation).
    #[must_use]
    pub fn new(operator: Operator) -> Self {
        Self {
            operator,
            dissipators: Vec::new(),
        }
    }

    /// Create an open-system Hamiltonian with Lindblad dissipators.
    ///
    /// Each dissipator is a `(rate, collapse_operator)` pair.
    #[must_use]
    pub fn with_dissipators(operator: Operator, dissipators: Vec<(f64, Operator)>) -> Self {
        Self {
            operator,
            dissipators,
        }
    }

    /// Add a Lindblad dissipator with rate γ and collapse operator L.
    pub fn add_dissipator(&mut self, rate: f64, collapse_op: Operator) {
        self.dissipators.push((rate, collapse_op));
    }

    /// Check if this is an open system (has dissipators).
    #[must_use]
    pub fn is_open(&self) -> bool {
        !self.dissipators.is_empty()
    }

    /// Dimension of the Hilbert space.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.operator.dim()
    }

    /// Schrödinger evolution: |ψ(t)⟩ = e^(−iHt) |ψ(0)⟩.
    ///
    /// Uses [`evolution_operator`](Self::evolution_operator). Only valid for
    /// closed systems (no dissipators). Returns [`KanaError::NotUnitary`] if H
    /// is not Hermitian (the evolution then does not preserve the norm).
    pub fn evolve_state(&self, state: &StateVector, dt: f64) -> Result<StateVector> {
        if self.is_open() {
            return Err(KanaError::invalid(
                "use evolve_density for open systems with dissipators",
            ));
        }
        if self.operator.dim() != state.dimension() {
            return Err(KanaError::dimension_mismatch(
                self.operator.dim(),
                state.dimension(),
            ));
        }
        let u = self.evolution_operator(dt)?;
        u.apply(state)
    }

    /// Compute the time-evolution operator U(t) = e^(−iHt).
    ///
    /// For a Hermitian H (within 1e-12 of its largest entry) this is
    /// V·diag(e^(−iλt))·V† from the eigen-decomposition H = V Λ V†, which is
    /// unitary to rounding for any t. Otherwise it uses scaling and squaring:
    /// M = −iHt is scaled by 2⁻ˢ so that ‖M‖₁ ≤ ½, the Taylor series of
    /// e^(M/2ˢ) is summed to machine precision (≤ 30 terms), and the result is
    /// squared s times; ‖Ht‖₁ > 2⁶⁰ is rejected there. The plain 30-term Taylor
    /// series used before 1.1.1 diverged for ‖Ht‖ ≫ 1.
    #[tracing::instrument(level = "trace", target = "kana", skip(self), fields(dim = self.operator.dim()))]
    pub fn evolution_operator(&self, dt: f64) -> Result<Operator> {
        if !dt.is_finite() {
            return Err(KanaError::invalid(format!("time step {dt} is not finite")));
        }
        let dim = self.operator.dim();
        let h = self.operator.elements();
        if is_hermitian(h, dim) {
            let eig = linalg::hermitian_eigen(h, dim, true);
            let v = &eig.vectors;
            let phases: Vec<C> = eig.values.iter().map(|&l| linalg::cis(-l * dt)).collect();
            // U[i][j] = Σₖ V[i][k] e^(−iλₖt) conj(V[j][k])
            let mut u = vec![linalg::ZERO; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (k, &p) in phases.iter().enumerate() {
                        let x = linalg::cmul(v[i * dim + k], p);
                        let y = linalg::conj(v[j * dim + k]);
                        let z = linalg::cmul(x, y);
                        re += z.0;
                        im += z.1;
                    }
                    u[i * dim + j] = (re, im);
                }
            }
            return Operator::new(dim, u);
        }
        Self::expm_scaled(h, dim, dt)
    }

    /// e^(−iHt) by scaling and squaring, for a non-Hermitian generator.
    fn expm_scaled(h: &[C], dim: usize, dt: f64) -> Result<Operator> {
        // M = −iHt: −i·(h_re + i·h_im)·t = (h_im·t) + i·(−h_re·t)
        let mut m: Vec<C> = h
            .iter()
            .map(|&(h_re, h_im)| (h_im * dt, -h_re * dt))
            .collect();

        // 1-norm (maximum absolute column sum).
        let norm1 = (0..dim)
            .map(|j| (0..dim).map(|i| linalg::cabs(m[i * dim + j])).sum::<f64>())
            .fold(0.0_f64, f64::max);
        const MAX_NORM: f64 = (1u64 << 60) as f64;
        if norm1.is_nan() || norm1 > MAX_NORM {
            return Err(KanaError::invalid(format!(
                "‖Ht‖₁ = {norm1} is too large for a non-Hermitian generator"
            )));
        }
        // Smallest s with norm1 / 2^s ≤ ½ (s ≤ 61 by the check above).
        let squarings = if norm1 > 0.5 {
            (norm1.log2() + 1.0).ceil() as i32
        } else {
            0
        };
        let scale = 0.5f64.powi(squarings);
        for x in &mut m {
            x.0 *= scale;
            x.1 *= scale;
        }

        // Taylor series of e^M with ‖M‖₁ ≤ ½: terms shrink at least 2× per step.
        let mut result = linalg::identity(dim);
        let mut term = linalg::identity(dim);
        let mut next = vec![linalg::ZERO; dim * dim];
        for k in 1..=30 {
            linalg::matmul_into(&term, &m, dim, &mut next);
            let inv_k = 1.0 / f64::from(k);
            let mut term_max = 0.0_f64;
            for ((t, nx), r) in term.iter_mut().zip(&next).zip(result.iter_mut()) {
                *t = (nx.0 * inv_k, nx.1 * inv_k);
                r.0 += t.0;
                r.1 += t.1;
                term_max = term_max.max(t.0.abs().max(t.1.abs()));
            }
            if term_max <= f64::EPSILON * 1e-2 {
                break;
            }
        }

        for _ in 0..squarings {
            linalg::matmul_into(&result, &result, dim, &mut next);
            std::mem::swap(&mut result, &mut next);
        }

        Operator::new(dim, result)
    }

    /// Validate the dissipators and build the generator for `dim`.
    fn lindbladian(&self) -> Result<Lindbladian> {
        let dim = self.operator.dim();
        let h = self.operator.elements();
        // K = Σ γ L†L
        let mut k_sum = vec![linalg::ZERO; dim * dim];
        let mut jumps = Vec::with_capacity(self.dissipators.len());
        for (k, (gamma, l_op)) in self.dissipators.iter().enumerate() {
            if l_op.dim() != dim {
                return Err(KanaError::dimension_mismatch(dim, l_op.dim()));
            }
            if !(gamma.is_finite() && *gamma >= 0.0) {
                return Err(KanaError::invalid(format!(
                    "dissipator {k} has rate {gamma}; rates must be finite and ≥ 0"
                )));
            }
            let l = l_op.elements().to_vec();
            let l_dag = linalg::dagger(&l, dim);
            let ldl = linalg::matmul(&l_dag, &l, dim);
            for (k, x) in k_sum.iter_mut().zip(&ldl) {
                k.0 += gamma * x.0;
                k.1 += gamma * x.1;
            }
            jumps.push((*gamma, l, l_dag));
        }
        // −iH = (h.im, −h.re), iH = (−h.im, h.re)
        let a = h
            .iter()
            .zip(&k_sum)
            .map(|(hv, kv)| (hv.1 - 0.5 * kv.0, -hv.0 - 0.5 * kv.1))
            .collect();
        let b = h
            .iter()
            .zip(&k_sum)
            .map(|(hv, kv)| (-hv.1 - 0.5 * kv.0, hv.0 - 0.5 * kv.1))
            .collect();
        Ok(Lindbladian { dim, a, b, jumps })
    }

    /// Lindblad master equation evolution of a density matrix.
    ///
    /// dρ/dt = −i\[H,ρ\] + Σₖ γₖ (Lₖ ρ Lₖ† − ½{Lₖ†Lₖ, ρ})
    ///
    /// Integrates over a total time `dt` with `steps` fixed RK4 steps of size
    /// `dt / steps`. Returns an error if `steps` is 0, `dt` is not finite, a
    /// dissipator's dimension differs from H's, or a rate is negative or not finite.
    #[tracing::instrument(level = "trace", target = "kana", skip(self, rho), fields(dim = self.operator.dim(), dissipators = self.dissipators.len()))]
    pub fn evolve_density(
        &self,
        rho: &DensityMatrix,
        dt: f64,
        steps: usize,
    ) -> Result<DensityMatrix> {
        let dim = self.operator.dim();
        if rho.dim() != dim {
            return Err(KanaError::dimension_mismatch(dim, rho.dim()));
        }
        if steps == 0 {
            return Err(KanaError::invalid("steps must be > 0"));
        }
        if !dt.is_finite() {
            return Err(KanaError::invalid(format!("time {dt} is not finite")));
        }
        let gen_l = self.lindbladian()?;

        let nn = dim * dim;
        let h = dt / steps as f64;
        let mut current = rho.elements().to_vec();
        let mut tmp = vec![linalg::ZERO; nn];
        let mut k = [
            vec![linalg::ZERO; nn],
            vec![linalg::ZERO; nn],
            vec![linalg::ZERO; nn],
            vec![linalg::ZERO; nn],
        ];
        let mut s1 = vec![linalg::ZERO; nn];
        let mut s2 = vec![linalg::ZERO; nn];

        for _ in 0..steps {
            // Classic RK4.
            for stage in 0..4 {
                let input: &[C] = if stage == 0 {
                    &current
                } else {
                    let w = if stage == 3 { h } else { 0.5 * h };
                    for ((t, c), prev) in tmp.iter_mut().zip(&current).zip(&k[stage - 1]) {
                        *t = (c.0 + w * prev.0, c.1 + w * prev.1);
                    }
                    &tmp
                };
                gen_l.rhs(input, &mut k[stage], &mut s1, &mut s2);
            }
            // ρ(t+h) = ρ(t) + (h/6)(k1 + 2k2 + 2k3 + k4)
            let w = h / 6.0;
            for (i, c) in current.iter_mut().enumerate() {
                c.0 += w * (k[0][i].0 + 2.0 * k[1][i].0 + 2.0 * k[2][i].0 + k[3][i].0);
                c.1 += w * (k[0][i].1 + 2.0 * k[1][i].1 + 2.0 * k[2][i].1 + k[3][i].1);
            }
        }

        DensityMatrix::new(dim, current)
    }
}

/// H = H† within 1e-12 of the largest entry.
fn is_hermitian(h: &[C], dim: usize) -> bool {
    let scale = h.iter().map(|&e| linalg::cabs(e)).fold(0.0_f64, f64::max);
    let tol = 1e-12 * scale.max(f64::MIN_POSITIVE);
    (0..dim).all(|i| {
        (i..dim).all(|j| {
            let (a, b) = (h[i * dim + j], h[j * dim + i]);
            (a.0 - b.0).abs() <= tol && (a.1 + b.1).abs() <= tol
        })
    })
}

/// Compute the expectation value ⟨O⟩ = Tr(O ρ) for an observable O and state ρ.
pub fn expectation_value(observable: &Operator, rho: &DensityMatrix) -> Result<(f64, f64)> {
    if observable.dim() != rho.dim() {
        return Err(KanaError::dimension_mismatch(observable.dim(), rho.dim()));
    }
    let dim = observable.dim();
    let o = observable.elements();
    let r = rho.elements();
    let (mut re, mut im) = (0.0, 0.0);
    for i in 0..dim {
        for j in 0..dim {
            let (o_re, o_im) = o[i * dim + j];
            let (r_re, r_im) = r[j * dim + i];
            re += o_re * r_re - o_im * r_im;
            im += o_re * r_im + o_im * r_re;
        }
    }
    Ok((re, im))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_schrodinger_identity_hamiltonian() {
        // H = 0 → U(t) = I → state unchanged
        let h = Hamiltonian::new(Operator::new(2, vec![(0.0, 0.0); 4]).unwrap());
        let state = StateVector::zero(1);
        let evolved = h.evolve_state(&state, 1.0).unwrap();
        assert!((evolved.probability(0).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_schrodinger_pauli_z() {
        // H = Z, |+⟩ evolves with phase oscillation
        let h = Hamiltonian::new(Operator::pauli_z());
        let state = StateVector::plus();
        let evolved = h.evolve_state(&state, std::f64::consts::FRAC_PI_2).unwrap();
        // At t = π/2: e^(-iZπ/2)|+⟩ should still have 50/50 probabilities
        let p0 = evolved.probability(0).unwrap();
        let p1 = evolved.probability(1).unwrap();
        assert!((p0 - 0.5).abs() < 1e-5);
        assert!((p1 - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_evolution_operator_unitarity() {
        let h = Hamiltonian::new(Operator::pauli_x());
        let u = h.evolution_operator(0.5).unwrap();
        // U†U should be ≈ I
        let udu = u.dagger().multiply(&u).unwrap();
        let id = Operator::identity(2);
        for i in 0..2 {
            for j in 0..2 {
                let (a_re, a_im) = udu.element(i, j).unwrap();
                let (b_re, b_im) = id.element(i, j).unwrap();
                assert!((a_re - b_re).abs() < 1e-8);
                assert!((a_im - b_im).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn test_lindblad_pure_dephasing() {
        // H = 0, one dephasing dissipator L = Z, γ = 0.1
        // Starting from |+⟩, off-diagonal should decay
        let mut h = Hamiltonian::new(Operator::new(2, vec![(0.0, 0.0); 4]).unwrap());
        h.add_dissipator(0.1, Operator::pauli_z());

        let s = std::f64::consts::FRAC_1_SQRT_2;
        let rho = DensityMatrix::from_pure_state(&[(s, 0.0), (s, 0.0)]);
        let evolved = h.evolve_density(&rho, 10.0, 1000).unwrap();

        // Off-diagonal should have decayed
        let (re01, _im01) = evolved.element(0, 1).unwrap();
        assert!(re01.abs() < 0.2); // should be much smaller than initial 0.5

        // Diagonal should be preserved (no energy exchange)
        let (re00, _) = evolved.element(0, 0).unwrap();
        assert!((re00 - 0.5).abs() < 0.05);
    }

    #[test]
    fn test_lindblad_amplitude_damping() {
        // H = 0, amplitude damping L = |0⟩⟨1|, γ = 0.5
        // Starting from |1⟩, should decay toward |0⟩
        let mut h = Hamiltonian::new(Operator::new(2, vec![(0.0, 0.0); 4]).unwrap());
        let l01 = Operator::new(2, vec![(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]).unwrap();
        h.add_dissipator(0.5, l01);

        let rho = DensityMatrix::from_pure_state(&[(0.0, 0.0), (1.0, 0.0)]);
        let evolved = h.evolve_density(&rho, 5.0, 500).unwrap();

        // Should be mostly |0⟩ after strong damping
        let (re00, _) = evolved.element(0, 0).unwrap();
        assert!(re00 > 0.8);
    }

    #[test]
    fn test_expectation_value_z() {
        // ⟨Z⟩ for |0⟩ should be 1
        let rho = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let (re, im) = expectation_value(&Operator::pauli_z(), &rho).unwrap();
        assert!((re - 1.0).abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_expectation_value_x_plus() {
        // ⟨X⟩ for |+⟩ should be 1
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let rho = DensityMatrix::from_pure_state(&[(s, 0.0), (s, 0.0)]);
        let (re, im) = expectation_value(&Operator::pauli_x(), &rho).unwrap();
        assert!((re - 1.0).abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_evolve_state_rejects_open_system() {
        let mut h = Hamiltonian::new(Operator::pauli_z());
        h.add_dissipator(0.1, Operator::pauli_z());
        let state = StateVector::zero(1);
        assert!(h.evolve_state(&state, 1.0).is_err());
    }

    #[test]
    fn test_evolution_operator_large_norm() {
        // ‖Ht‖ = 100: the unscaled Taylor series diverged here.
        let h = Hamiltonian::new(
            Operator::new(2, vec![(100.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-100.0, 0.0)]).unwrap(),
        );
        let u = h.evolution_operator(1.0).unwrap();
        let e = u.elements();
        assert!((e[0].0 - 100f64.cos()).abs() < 1e-10 && (e[0].1 + 100f64.sin()).abs() < 1e-10);
        assert!((e[3].0 - 100f64.cos()).abs() < 1e-10 && (e[3].1 - 100f64.sin()).abs() < 1e-10);
        let evolved = h.evolve_state(&StateVector::plus(), 1.0).unwrap();
        assert!((evolved.norm() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_evolution_stays_unitary_for_long_times() {
        // Squaring 25 times used to leave ~4e-9 of norm drift here.
        let h = Hamiltonian::new(Operator::pauli_z());
        let t = 1e7;
        let evolved = h.evolve_state(&StateVector::plus(), t).unwrap();
        assert!((evolved.norm() - 1.0).abs() < 1e-12);
        let (re, im) = evolved.amplitude(0).unwrap();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((re - s * t.cos()).abs() < 1e-8 && (im + s * t.sin()).abs() < 1e-8);
        // A 4×4 Hermitian with complex entries, ‖Ht‖ ≈ 1e5.
        let h4 = Operator::new(
            4,
            (0..16)
                .map(|i| {
                    let (r, c) = (i / 4, i % 4);
                    if r == c {
                        (r as f64 - 1.5, 0.0)
                    } else {
                        let sign = if r < c { 1.0 } else { -1.0 };
                        (0.3 * (r + c) as f64, sign * 0.2)
                    }
                })
                .collect(),
        )
        .unwrap();
        let u = Hamiltonian::new(h4).evolution_operator(3e4).unwrap();
        assert!(u.unitarity_deviation() < 1e-12);
    }

    #[test]
    fn test_evolution_non_hermitian_generator() {
        // H = −iγ|1⟩⟨1| (non-Hermitian): e^{−iHt} = diag(1, e^{−γt}).
        let gamma = 0.7;
        let h = Hamiltonian::new(
            Operator::new(2, vec![(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, -gamma)]).unwrap(),
        );
        let u = h.evolution_operator(3.0).unwrap();
        let e = u.elements();
        assert!((e[0].0 - 1.0).abs() < 1e-14);
        assert!((e[3].0 - (-gamma * 3.0f64).exp()).abs() < 1e-13 && e[3].1.abs() < 1e-14);
        // Huge non-Hermitian ‖Ht‖ is rejected instead of spinning.
        assert!(h.evolution_operator(1e300).is_err());
        // Huge Hermitian ‖Ht‖ is fine (pure phases) or rejected as non-finite, never a hang.
        let z = Hamiltonian::new(Operator::pauli_z());
        let _ = z.evolution_operator(1e308);
    }

    #[test]
    fn test_evolution_operator_closed_form_x() {
        // e^{−iXt} = cos t I − i sin t X
        let h = Hamiltonian::new(Operator::pauli_x());
        for t in [0.0, 0.3, 7.3, -42.0] {
            let e = h.evolution_operator(t).unwrap();
            let e = e.elements();
            assert!(
                (e[0].0 - t.cos()).abs() < 1e-11 && e[0].1.abs() < 1e-11,
                "t={t}"
            );
            assert!(
                e[1].0.abs() < 1e-11 && (e[1].1 + t.sin()).abs() < 1e-11,
                "t={t}"
            );
        }
        assert!(h.evolution_operator(f64::NAN).is_err());
    }

    #[test]
    fn test_evolve_density_validates_inputs() {
        let rho = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let closed = Hamiltonian::new(Operator::pauli_z());
        assert!(closed.evolve_density(&rho, 1.0, 0).is_err());
        assert!(closed.evolve_density(&rho, f64::INFINITY, 10).is_err());

        let mut wrong_dim = Hamiltonian::new(Operator::pauli_z());
        wrong_dim.add_dissipator(1.0, Operator::identity(4));
        assert!(matches!(
            wrong_dim.evolve_density(&rho, 0.1, 1),
            Err(KanaError::DimensionMismatch { .. })
        ));

        let negative =
            Hamiltonian::with_dissipators(Operator::pauli_z(), vec![(-0.1, Operator::pauli_x())]);
        assert!(negative.evolve_density(&rho, 0.1, 1).is_err());
    }

    /// Literal Lindblad right-hand side (the pre-1.1.1 O(d⁴) formula).
    fn reference_rhs(
        h: &[(f64, f64)],
        diss: &[(f64, Vec<(f64, f64)>)],
        rho: &[(f64, f64)],
        d: usize,
    ) -> Vec<(f64, f64)> {
        let mul = |a: &[(f64, f64)], b: &[(f64, f64)]| crate::linalg::matmul(a, b, d);
        let hr = mul(h, rho);
        let rh = mul(rho, h);
        let mut out: Vec<(f64, f64)> = hr
            .iter()
            .zip(&rh)
            .map(|(x, y)| ((x.1 - y.1), -(x.0 - y.0)))
            .collect();
        for (g, l) in diss {
            let ld = crate::linalg::dagger(l, d);
            let ldl = mul(&ld, l);
            let lrl = mul(&mul(l, rho), &ld);
            let a = mul(&ldl, rho);
            let b = mul(rho, &ldl);
            for i in 0..d * d {
                out[i].0 += g * (lrl[i].0 - 0.5 * (a[i].0 + b[i].0));
                out[i].1 += g * (lrl[i].1 - 0.5 * (a[i].1 + b[i].1));
            }
        }
        out
    }

    #[test]
    fn test_lindblad_matches_literal_reference() {
        // Complex H on 2 qubits, two dissipators, one complex.
        let h = Operator::new(
            4,
            (0..16)
                .map(|i| {
                    let (r, c) = (i / 4, i % 4);
                    if r == c {
                        (0.3 * r as f64, 0.0)
                    } else if r < c {
                        (0.1 * (r + c) as f64, 0.05 * (c - r) as f64)
                    } else {
                        (0.1 * (r + c) as f64, -0.05 * (r - c) as f64)
                    }
                })
                .collect(),
        )
        .unwrap();
        let l1 = Operator::new(2, vec![(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
            .unwrap()
            .tensor_product(&Operator::identity(2));
        let l2 = Operator::identity(2).tensor_product(
            &Operator::new(2, vec![(0.2, 0.1), (0.0, 0.3), (0.5, 0.0), (-0.1, 0.0)]).unwrap(),
        );
        let ham =
            Hamiltonian::with_dissipators(h.clone(), vec![(0.2, l1.clone()), (0.05, l2.clone())]);
        let psi = [(0.5, 0.0), (0.0, 0.5), (0.5, 0.0), (-0.5, 0.0)];
        let rho0 = DensityMatrix::from_pure_state(&psi);

        // Reference RK4 with the literal RHS.
        let diss = vec![
            (0.2, l1.elements().to_vec()),
            (0.05, l2.elements().to_vec()),
        ];
        let (steps, t) = (50, 1.0);
        let dt = t / steps as f64;
        let mut cur = rho0.elements().to_vec();
        for _ in 0..steps {
            let f = |x: &[(f64, f64)]| reference_rhs(h.elements(), &diss, x, 4);
            let add = |a: &[(f64, f64)], b: &[(f64, f64)], w: f64| -> Vec<(f64, f64)> {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x.0 + w * y.0, x.1 + w * y.1))
                    .collect()
            };
            let k1 = f(&cur);
            let k2 = f(&add(&cur, &k1, dt / 2.0));
            let k3 = f(&add(&cur, &k2, dt / 2.0));
            let k4 = f(&add(&cur, &k3, dt));
            for i in 0..16 {
                cur[i].0 += dt / 6.0 * (k1[i].0 + 2.0 * k2[i].0 + 2.0 * k3[i].0 + k4[i].0);
                cur[i].1 += dt / 6.0 * (k1[i].1 + 2.0 * k2[i].1 + 2.0 * k3[i].1 + k4[i].1);
            }
        }
        let got = ham.evolve_density(&rho0, t, steps).unwrap();
        for (x, y) in got.elements().iter().zip(&cur) {
            assert!((x.0 - y.0).abs() < 1e-13 && (x.1 - y.1).abs() < 1e-13);
        }
        assert!((got.trace().0 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_lindblad_amplitude_damping_analytic() {
        // H = 0, L = σ⁻ = |0⟩⟨1|: ρ₁₁(t) = e^{−γt} ρ₁₁(0), ρ₀₁(t) = e^{−γt/2} ρ₀₁(0)
        let gamma = 0.8;
        let sm = Operator::new(2, vec![(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]).unwrap();
        let ham = Hamiltonian::with_dissipators(
            Operator::new(2, vec![(0.0, 0.0); 4]).unwrap(),
            vec![(gamma, sm)],
        );
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let rho = DensityMatrix::from_pure_state(&[(s, 0.0), (s, 0.0)]);
        let t = 2.0;
        let out = ham.evolve_density(&rho, t, 400).unwrap();
        let p1 = out.element(1, 1).unwrap().0;
        let c01 = out.element(0, 1).unwrap().0;
        assert!((p1 - 0.5 * (-gamma * t).exp()).abs() < 1e-10, "{p1}");
        assert!(
            (c01 - 0.5 * (-gamma * t / 2.0).exp()).abs() < 1e-10,
            "{c01}"
        );
    }
}
