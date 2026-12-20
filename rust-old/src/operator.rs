//! Quantum operators — unitary operators, observables, Pauli matrices, measurement.
//!
//! Operators act on quantum states via matrix-vector multiplication.
//! Unitary operators preserve the norm: U†U = I.

use serde::{Deserialize, Serialize};

use crate::error::{KanaError, Result};
use crate::linalg::{self, C};
use crate::state::StateVector;

/// Tolerance on ‖U†U − I‖ (largest entry) for operations that require a unitary
/// (decompositions, basis-change measurement).
pub(crate) const UNITARY_TOLERANCE: f64 = 1e-8;

/// A quantum operator represented as a dense complex matrix.
///
/// Stored in row-major order as (re, im) pairs. Deserialization runs the same
/// validation as [`Operator::new`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "OperatorRepr")]
pub struct Operator {
    /// Matrix elements in row-major order.
    elements: Vec<(f64, f64)>,
    /// Dimension of the operator (n×n matrix).
    dim: usize,
}

/// Unvalidated serialized form of [`Operator`].
#[derive(Deserialize)]
struct OperatorRepr {
    elements: Vec<(f64, f64)>,
    dim: usize,
}

impl TryFrom<OperatorRepr> for Operator {
    type Error = KanaError;

    fn try_from(repr: OperatorRepr) -> Result<Self> {
        Self::new(repr.dim, repr.elements)
    }
}

/// Result of KAK decomposition of a two-qubit unitary.
///
/// Every U ∈ U(4) can be written as U = e^(iφ) (A₁⊗A₂) exp(i(x·XX + y·YY + z·ZZ)) (B₁⊗B₂)
/// with single-qubit unitaries A, B. The interaction coefficients are reported
/// in the canonical Weyl chamber, π/4 ≥ x ≥ y ≥ |z|, with z ≥ 0 when x = π/4,
/// so two gates are equivalent up to local operations exactly when their
/// coefficients are equal.
#[derive(Debug, Clone)]
pub struct KakDecomposition {
    /// Canonical interaction coefficients \[x, y, z\] where the interaction is
    /// exp(i(x·XX + y·YY + z·ZZ)).
    pub interaction: [f64; 3],
    /// Minimum CNOTs needed: 0 (local), 1, 2, or 3.
    pub cnot_count: usize,
}

/// Magic (Bell) basis, columns (|00⟩+|11⟩)/√2, i(|00⟩−|11⟩)/√2, i(|01⟩+|10⟩)/√2,
/// (|01⟩−|10⟩)/√2. In this basis SU(2)⊗SU(2) is SO(4) and XX, YY, ZZ are diagonal.
fn magic_basis() -> [C; 16] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [
        (s, 0.0),
        (0.0, s),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, s),
        (s, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, s),
        (-s, 0.0),
        (s, 0.0),
        (0.0, -s),
        (0.0, 0.0),
        (0.0, 0.0),
    ]
}

/// Snapping tolerance for canonical KAK coefficients.
const KAK_TOLERANCE: f64 = 1e-9;

/// Eigenvalues of a 4×4 complex symmetric unitary `m`.
///
/// Re(m) and Im(m) are commuting real symmetric matrices, so a generic real
/// combination Re(m) + c·Im(m) shares their orthogonal eigenbasis P and
/// Pᵀ m P is diagonal. A few irrational mixing constants guard against an
/// accidental degeneracy of the combination.
fn symmetric_unitary_eigenvalues(m: &[C; 16]) -> [C; 4] {
    const MIXES: [f64; 5] = [
        0.618_033_988_749_894_8,
        1.324_717_957_244_746,
        0.267_949_192_431_122_7,
        2.236_067_977_499_79,
        0.115_524_530_093_324_4,
    ];
    let mut best = (f64::INFINITY, [linalg::ZERO; 4]);
    for c in MIXES {
        let s: Vec<C> = m.iter().map(|&(re, im)| (re + c * im, 0.0)).collect();
        let eig = linalg::hermitian_eigen(&s, 4, true);
        let p: Vec<f64> = eig.vectors.iter().map(|v| v.0).collect();
        let mut diag = [linalg::ZERO; 4];
        let mut off = 0.0_f64;
        for i in 0..4 {
            for j in 0..4 {
                let (mut re, mut im) = (0.0, 0.0);
                for k in 0..4 {
                    for l in 0..4 {
                        let w = p[k * 4 + i] * p[l * 4 + j];
                        re += w * m[k * 4 + l].0;
                        im += w * m[k * 4 + l].1;
                    }
                }
                if i == j {
                    diag[i] = (re, im);
                } else {
                    off = off.max(re.hypot(im));
                }
            }
        }
        if off < best.0 {
            best = (off, diag);
        }
        if off < 1e-12 {
            break;
        }
    }
    best.1
}

/// Map interaction coefficients into the canonical Weyl chamber
/// π/4 ≥ x ≥ y ≥ |z| (z ≥ 0 when x = π/4).
///
/// Uses the local-equivalence symmetries of exp(i(x·XX + y·YY + z·ZZ)):
/// shifting one coefficient by π/2, negating two, and permuting.
fn weyl_canonical(c: [f64; 3]) -> [f64; 3] {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
    let mut v = c.map(|x| x - FRAC_PI_2 * (x / FRAC_PI_2).round());
    v.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
    if v[0] < 0.0 && v[1] < 0.0 {
        v[0] = -v[0];
        v[1] = -v[1];
    } else if v[0] < 0.0 {
        v[0] = -v[0];
        v[2] = -v[2];
    } else if v[1] < 0.0 {
        v[1] = -v[1];
        v[2] = -v[2];
    }
    for x in &mut v {
        if x.abs() < KAK_TOLERANCE {
            *x = 0.0;
        } else if (x.abs() - FRAC_PI_4).abs() < KAK_TOLERANCE {
            *x = FRAC_PI_4.copysign(*x);
        }
    }
    if v[0] == FRAC_PI_4 && v[2] < 0.0 {
        v[2] = -v[2];
    }
    v
}

impl Operator {
    /// Create an operator from a flat row-major complex matrix.
    ///
    /// Returns an error if `dim` is 0, `elements.len() != dim²`, or any element
    /// is not finite.
    pub fn new(dim: usize, elements: Vec<(f64, f64)>) -> Result<Self> {
        if dim == 0 {
            return Err(KanaError::invalid("operator dimension must be > 0"));
        }
        let expected = dim
            .checked_mul(dim)
            .ok_or_else(|| KanaError::invalid(format!("operator dimension {dim} overflows")))?;
        if elements.len() != expected {
            return Err(KanaError::dimension_mismatch(expected, elements.len()));
        }
        if let Some(i) = elements
            .iter()
            .position(|(re, im)| !re.is_finite() || !im.is_finite())
        {
            return Err(KanaError::invalid(format!(
                "operator element ({}, {}) is not finite",
                i / dim,
                i % dim
            )));
        }
        Ok(Self { elements, dim })
    }

    /// Identity operator for n×n.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        Self {
            elements: linalg::identity(dim),
            dim,
        }
    }

    /// Pauli-X (NOT gate): |0⟩↔|1⟩.
    #[must_use]
    pub fn pauli_x() -> Self {
        Self {
            elements: vec![(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)],
            dim: 2,
        }
    }

    /// Pauli-Y: maps |0⟩→i|1⟩, |1⟩→−i|0⟩.
    #[must_use]
    pub fn pauli_y() -> Self {
        Self {
            elements: vec![(0.0, 0.0), (0.0, -1.0), (0.0, 1.0), (0.0, 0.0)],
            dim: 2,
        }
    }

    /// Pauli-Z: phase flip |1⟩→−|1⟩.
    #[must_use]
    pub fn pauli_z() -> Self {
        Self {
            elements: vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.0, 0.0)],
            dim: 2,
        }
    }

    /// Hadamard gate: creates superposition.
    #[must_use]
    pub fn hadamard() -> Self {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        Self {
            elements: vec![(s, 0.0), (s, 0.0), (s, 0.0), (-s, 0.0)],
            dim: 2,
        }
    }

    /// Phase gate S: |1⟩→i|1⟩.
    #[must_use]
    pub fn phase_s() -> Self {
        Self {
            elements: vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 1.0)],
            dim: 2,
        }
    }

    /// T gate (π/8 gate): |1⟩→e^(iπ/4)|1⟩.
    #[must_use]
    pub fn phase_t() -> Self {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        Self {
            elements: vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (s, s)],
            dim: 2,
        }
    }

    /// Rotation around X axis: Rx(θ) = exp(−iθX/2).
    ///
    /// Rx(θ) = [[cos(θ/2), −i·sin(θ/2)], [−i·sin(θ/2), cos(θ/2)]]
    #[must_use]
    pub fn rx(theta: f64) -> Self {
        let (s, c) = (theta / 2.0).sin_cos();
        Self {
            elements: vec![(c, 0.0), (0.0, -s), (0.0, -s), (c, 0.0)],
            dim: 2,
        }
    }

    /// Rotation around Y axis: Ry(θ) = exp(−iθY/2).
    ///
    /// Ry(θ) = [[cos(θ/2), −sin(θ/2)], [sin(θ/2), cos(θ/2)]]
    #[must_use]
    pub fn ry(theta: f64) -> Self {
        let (s, c) = (theta / 2.0).sin_cos();
        Self {
            elements: vec![(c, 0.0), (-s, 0.0), (s, 0.0), (c, 0.0)],
            dim: 2,
        }
    }

    /// Rotation around Z axis: Rz(θ) = exp(−iθZ/2).
    ///
    /// Rz(θ) = [[e^(−iθ/2), 0], [0, e^(iθ/2)]]
    #[must_use]
    pub fn rz(theta: f64) -> Self {
        let (s, c) = (theta / 2.0).sin_cos();
        Self {
            elements: vec![(c, -s), (0.0, 0.0), (0.0, 0.0), (c, s)],
            dim: 2,
        }
    }

    /// Phase gate with arbitrary angle: |1⟩ → e^(iφ)|1⟩.
    #[must_use]
    pub fn phase(phi: f64) -> Self {
        Self {
            elements: vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), linalg::cis(phi)],
            dim: 2,
        }
    }

    /// CNOT (controlled-X) gate on 2 qubits.
    ///
    /// |00⟩→|00⟩, |01⟩→|01⟩, |10⟩→|11⟩, |11⟩→|10⟩
    /// Control is qubit 0, target is qubit 1.
    #[must_use]
    pub fn cnot() -> Self {
        Self::permutation(&[0, 1, 3, 2])
    }

    /// Controlled-Z gate on 2 qubits.
    ///
    /// |00⟩→|00⟩, |01⟩→|01⟩, |10⟩→|10⟩, |11⟩→−|11⟩
    #[must_use]
    pub fn cz() -> Self {
        let mut op = Self::identity(4);
        op.elements[15] = (-1.0, 0.0);
        op
    }

    /// SWAP gate on 2 qubits.
    ///
    /// |00⟩→|00⟩, |01⟩→|10⟩, |10⟩→|01⟩, |11⟩→|11⟩
    #[must_use]
    pub fn swap() -> Self {
        Self::permutation(&[0, 2, 1, 3])
    }

    /// Toffoli gate (CCX / CCNOT) on 3 qubits.
    ///
    /// Flips qubit 2 iff qubits 0 and 1 are both |1⟩.
    /// |110⟩→|111⟩, |111⟩→|110⟩, all others unchanged.
    #[must_use]
    pub fn toffoli() -> Self {
        Self::permutation(&[0, 1, 2, 3, 4, 5, 7, 6])
    }

    /// Fredkin gate (CSWAP) on 3 qubits.
    ///
    /// Swaps qubits 1 and 2 iff qubit 0 is |1⟩.
    /// |101⟩↔|110⟩, all others unchanged.
    #[must_use]
    pub fn fredkin() -> Self {
        Self::permutation(&[0, 1, 2, 3, 4, 6, 5, 7])
    }

    /// Permutation matrix mapping basis state |i⟩ to |perm\[i\]⟩.
    fn permutation(perm: &[usize]) -> Self {
        let dim = perm.len();
        let mut elements = vec![(0.0, 0.0); dim * dim];
        for (col, &row) in perm.iter().enumerate() {
            elements[row * dim + col] = (1.0, 0.0);
        }
        Self { elements, dim }
    }

    /// Build a controlled-U gate from a single-qubit operator.
    ///
    /// Returns a 4×4 operator: applies U to the target qubit when
    /// the control qubit is |1⟩. Control is qubit 0, target is qubit 1.
    pub fn controlled(u: &Self) -> Result<Self> {
        if u.dim != 2 {
            return Err(KanaError::dimension_mismatch(2, u.dim));
        }
        Ok(Self::controlled_2x2(&u.elements))
    }

    /// |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ U for a 2×2 `u`.
    fn controlled_2x2(u: &[C]) -> Self {
        let mut elements = vec![(0.0, 0.0); 16];
        // Top-left 2×2: identity (control=0)
        elements[0] = (1.0, 0.0);
        elements[5] = (1.0, 0.0);
        // Bottom-right 2×2: U (control=1)
        elements[10] = u[0];
        elements[11] = u[1];
        elements[14] = u[2];
        elements[15] = u[3];
        Self { elements, dim: 4 }
    }

    /// Controlled phase: diag(1, 1, 1, e^(iφ)).
    #[must_use]
    #[cfg_attr(not(feature = "circuit"), allow(dead_code))]
    pub(crate) fn controlled_phase(phi: f64) -> Self {
        let mut op = Self::identity(4);
        op.elements[15] = linalg::cis(phi);
        op
    }

    /// Dimension of this operator.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Direct slice access to all matrix elements (row-major).
    #[inline]
    #[must_use]
    pub fn elements(&self) -> &[(f64, f64)] {
        &self.elements
    }

    /// Get element at (row, col).
    #[inline]
    #[must_use]
    pub fn element(&self, row: usize, col: usize) -> Option<(f64, f64)> {
        if row < self.dim && col < self.dim {
            self.elements.get(row * self.dim + col).copied()
        } else {
            None
        }
    }

    /// Largest entry-wise deviation of U†U from the identity.
    #[must_use]
    pub(crate) fn unitarity_deviation(&self) -> f64 {
        linalg::unitarity_deviation(&self.elements, self.dim)
    }

    /// Apply this operator to a state vector: |ψ'⟩ = U|ψ⟩.
    ///
    /// Returns [`KanaError::NotUnitary`] if the result is not normalized.
    #[inline]
    pub fn apply(&self, state: &StateVector) -> Result<StateVector> {
        if self.dim != state.dimension() {
            return Err(KanaError::dimension_mismatch(self.dim, state.dimension()));
        }
        let amps = state.amplitudes();
        let mut result = vec![(0.0, 0.0); self.dim];
        for (slot, row) in result.iter_mut().zip(self.elements.chunks_exact(self.dim)) {
            let (mut re, mut im) = (0.0, 0.0);
            for (&(m_re, m_im), &(s_re, s_im)) in row.iter().zip(amps) {
                re += m_re * s_re - m_im * s_im;
                im += m_re * s_im + m_im * s_re;
            }
            *slot = (re, im);
        }
        StateVector::new(result).map_err(|e| match e {
            KanaError::NotNormalized { norm } => KanaError::not_unitary((norm - 1.0).abs()),
            other => other,
        })
    }

    /// Compute the conjugate transpose (dagger) U†.
    #[inline]
    #[must_use]
    pub fn dagger(&self) -> Self {
        Self {
            elements: linalg::dagger(&self.elements, self.dim),
            dim: self.dim,
        }
    }

    /// Multiply two operators: C = A × B.
    #[inline]
    pub fn multiply(&self, other: &Self) -> Result<Self> {
        if self.dim != other.dim {
            return Err(KanaError::dimension_mismatch(self.dim, other.dim));
        }
        Ok(Self {
            elements: linalg::matmul(&self.elements, &other.elements, self.dim),
            dim: self.dim,
        })
    }

    /// Tensor product of two operators: A ⊗ B.
    #[must_use]
    pub fn tensor_product(&self, other: &Self) -> Self {
        let new_dim = self.dim * other.dim;
        let mut elements = vec![(0.0, 0.0); new_dim * new_dim];
        for i in 0..self.dim {
            for j in 0..self.dim {
                let (a_re, a_im) = self.elements[i * self.dim + j];
                if a_re == 0.0 && a_im == 0.0 {
                    continue;
                }
                for k in 0..other.dim {
                    for l in 0..other.dim {
                        let (b_re, b_im) = other.elements[k * other.dim + l];
                        let row = i * other.dim + k;
                        let col = j * other.dim + l;
                        elements[row * new_dim + col] =
                            (a_re * b_re - a_im * b_im, a_re * b_im + a_im * b_re);
                    }
                }
            }
        }
        Self {
            elements,
            dim: new_dim,
        }
    }

    // -----------------------------------------------------------------------
    // Decompositions
    // -----------------------------------------------------------------------

    /// ZYZ Euler decomposition of a single-qubit unitary.
    ///
    /// Any U ∈ U(2) can be written as:
    /// U = e^(iα) Rz(β) Ry(γ) Rz(δ)
    ///
    /// Returns `(global_phase, beta, gamma, delta)` with α ∈ (−π/2, π/2] and
    /// γ ∈ \[0, π\], such that [`from_zyz`](Self::from_zyz) reconstructs U exactly
    /// (to rounding). Returns [`KanaError::NotUnitary`] for a non-unitary matrix.
    pub fn zyz_decomposition(&self) -> Result<(f64, f64, f64, f64)> {
        if self.dim != 2 {
            return Err(KanaError::dimension_mismatch(2, self.dim));
        }
        let deviation = self.unitarity_deviation();
        if deviation.is_nan() || deviation > UNITARY_TOLERANCE {
            return Err(KanaError::not_unitary(deviation));
        }
        let [a, b, c, d] = [
            self.elements[0],
            self.elements[1],
            self.elements[2],
            self.elements[3],
        ];
        // Normalize to SU(2): V = e^(−iα) U with α = arg(det U)/2. Then
        // V = [[cos(γ/2) e^(−iσ), −sin(γ/2) e^(−iτ)], [sin(γ/2) e^(iτ), cos(γ/2) e^(iσ)]]
        // with σ = (β+δ)/2, τ = (β−δ)/2. Either square root of det gives a valid
        // V, so there is no branch to get wrong.
        let det = (
            a.0 * d.0 - a.1 * d.1 - (b.0 * c.0 - b.1 * c.1),
            a.0 * d.1 + a.1 * d.0 - (b.0 * c.1 + b.1 * c.0),
        );
        let mut alpha = det.1.atan2(det.0) / 2.0;
        if alpha <= -std::f64::consts::FRAC_PI_2 {
            // atan2(−0.0, x < 0) = −π; the other square root keeps α in (−π/2, π/2].
            alpha += std::f64::consts::PI;
        }
        let unphase = linalg::cis(-alpha);
        let (va, vb, vc, vd) = (
            linalg::cmul(a, unphase),
            linalg::cmul(b, unphase),
            linalg::cmul(c, unphase),
            linalg::cmul(d, unphase),
        );
        // V₁₁ = conj(V₀₀) and V₁₀ = −conj(V₀₁) in SU(2); average both for symmetry.
        let w_diag = (0.5 * (vd.0 + va.0), 0.5 * (vd.1 - va.1)); // cos(γ/2) e^(iσ)
        let w_off = (0.5 * (vc.0 - vb.0), 0.5 * (vc.1 + vb.1)); // sin(γ/2) e^(iτ)
        let gamma = 2.0 * linalg::cabs(w_off).atan2(linalg::cabs(w_diag));
        let sigma = w_diag.1.atan2(w_diag.0);
        let tau = w_off.1.atan2(w_off.0);
        Ok((alpha, sigma + tau, gamma, sigma - tau))
    }

    /// Reconstruct a single-qubit unitary from ZYZ Euler angles.
    ///
    /// U = e^(iα) Rz(β) Ry(γ) Rz(δ)
    #[must_use]
    pub fn from_zyz(global_phase: f64, beta: f64, gamma: f64, delta: f64) -> Self {
        let (s, c) = (gamma / 2.0).sin_cos();
        let sigma = (beta + delta) / 2.0;
        let tau = (beta - delta) / 2.0;
        let scale = |r: f64, phase: f64| {
            let (im, re) = phase.sin_cos();
            (r * re, r * im)
        };
        Self {
            elements: vec![
                scale(c, global_phase - sigma),
                scale(-s, global_phase - tau),
                scale(s, global_phase + tau),
                scale(c, global_phase + sigma),
            ],
            dim: 2,
        }
    }

    /// KAK (Cartan) analysis of a two-qubit unitary.
    ///
    /// Returns the canonical interaction coefficients (see [`KakDecomposition`])
    /// and the minimum number of CNOTs needed to implement the gate:
    /// - 0: product of local unitaries (A⊗B)
    /// - 1: CNOT-equivalent (e.g. CNOT, CZ), coefficients (π/4, 0, 0)
    /// - 2: z = 0 (e.g. iSWAP, controlled-phase, √CNOT)
    /// - 3: everything else (e.g. SWAP, √SWAP)
    ///
    /// The coefficients come from the spectrum of m = U_Bᵀ U_B, where U_B is the
    /// SU(4)-normalized gate in the magic basis (Makhlin's local invariants); the
    /// CNOT count follows Shende, Bullock & Markov, PRA 69, 062321 (2004). The
    /// local unitaries A₁, A₂, B₁, B₂ are not computed.
    ///
    /// Returns [`KanaError::NotUnitary`] for a non-unitary matrix.
    #[tracing::instrument(level = "trace", target = "kana", skip_all)]
    pub fn kak_decomposition(&self) -> Result<KakDecomposition> {
        if self.dim != 4 {
            return Err(KanaError::dimension_mismatch(4, self.dim));
        }
        let deviation = self.unitarity_deviation();
        if deviation.is_nan() || deviation > UNITARY_TOLERANCE {
            return Err(KanaError::not_unitary(deviation));
        }

        // Normalize to SU(4). Any fourth root works: a factor i^k rescales m
        // by ±1, which shifts every coefficient by a multiple of π/2.
        let det = linalg::determinant(&self.elements, 4);
        let unphase = linalg::cis(-det.1.atan2(det.0) / 4.0);
        let u: Vec<C> = self
            .elements
            .iter()
            .map(|&e| linalg::cmul(e, unphase))
            .collect();

        // U_B = B† U B, m = U_Bᵀ U_B.
        let b = magic_basis();
        let ub = linalg::matmul(&linalg::matmul(&linalg::dagger(&b, 4), &u, 4), &b, 4);
        let mut ubt = [linalg::ZERO; 16];
        for i in 0..4 {
            for j in 0..4 {
                ubt[j * 4 + i] = ub[i * 4 + j];
            }
        }
        let m_vec = linalg::matmul(&ubt, &ub, 4);
        let m: [C; 16] = std::array::from_fn(|i| m_vec[i]);

        // For U = k₁ exp(i(x·XX + y·YY + z·ZZ)) k₂, m has eigenvalues e^(2iθ)
        // with θ = (x−y+z, −x+y+z, x+y−z, −x−y−z).
        let theta = symmetric_unitary_eigenvalues(&m).map(|l| l.1.atan2(l.0) / 2.0);
        let interaction = weyl_canonical([
            (theta[0] + theta[2]) / 2.0,
            (theta[1] + theta[2]) / 2.0,
            (theta[0] + theta[1]) / 2.0,
        ]);

        let [x, y, z] = interaction;
        let cnot_count = if x == 0.0 && y == 0.0 && z == 0.0 {
            0
        } else if x == std::f64::consts::FRAC_PI_4 && y == 0.0 && z == 0.0 {
            1
        } else if z == 0.0 {
            2
        } else {
            3
        };

        Ok(KakDecomposition {
            interaction,
            cnot_count,
        })
    }

    /// Convert to sparse representation, dropping entries below tolerance.
    #[must_use]
    pub fn to_sparse(&self) -> SparseOperator {
        SparseOperator::from_dense(self)
    }

    /// Check if a 4×4 operator can be written as A⊗B (tensor product of two 2×2 ops).
    ///
    /// Checks that the four 2×2 blocks of the matrix are all scalar multiples
    /// of a single reference block (rank-1 block structure).
    #[must_use]
    pub fn is_tensor_product_form(&self) -> bool {
        if self.dim != 4 {
            return false;
        }
        let tol = 1e-8;
        let e = &self.elements;
        // Extract four 2×2 blocks: B[i][j] = rows (2i..2i+2), cols (2j..2j+2)
        let block = |bi: usize, bj: usize| -> [(f64, f64); 4] {
            [
                e[(2 * bi) * 4 + 2 * bj],
                e[(2 * bi) * 4 + 2 * bj + 1],
                e[(2 * bi + 1) * 4 + 2 * bj],
                e[(2 * bi + 1) * 4 + 2 * bj + 1],
            ]
        };
        let blocks = [block(0, 0), block(0, 1), block(1, 0), block(1, 1)];

        let is_nonzero =
            |b: &[(f64, f64); 4]| b.iter().any(|(re, im)| re.abs() > tol || im.abs() > tol);

        // Find a non-zero block as reference
        let Some(ref_idx) = (0..4).find(|&i| is_nonzero(&blocks[i])) else {
            return true;
        };
        let ref_block = &blocks[ref_idx];

        // All other non-zero blocks must be scalar multiples of reference
        for (i, blk) in blocks.iter().enumerate() {
            if i == ref_idx || !is_nonzero(blk) {
                continue;
            }
            // Find ratio from first non-zero ref element
            let ratio = blk
                .iter()
                .zip(ref_block.iter())
                .find(|(_, (rr, ri))| rr.abs() > tol || ri.abs() > tol)
                .map(|((br, bi), (rr, ri))| {
                    let d = rr * rr + ri * ri;
                    ((br * rr + bi * ri) / d, (bi * rr - br * ri) / d)
                });
            let Some((r_re, r_im)) = ratio else {
                continue;
            };
            for (b_elem, r_elem) in blk.iter().zip(ref_block.iter()) {
                let exp_re = r_re * r_elem.0 - r_im * r_elem.1;
                let exp_im = r_re * r_elem.1 + r_im * r_elem.0;
                if (b_elem.0 - exp_re).abs() > tol || (b_elem.1 - exp_im).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    /// Sparsity ratio: fraction of zero elements.
    #[inline]
    #[must_use]
    pub fn sparsity(&self) -> f64 {
        let total = self.elements.len();
        if total == 0 {
            return 0.0;
        }
        let zeros = self
            .elements
            .iter()
            .filter(|&&(re, im)| re == 0.0 && im == 0.0)
            .count();
        zeros as f64 / total as f64
    }
}

/// Sparse quantum operator in COO (coordinate) format.
///
/// Stores only non-zero (row, col, value) entries. Efficient for
/// gates with many zeros (CNOT, Toffoli, identity-like operators).
/// Duplicate `(row, col)` entries are summed, as is conventional for COO.
#[derive(Debug, Clone)]
pub struct SparseOperator {
    /// Non-zero entries as (row, col, re, im).
    entries: Vec<(usize, usize, f64, f64)>,
    /// Dimension of the operator (n×n).
    dim: usize,
}

impl SparseOperator {
    /// Create a sparse operator from a list of non-zero entries.
    ///
    /// Duplicate `(row, col)` entries are summed. Returns an error for an entry
    /// out of bounds or a non-finite value.
    pub fn new(dim: usize, entries: Vec<(usize, usize, f64, f64)>) -> Result<Self> {
        if dim == 0 {
            return Err(KanaError::invalid("operator dimension must be > 0"));
        }
        for &(row, col, re, im) in &entries {
            if row >= dim || col >= dim {
                return Err(KanaError::invalid(format!(
                    "entry ({row}, {col}) out of bounds for dim {dim}"
                )));
            }
            if !re.is_finite() || !im.is_finite() {
                return Err(KanaError::invalid(format!(
                    "entry ({row}, {col}) is not finite"
                )));
            }
        }
        Ok(Self { entries, dim })
    }

    /// Convert from a dense operator, dropping entries with magnitude below tolerance.
    #[must_use]
    pub fn from_dense(op: &Operator) -> Self {
        let dim = op.dim();
        let tol = crate::state::NORM_TOLERANCE;
        let entries: Vec<(usize, usize, f64, f64)> = op
            .elements()
            .iter()
            .enumerate()
            .filter_map(|(idx, &(re, im))| {
                if re.abs() > tol || im.abs() > tol {
                    let row = idx / dim;
                    let col = idx % dim;
                    Some((row, col, re, im))
                } else {
                    None
                }
            })
            .collect();
        Self { entries, dim }
    }

    /// Convert back to a dense operator (duplicate entries are summed).
    #[must_use]
    pub fn to_dense(&self) -> Operator {
        let mut elements = vec![(0.0, 0.0); self.dim * self.dim];
        for &(row, col, re, im) in &self.entries {
            let slot = &mut elements[row * self.dim + col];
            slot.0 += re;
            slot.1 += im;
        }
        Operator {
            elements,
            dim: self.dim,
        }
    }

    /// Dimension of this operator.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of stored entries.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.entries.len()
    }

    /// Apply this sparse operator to a state vector: |ψ'⟩ = U|ψ⟩.
    ///
    /// Only multiplies by non-zero entries, skipping all zeros.
    /// For a gate with k non-zero entries out of n², this is O(k) per
    /// output element instead of O(n).
    pub fn apply(&self, state: &StateVector) -> Result<StateVector> {
        if self.dim != state.dimension() {
            return Err(KanaError::dimension_mismatch(self.dim, state.dimension()));
        }
        let amps = state.amplitudes();
        let mut result = vec![(0.0, 0.0); self.dim];
        for &(row, col, m_re, m_im) in &self.entries {
            let (s_re, s_im) = amps[col];
            result[row].0 += m_re * s_re - m_im * s_im;
            result[row].1 += m_re * s_im + m_im * s_re;
        }
        StateVector::new(result).map_err(|e| match e {
            KanaError::NotNormalized { norm } => KanaError::not_unitary((norm - 1.0).abs()),
            other => other,
        })
    }

    /// Sparse matrix-matrix multiply: C = A × B.
    ///
    /// Buckets B's entries by row, so the cost is O(Σ nnz(B row k) over A's
    /// entries) with an O(dim) accumulator, instead of O(nnz(A)·nnz(B)) work
    /// and an O(dim²) dense intermediate. Results below `NORM_TOLERANCE` are dropped.
    pub fn multiply(&self, other: &Self) -> Result<Self> {
        if self.dim != other.dim {
            return Err(KanaError::dimension_mismatch(self.dim, other.dim));
        }
        let dim = self.dim;
        let tol = crate::state::NORM_TOLERANCE;
        let alloc_err = || KanaError::invalid(format!("cannot allocate work space for dim {dim}"));
        let rows = dim.checked_add(1).ok_or_else(alloc_err)?;

        // CSR-style row buckets of `other`.
        let mut row_start: Vec<usize> = Vec::new();
        row_start.try_reserve_exact(rows).map_err(|_| alloc_err())?;
        row_start.resize(rows, 0);
        for &(k, _, _, _) in &other.entries {
            row_start[k + 1] += 1;
        }
        for k in 0..dim {
            row_start[k + 1] += row_start[k];
        }
        let mut cursor = row_start.clone();
        let mut b_rows = vec![(0usize, 0.0, 0.0); other.entries.len()];
        for &(k, j, re, im) in &other.entries {
            b_rows[cursor[k]] = (j, re, im);
            cursor[k] += 1;
        }

        // Group `self` entries by row, then accumulate one output row at a time.
        let mut a_sorted = self.entries.clone();
        a_sorted.sort_unstable_by_key(|e| e.0);
        let mut acc: Vec<(f64, f64)> = Vec::new();
        acc.try_reserve_exact(dim).map_err(|_| alloc_err())?;
        acc.resize(dim, (0.0, 0.0));
        let mut touched: Vec<usize> = Vec::new();
        let mut entries = Vec::new();
        for row_entries in a_sorted.chunk_by(|x, y| x.0 == y.0) {
            let i = row_entries[0].0;
            for &(_, k, a_re, a_im) in row_entries {
                for &(j, b_re, b_im) in &b_rows[row_start[k]..row_start[k + 1]] {
                    let slot = &mut acc[j];
                    if slot.0 == 0.0 && slot.1 == 0.0 {
                        touched.push(j);
                    }
                    slot.0 += a_re * b_re - a_im * b_im;
                    slot.1 += a_re * b_im + a_im * b_re;
                }
            }
            touched.sort_unstable();
            touched.dedup();
            for &j in &touched {
                let (re, im) = acc[j];
                if re.abs() > tol || im.abs() > tol {
                    entries.push((i, j, re, im));
                }
                acc[j] = (0.0, 0.0);
            }
            touched.clear();
        }
        Ok(Self { entries, dim })
    }

    /// Sparse Kronecker (tensor) product.
    #[must_use]
    pub fn tensor_product(&self, other: &Self) -> Self {
        let new_dim = self.dim * other.dim;
        let mut entries = Vec::with_capacity(self.entries.len() * other.entries.len());
        for &(i, j, a_re, a_im) in &self.entries {
            for &(k, l, b_re, b_im) in &other.entries {
                let row = i * other.dim + k;
                let col = j * other.dim + l;
                let re = a_re * b_re - a_im * b_im;
                let im = a_re * b_im + a_im * b_re;
                entries.push((row, col, re, im));
            }
        }
        Self {
            entries,
            dim: new_dim,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity() {
        let id = Operator::identity(2);
        let state = StateVector::zero(1);
        let result = id.apply(&state).unwrap();
        assert!((result.probability(0).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pauli_x_flip() {
        let x = Operator::pauli_x();
        let zero = StateVector::zero(1);
        let result = x.apply(&zero).unwrap();
        // |0⟩ → |1⟩
        assert!(result.probability(0).unwrap().abs() < 1e-10);
        assert!((result.probability(1).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pauli_x_involution() {
        let x = Operator::pauli_x();
        let xx = x.multiply(&x).unwrap();
        let state = StateVector::plus();
        let result = xx.apply(&state).unwrap();
        // X² = I, so state should be unchanged
        let (re, im) = state.inner_product(&result).unwrap();
        assert!((re - 1.0).abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_hadamard_creates_superposition() {
        let h = Operator::hadamard();
        let zero = StateVector::zero(1);
        let result = h.apply(&zero).unwrap();
        let p0 = result.probability(0).unwrap();
        let p1 = result.probability(1).unwrap();
        assert!((p0 - 0.5).abs() < 1e-10);
        assert!((p1 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_hadamard_involution() {
        let h = Operator::hadamard();
        let hh = h.multiply(&h).unwrap();
        let state = StateVector::zero(1);
        let result = hh.apply(&state).unwrap();
        assert!((result.probability(0).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pauli_z_phase() {
        let z = Operator::pauli_z();
        let one = StateVector::one();
        let result = z.apply(&one).unwrap();
        // Z|1⟩ = -|1⟩, probability unchanged
        assert!((result.probability(1).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_dagger() {
        let h = Operator::hadamard();
        let hd = h.dagger();
        // Hadamard is self-adjoint
        for i in 0..2 {
            for j in 0..2 {
                let (a_re, a_im) = h.element(i, j).unwrap();
                let (b_re, b_im) = hd.element(i, j).unwrap();
                assert!((a_re - b_re).abs() < 1e-10);
                assert!((a_im - b_im).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_tensor_product() {
        let x = Operator::pauli_x();
        let id = Operator::identity(2);
        let xi = x.tensor_product(&id);
        assert_eq!(xi.dim(), 4);
    }

    #[test]
    fn test_dimension_mismatch() {
        let op = Operator::identity(2);
        let state = StateVector::zero(2); // 4-dim
        assert!(op.apply(&state).is_err());
    }

    #[test]
    fn test_phase_s() {
        let s = Operator::phase_s();
        assert_eq!(s.dim(), 2);
        let (re, im) = s.element(1, 1).unwrap();
        assert!(re.abs() < 1e-10);
        assert!((im - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_phase_t() {
        let t = Operator::phase_t();
        assert_eq!(t.dim(), 2);
    }

    #[test]
    fn test_cnot_computational_basis() {
        let cnot = Operator::cnot();
        assert_eq!(cnot.dim(), 4);
        // |00⟩ → |00⟩
        let s00 = StateVector::zero(2);
        let r00 = cnot.apply(&s00).unwrap();
        assert!((r00.probability(0).unwrap() - 1.0).abs() < 1e-10);

        // |10⟩ → |11⟩
        let s10 = StateVector::new(vec![(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 0.0)]).unwrap();
        let r10 = cnot.apply(&s10).unwrap();
        assert!((r10.probability(3).unwrap() - 1.0).abs() < 1e-10);

        // |11⟩ → |10⟩
        let s11 = StateVector::new(vec![(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)]).unwrap();
        let r11 = cnot.apply(&s11).unwrap();
        assert!((r11.probability(2).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_cnot_involution() {
        let cnot = Operator::cnot();
        let cnot2 = cnot.multiply(&cnot).unwrap();
        // CNOT² = I
        let id = Operator::identity(4);
        for i in 0..4 {
            for j in 0..4 {
                let (a_re, a_im) = cnot2.element(i, j).unwrap();
                let (b_re, b_im) = id.element(i, j).unwrap();
                assert!((a_re - b_re).abs() < 1e-10);
                assert!((a_im - b_im).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_cz_gate() {
        let cz = Operator::cz();
        assert_eq!(cz.dim(), 4);
        // |11⟩ → −|11⟩
        let s11 = StateVector::new(vec![(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)]).unwrap();
        let r = cz.apply(&s11).unwrap();
        let (re, im) = r.amplitude(3).unwrap();
        assert!((re - (-1.0)).abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_swap_gate() {
        let swap = Operator::swap();
        // |01⟩ → |10⟩
        let s01 = StateVector::new(vec![(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]).unwrap();
        let r = swap.apply(&s01).unwrap();
        assert!((r.probability(2).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_toffoli() {
        let tof = Operator::toffoli();
        assert_eq!(tof.dim(), 8);
        // |110⟩ (idx 6) → |111⟩ (idx 7)
        let mut amps = vec![(0.0, 0.0); 8];
        amps[6] = (1.0, 0.0);
        let s = StateVector::new(amps).unwrap();
        let r = tof.apply(&s).unwrap();
        assert!((r.probability(7).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_toffoli_no_flip() {
        let tof = Operator::toffoli();
        // |100⟩ (idx 4) → |100⟩ (control_b is 0, no flip)
        let mut amps = vec![(0.0, 0.0); 8];
        amps[4] = (1.0, 0.0);
        let s = StateVector::new(amps).unwrap();
        let r = tof.apply(&s).unwrap();
        assert!((r.probability(4).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_toffoli_involution() {
        let tof = Operator::toffoli();
        let tof2 = tof.multiply(&tof).unwrap();
        let id = Operator::identity(8);
        for i in 0..8 {
            for j in 0..8 {
                let (a_re, a_im) = tof2.element(i, j).unwrap();
                let (b_re, b_im) = id.element(i, j).unwrap();
                assert!((a_re - b_re).abs() < 1e-10);
                assert!((a_im - b_im).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_fredkin() {
        let fred = Operator::fredkin();
        assert_eq!(fred.dim(), 8);
        // |101⟩ (idx 5) → |110⟩ (idx 6)
        let mut amps = vec![(0.0, 0.0); 8];
        amps[5] = (1.0, 0.0);
        let s = StateVector::new(amps).unwrap();
        let r = fred.apply(&s).unwrap();
        assert!((r.probability(6).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_fredkin_no_swap() {
        let fred = Operator::fredkin();
        // |010⟩ (idx 2) → |010⟩ (control is 0, no swap)
        let mut amps = vec![(0.0, 0.0); 8];
        amps[2] = (1.0, 0.0);
        let s = StateVector::new(amps).unwrap();
        let r = fred.apply(&s).unwrap();
        assert!((r.probability(2).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_controlled_u() {
        // Controlled-Z = CZ
        let cz_built = Operator::controlled(&Operator::pauli_z()).unwrap();
        let cz = Operator::cz();
        for i in 0..4 {
            for j in 0..4 {
                let (a_re, a_im) = cz_built.element(i, j).unwrap();
                let (b_re, b_im) = cz.element(i, j).unwrap();
                assert!((a_re - b_re).abs() < 1e-10);
                assert!((a_im - b_im).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_controlled_u_dimension_check() {
        let id4 = Operator::identity(4);
        assert!(Operator::controlled(&id4).is_err());
    }

    #[test]
    fn test_sparse_roundtrip() {
        let h = Operator::hadamard();
        let sparse = h.to_sparse();
        let back = sparse.to_dense();
        for i in 0..2 {
            for j in 0..2 {
                let (a_re, a_im) = h.element(i, j).unwrap();
                let (b_re, b_im) = back.element(i, j).unwrap();
                assert!((a_re - b_re).abs() < 1e-10);
                assert!((a_im - b_im).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_sparse_nnz() {
        // Identity 4x4 has 4 non-zero entries
        let id = Operator::identity(4);
        let sparse = id.to_sparse();
        assert_eq!(sparse.nnz(), 4);
        assert_eq!(sparse.dim(), 4);

        // CNOT has 4 non-zero entries
        let cnot = Operator::cnot();
        assert_eq!(cnot.to_sparse().nnz(), 4);
    }

    #[test]
    fn test_sparse_apply_matches_dense() {
        let h = Operator::hadamard();
        let sparse = h.to_sparse();
        let state = StateVector::zero(1);

        let dense_result = h.apply(&state).unwrap();
        let sparse_result = sparse.apply(&state).unwrap();

        for i in 0..2 {
            let (a_re, a_im) = dense_result.amplitude(i).unwrap();
            let (b_re, b_im) = sparse_result.amplitude(i).unwrap();
            assert!((a_re - b_re).abs() < 1e-10);
            assert!((a_im - b_im).abs() < 1e-10);
        }
    }

    #[test]
    fn test_sparse_tensor_product() {
        let x = Operator::pauli_x().to_sparse();
        let id = Operator::identity(2).to_sparse();
        let xi = x.tensor_product(&id);
        assert_eq!(xi.dim(), 4);
        assert_eq!(xi.nnz(), 4); // X⊗I has 4 non-zero entries
    }

    #[test]
    fn test_sparsity() {
        let id = Operator::identity(4);
        assert!((id.sparsity() - 0.75).abs() < 1e-10); // 12/16 zeros

        let tof = Operator::toffoli();
        assert!((tof.sparsity() - 0.875).abs() < 1e-10); // 56/64 zeros
    }

    #[test]
    fn test_zyz_roundtrip_hadamard() {
        let h = Operator::hadamard();
        let (alpha, beta, gamma, delta) = h.zyz_decomposition().unwrap();
        let reconstructed = Operator::from_zyz(alpha, beta, gamma, delta);
        // Check all elements match (up to global phase already accounted for)
        for i in 0..2 {
            for j in 0..2 {
                let (a_re, a_im) = h.element(i, j).unwrap();
                let (b_re, b_im) = reconstructed.element(i, j).unwrap();
                assert!(
                    (a_re - b_re).abs() < 1e-8 && (a_im - b_im).abs() < 1e-8,
                    "mismatch at ({i},{j}): ({a_re},{a_im}) vs ({b_re},{b_im})"
                );
            }
        }
    }

    #[test]
    fn test_zyz_roundtrip_rx() {
        let rx = Operator::rx(1.23);
        let (alpha, beta, gamma, delta) = rx.zyz_decomposition().unwrap();
        let reconstructed = Operator::from_zyz(alpha, beta, gamma, delta);
        for i in 0..2 {
            for j in 0..2 {
                let (a_re, a_im) = rx.element(i, j).unwrap();
                let (b_re, b_im) = reconstructed.element(i, j).unwrap();
                assert!((a_re - b_re).abs() < 1e-8 && (a_im - b_im).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn test_zyz_identity() {
        let id = Operator::identity(2);
        let (_alpha, _beta, gamma, _delta) = id.zyz_decomposition().unwrap();
        assert!(gamma.abs() < 1e-8); // γ ≈ 0 for identity
    }

    #[test]
    fn test_zyz_rejects_non_2x2() {
        let id4 = Operator::identity(4);
        assert!(id4.zyz_decomposition().is_err());
    }

    #[test]
    fn test_kak_identity() {
        let id = Operator::identity(4);
        let kak = id.kak_decomposition().unwrap();
        assert_eq!(kak.cnot_count, 0);
    }

    #[test]
    fn test_kak_cnot() {
        let cnot = Operator::cnot();
        let kak = cnot.kak_decomposition().unwrap();
        assert!(kak.cnot_count >= 1);
    }

    #[test]
    fn test_kak_rejects_non_4x4() {
        let h = Operator::hadamard();
        assert!(h.kak_decomposition().is_err());
    }

    /// Deterministic generator in [-0.5, 0.5).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    fn random_u2(seed: &mut u64) -> Operator {
        let tau = 2.0 * std::f64::consts::PI;
        Operator::from_zyz(
            tau * lcg(seed),
            2.0 * tau * lcg(seed),
            tau * lcg(seed),
            2.0 * tau * lcg(seed),
        )
    }

    fn assert_ops_close(a: &Operator, b: &Operator, tol: f64) {
        for (x, y) in a.elements().iter().zip(b.elements()) {
            assert!(
                (x.0 - y.0).abs() < tol && (x.1 - y.1).abs() < tol,
                "{x:?} vs {y:?}"
            );
        }
    }

    #[test]
    fn test_new_validates() {
        assert!(Operator::new(2, vec![(f64::NAN, 0.0); 4]).is_err());
        assert!(Operator::new(2, vec![(0.0, 0.0); 3]).is_err());
        assert!(Operator::new(1 << 33, vec![]).is_err());
        let bad = r#"{"elements":[[1.0,0.0]],"dim":2}"#;
        assert!(serde_json::from_str::<Operator>(bad).is_err());
        let h = Operator::hadamard();
        let back: Operator = serde_json::from_str(&serde_json::to_string(&h).unwrap()).unwrap();
        assert_eq!(back.elements(), h.elements());
    }

    #[test]
    fn test_zyz_roundtrip_global_phase_branch() {
        // e^{0.9πi}·I: arg(det)/2 lands on the other branch; reconstruction
        // used to return −U.
        let p = 0.9 * std::f64::consts::PI;
        let u = Operator::new(
            2,
            vec![
                (p.cos(), p.sin()),
                (0.0, 0.0),
                (0.0, 0.0),
                (p.cos(), p.sin()),
            ],
        )
        .unwrap();
        let (a, b, g, d) = u.zyz_decomposition().unwrap();
        assert_ops_close(&Operator::from_zyz(a, b, g, d), &u, 1e-12);
    }

    #[test]
    fn test_zyz_roundtrip_random_and_special() {
        let mut seed = 1;
        let mut ops: Vec<Operator> = (0..300).map(|_| random_u2(&mut seed)).collect();
        ops.extend([
            Operator::pauli_x(),
            Operator::pauli_y(),
            Operator::pauli_z(),
            Operator::phase_s(),
            Operator::phase_t().dagger(),
            Operator::rx(std::f64::consts::PI),
            Operator::ry(-std::f64::consts::PI),
            Operator::identity(2),
        ]);
        for u in &ops {
            let (a, b, g, d) = u.zyz_decomposition().unwrap();
            assert!((0.0..=std::f64::consts::PI + 1e-12).contains(&g));
            assert_ops_close(&Operator::from_zyz(a, b, g, d), u, 1e-12);
        }
    }

    #[test]
    fn test_zyz_global_phase_range() {
        let u = Operator::new(2, vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.0, -0.0)]).unwrap();
        let (a, b, g, d) = u.zyz_decomposition().unwrap();
        assert!(
            a > -std::f64::consts::FRAC_PI_2 && a <= std::f64::consts::FRAC_PI_2,
            "{a}"
        );
        assert_ops_close(&Operator::from_zyz(a, b, g, d), &u, 1e-14);
    }

    #[test]
    fn test_zyz_rejects_non_unitary() {
        let m = Operator::new(2, vec![(1.0, 0.0), (1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]).unwrap();
        assert!(matches!(
            m.zyz_decomposition(),
            Err(KanaError::NotUnitary { .. })
        ));
    }

    #[test]
    fn test_from_zyz_matches_rotation_product() {
        let mut seed = 7;
        for _ in 0..50 {
            let (a, b, g, d) = (
                lcg(&mut seed),
                6.0 * lcg(&mut seed),
                3.0 * lcg(&mut seed),
                lcg(&mut seed),
            );
            let product = Operator::rz(b)
                .multiply(&Operator::ry(g))
                .unwrap()
                .multiply(&Operator::rz(d))
                .unwrap();
            let phased: Vec<(f64, f64)> = product
                .elements()
                .iter()
                .map(|&(re, im)| (re * a.cos() - im * a.sin(), re * a.sin() + im * a.cos()))
                .collect();
            assert_ops_close(
                &Operator::from_zyz(a, b, g, d),
                &Operator::new(2, phased).unwrap(),
                1e-14,
            );
        }
    }

    /// exp(i(x·XX + y·YY + z·ZZ)); the three terms commute and square to I.
    fn canonical_gate(x: f64, y: f64, z: f64) -> Operator {
        let term = |c: f64, p: &Operator| {
            let pp = p.tensor_product(p);
            let e: Vec<(f64, f64)> = Operator::identity(4)
                .elements()
                .iter()
                .zip(pp.elements())
                .map(|(i, q)| (c.cos() * i.0 - c.sin() * q.1, c.cos() * i.1 + c.sin() * q.0))
                .collect();
            Operator::new(4, e).unwrap()
        };
        term(x, &Operator::pauli_x())
            .multiply(&term(y, &Operator::pauli_y()))
            .unwrap()
            .multiply(&term(z, &Operator::pauli_z()))
            .unwrap()
    }

    fn assert_kak(u: &Operator, coords: [f64; 3], cnots: usize) {
        let kak = u.kak_decomposition().unwrap();
        for (got, want) in kak.interaction.iter().zip(coords) {
            assert!(
                (got - want).abs() < 1e-9,
                "{:?} vs {coords:?}",
                kak.interaction
            );
        }
        assert_eq!(kak.cnot_count, cnots, "{:?}", kak.interaction);
    }

    #[test]
    fn test_kak_known_gates() {
        use std::f64::consts::{FRAC_PI_4, FRAC_PI_8};
        let swap = Operator::swap();
        let cnot_rev = swap
            .multiply(&Operator::cnot())
            .unwrap()
            .multiply(&swap)
            .unwrap();
        let iswap = Operator::new(
            4,
            vec![
                (1.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 1.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 1.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (1.0, 0.0),
            ],
        )
        .unwrap();
        let dcnot = Operator::cnot().multiply(&cnot_rev).unwrap();
        let local = Operator::hadamard().tensor_product(&Operator::phase_s());

        assert_kak(&Operator::identity(4), [0.0, 0.0, 0.0], 0);
        assert_kak(&local, [0.0, 0.0, 0.0], 0);
        assert_kak(&Operator::cnot(), [FRAC_PI_4, 0.0, 0.0], 1);
        assert_kak(&Operator::cz(), [FRAC_PI_4, 0.0, 0.0], 1);
        assert_kak(&cnot_rev, [FRAC_PI_4, 0.0, 0.0], 1);
        assert_kak(&iswap, [FRAC_PI_4, FRAC_PI_4, 0.0], 2);
        assert_kak(&dcnot, [FRAC_PI_4, FRAC_PI_4, 0.0], 2);
        assert_kak(
            &Operator::controlled_phase(std::f64::consts::FRAC_PI_2),
            [FRAC_PI_8, 0.0, 0.0],
            2,
        );
        assert_kak(&swap, [FRAC_PI_4, FRAC_PI_4, FRAC_PI_4], 3);
        assert_kak(
            &canonical_gate(FRAC_PI_8, FRAC_PI_8, FRAC_PI_8),
            [FRAC_PI_8; 3],
            3,
        );
    }

    #[test]
    fn test_kak_recovers_coordinates_under_random_locals() {
        use std::f64::consts::FRAC_PI_4;
        let mut seed = 99;
        let cases = [
            [0.6, 0.3, 0.1],
            [0.7, 0.2, -0.15],
            [0.5, 0.5, 0.5],
            [FRAC_PI_4, 0.4, 0.2],
            [FRAC_PI_4, 0.4, 0.0],
            [0.3, 0.0, 0.0],
            [0.25, 0.25, -0.25],
            [0.0, 0.0, 0.0],
        ];
        for coords in cases {
            for _ in 0..10 {
                let a = random_u2(&mut seed).tensor_product(&random_u2(&mut seed));
                let b = random_u2(&mut seed).tensor_product(&random_u2(&mut seed));
                let u = a
                    .multiply(&canonical_gate(coords[0], coords[1], coords[2]))
                    .unwrap()
                    .multiply(&b)
                    .unwrap();
                let kak = u.kak_decomposition().unwrap();
                for (got, want) in kak.interaction.iter().zip(coords) {
                    assert!(
                        (got - want).abs() < 1e-9,
                        "{:?} vs {coords:?}",
                        kak.interaction
                    );
                }
            }
        }
    }

    #[test]
    fn test_kak_rejects_non_unitary() {
        let m = Operator::new(4, vec![(0.5, 0.0); 16]).unwrap();
        assert!(matches!(
            m.kak_decomposition(),
            Err(KanaError::NotUnitary { .. })
        ));
    }

    #[test]
    fn test_sparse_duplicates_are_summed_consistently() {
        let sp = SparseOperator::new(
            2,
            vec![(0, 0, 0.5, 0.0), (0, 0, 0.5, 0.0), (1, 1, 1.0, 0.0)],
        )
        .unwrap();
        let dense = sp.to_dense();
        assert_eq!(dense.element(0, 0), Some((1.0, 0.0)));
        let state = StateVector::plus();
        let a = sp.apply(&state).unwrap();
        let b = dense.apply(&state).unwrap();
        assert_eq!(a.amplitudes(), b.amplitudes());
        assert!(SparseOperator::new(2, vec![(0, 0, f64::NAN, 0.0)]).is_err());
    }

    #[test]
    fn test_sparse_multiply_matches_dense() {
        let mut seed = 5;
        let ops: Vec<Operator> = vec![
            Operator::toffoli(),
            Operator::fredkin(),
            Operator::hadamard()
                .tensor_product(&Operator::cnot())
                .multiply(&Operator::toffoli())
                .unwrap(),
            random_u2(&mut seed)
                .tensor_product(&Operator::identity(2))
                .tensor_product(&random_u2(&mut seed)),
        ];
        for a in &ops {
            for b in &ops {
                let dense = a.multiply(b).unwrap();
                let sparse = a.to_sparse().multiply(&b.to_sparse()).unwrap().to_dense();
                assert_ops_close(&dense, &sparse, 1e-12);
            }
        }
        // Absurd dimensions are an error, not a panic.
        let huge = SparseOperator::new(usize::MAX, vec![]).unwrap();
        assert!(huge.multiply(&huge).is_err());
        // Different dimensions are rejected.
        assert!(
            Operator::cnot()
                .to_sparse()
                .multiply(&Operator::hadamard().to_sparse())
                .is_err()
        );
    }

    #[test]
    fn test_permutation_gates_unchanged() {
        let cnot = Operator::cnot();
        assert_eq!(cnot.element(2, 3), Some((1.0, 0.0)));
        assert_eq!(cnot.element(3, 2), Some((1.0, 0.0)));
        assert_eq!(cnot.element(2, 2), Some((0.0, 0.0)));
        assert_eq!(Operator::identity(0).sparsity(), 0.0);
    }
}
