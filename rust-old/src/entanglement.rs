//! Entanglement — Bell states, density matrices, partial trace, concurrence.
//!
//! Entangled states cannot be written as a tensor product of individual qubit states.
//! The density matrix formalism extends pure states to mixed states.

use serde::{Deserialize, Serialize};

use crate::error::{KanaError, Result};
use crate::linalg::{self, C};
use crate::state::NORM_TOLERANCE;

/// `a × b` for subsystem dimensions, as an error on overflow.
fn checked_dim(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| KanaError::invalid(format!("dimension {a} × {b} overflows")))
}

/// Density matrix ρ for a quantum system.
///
/// For pure states: ρ = |ψ⟩⟨ψ|
/// For mixed states: ρ = Σ pᵢ |ψᵢ⟩⟨ψᵢ|
///
/// Deserialization runs the same checks as [`DensityMatrix::new`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "DensityMatrixRepr")]
pub struct DensityMatrix {
    /// Matrix elements in row-major order as (re, im) pairs.
    elements: Vec<(f64, f64)>,
    /// Dimension of the density matrix.
    dim: usize,
}

/// Unvalidated serialized form of [`DensityMatrix`].
#[derive(Deserialize)]
struct DensityMatrixRepr {
    elements: Vec<(f64, f64)>,
    dim: usize,
}

impl TryFrom<DensityMatrixRepr> for DensityMatrix {
    type Error = KanaError;

    fn try_from(repr: DensityMatrixRepr) -> Result<Self> {
        Self::new(repr.dim, repr.elements)
    }
}

impl DensityMatrix {
    /// Create a density matrix from raw elements.
    ///
    /// Checks the shape (`elements.len() == dim²`) and that every element is
    /// finite. Use [`validate`](Self::validate) to also check Hermiticity,
    /// unit trace and positivity.
    pub fn new(dim: usize, elements: Vec<(f64, f64)>) -> Result<Self> {
        let expected = checked_dim(dim, dim)?;
        if elements.len() != expected {
            return Err(KanaError::dimension_mismatch(expected, elements.len()));
        }
        if let Some(i) = elements
            .iter()
            .position(|(re, im)| !re.is_finite() || !im.is_finite())
        {
            return Err(KanaError::invalid(format!(
                "density matrix element ({}, {}) is not finite",
                i / dim,
                i % dim
            )));
        }
        Ok(Self { elements, dim })
    }

    /// Create a pure-state density matrix from amplitudes: ρ = |ψ⟩⟨ψ|.
    #[must_use]
    pub fn from_pure_state(amplitudes: &[(f64, f64)]) -> Self {
        let dim = amplitudes.len();
        let mut elements = vec![(0.0, 0.0); dim * dim];
        for (i, &(a_re, a_im)) in amplitudes.iter().enumerate() {
            for (j, &(b_re, b_im)) in amplitudes.iter().enumerate() {
                // |ψ⟩⟨ψ| element = αᵢ × conj(αⱼ)
                elements[i * dim + j] = (a_re * b_re + a_im * b_im, a_im * b_re - a_re * b_im);
            }
        }
        Self { elements, dim }
    }

    /// Dimension of the density matrix.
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

    /// Trace of the density matrix (should be 1.0 for valid states).
    #[must_use]
    pub fn trace(&self) -> (f64, f64) {
        let mut re = 0.0;
        let mut im = 0.0;
        for i in 0..self.dim {
            let (r, m) = self.elements[i * self.dim + i];
            re += r;
            im += m;
        }
        (re, im)
    }

    /// Validate that this is a physically valid density matrix.
    ///
    /// Checks: (1) Hermitian (ρ = ρ†), (2) trace = 1, (3) positive semi-definite.
    /// Returns `Ok(())` if valid, or a descriptive error.
    pub fn validate(&self) -> Result<()> {
        let n = self.dim;
        // Hermiticity: ρ[i,j] = conj(ρ[j,i]) (diagonal entries real)
        for i in 0..n {
            for j in i..n {
                let (re_ij, im_ij) = self.elements[i * n + j];
                let (re_ji, im_ji) = self.elements[j * n + i];
                if !((re_ij - re_ji).abs() <= NORM_TOLERANCE
                    && (im_ij + im_ji).abs() <= NORM_TOLERANCE)
                {
                    return Err(KanaError::invalid(format!(
                        "not Hermitian at ({i},{j}): ({re_ij},{im_ij}) vs conj ({re_ji},{im_ji})"
                    )));
                }
            }
        }
        // Trace = 1
        let (tr_re, tr_im) = self.trace();
        if !((tr_re - 1.0).abs() <= NORM_TOLERANCE && tr_im.abs() <= NORM_TOLERANCE) {
            return Err(KanaError::invalid(format!(
                "trace = ({tr_re}, {tr_im}), expected (1, 0)"
            )));
        }
        // Positive semi-definite: all eigenvalues ≥ 0
        let evals = self.hermitian_eigenvalues();
        for (i, &e) in evals.iter().enumerate() {
            if e.is_nan() || e < -NORM_TOLERANCE {
                return Err(KanaError::invalid(format!(
                    "eigenvalue {i} = {e} < 0 (not positive semi-definite)"
                )));
            }
        }
        Ok(())
    }

    /// Purity Tr(ρ²): 1.0 for pure states, < 1.0 for mixed states.
    ///
    /// Computed as Σᵢⱼ |ρᵢⱼ|², which equals Tr(ρ²) for Hermitian ρ.
    #[must_use]
    pub fn purity(&self) -> f64 {
        self.elements.iter().map(|(re, im)| re * re + im * im).sum()
    }

    /// Von Neumann entropy S = −Tr(ρ log₂ ρ).
    ///
    /// For a pure state, S = 0. For a maximally mixed n-qubit state, S = n.
    /// Computed from the eigenvalues of the Hermitian density matrix.
    #[must_use]
    pub fn von_neumann_entropy(&self) -> f64 {
        entropy_of(&self.hermitian_eigenvalues())
    }

    /// Compute the real eigenvalues of this Hermitian density matrix, in
    /// decreasing order.
    ///
    /// Uses the cyclic complex Jacobi method on the Hermitian part of the
    /// matrix. Each eigenvalue is accurate to about ε·‖ρ‖_F.
    #[must_use]
    #[tracing::instrument(level = "trace", target = "kana", skip_all, fields(dim = self.dim))]
    pub fn hermitian_eigenvalues(&self) -> Vec<f64> {
        linalg::hermitian_eigen(&self.elements, self.dim, false).values
    }

    /// Partial trace over subsystem B for a bipartite system A⊗B.
    ///
    /// Returns the reduced density matrix for subsystem A.
    pub fn partial_trace_b(&self, dim_a: usize, dim_b: usize) -> Result<Self> {
        if checked_dim(dim_a, dim_b)? != self.dim {
            return Err(KanaError::incompatible_subsystems());
        }
        let mut reduced = vec![(0.0, 0.0); dim_a * dim_a];
        for i in 0..dim_a {
            for j in 0..dim_a {
                let (mut re, mut im) = (0.0, 0.0);
                for k in 0..dim_b {
                    let row = i * dim_b + k;
                    let col = j * dim_b + k;
                    let (r, m) = self.elements[row * self.dim + col];
                    re += r;
                    im += m;
                }
                reduced[i * dim_a + j] = (re, im);
            }
        }
        Ok(Self {
            elements: reduced,
            dim: dim_a,
        })
    }
}

/// −Σ λ log₂ λ over eigenvalues λ > 1e-15.
fn entropy_of(eigenvalues: &[f64]) -> f64 {
    eigenvalues
        .iter()
        .filter(|&&l| l > 1e-15)
        .map(|&l| -l * l.log2())
        .sum()
}

/// Create the Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2.
#[must_use]
pub fn bell_phi_plus() -> Vec<(f64, f64)> {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    vec![(s, 0.0), (0.0, 0.0), (0.0, 0.0), (s, 0.0)]
}

/// Create the Bell state |Φ−⟩ = (|00⟩ − |11⟩)/√2.
#[must_use]
pub fn bell_phi_minus() -> Vec<(f64, f64)> {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    vec![(s, 0.0), (0.0, 0.0), (0.0, 0.0), (-s, 0.0)]
}

/// Create the Bell state |Ψ+⟩ = (|01⟩ + |10⟩)/√2.
#[must_use]
pub fn bell_psi_plus() -> Vec<(f64, f64)> {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    vec![(0.0, 0.0), (s, 0.0), (s, 0.0), (0.0, 0.0)]
}

/// Create the Bell state |Ψ−⟩ = (|01⟩ − |10⟩)/√2.
#[must_use]
pub fn bell_psi_minus() -> Vec<(f64, f64)> {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    vec![(0.0, 0.0), (s, 0.0), (-s, 0.0), (0.0, 0.0)]
}

/// Concurrence of a 2-qubit pure state: C = 2|ad − bc|
/// where |ψ⟩ = a|00⟩ + b|01⟩ + c|10⟩ + d|11⟩.
///
/// Returns 0.0 if `amplitudes` does not have exactly 4 entries. The amplitudes
/// are assumed normalized. (The mixed-state Wootters concurrence,
/// max(0, λ₁ − λ₂ − λ₃ − λ₄) over the square roots of the eigenvalues of
/// ρ(σy⊗σy)ρ*(σy⊗σy), is not implemented.)
#[must_use]
pub fn concurrence_pure(amplitudes: &[(f64, f64)]) -> f64 {
    let &[(a_re, a_im), (b_re, b_im), (c_re, c_im), (d_re, d_im)] = amplitudes else {
        return 0.0;
    };

    // ad - bc (complex multiplication)
    let prod_re = (a_re * d_re - a_im * d_im) - (b_re * c_re - b_im * c_im);
    let prod_im = (a_re * d_im + a_im * d_re) - (b_re * c_im + b_im * c_re);

    2.0 * (prod_re * prod_re + prod_im * prod_im).sqrt()
}

/// Schmidt decomposition of a bipartite pure state.
///
/// For |ψ⟩ ∈ H_A ⊗ H_B, returns the Schmidt coefficients λᵢ such that
/// |ψ⟩ = Σᵢ λᵢ |aᵢ⟩|bᵢ⟩ where λᵢ ≥ 0 and Σ λᵢ² = 1, in decreasing order,
/// omitting coefficients ≤ `NORM_TOLERANCE`.
///
/// The number of non-zero coefficients (Schmidt rank) measures entanglement:
/// rank 1 = separable, rank > 1 = entangled.
///
/// Works with complex amplitudes. With ψ reshaped to the d_A × d_B matrix M,
/// the coefficients are the singular values of M, computed by one-sided
/// Jacobi in O(min(d_A,d_B)²·max(d_A,d_B)) time per sweep. The full
/// (d_A·d_B)² density matrix is never built, and a zero coefficient stays at
/// rounding level (≈1e-16) instead of the ≈1e-8 that √eig(ρ_A) gives, so
/// [`schmidt_rank`] does not count rounding noise as entanglement.
#[tracing::instrument(level = "trace", target = "kana", skip(amplitudes))]
pub fn schmidt_decomposition(
    amplitudes: &[(f64, f64)],
    dim_a: usize,
    dim_b: usize,
) -> Result<Vec<f64>> {
    let total = checked_dim(dim_a, dim_b)?;
    if amplitudes.len() != total {
        return Err(KanaError::dimension_mismatch(total, amplitudes.len()));
    }

    // ψ[a·d_B + b] = M[a][b]. The Schmidt coefficients are the singular
    // values of M; work on the orientation with fewer rows.
    let mut m: Vec<C> = if dim_a <= dim_b {
        amplitudes.to_vec()
    } else {
        let mut t = Vec::with_capacity(total);
        for b in 0..dim_b {
            for a in 0..dim_a {
                t.push(amplitudes[a * dim_b + b]);
            }
        }
        t
    };
    let (rows, cols) = (dim_a.min(dim_b), dim_a.max(dim_b));
    Ok(linalg::singular_values(&mut m, rows, cols)
        .into_iter()
        .filter(|&c| c > NORM_TOLERANCE)
        .collect())
}

/// Schmidt rank of a bipartite state (number of non-zero Schmidt coefficients).
///
/// Rank 1 = separable, rank > 1 = entangled.
pub fn schmidt_rank(amplitudes: &[(f64, f64)], dim_a: usize, dim_b: usize) -> Result<usize> {
    schmidt_decomposition(amplitudes, dim_a, dim_b).map(|c| c.len())
}

/// Reconstruct a single-qubit density matrix from Pauli expectation values.
///
/// Given ⟨X⟩, ⟨Y⟩, ⟨Z⟩ (Bloch vector components), reconstructs:
/// ρ = (I + x·σx + y·σy + z·σz) / 2
///
/// The result is a valid state only if x² + y² + z² ≤ 1 (check with
/// [`DensityMatrix::validate`]); estimates from finite counts can fall outside.
///
/// The expectation values can be estimated from measurement statistics:
/// - ⟨Z⟩ = P(|0⟩) − P(|1⟩) in computational basis
/// - ⟨X⟩ = P(|+⟩) − P(|−⟩) in X basis (apply H before measuring)
/// - ⟨Y⟩ = P(|+i⟩) − P(|−i⟩) in Y basis (apply S†, then H, before measuring)
#[must_use]
pub fn tomography_single_qubit(expect_x: f64, expect_y: f64, expect_z: f64) -> DensityMatrix {
    // ρ = (I + x·σx + y·σy + z·σz) / 2
    // = [ (1+z)/2      (x-iy)/2  ]
    //   [ (x+iy)/2     (1-z)/2   ]
    let elements = vec![
        ((1.0 + expect_z) / 2.0, 0.0),
        (expect_x / 2.0, -expect_y / 2.0),
        (expect_x / 2.0, expect_y / 2.0),
        ((1.0 - expect_z) / 2.0, 0.0),
    ];
    DensityMatrix { elements, dim: 2 }
}

/// Estimate Pauli expectation values from measurement counts.
///
/// Takes counts of 0 and 1 outcomes in each basis:
/// - `z_counts`: (count_0, count_1) from computational basis measurement
/// - `x_counts`: (count_0, count_1) from X basis measurement (H then measure)
/// - `y_counts`: (count_0, count_1) from Y basis measurement (S†, then H, then measure)
///
/// Returns (⟨X⟩, ⟨Y⟩, ⟨Z⟩). A basis with no counts gives 0.
#[must_use]
pub fn estimate_pauli_expectations(
    z_counts: (usize, usize),
    x_counts: (usize, usize),
    y_counts: (usize, usize),
) -> (f64, f64, f64) {
    let expect = |(n0, n1): (usize, usize)| -> f64 {
        let (n0, n1) = (n0 as f64, n1 as f64);
        let total = n0 + n1;
        if total == 0.0 {
            return 0.0;
        }
        (n0 - n1) / total
    };
    (expect(x_counts), expect(y_counts), expect(z_counts))
}

// ---------------------------------------------------------------------------
// Fidelity and distance metrics
// ---------------------------------------------------------------------------

/// Tr(ρσ) for Hermitian ρ, σ (real part of Σᵢⱼ ρᵢⱼ σⱼᵢ).
fn trace_product(rho: &DensityMatrix, sigma: &DensityMatrix) -> f64 {
    let n = rho.dim;
    let mut f = 0.0;
    for i in 0..n {
        for j in 0..n {
            let (r_re, r_im) = rho.elements[i * n + j];
            let (s_re, s_im) = sigma.elements[j * n + i];
            f += r_re * s_re - r_im * s_im;
        }
    }
    f
}

/// Quantum state fidelity F(ρ, σ) = (Tr √(√ρ σ √ρ))² (Uhlmann–Jozsa).
///
/// Exact for any pair of density matrices. When either state is pure
/// (purity 1 within `NORM_TOLERANCE`) it reduces to Tr(ρσ), which is used
/// directly. Otherwise √ρ comes from the eigen-decomposition of ρ (negative
/// rounding-level eigenvalues are clamped to 0) and the eigenvalues νᵢ of
/// √ρ σ √ρ give F = (Σ √νᵢ)².
///
/// Returns a value in \[0, 1\] where 1 means identical states.
#[tracing::instrument(level = "trace", target = "kana", skip_all, fields(dim = rho.dim()))]
pub fn state_fidelity(rho: &DensityMatrix, sigma: &DensityMatrix) -> Result<f64> {
    if rho.dim() != sigma.dim() {
        return Err(KanaError::dimension_mismatch(rho.dim(), sigma.dim()));
    }
    let n = rho.dim();

    if (rho.purity() - 1.0).abs() < NORM_TOLERANCE || (sigma.purity() - 1.0).abs() < NORM_TOLERANCE
    {
        return Ok(trace_product(rho, sigma).clamp(0.0, 1.0));
    }

    let eig = linalg::hermitian_eigen(&rho.elements, n, true);
    let sqrt_rho = linalg::hermitian_function(&eig, n, |l| l.max(0.0).sqrt());
    let inner = linalg::matmul(&linalg::matmul(&sqrt_rho, &sigma.elements, n), &sqrt_rho, n);
    let root_sum: f64 = linalg::hermitian_eigen(&inner, n, false)
        .values
        .iter()
        .map(|&v| v.max(0.0).sqrt())
        .sum();
    Ok((root_sum * root_sum).clamp(0.0, 1.0))
}

/// Trace distance D(ρ, σ) = ½ ‖ρ − σ‖₁.
///
/// The trace distance is the maximum probability of distinguishing
/// the two states in a single measurement. Range: \[0, 1\].
pub fn trace_distance(rho: &DensityMatrix, sigma: &DensityMatrix) -> Result<f64> {
    if rho.dim() != sigma.dim() {
        return Err(KanaError::dimension_mismatch(rho.dim(), sigma.dim()));
    }
    // Compute ρ − σ, then find eigenvalues, then D = ½ Σ |λ_i|
    let diff: Vec<C> = rho
        .elements
        .iter()
        .zip(&sigma.elements)
        .map(|(r, s)| (r.0 - s.0, r.1 - s.1))
        .collect();
    let eigenvalues = linalg::hermitian_eigen(&diff, rho.dim, false).values;
    let trace_norm: f64 = eigenvalues.iter().map(|&l| l.abs()).sum();
    Ok(0.5 * trace_norm)
}

// ---------------------------------------------------------------------------
// Entanglement measures
// ---------------------------------------------------------------------------

/// Partial transpose of a bipartite density matrix over subsystem A.
///
/// For a system A⊗B with dimensions dim_a × dim_b, the partial transpose
/// over A transposes only the A indices: ρ^(T_A)_{ij,kl} = ρ_{kj,il}.
pub fn partial_transpose_a(
    rho: &DensityMatrix,
    dim_a: usize,
    dim_b: usize,
) -> Result<DensityMatrix> {
    if checked_dim(dim_a, dim_b)? != rho.dim() {
        return Err(KanaError::incompatible_subsystems());
    }
    let n = rho.dim();
    let mut elements = vec![(0.0, 0.0); n * n];
    for i_a in 0..dim_a {
        for i_b in 0..dim_b {
            for j_a in 0..dim_a {
                for j_b in 0..dim_b {
                    let row = i_a * dim_b + i_b;
                    let col = j_a * dim_b + j_b;
                    // Transpose A indices: swap i_a ↔ j_a
                    let pt_row = j_a * dim_b + i_b;
                    let pt_col = i_a * dim_b + j_b;
                    elements[pt_row * n + pt_col] = rho.elements[row * n + col];
                }
            }
        }
    }
    Ok(DensityMatrix { elements, dim: n })
}

/// Negativity N(ρ) = (‖ρ^(T_A)‖₁ − 1) / 2.
///
/// A non-zero negativity certifies entanglement (necessary and sufficient
/// for 2×2 and 2×3 systems via the PPT criterion).
pub fn negativity(rho: &DensityMatrix, dim_a: usize, dim_b: usize) -> Result<f64> {
    let pt = partial_transpose_a(rho, dim_a, dim_b)?;
    let eigenvalues = pt.hermitian_eigenvalues();
    let trace_norm: f64 = eigenvalues.iter().map(|&l| l.abs()).sum();
    Ok((trace_norm - 1.0).max(0.0) / 2.0)
}

/// Logarithmic negativity E_N = log₂(2N + 1) where N is the negativity.
///
/// An upper bound on distillable entanglement.
pub fn log_negativity(rho: &DensityMatrix, dim_a: usize, dim_b: usize) -> Result<f64> {
    let n = negativity(rho, dim_a, dim_b)?;
    Ok((2.0 * n + 1.0).log2())
}

/// Quantum mutual information I(A:B) = S(A) + S(B) − S(AB).
///
/// Captures total correlations (classical + quantum) between subsystems.
pub fn mutual_information(rho: &DensityMatrix, dim_a: usize, dim_b: usize) -> Result<f64> {
    if checked_dim(dim_a, dim_b)? != rho.dim() {
        return Err(KanaError::incompatible_subsystems());
    }
    let n = rho.dim();
    let s_ab = rho.von_neumann_entropy();
    let s_a = rho.partial_trace_b(dim_a, dim_b)?.von_neumann_entropy();
    // ρ_B[i][j] = Σ_a ρ[(a,i),(a,j)]
    let mut rho_b = vec![(0.0, 0.0); dim_b * dim_b];
    for i in 0..dim_b {
        for j in 0..dim_b {
            let (mut re, mut im) = (0.0, 0.0);
            for a in 0..dim_a {
                let (r, m) = rho.elements[(a * dim_b + i) * n + (a * dim_b + j)];
                re += r;
                im += m;
            }
            rho_b[i * dim_b + j] = (re, im);
        }
    }
    let s_b = entropy_of(&linalg::hermitian_eigen(&rho_b, dim_b, false).values);
    Ok(s_a + s_b - s_ab)
}

/// Entanglement of formation for a 2-qubit state via the Wootters formula.
///
/// E_F = h((1 + √(1 − C²)) / 2) where h is the binary entropy
/// and C is the concurrence.
#[must_use]
pub fn entanglement_of_formation(concurrence: f64) -> f64 {
    if concurrence <= NORM_TOLERANCE {
        return 0.0;
    }
    let x = (1.0 + (1.0 - concurrence * concurrence).max(0.0).sqrt()) / 2.0;
    // Binary entropy h(x) = -x log₂(x) - (1-x) log₂(1-x)
    let mut h = 0.0;
    if x > 1e-15 {
        h -= x * x.log2();
    }
    if (1.0 - x) > 1e-15 {
        h -= (1.0 - x) * (1.0 - x).log2();
    }
    h
}

/// A quantum noise channel defined by Kraus operators.
///
/// Applies ρ → Σₖ Eₖ ρ Eₖ† where the Eₖ satisfy Σₖ Eₖ†Eₖ = I.
/// Deserialization re-runs the checks of [`NoiseChannel::new`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "NoiseChannelRepr")]
pub struct NoiseChannel {
    /// Kraus operators as (dim, elements) where elements are (re, im) pairs.
    kraus_ops: Vec<Vec<(f64, f64)>>,
    dim: usize,
}

/// Unvalidated serialized form of [`NoiseChannel`].
#[derive(Deserialize)]
struct NoiseChannelRepr {
    kraus_ops: Vec<Vec<(f64, f64)>>,
    dim: usize,
}

impl TryFrom<NoiseChannelRepr> for NoiseChannel {
    type Error = KanaError;

    fn try_from(repr: NoiseChannelRepr) -> Result<Self> {
        Self::new(repr.dim, repr.kraus_ops)
    }
}

/// Tolerance on the Kraus completeness relation Σ E†E = I.
const KRAUS_TOLERANCE: f64 = 1e-6;

impl NoiseChannel {
    /// Create a noise channel from a set of Kraus operators.
    ///
    /// Each operator is a flat row-major complex matrix of size dim×dim.
    ///
    /// Validates that every element is finite and that Σₖ Eₖ†Eₖ ≈ I within
    /// 1e-6 (trace preservation / Kraus completeness).
    pub fn new(dim: usize, kraus_ops: Vec<Vec<(f64, f64)>>) -> Result<Self> {
        if dim == 0 {
            return Err(KanaError::invalid("noise channel dimension must be > 0"));
        }
        let expected = checked_dim(dim, dim)?;
        for op in &kraus_ops {
            if op.len() != expected {
                return Err(KanaError::dimension_mismatch(expected, op.len()));
            }
        }
        // Validate Kraus completeness: Σ E†E ≈ I
        let mut sum = vec![(0.0, 0.0); expected];
        for op in &kraus_ops {
            for i in 0..dim {
                for j in 0..dim {
                    let (mut re, mut im) = (0.0, 0.0);
                    for k in 0..dim {
                        // E†[i][k] = conj(E[k][i])
                        let (e_ki_re, e_ki_im) = op[k * dim + i];
                        let (e_kj_re, e_kj_im) = op[k * dim + j];
                        re += e_ki_re * e_kj_re + e_ki_im * e_kj_im;
                        im += e_ki_re * e_kj_im - e_ki_im * e_kj_re;
                    }
                    sum[i * dim + j].0 += re;
                    sum[i * dim + j].1 += im;
                }
            }
        }
        // Check sum ≈ I (written so that NaN fails)
        for i in 0..dim {
            for j in 0..dim {
                let (re, im) = sum[i * dim + j];
                let expected_re = if i == j { 1.0 } else { 0.0 };
                if !((re - expected_re).abs() <= KRAUS_TOLERANCE && im.abs() <= KRAUS_TOLERANCE) {
                    return Err(KanaError::invalid(format!(
                        "Kraus operators not trace-preserving: Σ E†E[{i},{j}] = ({re:.6}, {im:.6}), expected ({expected_re}, 0)"
                    )));
                }
            }
        }
        Ok(Self { kraus_ops, dim })
    }

    /// Apply this channel to a density matrix: ρ → Σₖ Eₖ ρ Eₖ†.
    pub fn apply(&self, rho: &DensityMatrix) -> Result<DensityMatrix> {
        if rho.dim() != self.dim {
            return Err(KanaError::dimension_mismatch(self.dim, rho.dim()));
        }
        let n = self.dim;
        let mut result = vec![(0.0, 0.0); n * n];
        let mut temp = vec![(0.0, 0.0); n * n];

        for kraus in &self.kraus_ops {
            // temp = E ρ, result += temp E†
            linalg::matmul_into(kraus, &rho.elements, n, &mut temp);
            linalg::matmul_dagger_acc(&temp, kraus, n, &mut result);
        }

        Ok(DensityMatrix {
            elements: result,
            dim: n,
        })
    }

    /// Compose two noise channels: apply self first, then other.
    ///
    /// The composed channel has `self.len() × other.len()` Kraus operators.
    pub fn compose(&self, other: &Self) -> Result<Self> {
        if self.dim != other.dim {
            return Err(KanaError::dimension_mismatch(self.dim, other.dim));
        }
        // Composed Kraus: { F_j E_k } for all j, k
        let n = self.dim;
        let mut composed = Vec::with_capacity(self.kraus_ops.len() * other.kraus_ops.len());
        for f_op in &other.kraus_ops {
            for e_op in &self.kraus_ops {
                composed.push(linalg::matmul(f_op, e_op, n));
            }
        }
        Ok(Self {
            kraus_ops: composed,
            dim: n,
        })
    }

    /// Depolarizing channel: ρ → (1−3p/4)ρ + (p/4)(XρX + YρY + ZρZ).
    ///
    /// `p` is the depolarization probability (0 = no noise, 1 = maximally mixed).
    pub fn depolarizing(p: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(KanaError::invalid(format!(
                "depolarizing probability {p} not in [0, 1]"
            )));
        }
        let s0 = (1.0 - 3.0 * p / 4.0).sqrt();
        let sp = (p / 4.0).sqrt();
        Ok(Self {
            kraus_ops: vec![
                // √(1−3p/4) I
                vec![(s0, 0.0), (0.0, 0.0), (0.0, 0.0), (s0, 0.0)],
                // √(p/4) X
                vec![(0.0, 0.0), (sp, 0.0), (sp, 0.0), (0.0, 0.0)],
                // √(p/4) Y
                vec![(0.0, 0.0), (0.0, -sp), (0.0, sp), (0.0, 0.0)],
                // √(p/4) Z
                vec![(sp, 0.0), (0.0, 0.0), (0.0, 0.0), (-sp, 0.0)],
            ],
            dim: 2,
        })
    }

    /// Amplitude damping channel (energy relaxation, T1 decay).
    ///
    /// `gamma` is the decay probability (0 = no damping, 1 = full relaxation to |0⟩).
    pub fn amplitude_damping(gamma: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(KanaError::invalid(format!(
                "damping probability {gamma} not in [0, 1]"
            )));
        }
        let sg = gamma.sqrt();
        let s1g = (1.0 - gamma).sqrt();
        Ok(Self {
            kraus_ops: vec![
                // E0 = |0⟩⟨0| + √(1−γ)|1⟩⟨1|
                vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (s1g, 0.0)],
                // E1 = √γ |0⟩⟨1|
                vec![(0.0, 0.0), (sg, 0.0), (0.0, 0.0), (0.0, 0.0)],
            ],
            dim: 2,
        })
    }

    /// Phase damping channel (dephasing, T2 decay without energy loss).
    ///
    /// `gamma` is the dephasing probability (0 = no dephasing, 1 = full dephasing).
    pub fn phase_damping(gamma: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(KanaError::invalid(format!(
                "damping probability {gamma} not in [0, 1]"
            )));
        }
        let s1g = (1.0 - gamma).sqrt();
        let sg = gamma.sqrt();
        Ok(Self {
            kraus_ops: vec![
                // E0 = |0⟩⟨0| + √(1−γ)|1⟩⟨1|
                vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (s1g, 0.0)],
                // E1 = √γ |1⟩⟨1|
                vec![(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (sg, 0.0)],
            ],
            dim: 2,
        })
    }

    /// Compute the Choi matrix J(E) via the Choi-Jamiolkowski isomorphism.
    ///
    /// J(E) = Σᵢⱼ E(|i⟩⟨j|) ⊗ |i⟩⟨j|
    ///
    /// The Choi matrix is a d²×d² density matrix (up to normalization by d).
    /// A channel is CP iff J(E) ≥ 0, and TP iff Tr_output(J(E)) = I.
    #[must_use]
    pub fn choi_matrix(&self) -> DensityMatrix {
        let d = self.dim;
        let d2 = d * d;
        let mut choi = vec![(0.0, 0.0); d2 * d2];

        // E(|i⟩⟨j|)[a][b] = Σₖ Eₖ[a][i] conj(Eₖ[b][j])
        for kraus in &self.kraus_ops {
            for i in 0..d {
                for j in 0..d {
                    for a in 0..d {
                        let (x_re, x_im) = kraus[a * d + i];
                        if x_re == 0.0 && x_im == 0.0 {
                            continue;
                        }
                        for b in 0..d {
                            let (y_re, y_im) = kraus[b * d + j];
                            // Place in Choi matrix: J[a*d+i][b*d+j] = E(|i⟩⟨j|)[a][b]
                            let slot = &mut choi[(a * d + i) * d2 + (b * d + j)];
                            slot.0 += x_re * y_re + x_im * y_im;
                            slot.1 += x_im * y_re - x_re * y_im;
                        }
                    }
                }
            }
        }

        DensityMatrix {
            elements: choi,
            dim: d2,
        }
    }

    /// Process fidelity between this channel and the identity channel.
    ///
    /// F_pro = Tr(J(E) · J(I)) / d² = (1/d²) Σₖ |Tr Eₖ|².
    /// For a perfect channel, F_pro = 1.
    #[must_use]
    pub fn process_fidelity(&self) -> f64 {
        let d = self.dim;
        let f: f64 = self
            .kraus_ops
            .iter()
            .map(|kraus| {
                let (re, im) = (0..d).fold((0.0, 0.0), |acc, i| {
                    let (r, m) = kraus[i * d + i];
                    (acc.0 + r, acc.1 + m)
                });
                re * re + im * im
            })
            .sum();
        (f / (d as f64 * d as f64)).clamp(0.0, 1.0)
    }

    /// Average gate fidelity from process fidelity.
    ///
    /// F_avg = (d · F_pro + 1) / (d + 1)
    #[must_use]
    pub fn average_gate_fidelity(&self) -> f64 {
        let d = self.dim as f64;
        let f_pro = self.process_fidelity();
        (d * f_pro + 1.0) / (d + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pure_state_density_matrix() {
        let amps = vec![(1.0, 0.0), (0.0, 0.0)];
        let dm = DensityMatrix::from_pure_state(&amps);
        let (tr_re, tr_im) = dm.trace();
        assert!((tr_re - 1.0).abs() < 1e-10);
        assert!(tr_im.abs() < 1e-10);
    }

    #[test]
    fn test_pure_state_purity() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let amps = vec![(s, 0.0), (s, 0.0)];
        let dm = DensityMatrix::from_pure_state(&amps);
        assert!((dm.purity() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_bell_state_entanglement() {
        let phi_plus = bell_phi_plus();
        let c = concurrence_pure(&phi_plus);
        assert!((c - 1.0).abs() < 1e-10); // maximally entangled
    }

    #[test]
    fn test_product_state_no_entanglement() {
        // |00⟩ = not entangled
        let product = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let c = concurrence_pure(&product);
        assert!(c.abs() < 1e-10);
    }

    #[test]
    fn test_bell_states_maximally_entangled() {
        for bell in [
            bell_phi_plus(),
            bell_phi_minus(),
            bell_psi_plus(),
            bell_psi_minus(),
        ] {
            let c = concurrence_pure(&bell);
            assert!((c - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_partial_trace() {
        let phi_plus = bell_phi_plus();
        let dm = DensityMatrix::from_pure_state(&phi_plus);
        let reduced = dm.partial_trace_b(2, 2).unwrap();
        assert_eq!(reduced.dim(), 2);
        // Reduced state of Bell state is maximally mixed: ρ_A = I/2
        let (re_00, _) = reduced.element(0, 0).unwrap();
        let (re_11, _) = reduced.element(1, 1).unwrap();
        assert!((re_00 - 0.5).abs() < 1e-10);
        assert!((re_11 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_von_neumann_entropy_pure() {
        let amps = vec![(1.0, 0.0), (0.0, 0.0)];
        let dm = DensityMatrix::from_pure_state(&amps);
        assert!(dm.von_neumann_entropy().abs() < 1e-10);
    }

    #[test]
    fn test_von_neumann_entropy_mixed() {
        let phi_plus = bell_phi_plus();
        let dm = DensityMatrix::from_pure_state(&phi_plus);
        let reduced = dm.partial_trace_b(2, 2).unwrap();
        // Maximally mixed 2×2 → S = 1 bit
        assert!((reduced.von_neumann_entropy() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_incompatible_partial_trace() {
        let dm = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        assert!(dm.partial_trace_b(3, 2).is_err());
    }

    #[test]
    fn test_von_neumann_entropy_4x4_pure() {
        // Pure 2-qubit state |00⟩ has S = 0
        let amps = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let dm = DensityMatrix::from_pure_state(&amps);
        assert!(dm.von_neumann_entropy().abs() < 1e-5);
    }

    #[test]
    fn test_von_neumann_entropy_4x4_bell() {
        // Bell state |Φ+⟩: full density matrix is pure (S = 0)
        let phi_plus = bell_phi_plus();
        let dm = DensityMatrix::from_pure_state(&phi_plus);
        assert!(dm.von_neumann_entropy().abs() < 1e-5);
    }

    #[test]
    fn test_eigenvalues_maximally_mixed_2x2() {
        // Maximally mixed: ρ = I/2 → eigenvalues (0.5, 0.5) → S = 1
        let dm =
            DensityMatrix::new(2, vec![(0.5, 0.0), (0.0, 0.0), (0.0, 0.0), (0.5, 0.0)]).unwrap();
        assert!((dm.von_neumann_entropy() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_concurrence_wrong_length() {
        let amps = vec![(1.0, 0.0), (0.0, 0.0)];
        assert!(concurrence_pure(&amps).abs() < 1e-10);
    }

    #[test]
    fn test_schmidt_product_state() {
        // |00⟩ is separable → Schmidt rank 1
        let amps = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let coeffs = schmidt_decomposition(&amps, 2, 2).unwrap();
        assert_eq!(coeffs.len(), 1);
        assert!((coeffs[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_schmidt_bell_state() {
        // |Φ+⟩ is maximally entangled → Schmidt rank 2, coefficients (1/√2, 1/√2)
        let bell = bell_phi_plus();
        let coeffs = schmidt_decomposition(&bell, 2, 2).unwrap();
        assert_eq!(coeffs.len(), 2);
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((coeffs[0] - s).abs() < 1e-5);
        assert!((coeffs[1] - s).abs() < 1e-5);
    }

    #[test]
    fn test_schmidt_rank() {
        let product = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        assert_eq!(schmidt_rank(&product, 2, 2).unwrap(), 1);

        let bell = bell_phi_plus();
        assert_eq!(schmidt_rank(&bell, 2, 2).unwrap(), 2);
    }

    #[test]
    fn test_schmidt_dimension_mismatch() {
        let amps = vec![(1.0, 0.0), (0.0, 0.0)];
        assert!(schmidt_decomposition(&amps, 2, 2).is_err());
    }

    #[test]
    fn test_tomography_zero_state() {
        // |0⟩ has Bloch vector (0, 0, 1)
        let dm = tomography_single_qubit(0.0, 0.0, 1.0);
        let (re00, _) = dm.element(0, 0).unwrap();
        let (re11, _) = dm.element(1, 1).unwrap();
        assert!((re00 - 1.0).abs() < 1e-10);
        assert!(re11.abs() < 1e-10);
    }

    #[test]
    fn test_tomography_plus_state() {
        // |+⟩ has Bloch vector (1, 0, 0)
        let dm = tomography_single_qubit(1.0, 0.0, 0.0);
        // ρ = [[0.5, 0.5], [0.5, 0.5]]
        let (re00, _) = dm.element(0, 0).unwrap();
        let (re01, _) = dm.element(0, 1).unwrap();
        assert!((re00 - 0.5).abs() < 1e-10);
        assert!((re01 - 0.5).abs() < 1e-10);
        assert!((dm.purity() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_tomography_maximally_mixed() {
        // Maximally mixed: (0, 0, 0) → ρ = I/2
        let dm = tomography_single_qubit(0.0, 0.0, 0.0);
        assert!((dm.purity() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_estimate_pauli_expectations() {
        // All |0⟩ measurements in Z basis → ⟨Z⟩ = 1
        let (x, y, z) = estimate_pauli_expectations((100, 0), (50, 50), (50, 50));
        assert!((z - 1.0).abs() < 1e-10);
        assert!(x.abs() < 1e-10);
        assert!(y.abs() < 1e-10);
    }

    #[test]
    fn test_depolarizing_no_noise() {
        let ch = NoiseChannel::depolarizing(0.0).unwrap();
        let dm = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let result = ch.apply(&dm).unwrap();
        assert!((result.purity() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_depolarizing_full_noise() {
        let ch = NoiseChannel::depolarizing(1.0).unwrap();
        let dm = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let result = ch.apply(&dm).unwrap();
        // Fully depolarized → maximally mixed → purity = 0.5
        assert!((result.purity() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_amplitude_damping_no_decay() {
        let ch = NoiseChannel::amplitude_damping(0.0).unwrap();
        let dm = DensityMatrix::from_pure_state(&[(0.0, 0.0), (1.0, 0.0)]); // |1⟩
        let result = ch.apply(&dm).unwrap();
        let (re11, _) = result.element(1, 1).unwrap();
        assert!((re11 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_amplitude_damping_full_decay() {
        let ch = NoiseChannel::amplitude_damping(1.0).unwrap();
        let dm = DensityMatrix::from_pure_state(&[(0.0, 0.0), (1.0, 0.0)]); // |1⟩
        let result = ch.apply(&dm).unwrap();
        // Full decay: |1⟩ → |0⟩
        let (re00, _) = result.element(0, 0).unwrap();
        assert!((re00 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_phase_damping() {
        let ch = NoiseChannel::phase_damping(1.0).unwrap();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let dm = DensityMatrix::from_pure_state(&[(s, 0.0), (s, 0.0)]); // |+⟩
        let result = ch.apply(&dm).unwrap();
        // Full dephasing kills off-diagonals
        let (re01, im01) = result.element(0, 1).unwrap();
        assert!(re01.abs() < 1e-10);
        assert!(im01.abs() < 1e-10);
        // Diagonals preserved
        let (re00, _) = result.element(0, 0).unwrap();
        assert!((re00 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_noise_channel_preserves_trace() {
        let ch = NoiseChannel::depolarizing(0.5).unwrap();
        let dm = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let result = ch.apply(&dm).unwrap();
        let (tr_re, tr_im) = result.trace();
        assert!((tr_re - 1.0).abs() < 1e-10);
        assert!(tr_im.abs() < 1e-10);
    }

    #[test]
    fn test_noise_channel_compose() {
        let ch1 = NoiseChannel::depolarizing(0.1).unwrap();
        let ch2 = NoiseChannel::depolarizing(0.1).unwrap();
        let composed = ch1.compose(&ch2).unwrap();
        let dm = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let result = composed.apply(&dm).unwrap();
        // Composed channel should degrade purity more than single application
        let single = ch1.apply(&dm).unwrap();
        assert!(result.purity() < single.purity() + 1e-10);
    }

    #[test]
    fn test_noise_dimension_mismatch() {
        let ch = NoiseChannel::depolarizing(0.5).unwrap(); // 2×2
        let dm = DensityMatrix::from_pure_state(&bell_phi_plus()); // 4×4
        assert!(ch.apply(&dm).is_err());
    }

    // --- Fidelity / distance tests ---

    #[test]
    fn test_state_fidelity_identical() {
        let dm = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let f = state_fidelity(&dm, &dm).unwrap();
        assert!((f - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_state_fidelity_orthogonal() {
        let dm0 = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let dm1 = DensityMatrix::from_pure_state(&[(0.0, 0.0), (1.0, 0.0)]);
        let f = state_fidelity(&dm0, &dm1).unwrap();
        assert!(f.abs() < 1e-10);
    }

    #[test]
    fn test_trace_distance_identical() {
        let dm = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let d = trace_distance(&dm, &dm).unwrap();
        assert!(d.abs() < 1e-10);
    }

    #[test]
    fn test_trace_distance_orthogonal() {
        let dm0 = DensityMatrix::from_pure_state(&[(1.0, 0.0), (0.0, 0.0)]);
        let dm1 = DensityMatrix::from_pure_state(&[(0.0, 0.0), (1.0, 0.0)]);
        let d = trace_distance(&dm0, &dm1).unwrap();
        assert!((d - 1.0).abs() < 1e-10);
    }

    // --- Entanglement measure tests ---

    #[test]
    fn test_negativity_bell_state() {
        let bell = bell_phi_plus();
        let dm = DensityMatrix::from_pure_state(&bell);
        let n = negativity(&dm, 2, 2).unwrap();
        assert!((n - 0.5).abs() < 1e-5); // maximally entangled → N = 0.5
    }

    #[test]
    fn test_negativity_product_state() {
        let product = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let dm = DensityMatrix::from_pure_state(&product);
        let n = negativity(&dm, 2, 2).unwrap();
        assert!(n.abs() < 1e-5); // separable → N = 0
    }

    #[test]
    fn test_log_negativity_bell() {
        let bell = bell_phi_plus();
        let dm = DensityMatrix::from_pure_state(&bell);
        let en = log_negativity(&dm, 2, 2).unwrap();
        assert!((en - 1.0).abs() < 1e-5); // maximally entangled → E_N = 1
    }

    #[test]
    fn test_mutual_information_bell() {
        let bell = bell_phi_plus();
        let dm = DensityMatrix::from_pure_state(&bell);
        let mi = mutual_information(&dm, 2, 2).unwrap();
        // Bell state: S(A) = S(B) = 1, S(AB) = 0 → I = 2
        assert!((mi - 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_mutual_information_product() {
        let product = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let dm = DensityMatrix::from_pure_state(&product);
        let mi = mutual_information(&dm, 2, 2).unwrap();
        // Product state: S(A) = S(B) = S(AB) = 0 → I = 0
        assert!(mi.abs() < 1e-5);
    }

    #[test]
    fn test_entanglement_of_formation() {
        // C = 1 (maximally entangled) → E_F = 1
        assert!((entanglement_of_formation(1.0) - 1.0).abs() < 1e-10);
        // C = 0 (separable) → E_F = 0
        assert!(entanglement_of_formation(0.0).abs() < 1e-10);
    }

    #[test]
    fn test_partial_transpose_product() {
        // Partial transpose of a product state should still be valid (PSD)
        let product = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let dm = DensityMatrix::from_pure_state(&product);
        let pt = partial_transpose_a(&dm, 2, 2).unwrap();
        // All eigenvalues should be non-negative
        let evals = pt.hermitian_eigenvalues();
        for &e in &evals {
            assert!(e >= -1e-10);
        }
    }

    #[test]
    fn test_partial_transpose_bell_has_negative_eigenvalue() {
        // Bell state partial transpose has a negative eigenvalue (PPT violation)
        let bell = bell_phi_plus();
        let dm = DensityMatrix::from_pure_state(&bell);
        let pt = partial_transpose_a(&dm, 2, 2).unwrap();
        let evals = pt.hermitian_eigenvalues();
        let min_eval = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(min_eval < -0.1); // should be -0.5
    }

    // --- Choi matrix / process tomography tests ---

    #[test]
    fn test_choi_identity_channel() {
        // Identity channel: Kraus = {I}
        let ch = NoiseChannel::new(
            2,
            vec![vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)]],
        )
        .unwrap();
        let choi = ch.choi_matrix();
        assert_eq!(choi.dim(), 4);
        // Choi matrix of identity is |Φ+⟩⟨Φ+| (maximally entangled, unnormalized)
        // Diagonal elements [0,0] and [3,3] should be 1
        let (re00, _) = choi.element(0, 0).unwrap();
        let (re33, _) = choi.element(3, 3).unwrap();
        assert!((re00 - 1.0).abs() < 1e-10);
        assert!((re33 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_process_fidelity_identity() {
        let ch = NoiseChannel::new(
            2,
            vec![vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)]],
        )
        .unwrap();
        let f = ch.process_fidelity();
        assert!((f - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_process_fidelity_depolarizing() {
        let ch = NoiseChannel::depolarizing(0.5).unwrap();
        let f = ch.process_fidelity();
        // Partially noisy → 0 < F < 1
        assert!(f > 0.0 && f < 1.0);
    }

    #[test]
    fn test_average_gate_fidelity_identity() {
        let ch = NoiseChannel::new(
            2,
            vec![vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)]],
        )
        .unwrap();
        let f = ch.average_gate_fidelity();
        assert!((f - 1.0).abs() < 1e-5);
    }

    fn qubit_state(x: f64, y: f64, z: f64) -> DensityMatrix {
        tomography_single_qubit(x, y, z)
    }

    /// Exact qubit fidelity: Tr(ρσ) + 2√(det ρ · det σ).
    fn qubit_fidelity(r: (f64, f64, f64), s: (f64, f64, f64)) -> f64 {
        let dot = r.0 * s.0 + r.1 * s.1 + r.2 * s.2;
        let det = |v: (f64, f64, f64)| (1.0 - (v.0 * v.0 + v.1 * v.1 + v.2 * v.2)) / 4.0;
        (1.0 + dot) / 2.0 + 2.0 * (det(r) * det(s)).sqrt()
    }

    #[test]
    fn test_fidelity_mixed_states_is_exact() {
        let a =
            DensityMatrix::new(2, vec![(0.7, 0.0), (0.0, 0.0), (0.0, 0.0), (0.3, 0.0)]).unwrap();
        let b =
            DensityMatrix::new(2, vec![(0.3, 0.0), (0.0, 0.0), (0.0, 0.0), (0.7, 0.0)]).unwrap();
        // (√0.21 + √0.21)² = 0.84; the old eigenvalue pairing reported 1.0.
        assert!((state_fidelity(&a, &b).unwrap() - 0.84).abs() < 1e-12);

        let cases = [
            ((0.3, 0.2, 0.5), (-0.1, 0.6, 0.2)),
            ((0.0, 0.0, 0.9), (0.9, 0.0, 0.0)),
            ((0.5, -0.5, 0.1), (0.5, -0.5, 0.1)),
            ((0.1, 0.1, 0.1), (0.0, -0.7, 0.3)),
        ];
        for (r, s) in cases {
            let f =
                state_fidelity(&qubit_state(r.0, r.1, r.2), &qubit_state(s.0, s.1, s.2)).unwrap();
            assert!((f - qubit_fidelity(r, s)).abs() < 1e-10, "{r:?} {s:?}: {f}");
        }
    }

    #[test]
    fn test_fidelity_symmetric_and_bounded() {
        let depol = NoiseChannel::depolarizing(0.4).unwrap();
        let damp = NoiseChannel::amplitude_damping(0.3).unwrap();
        let psi = [(0.6, 0.0), (0.0, 0.8)];
        let rho1 = depol.apply(&DensityMatrix::from_pure_state(&psi)).unwrap();
        let rho2 = damp.apply(&qubit_state(0.2, -0.3, 0.4)).unwrap();
        // Two-qubit mixed states as tensor products with different partners.
        let kron = |a: &DensityMatrix, b: &DensityMatrix| {
            let (x, y) = (a.elements(), b.elements());
            let mut e = vec![(0.0, 0.0); 16];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..2 {
                            e[(i * 2 + k) * 4 + (j * 2 + l)] =
                                crate::linalg::cmul(x[i * 2 + j], y[k * 2 + l]);
                        }
                    }
                }
            }
            DensityMatrix::new(4, e).unwrap()
        };
        let a = kron(&rho1, &rho2);
        let b = kron(&rho2, &rho1);
        let fab = state_fidelity(&a, &b).unwrap();
        let fba = state_fidelity(&b, &a).unwrap();
        assert!((fab - fba).abs() < 1e-12);
        // Fidelity is multiplicative over tensor products.
        let f1 = state_fidelity(&rho1, &rho2).unwrap();
        assert!((fab - f1 * f1).abs() < 1e-10, "{fab} vs {}", f1 * f1);
        assert!((state_fidelity(&a, &a).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_hermitian_eigenvalues_complex_entries() {
        // [[2, i], [−i, 2]] → 3, 1
        let m =
            DensityMatrix::new(2, vec![(2.0, 0.0), (0.0, 1.0), (0.0, -1.0), (2.0, 0.0)]).unwrap();
        let ev = m.hermitian_eigenvalues();
        assert!((ev[0] - 3.0).abs() < 1e-14 && (ev[1] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_schmidt_complex_and_rectangular() {
        // Reference: eigenvalues of the reduced density matrix on the smaller side.
        let reference = |amps: &[(f64, f64)], da: usize, db: usize| -> Vec<f64> {
            let dm = DensityMatrix::from_pure_state(amps);
            let reduced = dm.partial_trace_b(da, db).unwrap();
            reduced
                .hermitian_eigenvalues()
                .into_iter()
                .map(|l| l.max(0.0).sqrt())
                .collect()
        };
        let mut seed = 3u64;
        let mut amps: Vec<(f64, f64)> = (0..8)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (a, (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
            })
            .collect();
        let norm = amps
            .iter()
            .map(|a| a.0 * a.0 + a.1 * a.1)
            .sum::<f64>()
            .sqrt();
        for a in &mut amps {
            *a = (a.0 / norm, a.1 / norm);
        }
        for (da, db) in [(2, 4), (4, 2), (1, 8), (8, 1)] {
            let got = schmidt_decomposition(&amps, da, db).unwrap();
            // At most min(d_A, d_B) coefficients; the 4×2 split used to report 4.
            assert_eq!(got.len(), da.min(db), "{da}x{db}");
            let want = reference(&amps, da, db);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-9, "{da}x{db}: {got:?} vs {want:?}");
            }
            let total: f64 = got.iter().map(|c| c * c).sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
        assert!(schmidt_decomposition(&amps, usize::MAX, 2).is_err());
    }

    #[test]
    fn test_schmidt_rank_of_random_product_states() {
        // a ⊗ b with generic complex factors has rank exactly 1.
        let mut seed = 11u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for (da, db) in [(2, 2), (4, 2), (2, 8), (8, 8)] {
            let a: Vec<(f64, f64)> = (0..da).map(|_| (next(), next())).collect();
            let b: Vec<(f64, f64)> = (0..db).map(|_| (next(), next())).collect();
            let mut psi: Vec<(f64, f64)> = a
                .iter()
                .flat_map(|&x| b.iter().map(move |&y| crate::linalg::cmul(x, y)))
                .collect();
            let norm = psi
                .iter()
                .map(|z| z.0 * z.0 + z.1 * z.1)
                .sum::<f64>()
                .sqrt();
            for z in &mut psi {
                *z = (z.0 / norm, z.1 / norm);
            }
            assert_eq!(schmidt_rank(&psi, da, db).unwrap(), 1, "{da}x{db}");
        }
    }

    #[test]
    fn test_density_matrix_validation() {
        assert!(DensityMatrix::new(2, vec![(f64::NAN, 0.0); 4]).is_err());
        assert!(DensityMatrix::new(usize::MAX, vec![]).is_err());
        // tomography can produce NaN; validate must reject it.
        assert!(
            tomography_single_qubit(f64::NAN, 0.0, 0.0)
                .validate()
                .is_err()
        );
        // Outside the Bloch ball: not PSD.
        assert!(tomography_single_qubit(0.0, 0.0, 1.5).validate().is_err());
        // Complex diagonal: not Hermitian.
        let m =
            DensityMatrix::new(2, vec![(0.5, 0.1), (0.0, 0.0), (0.0, 0.0), (0.5, -0.1)]).unwrap();
        assert!(m.validate().is_err());
        let bad = r#"{"elements":[[1.0,0.0]],"dim":2}"#;
        assert!(serde_json::from_str::<DensityMatrix>(bad).is_err());
    }

    #[test]
    fn test_noise_channel_validation() {
        let nan = vec![vec![(f64::NAN, 0.0); 4]];
        assert!(NoiseChannel::new(2, nan).is_err());
        let ch = NoiseChannel::depolarizing(0.2).unwrap();
        let json = serde_json::to_string(&ch).unwrap();
        let back: NoiseChannel = serde_json::from_str(&json).unwrap();
        assert!((back.process_fidelity() - ch.process_fidelity()).abs() < 1e-15);
        let short = r#"{"kraus_ops":[[[1.0,0.0]]],"dim":2}"#;
        assert!(serde_json::from_str::<NoiseChannel>(short).is_err());
        let not_tp = r#"{"kraus_ops":[[[0.5,0.0],[0.0,0.0],[0.0,0.0],[0.5,0.0]]],"dim":2}"#;
        assert!(serde_json::from_str::<NoiseChannel>(not_tp).is_err());
    }

    #[test]
    fn test_process_fidelity_closed_forms() {
        for p in [0.0, 0.1, 0.5, 1.0] {
            let f = NoiseChannel::depolarizing(p).unwrap().process_fidelity();
            assert!((f - (1.0 - 0.75 * p)).abs() < 1e-14);
        }
        for g in [0.0, 0.3, 1.0] {
            let f = NoiseChannel::amplitude_damping(g)
                .unwrap()
                .process_fidelity();
            let want = (1.0 + (1.0 - g).sqrt()).powi(2) / 4.0;
            assert!((f - want).abs() < 1e-14);
            // Consistent with the Choi matrix definition.
            let ch = NoiseChannel::amplitude_damping(g).unwrap();
            let choi = ch.choi_matrix();
            let from_choi: f64 = (0..2)
                .flat_map(|i| (0..2).map(move |j| (i, j)))
                .map(|(i, j)| choi.element(i * 2 + i, j * 2 + j).unwrap().0)
                .sum::<f64>()
                / 4.0;
            assert!((f - from_choi).abs() < 1e-14);
        }
    }

    #[test]
    fn test_estimate_pauli_large_counts() {
        // Arguments are (z, x, y) counts; the result is (⟨X⟩, ⟨Y⟩, ⟨Z⟩).
        let (x, y, z) = estimate_pauli_expectations((usize::MAX, 0), (0, usize::MAX), (1, 1));
        assert_eq!((x, y, z), (-1.0, 0.0, 1.0));
    }

    #[test]
    fn test_mutual_information_bell_and_asymmetric_split() {
        let rho = DensityMatrix::from_pure_state(&bell_phi_plus());
        assert!((mutual_information(&rho, 2, 2).unwrap() - 2.0).abs() < 1e-12);
        // Asymmetric split: |0⟩ ⊗ Bell on 3 qubits as 2×4 has I(A:B) = 0.
        let mut amps = vec![(0.0, 0.0); 8];
        amps[0] = (std::f64::consts::FRAC_1_SQRT_2, 0.0);
        amps[3] = (std::f64::consts::FRAC_1_SQRT_2, 0.0);
        let rho = DensityMatrix::from_pure_state(&amps);
        assert!(mutual_information(&rho, 2, 4).unwrap().abs() < 1e-12);
    }
}
