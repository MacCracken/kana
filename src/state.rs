//! Quantum state vectors — kets, bras, Hilbert spaces, superposition.
//!
//! A quantum state |ψ⟩ is a unit vector in a complex Hilbert space.
//! For n qubits, the state lives in ℂ^(2^n).

use serde::{Deserialize, Serialize};

use crate::error::{KanaError, Result};

/// Tolerance for floating-point comparisons in normalization and unitarity checks.
pub const NORM_TOLERANCE: f64 = 1e-10;

/// Maximum number of qubits supported (prevents overflow in 2^n dimension).
///
/// At 28 qubits, the state vector is 2^28 × 16 bytes = 4 GiB.
/// The OS page cache handles virtual memory transparently.
pub const MAX_QUBITS: usize = 28;

/// A quantum state vector in the computational basis.
///
/// Stores complex amplitudes as pairs of (real, imaginary) components.
/// The state must be normalized: Σ|αᵢ|² = 1.
///
/// Qubit 0 is the most significant bit of a basis index: for two qubits,
/// index 1 is |01⟩ (qubit 0 in |0⟩, qubit 1 in |1⟩).
///
/// Deserialization runs the same validation as [`StateVector::new`] and also
/// checks that `num_qubits` matches the number of amplitudes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "StateVectorRepr")]
pub struct StateVector {
    /// Complex amplitudes as (re, im) pairs.
    amplitudes: Vec<(f64, f64)>,
    /// Number of qubits in the system.
    num_qubits: usize,
}

/// Unvalidated serialized form of [`StateVector`].
#[derive(Deserialize)]
struct StateVectorRepr {
    amplitudes: Vec<(f64, f64)>,
    num_qubits: usize,
}

impl TryFrom<StateVectorRepr> for StateVector {
    type Error = KanaError;

    fn try_from(repr: StateVectorRepr) -> Result<Self> {
        let state = Self::new(repr.amplitudes)?;
        if state.num_qubits != repr.num_qubits {
            return Err(KanaError::invalid(format!(
                "num_qubits = {} does not match {} amplitudes",
                repr.num_qubits,
                state.amplitudes.len()
            )));
        }
        Ok(state)
    }
}

/// Number of amplitudes of an `n`-qubit register, saturating at `usize::MAX`.
#[inline]
#[must_use]
pub(crate) const fn dimension_of(num_qubits: usize) -> usize {
    if num_qubits >= usize::BITS as usize {
        usize::MAX
    } else {
        1usize << num_qubits
    }
}

/// Cumulative Born-rule distribution of a state, for repeated sampling.
pub(crate) struct Cdf {
    /// Running sums of |αᵢ|².
    cumulative: Vec<f64>,
    /// Index of the last outcome with non-zero probability.
    last_nonzero: usize,
}

impl Cdf {
    /// Outcome for a uniform `r ∈ [0, 1)`: the first index whose cumulative
    /// probability exceeds `r · total`. Never returns a zero-probability outcome.
    #[inline]
    #[must_use]
    pub(crate) fn sample(&self, r: f64) -> usize {
        let total = self.cumulative.last().copied().unwrap_or(0.0);
        let target = r * total;
        let idx = self.cumulative.partition_point(|&c| c <= target);
        idx.min(self.last_nonzero)
    }
}

/// Reject sampling values outside \[0, 1).
pub(crate) fn validate_random_values(random_values: &[f64]) -> Result<()> {
    match random_values.iter().find(|r| !(0.0..1.0).contains(*r)) {
        Some(r) => Err(KanaError::invalid(format!(
            "random value {r} not in [0, 1)"
        ))),
        None => Ok(()),
    }
}

impl StateVector {
    /// Create a new state vector from complex amplitudes.
    ///
    /// Validates that the dimension is a power of 2, every amplitude is finite,
    /// and the state is normalized (|‖ψ‖ − 1| ≤ [`NORM_TOLERANCE`]).
    pub fn new(amplitudes: Vec<(f64, f64)>) -> Result<Self> {
        let dim = amplitudes.len();
        if dim == 0 || (dim & (dim - 1)) != 0 {
            return Err(KanaError::invalid(format!(
                "dimension {dim} is not a power of 2"
            )));
        }
        let num_qubits = dim.trailing_zeros() as usize;
        let state = Self {
            amplitudes,
            num_qubits,
        };
        // A NaN or infinite amplitude makes the norm non-finite, so one pass
        // checks both finiteness and normalization.
        let norm = state.norm();
        if !norm.is_finite() {
            return Err(Self::non_finite_error(&state.amplitudes));
        }
        if (norm - 1.0).abs() > NORM_TOLERANCE {
            return Err(KanaError::not_normalized(norm));
        }
        Ok(state)
    }

    /// Error naming the first non-finite amplitude.
    #[cold]
    fn non_finite_error(amplitudes: &[(f64, f64)]) -> KanaError {
        match amplitudes
            .iter()
            .position(|(re, im)| !re.is_finite() || !im.is_finite())
        {
            Some(i) => {
                KanaError::invalid(format!("amplitude {i} is not finite: {:?}", amplitudes[i]))
            }
            None => KanaError::not_normalized(f64::INFINITY),
        }
    }

    /// Mutable access to amplitudes for in-place gate application.
    #[inline]
    #[cfg_attr(not(any(feature = "circuit", feature = "parallel")), allow(dead_code))]
    pub(crate) fn amplitudes_mut(&mut self) -> &mut [(f64, f64)] {
        &mut self.amplitudes
    }

    /// Compute the memory required for an n-qubit state vector in bytes.
    ///
    /// Saturates at `usize::MAX` when the size is not representable.
    #[inline]
    #[must_use]
    pub const fn memory_bytes(num_qubits: usize) -> usize {
        // 2^n amplitudes × 2 f64 per amplitude × 8 bytes per f64
        match dimension_of(num_qubits).checked_mul(16) {
            Some(bytes) => bytes,
            None => usize::MAX,
        }
    }

    /// Create the |0⟩ state for n qubits (all zeros computational basis state).
    ///
    /// # Panics
    ///
    /// Panics if `num_qubits` is 0 or exceeds `MAX_QUBITS`, or the allocation
    /// fails. Use [`try_zero`](Self::try_zero) to handle these as errors.
    #[must_use]
    pub fn zero(num_qubits: usize) -> Self {
        Self::try_zero(num_qubits).expect("failed to allocate state vector")
    }

    /// Try to create the |0⟩ state, returning an error instead of panicking
    /// if `num_qubits` is invalid or allocation fails.
    ///
    /// For 16+ qubits, consider checking `memory_bytes()` first.
    pub fn try_zero(num_qubits: usize) -> Result<Self> {
        if num_qubits == 0 || num_qubits > MAX_QUBITS {
            return Err(KanaError::invalid(format!(
                "num_qubits must be 1..={MAX_QUBITS}, got {num_qubits}"
            )));
        }
        let dim = 1usize << num_qubits;
        let mut amps = Vec::new();
        if amps.try_reserve_exact(dim).is_err() {
            return Err(Self::alloc_error(num_qubits));
        }
        amps.resize(dim, (0.0, 0.0));
        amps[0] = (1.0, 0.0);
        Ok(Self {
            amplitudes: amps,
            num_qubits,
        })
    }

    /// Error for a failed amplitude allocation.
    #[cold]
    fn alloc_error(num_qubits: usize) -> KanaError {
        KanaError::invalid(format!(
            "cannot allocate {} bytes for {num_qubits}-qubit state",
            Self::memory_bytes(num_qubits)
        ))
    }

    /// Create the |1⟩ state for a single qubit.
    #[must_use]
    pub fn one() -> Self {
        Self {
            amplitudes: vec![(0.0, 0.0), (1.0, 0.0)],
            num_qubits: 1,
        }
    }

    /// Create an equal superposition state: (|0⟩ + |1⟩)/√2 for a single qubit.
    #[must_use]
    pub fn plus() -> Self {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        Self {
            amplitudes: vec![(s, 0.0), (s, 0.0)],
            num_qubits: 1,
        }
    }

    /// Create the |−⟩ state: (|0⟩ − |1⟩)/√2.
    #[must_use]
    pub fn minus() -> Self {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        Self {
            amplitudes: vec![(s, 0.0), (-s, 0.0)],
            num_qubits: 1,
        }
    }

    /// Number of qubits in this state.
    #[inline]
    #[must_use]
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Dimension of the Hilbert space (2^n).
    #[inline]
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.amplitudes.len()
    }

    /// Get the complex amplitude at index i.
    #[inline]
    #[must_use]
    pub fn amplitude(&self, i: usize) -> Option<(f64, f64)> {
        self.amplitudes.get(i).copied()
    }

    /// Direct slice access to all amplitudes.
    #[inline]
    #[must_use]
    pub fn amplitudes(&self) -> &[(f64, f64)] {
        &self.amplitudes
    }

    /// Compute the norm (should be 1.0 for valid states).
    #[inline]
    #[must_use]
    pub fn norm(&self) -> f64 {
        self.amplitudes
            .iter()
            .map(|(re, im)| re * re + im * im)
            .sum::<f64>()
            .sqrt()
    }

    /// Renormalize the state vector to unit norm.
    ///
    /// Corrects floating-point drift after many gate applications.
    /// Safe to call periodically during long circuit executions.
    pub fn renormalize(&mut self) {
        let n = self.norm();
        if n > 0.0 && n.is_finite() && (n - 1.0).abs() > f64::EPSILON {
            let inv_n = 1.0 / n;
            for (re, im) in &mut self.amplitudes {
                *re *= inv_n;
                *im *= inv_n;
            }
        }
    }

    /// Probability of measuring basis state |i⟩.
    #[inline]
    #[must_use]
    pub fn probability(&self, i: usize) -> Option<f64> {
        self.amplitudes.get(i).map(|(re, im)| re * re + im * im)
    }

    /// All probabilities for each basis state.
    #[must_use]
    pub fn probabilities(&self) -> Vec<f64> {
        self.amplitudes
            .iter()
            .map(|(re, im)| re * re + im * im)
            .collect()
    }

    /// Find the most probable basis state and its probability.
    ///
    /// For large systems this avoids allocating a full probability vector.
    #[must_use]
    pub fn most_probable(&self) -> (usize, f64) {
        self.amplitudes
            .iter()
            .enumerate()
            .map(|(i, (re, im))| (i, re * re + im * im))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0))
    }

    /// Count of non-negligible basis states (probability > tolerance).
    ///
    /// Useful for understanding effective dimension of the state.
    #[must_use]
    pub fn support_size(&self) -> usize {
        self.amplitudes
            .iter()
            .filter(|(re, im)| re * re + im * im > NORM_TOLERANCE)
            .count()
    }

    /// Inner product ⟨self|other⟩.
    pub fn inner_product(&self, other: &Self) -> Result<(f64, f64)> {
        if self.amplitudes.len() != other.amplitudes.len() {
            return Err(KanaError::dimension_mismatch(
                self.amplitudes.len(),
                other.amplitudes.len(),
            ));
        }
        let (mut re, mut im) = (0.0, 0.0);
        for ((a_re, a_im), (b_re, b_im)) in self.amplitudes.iter().zip(other.amplitudes.iter()) {
            // ⟨a|b⟩ = conj(a) * b = (a_re - i*a_im)(b_re + i*b_im)
            re += a_re * b_re + a_im * b_im;
            im += a_re * b_im - a_im * b_re;
        }
        Ok((re, im))
    }

    /// Tensor product |self⟩ ⊗ |other⟩.
    ///
    /// Returns an error if the combined system exceeds [`MAX_QUBITS`] or the
    /// allocation fails.
    pub fn tensor_product(&self, other: &Self) -> Result<Self> {
        let num_qubits = self.num_qubits + other.num_qubits;
        if num_qubits > MAX_QUBITS {
            return Err(KanaError::invalid(format!(
                "tensor product has {num_qubits} qubits (maximum {MAX_QUBITS})"
            )));
        }
        let mut amps = Vec::new();
        if amps.try_reserve_exact(1usize << num_qubits).is_err() {
            return Err(Self::alloc_error(num_qubits));
        }
        for (a_re, a_im) in &self.amplitudes {
            for (b_re, b_im) in &other.amplitudes {
                amps.push((a_re * b_re - a_im * b_im, a_re * b_im + a_im * b_re));
            }
        }
        Ok(Self {
            amplitudes: amps,
            num_qubits,
        })
    }

    /// Born-rule outcome for a single `r ∈ [0, 1)` with one linear scan.
    ///
    /// `r` is scaled by the total probability, so slight normalization drift
    /// cannot select an outcome past the end, and outcomes with zero
    /// probability are never selected.
    fn born_outcome(&self, r: f64) -> usize {
        let total: f64 = self
            .amplitudes
            .iter()
            .map(|(re, im)| re * re + im * im)
            .sum();
        let target = r * total;
        let mut cumulative = 0.0;
        let mut last_nonzero = 0;
        for (i, (re, im)) in self.amplitudes.iter().enumerate() {
            let p = re * re + im * im;
            if p > 0.0 {
                last_nonzero = i;
                cumulative += p;
                if target < cumulative {
                    return i;
                }
            }
        }
        last_nonzero
    }

    /// Cumulative distribution for repeated sampling.
    pub(crate) fn cdf(&self) -> Cdf {
        let mut running = 0.0;
        let mut last_nonzero = 0;
        let cumulative = self
            .amplitudes
            .iter()
            .enumerate()
            .map(|(i, (re, im))| {
                let p = re * re + im * im;
                if p > 0.0 {
                    last_nonzero = i;
                }
                running += p;
                running
            })
            .collect();
        Cdf {
            cumulative,
            last_nonzero,
        }
    }

    /// Measure the full state in the computational basis using Born rule.
    ///
    /// Takes a random value `r` in \[0, 1) to select the outcome deterministically.
    /// Returns `(outcome_index, collapsed_state)`.
    ///
    /// The state collapses to the measured basis state. Outcomes with zero
    /// probability are never returned.
    pub fn measure(&self, r: f64) -> Result<(usize, Self)> {
        validate_random_values(&[r])?;
        let outcome = self.born_outcome(r);
        // Collapse to |outcome⟩
        let mut collapsed = vec![(0.0, 0.0); self.amplitudes.len()];
        collapsed[outcome] = (1.0, 0.0);
        Ok((
            outcome,
            Self {
                amplitudes: collapsed,
                num_qubits: self.num_qubits,
            },
        ))
    }

    /// Measure a single qubit, collapsing only that qubit.
    ///
    /// Returns `(bit_value, collapsed_state)` where bit_value is 0 or 1.
    /// The remaining qubits are renormalized but not collapsed. An outcome
    /// with zero probability is never returned.
    pub fn measure_qubit(&self, qubit: usize, r: f64) -> Result<(usize, Self)> {
        if qubit >= self.num_qubits {
            return Err(KanaError::invalid_qubit(qubit, self.num_qubits));
        }
        validate_random_values(&[r])?;

        let bit_mask = 1usize << (self.num_qubits - 1 - qubit);

        let (mut p0, mut p1) = (0.0, 0.0);
        for (i, (re, im)) in self.amplitudes.iter().enumerate() {
            let p = re * re + im * im;
            if i & bit_mask == 0 {
                p0 += p;
            } else {
                p1 += p;
            }
        }

        // r is scaled by the total probability; a boundary case that lands on
        // a zero-probability outcome through rounding takes the other one.
        let mut bit_value = usize::from(r * (p0 + p1) >= p0);
        if bit_value == 1 && p1 <= 0.0 {
            bit_value = 0;
        }
        let prob_selected = if bit_value == 0 { p0 } else { p1 };
        if prob_selected <= 0.0 {
            return Err(KanaError::division_by_zero(format!(
                "qubit {qubit} has no measurable outcome (zero state)"
            )));
        }

        // Collapse: zero out amplitudes inconsistent with measurement,
        // renormalize the rest
        let norm_factor = 1.0 / prob_selected.sqrt();
        let keep = if bit_value == 0 { 0 } else { bit_mask };
        let collapsed: Vec<(f64, f64)> = self
            .amplitudes
            .iter()
            .enumerate()
            .map(|(i, &(re, im))| {
                if i & bit_mask == keep {
                    (re * norm_factor, im * norm_factor)
                } else {
                    (0.0, 0.0)
                }
            })
            .collect();

        Ok((
            bit_value,
            Self {
                amplitudes: collapsed,
                num_qubits: self.num_qubits,
            },
        ))
    }

    /// Sample multiple measurement outcomes via Born rule.
    ///
    /// Each `r` value in `random_values` must be in \[0, 1).
    /// Returns a vector of outcome indices (does NOT collapse — each sample
    /// is independent from the original state). Outcomes with zero probability
    /// are never returned.
    ///
    /// Builds the cumulative distribution once and binary-searches it per
    /// sample: O(2ⁿ + m log 2ⁿ) for m samples.
    pub fn sample(&self, random_values: &[f64]) -> Result<Vec<usize>> {
        validate_random_values(random_values)?;
        let cdf = self.cdf();
        Ok(random_values.iter().map(|&r| cdf.sample(r)).collect())
    }

    /// Measure a single qubit in an arbitrary basis defined by a 2×2 unitary.
    ///
    /// `basis_gate` rotates from the measurement basis to the computational basis:
    /// H for the X basis, and the product H·S† (apply S†, then H) for the Y basis.
    /// Returns `(bit_value, collapsed_state)`, rotated back to the original frame.
    ///
    /// Returns an error if `qubit` is out of range or `basis_gate` is not a
    /// 2×2 unitary.
    #[cfg(feature = "operator")]
    pub fn measure_in_basis(
        &self,
        qubit: usize,
        basis_gate: &crate::operator::Operator,
        r: f64,
    ) -> Result<(usize, Self)> {
        if basis_gate.dim() != 2 {
            return Err(KanaError::dimension_mismatch(2, basis_gate.dim()));
        }
        if qubit >= self.num_qubits {
            return Err(KanaError::invalid_qubit(qubit, self.num_qubits));
        }
        let deviation = basis_gate.unitarity_deviation();
        if deviation.is_nan() || deviation > crate::operator::UNITARY_TOLERANCE {
            return Err(KanaError::not_unitary(deviation));
        }
        // Apply basis rotation, measure in computational basis, rotate back
        let bit = crate::kernels::qubit_bit(self.num_qubits, qubit);
        let mut rotated = self.clone();
        crate::kernels::apply_1q(
            &mut rotated.amplitudes,
            bit,
            &crate::kernels::matrix_2x2(basis_gate.elements()),
        );
        let (outcome, mut collapsed) = rotated.measure_qubit(qubit, r)?;
        let basis_inv = basis_gate.dagger();
        crate::kernels::apply_1q(
            &mut collapsed.amplitudes,
            bit,
            &crate::kernels::matrix_2x2(basis_inv.elements()),
        );
        Ok((outcome, collapsed))
    }

    /// Bloch sphere representation for a single-qubit state.
    ///
    /// Returns `(theta, phi)` where the state is:
    /// |ψ⟩ = cos(θ/2)|0⟩ + e^(iφ) sin(θ/2)|1⟩
    ///
    /// Bloch vector: (sin θ cos φ, sin θ sin φ, cos θ)
    /// - θ ∈ \[0, π\]: polar angle (0 = |0⟩, π = |1⟩)
    /// - φ ∈ \[0, 2π): azimuthal angle (0 at the poles, where it is undefined)
    pub fn bloch_angles(&self) -> Result<(f64, f64)> {
        if self.num_qubits != 1 {
            return Err(KanaError::invalid(format!(
                "Bloch sphere only for single-qubit states, got {} qubits",
                self.num_qubits
            )));
        }
        let (a_re, a_im) = self.amplitudes[0];
        let (b_re, b_im) = self.amplitudes[1];
        let alpha_abs = a_re.hypot(a_im);
        let beta_abs = b_re.hypot(b_im);

        // tan(θ/2) = |β|/|α|: well-conditioned everywhere, including the poles,
        // and insensitive to normalization drift (acos(|α|) is NaN for |α| > 1).
        let theta = 2.0 * beta_abs.atan2(alpha_abs);

        let two_pi = 2.0 * std::f64::consts::PI;
        let phi = if alpha_abs <= NORM_TOLERANCE || beta_abs <= NORM_TOLERANCE {
            0.0 // at poles, φ is undefined — conventionally 0
        } else {
            // φ = arg(β) − arg(α) = arg(conj(α)·β)
            let p = (a_re * b_im - a_im * b_re).atan2(a_re * b_re + a_im * b_im);
            let p = if p < 0.0 { p + two_pi } else { p };
            if p >= two_pi { 0.0 } else { p }
        };

        Ok((theta, phi))
    }

    /// Bloch vector (x, y, z) for a single-qubit state.
    ///
    /// x = sin θ cos φ, y = sin θ sin φ, z = cos θ. Computed directly as
    /// (2 Re(ᾱβ), 2 Im(ᾱβ), |α|² − |β|²) / (|α|² + |β|²).
    pub fn bloch_vector(&self) -> Result<(f64, f64, f64)> {
        if self.num_qubits != 1 {
            return Err(KanaError::invalid(format!(
                "Bloch sphere only for single-qubit states, got {} qubits",
                self.num_qubits
            )));
        }
        let (a_re, a_im) = self.amplitudes[0];
        let (b_re, b_im) = self.amplitudes[1];
        let pa = a_re * a_re + a_im * a_im;
        let pb = b_re * b_re + b_im * b_im;
        let total = pa + pb;
        // ᾱβ
        let cross_re = a_re * b_re + a_im * b_im;
        let cross_im = a_re * b_im - a_im * b_re;
        Ok((
            2.0 * cross_re / total,
            2.0 * cross_im / total,
            (pa - pb) / total,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_state() {
        let s = StateVector::zero(1);
        assert_eq!(s.num_qubits(), 1);
        assert_eq!(s.dimension(), 2);
        assert_eq!(s.amplitude(0), Some((1.0, 0.0)));
        assert_eq!(s.amplitude(1), Some((0.0, 0.0)));
    }

    #[test]
    fn test_one_state() {
        let s = StateVector::one();
        assert_eq!(s.probability(0), Some(0.0));
        assert!((s.probability(1).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_plus_state() {
        let s = StateVector::plus();
        let p0 = s.probability(0).unwrap();
        let p1 = s.probability(1).unwrap();
        assert!((p0 - 0.5).abs() < 1e-10);
        assert!((p1 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_minus_state() {
        let s = StateVector::minus();
        let probs = s.probabilities();
        assert!((probs[0] - 0.5).abs() < 1e-10);
        assert!((probs[1] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_norm() {
        let s = StateVector::zero(2);
        assert!((s.norm() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_inner_product_orthogonal() {
        let z = StateVector::zero(1);
        let o = StateVector::one();
        let (re, im) = z.inner_product(&o).unwrap();
        assert!(re.abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_inner_product_self() {
        let s = StateVector::plus();
        let (re, im) = s.inner_product(&s).unwrap();
        assert!((re - 1.0).abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_tensor_product() {
        let z = StateVector::zero(1);
        let o = StateVector::one();
        let zz = z.tensor_product(&o).unwrap();
        assert_eq!(zz.num_qubits(), 2);
        assert_eq!(zz.dimension(), 4);
        // |0⟩⊗|1⟩ = |01⟩ → index 1
        assert!((zz.probability(1).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_new_validates_normalization() {
        let result = StateVector::new(vec![(1.0, 0.0), (1.0, 0.0)]);
        assert!(result.is_err());
    }

    #[test]
    fn test_new_validates_power_of_two() {
        let result = StateVector::new(vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
        assert!(result.is_err());
    }

    #[test]
    fn test_new_valid() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let result = StateVector::new(vec![(s, 0.0), (s, 0.0)]);
        assert!(result.is_ok());
    }

    #[test]
    fn test_multi_qubit_zero() {
        let s = StateVector::zero(3);
        assert_eq!(s.dimension(), 8);
        assert!((s.probability(0).unwrap() - 1.0).abs() < 1e-10);
        for i in 1..8 {
            assert!(s.probability(i).unwrap().abs() < 1e-10);
        }
    }

    #[test]
    fn test_dimension_mismatch_inner() {
        let a = StateVector::zero(1);
        let b = StateVector::zero(2);
        assert!(a.inner_product(&b).is_err());
    }

    #[test]
    fn test_measure_deterministic_zero() {
        let s = StateVector::zero(1);
        let (outcome, collapsed) = s.measure(0.5).unwrap();
        assert_eq!(outcome, 0);
        assert!((collapsed.probability(0).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_measure_deterministic_one() {
        let s = StateVector::one();
        let (outcome, collapsed) = s.measure(0.5).unwrap();
        assert_eq!(outcome, 1);
        assert!((collapsed.probability(1).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_measure_superposition() {
        let s = StateVector::plus();
        // r < 0.5 → outcome 0
        let (outcome_0, _) = s.measure(0.3).unwrap();
        assert_eq!(outcome_0, 0);
        // r >= 0.5 → outcome 1
        let (outcome_1, _) = s.measure(0.7).unwrap();
        assert_eq!(outcome_1, 1);
    }

    #[test]
    fn test_measure_invalid_r() {
        let s = StateVector::zero(1);
        assert!(s.measure(1.0).is_err());
        assert!(s.measure(-0.1).is_err());
    }

    #[test]
    fn test_measure_qubit_bell() {
        // |Φ+⟩ = (|00⟩ + |11⟩)/√2
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let bell = StateVector::new(vec![(s, 0.0), (0.0, 0.0), (0.0, 0.0), (s, 0.0)]).unwrap();

        // Measure qubit 0, r=0.3 → should get 0, collapse to |00⟩
        let (bit, collapsed) = bell.measure_qubit(0, 0.3).unwrap();
        assert_eq!(bit, 0);
        assert!((collapsed.probability(0).unwrap() - 1.0).abs() < 1e-10);

        // Measure qubit 0, r=0.7 → should get 1, collapse to |11⟩
        let (bit, collapsed) = bell.measure_qubit(0, 0.7).unwrap();
        assert_eq!(bit, 1);
        assert!((collapsed.probability(3).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_measure_qubit_oob() {
        let s = StateVector::zero(1);
        assert!(s.measure_qubit(5, 0.5).is_err());
    }

    #[test]
    fn test_sample_deterministic() {
        let s = StateVector::zero(1);
        let outcomes = s.sample(&[0.0, 0.5, 0.99]).unwrap();
        assert_eq!(outcomes, vec![0, 0, 0]);
    }

    #[test]
    fn test_sample_superposition() {
        let s = StateVector::plus();
        let outcomes = s.sample(&[0.1, 0.3, 0.6, 0.9]).unwrap();
        // r < 0.5 → 0, r >= 0.5 → 1
        assert_eq!(outcomes, vec![0, 0, 1, 1]);
    }

    #[test]
    fn test_bloch_zero_state() {
        let s = StateVector::zero(1);
        let (theta, _phi) = s.bloch_angles().unwrap();
        assert!(theta.abs() < 1e-10); // north pole
        let (x, y, z) = s.bloch_vector().unwrap();
        assert!(x.abs() < 1e-10);
        assert!(y.abs() < 1e-10);
        assert!((z - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_bloch_one_state() {
        let s = StateVector::one();
        let (theta, _phi) = s.bloch_angles().unwrap();
        assert!((theta - std::f64::consts::PI).abs() < 1e-10); // south pole
        let (x, y, z) = s.bloch_vector().unwrap();
        assert!(x.abs() < 1e-10);
        assert!(y.abs() < 1e-10);
        assert!((z - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_bloch_plus_state() {
        let s = StateVector::plus();
        let (x, y, z) = s.bloch_vector().unwrap();
        // |+⟩ is on the +x axis
        assert!((x - 1.0).abs() < 1e-10);
        assert!(y.abs() < 1e-10);
        assert!(z.abs() < 1e-10);
    }

    #[test]
    fn test_bloch_minus_state() {
        let s = StateVector::minus();
        let (x, y, z) = s.bloch_vector().unwrap();
        // |−⟩ is on the −x axis
        assert!((x - (-1.0)).abs() < 1e-10);
        assert!(y.abs() < 1e-10);
        assert!(z.abs() < 1e-10);
    }

    #[test]
    fn test_bloch_multi_qubit_rejected() {
        let s = StateVector::zero(2);
        assert!(s.bloch_angles().is_err());
    }

    #[test]
    fn test_try_zero_valid() {
        let s = StateVector::try_zero(4).unwrap();
        assert_eq!(s.num_qubits(), 4);
        assert_eq!(s.dimension(), 16);
    }

    #[test]
    fn test_try_zero_invalid() {
        assert!(StateVector::try_zero(0).is_err());
        assert!(StateVector::try_zero(29).is_err()); // > MAX_QUBITS
    }

    #[test]
    fn test_memory_bytes() {
        assert_eq!(StateVector::memory_bytes(1), 32); // 2 × 16
        assert_eq!(StateVector::memory_bytes(10), 16384); // 1024 × 16
    }

    #[test]
    fn test_most_probable() {
        let s = StateVector::zero(2);
        let (idx, prob) = s.most_probable();
        assert_eq!(idx, 0);
        assert!((prob - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_most_probable_superposition() {
        let s = StateVector::plus();
        let (_idx, prob) = s.most_probable();
        assert!((prob - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_support_size() {
        let s = StateVector::zero(3);
        assert_eq!(s.support_size(), 1); // only |000⟩

        let s = StateVector::plus();
        assert_eq!(s.support_size(), 2); // |0⟩ and |1⟩
    }

    #[test]
    fn test_new_rejects_non_finite() {
        assert!(StateVector::new(vec![(f64::NAN, 0.0), (0.0, 0.0)]).is_err());
        assert!(StateVector::new(vec![(1.0, 0.0), (0.0, f64::INFINITY)]).is_err());
        assert!(StateVector::new(vec![(f64::NAN, f64::NAN)]).is_err());
    }

    #[test]
    fn test_deserialize_validates() {
        let bad_qubits = r#"{"amplitudes":[[1.0,0.0],[0.0,0.0]],"num_qubits":5}"#;
        assert!(serde_json::from_str::<StateVector>(bad_qubits).is_err());
        let unnormalized = r#"{"amplitudes":[[1.0,0.0],[1.0,0.0]],"num_qubits":1}"#;
        assert!(serde_json::from_str::<StateVector>(unnormalized).is_err());
        let not_pow2 = r#"{"amplitudes":[[1.0,0.0],[0.0,0.0],[0.0,0.0]],"num_qubits":1}"#;
        assert!(serde_json::from_str::<StateVector>(not_pow2).is_err());
        let s = StateVector::plus();
        let back: StateVector = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back.amplitudes(), s.amplitudes());
        assert_eq!(back.num_qubits(), 1);
    }

    #[test]
    fn test_measure_never_selects_zero_probability_outcome() {
        // Norm slightly below 1: r near 1 used to fall through to the last
        // index, which has probability 0.
        let s = StateVector::new(vec![(1.0 - 1e-11, 0.0), (0.0, 0.0)]).unwrap();
        let (outcome, collapsed) = s.measure(0.999_999_999_99).unwrap();
        assert_eq!(outcome, 0);
        assert!((collapsed.probability(0).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(s.sample(&[0.999_999_999_999]).unwrap(), vec![0]);

        let mut amps = vec![(0.0, 0.0); 8];
        amps[2] = (1.0 - 5e-11, 0.0);
        let s = StateVector::new(amps).unwrap();
        let r = 1.0 - f64::EPSILON;
        assert_eq!(s.measure(r).unwrap().0, 2);
        assert_eq!(s.sample(&[0.0, 0.5, r]).unwrap(), vec![2, 2, 2]);
    }

    #[test]
    fn test_measure_qubit_boundary_takes_possible_outcome() {
        let s = StateVector::new(vec![(1.0 - 1e-11, 0.0), (0.0, 0.0)]).unwrap();
        let (bit, collapsed) = s.measure_qubit(0, 1.0 - f64::EPSILON).unwrap();
        assert_eq!(bit, 0);
        assert!((collapsed.norm() - 1.0).abs() < 1e-12);
        // Tiny but non-zero probabilities are still measurable.
        let eps: f64 = 1e-6;
        let s = StateVector::new(vec![((1.0 - eps * eps).sqrt(), 0.0), (eps, 0.0)]).unwrap();
        let (bit, collapsed) = s.measure_qubit(0, 1.0 - 1e-13).unwrap();
        assert_eq!(bit, 1);
        assert!((collapsed.probability(1).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_sample_matches_linear_scan() {
        let mut seed = 42u64;
        let mut amps: Vec<(f64, f64)> = (0..64)
            .map(|i| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                // Some exact zeros to exercise the zero-probability skip.
                if i % 7 == 0 {
                    (0.0, 0.0)
                } else {
                    ((seed >> 40) as f64, (i as f64).sin())
                }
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
        let s = StateVector::new(amps).unwrap();
        let rs: Vec<f64> = (0..2000).map(|i| (i as f64 + 0.25) / 2000.0).collect();
        let fast = s.sample(&rs).unwrap();
        for (&r, &got) in rs.iter().zip(&fast) {
            assert_eq!(got, s.measure(r).unwrap().0, "r = {r}");
            assert!(s.probability(got).unwrap() > 0.0);
        }
    }

    #[cfg(feature = "operator")]
    #[test]
    fn test_measure_in_basis_validates() {
        use crate::operator::Operator;
        let s = StateVector::zero(1);
        assert!(s.measure_in_basis(5, &Operator::hadamard(), 0.5).is_err());
        let not_unitary = Operator::new(2, vec![(1.0, 0.0), (1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]);
        assert!(s.measure_in_basis(0, &not_unitary.unwrap(), 0.5).is_err());
        assert!(s.measure_in_basis(0, &Operator::cnot(), 0.5).is_err());
    }

    #[cfg(feature = "operator")]
    #[test]
    fn test_measure_in_y_basis() {
        use crate::operator::Operator;
        // |+i⟩ = (|0⟩ + i|1⟩)/√2; basis change H·S† maps it to |0⟩.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let plus_i = StateVector::new(vec![(s, 0.0), (0.0, s)]).unwrap();
        let basis = Operator::hadamard()
            .multiply(&Operator::phase_s().dagger())
            .unwrap();
        for r in [0.0, 0.5, 0.999] {
            let (bit, after) = plus_i.measure_in_basis(0, &basis, r).unwrap();
            assert_eq!(bit, 0);
            let (re, im) = after.inner_product(&plus_i).unwrap();
            assert!((re.hypot(im) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_bloch_robust_to_normalization_drift() {
        let s = StateVector::new(vec![(1.0 + 4e-11, 0.0), (0.0, 0.0)]).unwrap();
        let (theta, phi) = s.bloch_angles().unwrap();
        assert_eq!((theta, phi), (0.0, 0.0));
        let (x, y, z) = s.bloch_vector().unwrap();
        assert!(x.abs() < 1e-15 && y.abs() < 1e-15 && (z - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_bloch_phi_range_and_consistency() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        // |−i⟩: φ = 3π/2
        let minus_i = StateVector::new(vec![(s, 0.0), (0.0, -s)]).unwrap();
        let (theta, phi) = minus_i.bloch_angles().unwrap();
        assert!((theta - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!((phi - 1.5 * std::f64::consts::PI).abs() < 1e-12);
        // Global phase does not change the Bloch vector.
        for k in 0..24 {
            let theta = 0.13 * k as f64;
            let phi = 0.29 * k as f64;
            let g = 0.7 * k as f64;
            let (c, sn) = ((theta / 2.0).cos(), (theta / 2.0).sin());
            let state = StateVector::new(vec![
                (c * g.cos(), c * g.sin()),
                (sn * (g + phi).cos(), sn * (g + phi).sin()),
            ])
            .unwrap();
            let (t, p) = state.bloch_angles().unwrap();
            assert!((0.0..2.0 * std::f64::consts::PI).contains(&p));
            let (x, y, z) = state.bloch_vector().unwrap();
            assert!((x - t.sin() * p.cos()).abs() < 1e-12, "k={k}");
            assert!((y - t.sin() * p.sin()).abs() < 1e-12, "k={k}");
            assert!((z - t.cos()).abs() < 1e-12, "k={k}");
        }
    }

    #[test]
    fn test_memory_bytes_saturates() {
        assert_eq!(StateVector::memory_bytes(28), (1usize << 28) * 16);
        assert_eq!(StateVector::memory_bytes(60), usize::MAX);
        assert_eq!(StateVector::memory_bytes(64), usize::MAX);
        assert_eq!(StateVector::memory_bytes(usize::MAX), usize::MAX);
    }

    #[test]
    fn test_tensor_product_respects_max_qubits() {
        let big = StateVector::zero(15);
        let other = StateVector::zero(14);
        assert!(big.tensor_product(&other).is_err());
        let small = StateVector::plus()
            .tensor_product(&StateVector::zero(2))
            .unwrap();
        assert_eq!(small.num_qubits(), 3);
        assert!((small.probability(0b100).unwrap() - 0.5).abs() < 1e-15);
    }
}
