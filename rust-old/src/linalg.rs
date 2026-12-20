//! Small dense complex linear-algebra kernels shared by the operator,
//! entanglement and dynamics modules.
//!
//! Complex numbers are `(re, im)` tuples and matrices are row-major `n × n`
//! slices, matching the public storage of [`Operator`](crate::operator::Operator)
//! and [`DensityMatrix`](crate::entanglement::DensityMatrix).

// Each feature-gated module uses a different subset of these kernels.
#![cfg_attr(
    not(all(feature = "operator", feature = "entanglement")),
    allow(dead_code)
)]

pub(crate) type C = (f64, f64);

pub(crate) const ZERO: C = (0.0, 0.0);
pub(crate) const ONE: C = (1.0, 0.0);

#[inline]
#[must_use]
pub(crate) fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
#[must_use]
pub(crate) fn conj(a: C) -> C {
    (a.0, -a.1)
}

#[inline]
#[must_use]
pub(crate) fn cabs(a: C) -> f64 {
    a.0.hypot(a.1)
}

/// `e^{iφ}`.
#[inline]
#[must_use]
pub(crate) fn cis(phi: f64) -> C {
    let (s, c) = phi.sin_cos();
    (c, s)
}

/// Identity matrix of size `n × n`.
#[inline]
#[must_use]
pub(crate) fn identity(n: usize) -> Vec<C> {
    let mut m = vec![ZERO; n * n];
    for i in 0..n {
        m[i * n + i] = ONE;
    }
    m
}

/// `out = A · B` for `n × n` matrices. `out` must not alias `a` or `b`.
///
/// i-k-j loop order: the inner loop streams a row of `B` and a row of `out`,
/// and zero entries of `A` (common in gates and density matrices) are skipped.
#[inline]
pub(crate) fn matmul_into(a: &[C], b: &[C], n: usize, out: &mut [C]) {
    out.fill(ZERO);
    for i in 0..n {
        let out_row = &mut out[i * n..(i + 1) * n];
        for k in 0..n {
            let aik = a[i * n + k];
            if aik.0 == 0.0 && aik.1 == 0.0 {
                continue;
            }
            let b_row = &b[k * n..(k + 1) * n];
            for (o, &bkj) in out_row.iter_mut().zip(b_row) {
                o.0 += aik.0 * bkj.0 - aik.1 * bkj.1;
                o.1 += aik.0 * bkj.1 + aik.1 * bkj.0;
            }
        }
    }
}

/// `out += A · B†` for `n × n` matrices (row-by-row dot products, so `B†` is
/// never materialized).
#[inline]
pub(crate) fn matmul_dagger_acc(a: &[C], b: &[C], n: usize, out: &mut [C]) {
    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * n..(j + 1) * n];
            let (mut re, mut im) = (0.0, 0.0);
            for (x, y) in a_row.iter().zip(b_row) {
                // x · conj(y)
                re += x.0 * y.0 + x.1 * y.1;
                im += x.1 * y.0 - x.0 * y.1;
            }
            out[i * n + j].0 += re;
            out[i * n + j].1 += im;
        }
    }
}

/// `A · B` for `n × n` matrices.
#[inline]
#[must_use]
pub(crate) fn matmul(a: &[C], b: &[C], n: usize) -> Vec<C> {
    let mut out = vec![ZERO; n * n];
    matmul_into(a, b, n, &mut out);
    out
}

/// Conjugate transpose `A†`.
#[inline]
#[must_use]
pub(crate) fn dagger(a: &[C], n: usize) -> Vec<C> {
    let mut out = vec![ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            out[j * n + i] = conj(a[i * n + j]);
        }
    }
    out
}

/// Largest entry-wise deviation of `A†A` from the identity.
///
/// Returns `f64::INFINITY` for non-finite input so callers can compare with `<=`.
#[must_use]
pub(crate) fn unitarity_deviation(a: &[C], n: usize) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let (mut re, mut im) = (0.0, 0.0);
            for k in 0..n {
                // (A†)[i][k] · A[k][j] = conj(A[k][i]) · A[k][j]
                let (x_re, x_im) = a[k * n + i];
                let (y_re, y_im) = a[k * n + j];
                re += x_re * y_re + x_im * y_im;
                im += x_re * y_im - x_im * y_re;
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            let dev = (re - expected).hypot(im);
            if !dev.is_finite() {
                return f64::INFINITY;
            }
            worst = worst.max(dev);
        }
    }
    worst
}

/// Determinant of an `n × n` complex matrix via LU with partial pivoting.
#[must_use]
pub(crate) fn determinant(a: &[C], n: usize) -> C {
    let mut m = a.to_vec();
    let mut det = ONE;
    for col in 0..n {
        // Partial pivot: largest magnitude in this column.
        let mut pivot = col;
        let mut best = cabs(m[col * n + col]);
        for row in (col + 1)..n {
            let v = cabs(m[row * n + col]);
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best == 0.0 {
            return ZERO;
        }
        if pivot != col {
            for k in 0..n {
                m.swap(col * n + k, pivot * n + k);
            }
            det = (-det.0, -det.1);
        }
        let p = m[col * n + col];
        det = cmul(det, p);
        let p_norm = p.0 * p.0 + p.1 * p.1;
        let p_inv = (p.0 / p_norm, -p.1 / p_norm);
        for row in (col + 1)..n {
            let factor = cmul(m[row * n + col], p_inv);
            if factor == ZERO {
                continue;
            }
            for k in col..n {
                let sub = cmul(factor, m[col * n + k]);
                m[row * n + k].0 -= sub.0;
                m[row * n + k].1 -= sub.1;
            }
        }
    }
    det
}

/// Eigen-decomposition of a Hermitian matrix.
pub(crate) struct HermitianEigen {
    /// Real eigenvalues, sorted in decreasing order.
    pub values: Vec<f64>,
    /// Eigenvectors as the columns of a row-major `n × n` unitary
    /// (column `k` belongs to `values[k]`). Empty unless requested.
    pub vectors: Vec<C>,
}

/// Maximum number of cyclic Jacobi sweeps. Convergence is quadratic; dense
/// Hermitian matrices up to a few hundred rows need fewer than 15 sweeps.
const MAX_SWEEPS: usize = 64;

/// Eigenvalues (and optionally eigenvectors) of the Hermitian part of `a`
/// by the cyclic complex Jacobi method.
///
/// Each rotation first removes the phase of the pivot `a[p][q]` and then applies
/// a real Jacobi rotation, so the iteration stays in the `n × n` complex space
/// (no `2n × 2n` real embedding). Sweeps stop when the off-diagonal Frobenius
/// norm is at most `ε·‖A‖_F`, which bounds every eigenvalue error by the same
/// amount (Weyl's inequality).
#[must_use]
pub(crate) fn hermitian_eigen(a: &[C], n: usize, want_vectors: bool) -> HermitianEigen {
    if n == 0 {
        return HermitianEigen {
            values: Vec::new(),
            vectors: Vec::new(),
        };
    }

    // Scale by the largest entry so ‖A‖_F cannot overflow (entries up to
    // f64::MAX work); eigenvalues are scaled back at the end.
    // `f64::max` ignores NaN, so finiteness is tracked separately.
    let mut amax = 0.0_f64;
    let mut finite = true;
    for &(re, im) in a {
        finite &= re.is_finite() && im.is_finite();
        amax = amax.max(re.abs()).max(im.abs());
    }
    if !finite {
        return HermitianEigen {
            values: vec![f64::NAN; n],
            vectors: if want_vectors {
                vec![(f64::NAN, f64::NAN); n * n]
            } else {
                Vec::new()
            },
        };
    }
    if n <= 2 && !want_vectors {
        return HermitianEigen {
            values: small_eigenvalues(a, n),
            vectors: Vec::new(),
        };
    }
    let inv = if amax > 0.0 { 1.0 / amax } else { 1.0 };

    // Work on the Hermitian part: (A + A†)/2 with a real diagonal.
    let mut m = vec![ZERO; n * n];
    for i in 0..n {
        m[i * n + i] = (a[i * n + i].0 * inv, 0.0);
        for j in (i + 1)..n {
            let (x, y) = (a[i * n + j], a[j * n + i]);
            let h = (0.5 * (x.0 * inv + y.0 * inv), 0.5 * (x.1 * inv - y.1 * inv));
            m[i * n + j] = h;
            m[j * n + i] = conj(h);
        }
    }
    let mut v = if want_vectors {
        identity(n)
    } else {
        Vec::new()
    };

    let frob = m
        .iter()
        .map(|&(re, im)| re * re + im * im)
        .sum::<f64>()
        .sqrt();
    if frob > 0.0 {
        let stop = f64::EPSILON * frob;
        let skip = stop / n as f64;
        for _ in 0..MAX_SWEEPS {
            let mut off = 0.0;
            for p in 0..n {
                for q in (p + 1)..n {
                    let (re, im) = m[p * n + q];
                    off += 2.0 * (re * re + im * im);
                }
            }
            if off.sqrt() <= stop {
                break;
            }
            for p in 0..n.saturating_sub(1) {
                for q in (p + 1)..n {
                    rotate(&mut m, &mut v, n, p, q, skip);
                }
            }
        }
    }

    let scale = if amax > 0.0 { amax } else { 1.0 };
    let mut diag: Vec<f64> = (0..n).map(|i| m[i * n + i].0 * scale).collect();
    if !want_vectors {
        diag.sort_by(|x, y| y.total_cmp(x));
        return HermitianEigen {
            values: diag,
            vectors: Vec::new(),
        };
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| diag[y].total_cmp(&diag[x]));
    let values = order.iter().map(|&i| diag[i]).collect();
    let mut vectors = vec![ZERO; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for row in 0..n {
            vectors[row * n + new_col] = v[row * n + old_col];
        }
    }
    HermitianEigen { values, vectors }
}

/// Eigenvalues of the Hermitian part of a 1×1 or 2×2 matrix in closed form:
/// (a+d)/2 ± √(((a−d)/2)² + |b|²), decreasing.
fn small_eigenvalues(a: &[C], n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a[0].0];
    }
    let (p, q) = (a[0].0, a[3].0);
    let b = (0.5 * (a[1].0 + a[2].0), 0.5 * (a[1].1 - a[2].1));
    let mean = 0.5 * (p + q);
    let r = (0.5 * (p - q)).hypot(cabs(b));
    vec![mean + r, mean - r]
}

/// One complex Jacobi rotation annihilating `m[p][q]` (and `m[q][p]`).
#[inline]
fn rotate(m: &mut [C], v: &mut [C], n: usize, p: usize, q: usize, skip: f64) {
    let apq = m[p * n + q];
    // Entries are scaled to ≤ 1, so the squared magnitude cannot overflow and
    // the skip test needs no square root (hypot is comparatively slow).
    let b2 = apq.0 * apq.0 + apq.1 * apq.1;
    if b2 <= skip * skip || b2 == 0.0 {
        return;
    }
    let b = b2.sqrt();
    // Phase that makes the pivot real: column q is multiplied by e^{−iφ}.
    let e = (apq.0 / b, -apq.1 / b);
    let app = m[p * n + p].0;
    let aqq = m[q * n + q].0;
    let theta = (aqq - app) / (2.0 * b);
    let t = if theta.abs() > 1e150 {
        0.5 / theta
    } else {
        theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
    };
    // signum(0.0) = 1.0, so t = 1 when the diagonal entries are equal.
    let c = 1.0 / (t * t + 1.0).sqrt();
    let s = t * c;

    for r in 0..n {
        if r == p || r == q {
            continue;
        }
        let x = m[r * n + p];
        let y = cmul(m[r * n + q], e);
        let new_p = (c * x.0 - s * y.0, c * x.1 - s * y.1);
        let new_q = (s * x.0 + c * y.0, s * x.1 + c * y.1);
        m[r * n + p] = new_p;
        m[r * n + q] = new_q;
        m[p * n + r] = conj(new_p);
        m[q * n + r] = conj(new_q);
    }
    m[p * n + p] = (app - t * b, 0.0);
    m[q * n + q] = (aqq + t * b, 0.0);
    m[p * n + q] = ZERO;
    m[q * n + p] = ZERO;

    if !v.is_empty() {
        for r in 0..n {
            let x = v[r * n + p];
            let y = cmul(v[r * n + q], e);
            v[r * n + p] = (c * x.0 - s * y.0, c * x.1 - s * y.1);
            v[r * n + q] = (s * x.0 + c * y.0, s * x.1 + c * y.1);
        }
    }
}

/// Singular values of a row-major `rows × cols` complex matrix, in decreasing
/// order, by one-sided (Hestenes) Jacobi on the rows.
///
/// Pairs of rows are rotated until they are orthogonal to working precision;
/// the singular values are then the row norms. Unlike √eig(M M†), each
/// singular value is accurate to about ε·‖M‖ in absolute terms, so a zero
/// singular value comes out near ε·‖M‖ instead of near √ε·‖M‖. `m` is
/// overwritten. Put the smaller dimension in `rows` for speed.
#[must_use]
pub(crate) fn singular_values(m: &mut [C], rows: usize, cols: usize) -> Vec<f64> {
    singular_values_counted(m, rows, cols).0
}

/// [`singular_values`] plus the number of sweeps used.
#[must_use]
fn singular_values_counted(m: &mut [C], rows: usize, cols: usize) -> (Vec<f64>, usize) {
    let norm2 = |r: &[C]| r.iter().map(|&(re, im)| re * re + im * im).sum::<f64>();
    // Rows count as orthogonal when |⟨rᵢ,rⱼ⟩| ≤ cols·ε·‖rᵢ‖‖rⱼ‖, the rounding
    // level of the computed inner product (Demmel–Veselić use m·ε), or when
    // both rows are at the matrix's rounding floor (rank-deficient input).
    let rel_tol = (cols.max(1) as f64) * f64::EPSILON;
    let frob2 = norm2(m);
    let abs_floor = f64::EPSILON * f64::EPSILON * frob2;
    let mut sweeps = 0;
    for _ in 0..MAX_SWEEPS {
        sweeps += 1;
        let mut rotated = false;
        for i in 0..rows {
            for j in (i + 1)..rows {
                let (head, tail) = m.split_at_mut(j * cols);
                let ri = &mut head[i * cols..(i + 1) * cols];
                let rj = &mut tail[..cols];
                let alpha = norm2(ri);
                let beta = norm2(rj);
                // γ = ⟨rᵢ, rⱼ⟩ = Σ rᵢ·conj(rⱼ), the (i, j) entry of M M†.
                let (mut g_re, mut g_im) = (0.0, 0.0);
                for (x, y) in ri.iter().zip(rj.iter()) {
                    g_re += x.0 * y.0 + x.1 * y.1;
                    g_im += x.1 * y.0 - x.0 * y.1;
                }
                let g = g_re.hypot(g_im);
                if g == 0.0 || g <= rel_tol * (alpha * beta).sqrt() || g <= abs_floor {
                    continue;
                }
                rotated = true;
                // Jacobi rotation of the 2×2 Gram block [[α, γ], [γ̄, β]],
                // applied to the rows: rᵢ' = c·rᵢ − s·(γ/|γ|)·rⱼ, rⱼ' = s·rᵢ + c·(γ/|γ|)·rⱼ.
                let theta = (beta - alpha) / (2.0 * g);
                let t = if theta.abs() > 1e150 {
                    0.5 / theta
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                let ph = (g_re / g, g_im / g);
                for (x, y) in ri.iter_mut().zip(rj.iter_mut()) {
                    let py = cmul(ph, *y);
                    let xi = *x;
                    *x = (c * xi.0 - s * py.0, c * xi.1 - s * py.1);
                    *y = (s * xi.0 + c * py.0, s * xi.1 + c * py.1);
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sv: Vec<f64> = m
        .chunks_exact(cols.max(1))
        .take(rows)
        .map(|r| norm2(r).sqrt())
        .collect();
    sv.sort_by(|a, b| b.total_cmp(a));
    (sv, sweeps)
}

/// `f(A) = V · diag(f(λ)) · V†` for a Hermitian `A` given its eigen-decomposition.
#[must_use]
pub(crate) fn hermitian_function(eig: &HermitianEigen, n: usize, f: impl Fn(f64) -> f64) -> Vec<C> {
    let fl: Vec<f64> = eig.values.iter().map(|&l| f(l)).collect();
    let v = &eig.vectors;
    let mut out = vec![ZERO; n * n];
    for i in 0..n {
        for j in i..n {
            let (mut re, mut im) = (0.0, 0.0);
            for (k, &w) in fl.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                // V[i][k] · w · conj(V[j][k])
                let x = v[i * n + k];
                let y = v[j * n + k];
                re += w * (x.0 * y.0 + x.1 * y.1);
                im += w * (x.1 * y.0 - x.0 * y.1);
            }
            out[i * n + j] = (re, im);
            out[j * n + i] = (re, -im);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random Hermitian matrix.
    fn hermitian(n: usize, seed: u64) -> Vec<C> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut a = vec![ZERO; n * n];
        for i in 0..n {
            a[i * n + i] = (next(), 0.0);
            for j in (i + 1)..n {
                let z = (next(), next());
                a[i * n + j] = z;
                a[j * n + i] = conj(z);
            }
        }
        a
    }

    #[test]
    fn eigen_reconstructs_matrix() {
        for (n, seed) in [(1, 1), (2, 2), (5, 3), (16, 4), (33, 5)] {
            let a = hermitian(n, seed);
            let eig = hermitian_eigen(&a, n, true);
            let back = hermitian_function(&eig, n, |l| l);
            for (x, y) in a.iter().zip(&back) {
                assert!(
                    (x.0 - y.0).abs() < 1e-12 && (x.1 - y.1).abs() < 1e-12,
                    "n={n}"
                );
            }
            // Eigenvectors are orthonormal.
            assert!(unitarity_deviation(&eig.vectors, n) < 1e-12, "n={n}");
            // Sorted decreasing.
            assert!(eig.values.windows(2).all(|w| w[0] >= w[1]));
        }
    }

    #[test]
    fn eigen_handles_degenerate_and_zero() {
        let n = 6;
        let eig = hermitian_eigen(&identity(n), n, true);
        assert!(eig.values.iter().all(|&l| (l - 1.0).abs() < 1e-15));
        let eig = hermitian_eigen(&vec![ZERO; n * n], n, false);
        assert!(eig.values.iter().all(|&l| l == 0.0));
    }

    #[test]
    fn determinant_matches_known_values() {
        let id = identity(4);
        assert_eq!(determinant(&id, 4), ONE);
        // diag(i, 2, -1) → det = -2i
        let mut d = vec![ZERO; 9];
        d[0] = (0.0, 1.0);
        d[4] = (2.0, 0.0);
        d[8] = (-1.0, 0.0);
        let det = determinant(&d, 3);
        assert!(det.0.abs() < 1e-15 && (det.1 + 2.0).abs() < 1e-15);
        // Permutation (swap rows) flips the sign.
        let swap = [ZERO, ONE, ONE, ZERO];
        let det = determinant(&swap, 2);
        assert!((det.0 + 1.0).abs() < 1e-15);
    }

    #[test]
    fn singular_values_match_eigen_and_find_rank() {
        // Rank-1 complex matrix: u vᵀ with complex u, v.
        let u = [(0.3, -0.2), (0.1, 0.9), (-0.4, 0.05)];
        let v = [
            (0.2, 0.1),
            (-0.7, 0.3),
            (0.0, 0.5),
            (0.6, -0.1),
            (0.25, 0.25),
        ];
        let mut m: Vec<C> = u
            .iter()
            .flat_map(|&a| v.iter().map(move |&b| cmul(a, b)))
            .collect();
        let sv = singular_values(&mut m, 3, 5);
        let nu: f64 = u.iter().map(|z| z.0 * z.0 + z.1 * z.1).sum::<f64>().sqrt();
        let nv: f64 = v.iter().map(|z| z.0 * z.0 + z.1 * z.1).sum::<f64>().sqrt();
        assert!((sv[0] - nu * nv).abs() < 1e-14);
        assert!(sv[1] < 1e-15 && sv[2] < 1e-15, "{sv:?}");

        // Full-rank: σ² must equal the eigenvalues of M M†.
        let n = 4;
        let a = hermitian(n, 21);
        let mut work = a.clone();
        let sv = singular_values(&mut work, n, n);
        let gram = matmul(&a, &dagger(&a, n), n);
        let ev = hermitian_eigen(&gram, n, false).values;
        for (s, l) in sv.iter().zip(&ev) {
            assert!((s * s - l).abs() < 1e-13, "{sv:?} vs {ev:?}");
        }
    }

    #[test]
    fn singular_values_converge_quickly() {
        // Maximally entangled 32×32 (a unitary / √32): all σ equal, the case
        // where a too-tight stopping test rotates noise every sweep.
        let n = 32;
        let a = hermitian(n, 31);
        let eig = hermitian_eigen(&a, n, true);
        let s = 1.0 / (n as f64).sqrt();
        let mut m: Vec<C> = eig
            .vectors
            .iter()
            .map(|&(re, im)| (re * s, im * s))
            .collect();
        let (sv, sweeps) = singular_values_counted(&mut m, n, n);
        assert!(sv.iter().all(|&x| (x - s).abs() < 1e-14), "{sv:?}");
        assert!(sweeps <= 3, "{sweeps} sweeps");
        // Rank-2 32×32: noise rows must not keep the sweeps going.
        let u: Vec<C> = (0..n)
            .map(|i| ((i as f64).sin(), (i as f64).cos()))
            .collect();
        let w: Vec<C> = (0..n).map(|i| (1.0 / (i as f64 + 1.0), 0.3)).collect();
        let mut m: Vec<C> = (0..n * n)
            .map(|idx| {
                let (i, j) = (idx / n, idx % n);
                let x = cmul(u[i], w[j]);
                let y = cmul(w[i], u[j]);
                (x.0 + 0.5 * y.0, x.1 + 0.5 * y.1)
            })
            .collect();
        let (sv, sweeps) = singular_values_counted(&mut m, n, n);
        assert!(sv[2] < 1e-13 * sv[0], "{:?}", &sv[..4]);
        assert!(sweeps <= 12, "{sweeps} sweeps");
    }

    #[test]
    fn eigen_survives_huge_entries() {
        // ‖A‖_F overflows f64 without scaling.
        let a = [(0.5, 0.0), (1e200, 0.0), (1e200, 0.0), (0.5, 0.0)];
        let ev = hermitian_eigen(&a, 2, false).values;
        assert!((ev[0] / 1e200 - 1.0).abs() < 1e-14 && (ev[1] / 1e200 + 1.0).abs() < 1e-14);
        let ev = hermitian_eigen(&[(f64::INFINITY, 0.0)], 1, false).values;
        assert!(ev[0].is_nan());
        // A NaN off the diagonal must not leave the diagonal looking valid.
        let a = [(0.5, 0.0), (f64::NAN, 0.0), (f64::NAN, 0.0), (0.5, 0.0)];
        assert!(
            hermitian_eigen(&a, 2, false)
                .values
                .iter()
                .all(|v| v.is_nan())
        );
        let a3: Vec<C> = (0..9)
            .map(|i| if i == 5 { (f64::NAN, 0.0) } else { ONE })
            .collect();
        assert!(
            hermitian_eigen(&a3, 3, true)
                .values
                .iter()
                .all(|v| v.is_nan())
        );
    }

    #[test]
    fn matmul_and_dagger() {
        let a = hermitian(4, 9);
        let ad = dagger(&a, 4);
        for (x, y) in a.iter().zip(&ad) {
            assert!((x.0 - y.0).abs() < 1e-15 && (x.1 - y.1).abs() < 1e-15);
        }
        let id = identity(4);
        assert_eq!(matmul(&a, &id, 4), a);
    }
}
