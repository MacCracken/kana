//! Statevector gate kernels.
//!
//! Qubit 0 is the most significant bit of a basis index, so qubit `q` of an
//! `n`-qubit register has bit `1 << (n - 1 - q)`.
//!
//! A k-qubit gate couples the 2^k amplitudes whose indices differ only in the
//! target bits.
//!
//! - Single-qubit gates split the amplitude slice at the target bit into two
//!   equal-length lanes and walk them in lockstep (contiguous, no branches, no
//!   bounds checks, no integer division).
//! - Two- and three-qubit gates enumerate the 2ⁿ⁻ᵏ groups directly, building
//!   each base index by inserting zero bits at the target positions
//!   ([`apply_indexed`]). This is branch-free, has no setup cost, and stays fast
//!   when a target is a low qubit (where lanes would be 1–2 elements long).
//! - The rayon kernels in `parallel` run [`apply_indexed`] on independent
//!   chunks, and fall back to lane splitting (`Layout2`, `Layout3`) only when a
//!   target is a high qubit and there are too few chunks to share out.

// Without `circuit` or `parallel`, only the single-qubit kernel
// (`StateVector::measure_in_basis`) is reachable.
#![cfg_attr(not(any(feature = "circuit", feature = "parallel")), allow(dead_code))]

use crate::linalg::C;

/// Bit mask of qubit `q` in an `n`-qubit register.
#[inline]
#[must_use]
pub(crate) fn qubit_bit(n: usize, q: usize) -> usize {
    1usize << (n - 1 - q)
}

/// A 2×2 gate as a row-major array.
#[inline]
#[must_use]
pub(crate) fn matrix_2x2(elems: &[C]) -> [C; 4] {
    std::array::from_fn(|i| elems[i])
}

#[inline(always)]
fn dot<const K: usize>(row: &[C], x: &[C; K]) -> C {
    let (mut re, mut im) = (0.0, 0.0);
    for (m, s) in row.iter().zip(x) {
        re += m.0 * s.0 - m.1 * s.1;
        im += m.0 * s.1 + m.1 * s.0;
    }
    (re, im)
}

/// Call `f` on consecutive `size`-element chunks of `slice`.
///
/// `size` is a power of two that divides the length. Unlike the standard
/// chunk iterators this needs no integer division, which matters for 1–6 qubit
/// registers where a gate touches only a handful of amplitudes.
#[inline(always)]
fn for_chunks(slice: &mut [C], size: usize, mut f: impl FnMut(&mut [C])) {
    let mut rest = slice;
    while rest.len() >= size {
        let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(size);
        f(chunk);
        rest = tail;
    }
}

// ---------------------------------------------------------------------------
// 1 qubit
// ---------------------------------------------------------------------------

/// Apply a 2×2 gate across two equal-length lanes (target bit 0 / 1).
#[inline]
pub(crate) fn lanes_1q(lo: &mut [C], hi: &mut [C], m: &[C; 4]) {
    let [u00, u01, u10, u11] = *m;
    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
        let (x, y) = (*a, *b);
        *a = (
            u00.0 * x.0 - u00.1 * x.1 + u01.0 * y.0 - u01.1 * y.1,
            u00.0 * x.1 + u00.1 * x.0 + u01.0 * y.1 + u01.1 * y.0,
        );
        *b = (
            u10.0 * x.0 - u10.1 * x.1 + u11.0 * y.0 - u11.1 * y.1,
            u10.0 * x.1 + u10.1 * x.0 + u11.0 * y.1 + u11.1 * y.0,
        );
    }
}

/// Apply a 2×2 gate to the qubit with bit mask `bit`.
#[inline]
pub(crate) fn apply_1q(amps: &mut [C], bit: usize, m: &[C; 4]) {
    for_chunks(amps, 2 * bit, |chunk| {
        let (lo, hi) = chunk.split_at_mut(bit);
        lanes_1q(lo, hi, m);
    });
}

/// A gate matrix in lane order: borrowed when the targets are already in
/// descending-bit order (the permutation is the identity, the common case),
/// otherwise a permuted copy. Used by the rayon kernels, which need disjoint
/// lane slices when a target is a high qubit.
#[cfg(feature = "parallel")]
pub(crate) enum LaneMatrix<'a, const N: usize> {
    Borrowed(&'a [C; N]),
    Owned([C; N]),
}

#[cfg(feature = "parallel")]
impl<'a, const N: usize> LaneMatrix<'a, N> {
    /// `perm[lane]` = gate basis index of that lane; `k` = matrix side (N = k²).
    fn new(elems: &'a [C], perm: &[usize], k: usize) -> Self {
        let identity = perm.iter().enumerate().all(|(i, &p)| i == p);
        if identity && let Ok(m) = <&[C; N]>::try_from(elems) {
            return Self::Borrowed(m);
        }
        Self::Owned(std::array::from_fn(|idx| {
            elems[perm[idx / k] * k + perm[idx % k]]
        }))
    }

    #[inline]
    pub(crate) fn get(&self) -> &[C; N] {
        match self {
            Self::Borrowed(m) => m,
            Self::Owned(m) => m,
        }
    }
}

// ---------------------------------------------------------------------------
// 2 qubits
// ---------------------------------------------------------------------------

/// A 4×4 gate laid out for its target bits.
#[cfg(feature = "parallel")]
pub(crate) struct Layout2<'a> {
    /// Higher target bit mask.
    pub hi: usize,
    /// Lower target bit mask.
    pub lo: usize,
    /// Target bit masks in gate order (q0, q1), for [`apply_indexed`].
    pub bits: [usize; 2],
    /// Gate matrix in gate order.
    pub elems: &'a [C],
    /// Gate matrix in lane order `(hi_bit << 1) | lo_bit`.
    pub m: LaneMatrix<'a, 16>,
}

#[cfg(feature = "parallel")]
impl<'a> Layout2<'a> {
    /// Layout for a gate whose basis index is `(q0_bit << 1) | q1_bit`.
    #[must_use]
    pub(crate) fn new(n: usize, q0: usize, q1: usize, elems: &'a [C]) -> Self {
        let (b0, b1) = (qubit_bit(n, q0), qubit_bit(n, q1));
        // perm[lane] = gate basis index of that lane.
        let (hi, lo, perm) = if b0 > b1 {
            (b0, b1, [0, 1, 2, 3])
        } else {
            (b1, b0, [0, 2, 1, 3])
        };
        Self {
            hi,
            lo,
            bits: [b0, b1],
            elems,
            m: LaneMatrix::new(elems, &perm, 4),
        }
    }
}

/// Apply the gate across four equal-length lanes.
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn lanes_2q(lanes: [&mut [C]; 4], m: &[C; 16]) {
    let [a0, a1, a2, a3] = lanes;
    let len = a0.len();
    let (a1, a2, a3) = (&mut a1[..len], &mut a2[..len], &mut a3[..len]);
    for i in 0..len {
        let x = [a0[i], a1[i], a2[i], a3[i]];
        a0[i] = dot(&m[0..4], &x);
        a1[i] = dot(&m[4..8], &x);
        a2[i] = dot(&m[8..12], &x);
        a3[i] = dot(&m[12..16], &x);
    }
}

// ---------------------------------------------------------------------------
// 3 qubits
// ---------------------------------------------------------------------------

/// An 8×8 gate laid out for its target bits.
#[cfg(feature = "parallel")]
pub(crate) struct Layout3<'a> {
    /// Target bit masks, highest first.
    pub bits: [usize; 3],
    /// Target bit masks in gate order (q0, q1, q2), for [`apply_indexed`].
    pub gate_bits: [usize; 3],
    /// Gate matrix in gate order.
    pub elems: &'a [C],
    /// Gate matrix in lane order `(hi << 2) | (mid << 1) | lo`.
    pub m: LaneMatrix<'a, 64>,
}

#[cfg(feature = "parallel")]
impl<'a> Layout3<'a> {
    /// Layout for a gate whose basis index is `(q0 << 2) | (q1 << 1) | q2`.
    #[must_use]
    pub(crate) fn new(n: usize, targets: [usize; 3], elems: &'a [C]) -> Self {
        let tb = targets.map(|q| qubit_bit(n, q));
        let mut bits = tb;
        bits.sort_unstable_by(|a, b| b.cmp(a));
        // rank[j] = position of target j in `bits` (0 = highest).
        let rank: [usize; 3] =
            std::array::from_fn(|j| bits.iter().position(|&b| b == tb[j]).unwrap_or(0));
        let perm: [usize; 8] = std::array::from_fn(|lane| {
            (0..3).fold(0, |g, j| g | (((lane >> (2 - rank[j])) & 1) << (2 - j)))
        });
        Self {
            bits,
            gate_bits: tb,
            elems,
            m: LaneMatrix::new(elems, &perm, 8),
        }
    }
}

/// Apply the gate across eight equal-length lanes.
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn lanes_3q(lanes: [&mut [C]; 8], m: &[C; 64]) {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = lanes;
    let len = a0.len();
    let (a1, a2, a3) = (&mut a1[..len], &mut a2[..len], &mut a3[..len]);
    let (a4, a5, a6, a7) = (
        &mut a4[..len],
        &mut a5[..len],
        &mut a6[..len],
        &mut a7[..len],
    );
    for i in 0..len {
        let x = [a0[i], a1[i], a2[i], a3[i], a4[i], a5[i], a6[i], a7[i]];
        a0[i] = dot(&m[0..8], &x);
        a1[i] = dot(&m[8..16], &x);
        a2[i] = dot(&m[16..24], &x);
        a3[i] = dot(&m[24..32], &x);
        a4[i] = dot(&m[32..40], &x);
        a5[i] = dot(&m[40..48], &x);
        a6[i] = dot(&m[48..56], &x);
        a7[i] = dot(&m[56..64], &x);
    }
}

/// Process one `2·mid` sub-chunk pair: (hi=0, hi=1) halves at the mid level.
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn quarters_3q(s0: &mut [C], s1: &mut [C], l: &Layout3<'_>) {
    let (mid, lo) = (l.bits[1], l.bits[2]);
    let m = l.m.get();
    let (q00, q01) = s0.split_at_mut(mid);
    let (q10, q11) = s1.split_at_mut(mid);
    let (mut r00, mut r01, mut r10, mut r11) = (q00, q01, q10, q11);
    while r00.len() >= 2 * lo {
        let (c00, t00) = std::mem::take(&mut r00).split_at_mut(2 * lo);
        let (c01, t01) = std::mem::take(&mut r01).split_at_mut(2 * lo);
        let (c10, t10) = std::mem::take(&mut r10).split_at_mut(2 * lo);
        let (c11, t11) = std::mem::take(&mut r11).split_at_mut(2 * lo);
        let (a0, a1) = c00.split_at_mut(lo);
        let (a2, a3) = c01.split_at_mut(lo);
        let (a4, a5) = c10.split_at_mut(lo);
        let (a6, a7) = c11.split_at_mut(lo);
        lanes_3q([a0, a1, a2, a3, a4, a5, a6, a7], m);
        (r00, r01, r10, r11) = (t00, t01, t10, t11);
    }
}

// ---------------------------------------------------------------------------
// Index-insertion kernels (sequential 2- and 3-qubit gates)
// ---------------------------------------------------------------------------

/// Registers with at most this many amplitudes (6 qubits) apply single-qubit
/// gates with [`apply_1q_indexed`]: on a handful of amplitudes its lack of
/// setup beats the lane kernel's contiguous inner loop.
#[cfg_attr(not(feature = "circuit"), allow(dead_code))]
pub(crate) const SMALL_DIM: usize = 64;

/// Insert a zero bit at mask `bit` (a power of two) into `k`.
#[inline(always)]
fn insert_zero(k: usize, bit: usize) -> usize {
    let low = k & (bit - 1);
    ((k ^ low) << 1) | low
}

/// Single-qubit form of [`apply_indexed`] for small registers: one pass over
/// the 2ⁿ⁻¹ pairs with no offset or sort setup.
#[inline]
#[cfg_attr(not(feature = "circuit"), allow(dead_code))]
pub(crate) fn apply_1q_indexed(amps: &mut [C], bit: usize, m: &[C; 4]) {
    let [u00, u01, u10, u11] = *m;
    for group in 0..(amps.len() >> 1) {
        let i = insert_zero(group, bit);
        let j = i | bit;
        let (x, y) = (amps[i], amps[j]);
        amps[i] = (
            u00.0 * x.0 - u00.1 * x.1 + u01.0 * y.0 - u01.1 * y.1,
            u00.0 * x.1 + u00.1 * x.0 + u01.0 * y.1 + u01.1 * y.0,
        );
        amps[j] = (
            u10.0 * x.0 - u10.1 * x.1 + u11.0 * y.0 - u11.1 * y.1,
            u10.0 * x.1 + u10.1 * x.0 + u11.0 * y.1 + u11.1 * y.0,
        );
    }
}

/// Apply a k-qubit gate (k ≤ 3, `K` = 2^k amplitudes per group) by enumerating the
/// 2ⁿ⁻ᵏ groups directly: group g's base index is g with zero bits inserted at
/// the target positions. `bits[j]` is the mask of target j, the gate index bit
/// k−1−j, so the matrix is used in gate order with no permutation.
///
/// Branch-free, every amplitude visited once, no setup: faster than the lane
/// kernels for 2- and 3-qubit gates, whose lanes are short whenever the lowest
/// target is a low qubit.
#[inline]
pub(crate) fn apply_indexed<const K: usize>(amps: &mut [C], bits: &[usize], m: &[C]) {
    let k = bits.len();
    // Offsets of the K group members, in gate order.
    let mut offset = [0usize; K];
    for (g, slot) in offset.iter_mut().enumerate() {
        *slot = (0..k).fold(0, |acc, j| {
            if (g >> (k - 1 - j)) & 1 == 1 {
                acc | bits[j]
            } else {
                acc
            }
        });
    }
    // Insert from the lowest target bit up so each mask lands in place.
    let mut sorted = [usize::MAX; 3];
    sorted[..k].copy_from_slice(bits);
    if sorted[0] > sorted[1] {
        sorted.swap(0, 1);
    }
    if sorted[1] > sorted[2] {
        sorted.swap(1, 2);
    }
    if sorted[0] > sorted[1] {
        sorted.swap(0, 1);
    }
    let (rows, _) = m.as_chunks::<K>();
    let rows = &rows[..K];
    for group in 0..(amps.len() >> k) {
        let base = sorted[..k]
            .iter()
            .fold(group, |acc, &bit| insert_zero(acc, bit));
        let x: [C; K] = std::array::from_fn(|g| amps[base | offset[g]]);
        for (row, &off) in rows.iter().zip(&offset) {
            amps[base | off] = dot(row, &x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference: apply a k-qubit gate by explicit index arithmetic.
    fn reference(amps: &[C], n: usize, targets: &[usize], m: &[C]) -> Vec<C> {
        let k = targets.len();
        let bits: Vec<usize> = targets.iter().map(|&q| qubit_bit(n, q)).collect();
        let mask: usize = bits.iter().sum();
        let mut out = amps.to_vec();
        for base in 0..amps.len() {
            if base & mask != 0 {
                continue;
            }
            let idx = |g: usize| {
                (0..k).fold(base, |i, j| {
                    if (g >> (k - 1 - j)) & 1 == 1 {
                        i | bits[j]
                    } else {
                        i
                    }
                })
            };
            for r in 0..(1 << k) {
                let (mut re, mut im) = (0.0, 0.0);
                for c in 0..(1 << k) {
                    let (mr, mi) = m[r * (1 << k) + c];
                    let (sr, si) = amps[idx(c)];
                    re += mr * sr - mi * si;
                    im += mr * si + mi * sr;
                }
                out[idx(r)] = (re, im);
            }
        }
        out
    }

    fn pseudo(len: usize, seed: u64) -> Vec<C> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let b = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                (a, b)
            })
            .collect()
    }

    fn close(a: &[C], b: &[C]) -> bool {
        a.iter()
            .zip(b)
            .all(|(x, y)| (x.0 - y.0).abs() < 1e-12 && (x.1 - y.1).abs() < 1e-12)
    }

    #[test]
    fn small_single_qubit_kernel_matches_lanes() {
        for n in 1..=6 {
            let amps = pseudo(1 << n, 23);
            let m = matrix_2x2(&pseudo(4, 29));
            for t in 0..n {
                let bit = qubit_bit(n, t);
                let mut a = amps.clone();
                let mut b = amps.clone();
                apply_1q(&mut a, bit, &m);
                apply_1q_indexed(&mut b, bit, &m);
                assert!(close(&a, &b), "n={n} t={t}");
            }
        }
    }

    #[test]
    fn kernels_match_reference_for_every_target_order() {
        let n = 5;
        let amps = pseudo(1 << n, 7);
        let m2 = pseudo(4, 11);
        let m4 = pseudo(16, 13);
        let m8 = pseudo(64, 17);
        for t in 0..n {
            let mut s = amps.clone();
            apply_1q(&mut s, qubit_bit(n, t), &matrix_2x2(&m2));
            assert!(close(&s, &reference(&amps, n, &[t], &m2)), "1q t={t}");
        }
        for q0 in 0..n {
            for q1 in 0..n {
                if q0 == q1 {
                    continue;
                }
                let mut s = amps.clone();
                apply_indexed::<4>(&mut s, &[qubit_bit(n, q0), qubit_bit(n, q1)], &m4);
                assert!(
                    close(&s, &reference(&amps, n, &[q0, q1], &m4)),
                    "2q {q0},{q1}"
                );
            }
        }
        for q0 in 0..n {
            for q1 in 0..n {
                for q2 in 0..n {
                    if q0 == q1 || q0 == q2 || q1 == q2 {
                        continue;
                    }
                    let mut s = amps.clone();
                    apply_indexed::<8>(&mut s, &[q0, q1, q2].map(|q| qubit_bit(n, q)), &m8);
                    assert!(
                        close(&s, &reference(&amps, n, &[q0, q1, q2], &m8)),
                        "3q {q0},{q1},{q2}"
                    );
                }
            }
        }
    }
}
