# ADR-003: Hermitian Eigenvalue Computation

**Status**: Accepted (revised in 1.1.1)

## Context

Von Neumann entropy, state fidelity, negativity, trace distance, KAK analysis and other functions require eigenvalues of Hermitian matrices, and exact mixed-state fidelity also needs eigenvectors (for √ρ). The naive approach (extract real part, run Jacobi) fails for matrices with significant imaginary off-diagonal elements.

## Decision (1.1.1)

Use the **cyclic complex Jacobi method directly on the n×n Hermitian matrix** (`linalg::hermitian_eigen`). Each rotation first removes the phase of the pivot a_pq (column q times e^(−iφ)) and then applies a real Jacobi rotation, so the iteration never leaves ℂⁿˣⁿ. Eigenvectors are accumulated on request.

Schmidt coefficients use **one-sided (Hestenes) Jacobi on the rows** of the reshaped amplitude matrix (`linalg::singular_values`), not √eig(ρ_A).

## Key Choices

- **Cyclic sweeps, no pivot search**: O(n³) per sweep instead of an O(n²) max-search per rotation. Sweeps stop when the off-diagonal Frobenius norm is ≤ ε·‖A‖_F, which bounds each eigenvalue error by the same amount (Weyl). Hard cap: 64 sweeps (convergence is quadratic; dense matrices of a few hundred rows need < 15).
- **No 2n×2n embedding**: the previous real embedding M = [[Re H, −Im H], [Im H, Re H]] doubled n (8× the work) and returned each eigenvalue twice. It is gone.
- **Hermitian part**: the solver works on (A + A†)/2, so slightly non-Hermitian input (rounding) is handled consistently.
- **Eigenvectors**: `hermitian_function` builds f(A) = V f(Λ) V†, used for √ρ in Uhlmann fidelity.
- **Singular values for Schmidt**: √eig(M M†) turns a zero singular value into ≈√ε ≈ 1e-8, which passed the 1e-10 cutoff and made `schmidt_rank` count rounding noise as entanglement (rank 2–4 for product states). Hestenes Jacobi keeps zero singular values at ≈ε.
- **Hisab bridge**: `bridge::eigenvalues_hermitian` (hisab QR) remains available.

## Consequences

- Correct for all Hermitian matrices (real and complex), with eigenvectors.
- Benchmarks: `eigenvalues_16x16` 38.61 µs → 3.37 µs; `eigenvalues_64x64` 2.24 ms → 216.12 µs; `schmidt_10q_32x32` 1.17 ms → 133.40 µs. 1×1 and 2×2 eigenvalues use the closed form.
- `state_fidelity` is exact for mixed–mixed pairs (it was an upper bound that could report 1.0 for distinct states).

## History

- 1.1.0: classical Jacobi (largest-element pivot search) on the 2n×2n real symmetric embedding, capped at (2n)²·100 rotations.
