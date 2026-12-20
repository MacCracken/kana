# 0005 — One gate: the exact value

**Status**: Accepted
**Date**: 2026-12-20

## Context

falak holds a port to two references: the exact mathematics, on a Python model of the port's formulas, and that model's bits, on the
port. kana's results are definitions (an eigenvalue, an entropy, a fidelity, e^(−iHt)), and half of them come from iterations. A model
of those would be the port written a second time, and would say nothing about whether either is right.

## Decision

**The port itself is held to the exact value**, on every target. `scripts/oracle/gen.py` calls each numeric function's definition in
256-bit MPFR on pseudo-random and edge inputs, and `tests/truth.tcyr` calls the library on the same binary64 inputs. The error, as a
vector, must be within

    K · (1 ulp of the result's length + the spread)

where the spread is how far the exact result moves, summed over the inputs, when each moves by half an ulp. An ill-conditioned question
is then not blamed on the formula, and a formula that loses digits is not excused by it.

- **K = 16**, the family's. It is never raised for one function. The worst of 28 functions over 2,186 rows uses 0.50 of it: the bridge's
  `matrix_exp`, which is hisab's `cmat_exp` (2.1.0). Without the bridge, 0.42.
- **The same bits everywhere** is a check of its own: the suite prints a digest of every bit the library gave, which must be equal on
  the three targets.
- **The corpus is generated and not committed**; its sha256 is, in `scripts/oracle/digests.txt`.
- **Lindblad's rows** are the Runge–Kutta steps without rounding: the method is the function, and its distance from the solution is
  tested apart.

## The gate is tested

1.1.1's own formulas, and others that lose digits, were put in the library one at a time:

| Formula put in | Rows that catch it |
|---|---|
| entanglement of formation with `1 − x` | 114 |
| the small eigenvalue of a 2 × 2 matrix as a difference | 3 |
| fidelity as Tr ρσ when the purity is within 1e-10 of 1 | 2 |
| eigenvalues up to 1e-15 left out of an entropy | 1 |
| 1.1.1's bridge `matrix_exp`, through hisab 1.4.0: 20 terms of the series once ‖A‖_F ≤ 5.37 (2.1.0) | 45 |
| concurrence by the root of a sum of squares, which underflows | 1 |

The last was not caught at first: the suite squared the errors before it compared them, and a tiny one vanished. It now divides by the
bound first. That in turn showed one truth to be wrong, the entanglement of formation at C = 1e-100, where 1 − C² needs more than 256
bits: it is worked out with 1,024.

## Consequences

- **Positive** — the claim "accurate" is checked on the code that ships.
- **Negative** — writing the corpus takes some three minutes on eight cores.
