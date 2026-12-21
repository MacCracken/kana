# 0006 — Where the port differs from 1.1.1

**Status**: Accepted
**Date**: 2026-12-20

Names and calling conventions are in the [migration guide](../guides/migration-2.0.md). These are the differences in what a call does.

## Accuracy: 1.1.1's value was wrong, or lost digits

| # | Function | 1.1.1 | The port |
|---|---|---|---|
| A1 | `state_fidelity` | Tr ρσ when either purity is within 1e-10 of 1: 0.5 for diag(1 − 5e-11, 5e-11) and I/2 | 0.500007071…, the fidelity. No threshold |
| A2 | `state_fidelity` | square roots of √ρσ√ρ's eigenvalues, right to √ε where they are small | singular values of √ρ√σ, right to ε |
| A3 | `entanglement_of_formation` | `1 − x` cancels: no digit right below C ≈ 1e-8, and 0 below 1e-10 | all digits, down to C = 1e-100. A NaN gives a NaN, and not 1 |
| A4 | eigenvalues of a 2 × 2 matrix | the smaller is a difference: noise of 1e-16 for a nearly pure state | the determinant over the larger |
| A5 | `von_neumann_entropy` | leaves out eigenvalues up to 1e-15, and can be below 0 | counts every positive one, and is never below 0 |
| A6 | `concurrence_pure` | underflows to 0 below some 1e-162 | does not |
| A7 | `estimate_pauli_expectations` | counts past 2^53 rounded before they are subtracted | after |
| A8 | transcendentals | glibc's, which misround a few arguments in a thousand | correctly rounded |
| A9 | eigenvalues, and so e^(−iHt), of a matrix whose largest entry is below some 1e-308 | NaN | scaled first (2.0.1) |
| A10 | `evolution_operator` of an H with an entry whose size is past the f64s | any is taken for Hermitian | only one that is (2.0.1) |
| A11 | `is_tensor_product_form` | divides by the first entry past 1e-8, which may be mostly rounding | by the largest (2.0.1) |
| A12 | the bridge's `matrix_exp` | hisab 1.4.0's: A halved until ‖A‖_F ≤ 5.37, then 20 terms of Taylor's series, though its comment says Padé [13/13]. e^5.37 is short by 2.6e-7 of itself | hisab 3.5.0's `cmat_exp`, and 3.6.0's, which halves to ‖A‖_F ≤ 1: the series is short by 7.5e-21 of e. In the truth gate (2.1.0) |
| A13 | the bridge's `matrix_exp` of a Frobenius norm past 2^52 | hisab 1.4.0 squares back as many times as the norm asks, whatever its rounding leaves; through hisab 3.5.0, e^(−iZt) at t = 1e17, which is unitary, came back with \|u₀₀\|² = 0 | `KANA_ERR_INVALID_PARAMETER`: the rounding of an entry turns e^A's phases by half a radian, and no digit is the input's (2.1.0) |

## Behaviour

| # | What | 1.1.1 | The port |
|---|---|---|---|
| B1 | `zero` and `try_zero` | the first panics | one function, `kana_state_zero`, which returns a code |
| B2 | Constructors that cannot fail in Rust | abort when there is no memory | return `KANA_ERR_OUT_OF_MEMORY` |
| B3 | `cannot allocate …` | `InvalidParameter` | `KANA_ERR_OUT_OF_MEMORY` |
| B4 | Negative counts, indices and dimensions | no such value | an error each |
| B5 | `QuantumBuilder` | a qubit used twice does not compile; a wrong handle panics | both are `KANA_ERR_INVALID_PARAMETER` ([0007](0007-no-cloning-at-run-time.md)) |
| B6 | Oracles of `deutsch_jozsa` and `grover` | closures | `oracle(ctx, call)`, which returns a code; 0 is the oracle that does nothing |
| B7 | A gate's name in an OpenQASM comment | written as it is, so a line break in JSON could add statements | control characters become `?` |
| B8 | `parallel::apply_*_par` with a wrong target | logs, and returns nothing | returns the code, and logs |
| B9 | Threads in a circuit | from 10 qubits | from 17: a thread costs more to start than it saves below that |
| B10 | `register_agent` | POST `/v1/agents/register`, a string `agent_id` | POST `/v1/agents`, an integer `id`: what daimon 2.5.6 serves |
| B11 | A key or endpoint with a control character | refused by reqwest | refused before a connection is made |
| B12 | `Gate` from JSON | any number of targets | at most three |
| B13 | `Debug` of the types | derived | not carried, but for `DaimonConfig`, whose text hides its key. JSON is the text form |
| B14 | `rx`, `ry`, `rz`, `phase`, `from_zyz` of an angle that is not finite | a matrix of NaNs | `KANA_ERR_INVALID_PARAMETER` (2.0.1) |
| B15 | `Display` of a circuit: a control character in a gate's name | written as it is | `?`, as in the text of an error (2.0.1) |
| B16 | `Display` of a circuit past 2^28 characters | written until memory ends | `KANA_ERR_OUT_OF_MEMORY`, at once (2.0.1) |
| B17 | Qubits of an algorithm's circuit or a builder's | no bound | at most 2^20 |
| B18 | The bridge's matrices | any size | at most 65,536 entries, hisab's cap: 8 qubits. Past it, and for 0 × 0, `KANA_ERR_INVALID_PARAMETER` (2.1.0) |
| B19 | A hisab value given to the bridge | a value, always there | a handle: 0, what hisab gives for one it refused, is `KANA_ERR_INVALID_PARAMETER` (2.1.0) |
| B20 | Memory of hisab's values, and of its work | dropped with the value | a value the bridge gives is in the caller's hisab scope; the four operations free their work before they return ([0008](0008-hisab-bridge.md), 2.1.0) |
| B21 | The bridge's `is_unitary`, `is_hermitian`, `eigenvalues_hermitian` | hisab's | not yet: hisab has none of them, 3.6.0 included (2.1.1) |
