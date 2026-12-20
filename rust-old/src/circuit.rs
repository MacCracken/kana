//! Quantum circuits — gate sequences, circuit construction, measurement.
//!
//! A quantum circuit is a sequence of gates applied to qubits.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{KanaError, Result};
use crate::kernels;
#[cfg(feature = "parallel")]
use crate::kernels::{Layout2, Layout3};
use crate::linalg::C;
use crate::operator::Operator;
use crate::state::{StateVector, dimension_of};

/// Reserved gate name for measurement markers.
const MEASURE: &str = "M";

/// Renormalize the state every this many gates during execution.
const RENORMALIZE_EVERY: usize = 100;

/// A gate applied to specific qubit(s) in a circuit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate {
    /// Name of the gate (for display/serialization).
    pub name: String,
    /// Target qubit indices.
    pub targets: Vec<usize>,
    /// The operator matrix (for the gate's own Hilbert space).
    /// Note: not serialized. Deserialized circuits must be rebuilt via constructors.
    #[serde(skip)]
    operator: Option<Operator>,
}

impl Gate {
    #[inline]
    fn is_measurement(&self) -> bool {
        self.name == MEASURE
    }
}

/// A quantum circuit: a sequence of gates on a fixed number of qubits.
///
/// Gate operators are not serialized: a deserialized circuit keeps its gate
/// names and targets (checked against `num_qubits`) but cannot be executed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "CircuitRepr")]
pub struct Circuit {
    /// Number of qubits in the circuit.
    num_qubits: usize,
    /// Ordered list of gates to apply.
    gates: Vec<Gate>,
}

/// Unvalidated serialized form of [`Circuit`].
#[derive(Deserialize)]
struct CircuitRepr {
    num_qubits: usize,
    gates: Vec<Gate>,
}

impl TryFrom<CircuitRepr> for Circuit {
    type Error = KanaError;

    fn try_from(repr: CircuitRepr) -> Result<Self> {
        for gate in &repr.gates {
            let k = gate.targets.len();
            if k == 0 || k > 3 || (gate.is_measurement() && k != 1) {
                return Err(KanaError::invalid(format!(
                    "gate '{}' has {k} targets",
                    gate.name
                )));
            }
            Circuit::check_targets(repr.num_qubits, &gate.targets)?;
        }
        Ok(Self {
            num_qubits: repr.num_qubits,
            gates: repr.gates,
        })
    }
}

impl Circuit {
    /// Create a new empty circuit for n qubits.
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self {
            num_qubits,
            gates: Vec::new(),
        }
    }

    /// Number of qubits in this circuit.
    #[inline]
    #[must_use]
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Number of gates in this circuit.
    #[inline]
    #[must_use]
    pub fn num_gates(&self) -> usize {
        self.gates.len()
    }

    /// Targets must be in range and pairwise distinct.
    fn check_targets(num_qubits: usize, targets: &[usize]) -> Result<()> {
        for (i, &t) in targets.iter().enumerate() {
            if t >= num_qubits {
                return Err(KanaError::invalid_qubit(t, num_qubits));
            }
            if targets[..i].contains(&t) {
                return Err(KanaError::invalid(format!(
                    "{}-qubit gate targets must be distinct",
                    targets.len()
                )));
            }
        }
        Ok(())
    }

    /// Validate a user-supplied gate before it is added.
    fn check_gate(&self, name: &str, targets: &[usize], operator: &Operator) -> Result<()> {
        if name == MEASURE {
            return Err(KanaError::invalid(format!(
                "gate name \"{MEASURE}\" is reserved for measurement"
            )));
        }
        Self::check_targets(self.num_qubits, targets)?;
        let expected = 1usize << targets.len();
        if operator.dim() != expected {
            return Err(KanaError::dimension_mismatch(expected, operator.dim()));
        }
        Ok(())
    }

    /// Append a gate whose targets and dimension are valid by construction.
    #[inline]
    fn push(&mut self, name: &str, targets: &[usize], operator: Option<Operator>) {
        self.gates.push(Gate {
            name: name.to_string(),
            targets: targets.to_vec(),
            operator,
        });
    }

    /// Add a single-qubit gate.
    ///
    /// `operator` must be 2×2. The name `"M"` is reserved for measurements.
    pub fn add_gate(&mut self, name: &str, target: usize, operator: Operator) -> Result<()> {
        self.check_gate(name, &[target], &operator)?;
        self.push(name, &[target], Some(operator));
        Ok(())
    }

    /// Add a two-qubit gate (e.g. CNOT, CZ, SWAP).
    ///
    /// `targets` should be `[control, target]` for controlled gates.
    /// `operator` must be 4×4, indexed as |targets\[0\] targets\[1\]⟩.
    pub fn add_two_qubit_gate(
        &mut self,
        name: &str,
        targets: [usize; 2],
        operator: Operator,
    ) -> Result<()> {
        self.check_gate(name, &targets, &operator)?;
        self.push(name, &targets, Some(operator));
        Ok(())
    }

    /// Add a CNOT gate (control → target).
    pub fn cnot(&mut self, control: usize, target: usize) -> Result<()> {
        self.add_two_qubit_gate("CNOT", [control, target], Operator::cnot())
    }

    /// Add a CZ gate.
    pub fn cz(&mut self, qubit_a: usize, qubit_b: usize) -> Result<()> {
        self.add_two_qubit_gate("CZ", [qubit_a, qubit_b], Operator::cz())
    }

    /// Add a SWAP gate.
    pub fn swap(&mut self, qubit_a: usize, qubit_b: usize) -> Result<()> {
        self.add_two_qubit_gate("SWAP", [qubit_a, qubit_b], Operator::swap())
    }

    /// Add a controlled-U gate from an arbitrary single-qubit operator.
    pub fn controlled_u(&mut self, control: usize, target: usize, u: &Operator) -> Result<()> {
        let cu = Operator::controlled(u)?;
        self.add_two_qubit_gate("CU", [control, target], cu)
    }

    /// Add a three-qubit gate (e.g. Toffoli, Fredkin).
    ///
    /// `targets` should be `[q0, q1, q2]` in the gate's qubit order.
    /// `operator` must be 8×8.
    pub fn add_three_qubit_gate(
        &mut self,
        name: &str,
        targets: [usize; 3],
        operator: Operator,
    ) -> Result<()> {
        self.check_gate(name, &targets, &operator)?;
        self.push(name, &targets, Some(operator));
        Ok(())
    }

    /// Add a Toffoli (CCX) gate: flips q2 iff q0 and q1 are both |1⟩.
    pub fn toffoli(&mut self, control_a: usize, control_b: usize, target: usize) -> Result<()> {
        self.add_three_qubit_gate(
            "Toffoli",
            [control_a, control_b, target],
            Operator::toffoli(),
        )
    }

    /// Add a Fredkin (CSWAP) gate: swaps q1 and q2 iff q0 is |1⟩.
    pub fn fredkin(&mut self, control: usize, target_a: usize, target_b: usize) -> Result<()> {
        self.add_three_qubit_gate(
            "Fredkin",
            [control, target_a, target_b],
            Operator::fredkin(),
        )
    }

    /// Add Hadamard gate to a qubit.
    pub fn hadamard(&mut self, target: usize) -> Result<()> {
        self.add_gate("H", target, Operator::hadamard())
    }

    /// Add Pauli-X gate to a qubit.
    pub fn pauli_x(&mut self, target: usize) -> Result<()> {
        self.add_gate("X", target, Operator::pauli_x())
    }

    /// Add Pauli-Y gate to a qubit.
    pub fn pauli_y(&mut self, target: usize) -> Result<()> {
        self.add_gate("Y", target, Operator::pauli_y())
    }

    /// Add Pauli-Z gate to a qubit.
    pub fn pauli_z(&mut self, target: usize) -> Result<()> {
        self.add_gate("Z", target, Operator::pauli_z())
    }

    /// Add Phase-S gate to a qubit.
    pub fn phase_s(&mut self, target: usize) -> Result<()> {
        self.add_gate("S", target, Operator::phase_s())
    }

    /// Add T gate to a qubit.
    pub fn phase_t(&mut self, target: usize) -> Result<()> {
        self.add_gate("T", target, Operator::phase_t())
    }

    /// Build a quantum teleportation circuit.
    ///
    /// Uses 3 qubits: q0 = state to teleport, q1 = Alice's Bell pair half,
    /// q2 = Bob's Bell pair half.
    ///
    /// The circuit:
    /// 1. Create Bell pair between q1, q2
    /// 2. Alice: CNOT(q0, q1), then H(q0)
    /// 3. Measure q0, q1
    /// 4. Bob: conditional X and Z corrections (classically controlled)
    ///
    /// After measurement, Bob's qubit q2 holds the teleported state
    /// (up to X/Z corrections determined by measurement outcomes).
    #[must_use]
    pub fn teleportation() -> Self {
        let mut c = Self::new(3);
        // Create Bell pair: q1, q2
        c.push("H", &[1], Some(Operator::hadamard()));
        c.push("CNOT", &[1, 2], Some(Operator::cnot()));
        // Alice's operations on q0, q1
        c.push("CNOT", &[0, 1], Some(Operator::cnot()));
        c.push("H", &[0], Some(Operator::hadamard()));
        // Measurements
        c.push(MEASURE, &[0], None);
        c.push(MEASURE, &[1], None);
        c
    }

    /// Apply teleportation corrections to Bob's qubit based on measurement results.
    ///
    /// `m0` = measurement of q0, `m1` = measurement of q1.
    /// Appends X and/or Z gates to qubit 2 as needed.
    pub fn teleportation_correction(&mut self, m0: usize, m1: usize) -> Result<()> {
        if m1 == 1 {
            self.pauli_x(2)?;
        }
        if m0 == 1 {
            self.pauli_z(2)?;
        }
        Ok(())
    }

    /// Build a superdense coding circuit.
    ///
    /// Uses 2 qubits. Alice encodes 2 classical bits (b0, b1) into one qubit
    /// of a shared Bell pair. Bob decodes by reversing the Bell state.
    ///
    /// Encoding: b1=1 → X, b0=1 → Z on Alice's qubit (q0).
    /// Decoding: CNOT(q0,q1), H(q0), then measure both.
    #[must_use]
    pub fn superdense_coding(b0: bool, b1: bool) -> Self {
        let mut c = Self::new(2);
        // Create Bell pair
        c.push("H", &[0], Some(Operator::hadamard()));
        c.push("CNOT", &[0, 1], Some(Operator::cnot()));
        // Alice encodes
        if b1 {
            c.push("X", &[0], Some(Operator::pauli_x()));
        }
        if b0 {
            c.push("Z", &[0], Some(Operator::pauli_z()));
        }
        // Bob decodes
        c.push("CNOT", &[0, 1], Some(Operator::cnot()));
        c.push("H", &[0], Some(Operator::hadamard()));
        // Measure
        c.push(MEASURE, &[0], None);
        c.push(MEASURE, &[1], None);
        c
    }

    /// Add an Rx rotation gate.
    pub fn rx(&mut self, target: usize, theta: f64) -> Result<()> {
        self.add_gate("Rx", target, Operator::rx(theta))
    }

    /// Add an Ry rotation gate.
    pub fn ry(&mut self, target: usize, theta: f64) -> Result<()> {
        self.add_gate("Ry", target, Operator::ry(theta))
    }

    /// Add an Rz rotation gate.
    pub fn rz(&mut self, target: usize, theta: f64) -> Result<()> {
        self.add_gate("Rz", target, Operator::rz(theta))
    }

    /// Build a Deutsch-Jozsa circuit for n input qubits.
    ///
    /// The oracle is specified as a function: `oracle(circuit, input_qubits, output_qubit)`.
    /// Total qubits = n + 1 (n input + 1 output).
    ///
    /// After execution, measuring the input qubits gives:
    /// - all 0s → constant function
    /// - any non-zero → balanced function
    pub fn deutsch_jozsa<F>(n: usize, oracle: F) -> Self
    where
        F: FnOnce(&mut Self, &[usize], usize),
    {
        let total = n + 1;
        let mut c = Self::new(total);
        let output = n;

        // Prepare output qubit in |1⟩
        c.push("X", &[output], Some(Operator::pauli_x()));

        // Apply H to all qubits
        for q in 0..total {
            c.push("H", &[q], Some(Operator::hadamard()));
        }

        // Apply oracle
        let input_qubits: Vec<usize> = (0..n).collect();
        oracle(&mut c, &input_qubits, output);

        // Apply H to input qubits
        for q in 0..n {
            c.push("H", &[q], Some(Operator::hadamard()));
        }

        // Measure input qubits
        for q in 0..n {
            c.push(MEASURE, &[q], None);
        }
        c
    }

    /// Build a Grover's search circuit for n qubits.
    ///
    /// `oracle`: marks target states by flipping their phase.
    /// `iterations`: number of Grover iterations (optimal ≈ π/4 · √(2^n)).
    ///
    /// For n > 3, uses ancilla qubits (starting at index n, returned to |0⟩)
    /// for the multi-controlled-Z decomposition.
    /// Total qubits = n + max(0, n-3) ancillas. For n = 0 the circuit is empty
    /// and the oracle is not called.
    pub fn grover<F>(n: usize, iterations: usize, oracle: F) -> Self
    where
        F: Fn(&mut Self, &[usize]),
    {
        let n_ancilla = n.saturating_sub(3);
        let total_qubits = n + n_ancilla;
        let mut c = Self::new(total_qubits);
        if n == 0 {
            return c;
        }
        let qubits: Vec<usize> = (0..n).collect();

        // Initial superposition on data qubits
        for &q in &qubits {
            c.push("H", &[q], Some(Operator::hadamard()));
        }

        for _ in 0..iterations {
            // Oracle
            oracle(&mut c, &qubits);

            // Diffusion operator: 2|s⟩⟨s| − I where |s⟩ = H|0⟩^⊗n
            // = H^⊗n (2|0⟩⟨0| − I) H^⊗n
            for &q in &qubits {
                c.push("H", &[q], Some(Operator::hadamard()));
            }
            for &q in &qubits {
                c.push("X", &[q], Some(Operator::pauli_x()));
            }
            // Multi-controlled Z: phase flip |11...1⟩
            Self::multi_controlled_z(&mut c, &qubits);
            for &q in &qubits {
                c.push("X", &[q], Some(Operator::pauli_x()));
            }
            for &q in &qubits {
                c.push("H", &[q], Some(Operator::hadamard()));
            }
        }

        // Measure data qubits only
        for &q in &qubits {
            c.push(MEASURE, &[q], None);
        }
        c
    }

    /// Append a multi-controlled-Z gate on the given qubits.
    ///
    /// For n=1: Z gate. For n=2: CZ. For n=3: H-Toffoli-H.
    /// For n>3: H, a Toffoli V-chain computing the AND of the first n−2
    /// controls into n−3 ancillas (indices n, n+1, …), a Toffoli from the last
    /// control and last ancilla onto the target, uncomputation, H.
    fn multi_controlled_z(c: &mut Self, qubits: &[usize]) {
        let n = qubits.len();
        let toffoli = |c: &mut Self, a: usize, b: usize, t: usize| {
            c.push("Toffoli", &[a, b, t], Some(Operator::toffoli()));
        };
        match n {
            0 => {}
            1 => c.push("Z", &[qubits[0]], Some(Operator::pauli_z())),
            2 => c.push("CZ", &[qubits[0], qubits[1]], Some(Operator::cz())),
            _ => {
                let last = qubits[n - 1];
                c.push("H", &[last], Some(Operator::hadamard()));
                if n == 3 {
                    toffoli(c, qubits[0], qubits[1], last);
                } else {
                    let anc = |i: usize| n + i;
                    // Forward: anc(0) = q0 ∧ q1, anc(i−1) = q_i ∧ anc(i−2)
                    toffoli(c, qubits[0], qubits[1], anc(0));
                    for (k, &q) in qubits[2..=n - 3].iter().enumerate() {
                        toffoli(c, q, anc(k), anc(k + 1));
                    }
                    // Target flip: q_{n−2} ∧ anc(n−4)
                    toffoli(c, qubits[n - 2], anc(n - 4), last);
                    // Uncompute ancillas
                    for (k, &q) in qubits[2..=n - 3].iter().enumerate().rev() {
                        toffoli(c, q, anc(k), anc(k + 1));
                    }
                    toffoli(c, qubits[0], qubits[1], anc(0));
                }
                c.push("H", &[last], Some(Operator::hadamard()));
            }
        }
    }

    /// Controlled-phase angle π/2^k.
    #[inline]
    fn qft_angle(k: usize) -> f64 {
        std::f64::consts::PI * 0.5f64.powi(i32::try_from(k).unwrap_or(i32::MAX))
    }

    /// Build a Quantum Fourier Transform circuit on n qubits.
    ///
    /// Applies the QFT: |j⟩ → (1/√N) Σₖ e^(2πijk/N) |k⟩
    #[must_use]
    pub fn qft(n: usize) -> Self {
        let mut c = Self::new(n);
        for j in 0..n {
            c.push("H", &[j], Some(Operator::hadamard()));
            for k in (j + 1)..n {
                let cp = Operator::controlled_phase(Self::qft_angle(k - j));
                c.push("CP", &[k, j], Some(cp));
            }
        }
        // Swap qubits to reverse order (standard QFT convention)
        for i in 0..n / 2 {
            c.push("SWAP", &[i, n - 1 - i], Some(Operator::swap()));
        }
        c
    }

    /// Build an inverse QFT circuit on n qubits.
    #[must_use]
    pub fn inverse_qft(n: usize) -> Self {
        let mut c = Self::new(n);
        // Reverse swap
        for i in 0..n / 2 {
            c.push("SWAP", &[i, n - 1 - i], Some(Operator::swap()));
        }
        for j in (0..n).rev() {
            for k in ((j + 1)..n).rev() {
                let cp = Operator::controlled_phase(-Self::qft_angle(k - j));
                c.push("CP", &[k, j], Some(cp));
            }
            c.push("H", &[j], Some(Operator::hadamard()));
        }
        c
    }

    /// Build a simple VQE ansatz circuit (hardware-efficient ansatz).
    ///
    /// `params` is a flat array of rotation angles: for each layer,
    /// each qubit gets (Ry, Rz), then CNOT entanglement between adjacent pairs.
    /// Total params needed: n_qubits * 2 * n_layers.
    pub fn vqe_ansatz(n_qubits: usize, n_layers: usize, params: &[f64]) -> Result<Self> {
        let params_needed = n_qubits
            .checked_mul(2)
            .and_then(|x| x.checked_mul(n_layers))
            .ok_or_else(|| KanaError::invalid("VQE ansatz parameter count overflows"))?;
        if params.len() != params_needed {
            return Err(KanaError::invalid(format!(
                "VQE ansatz needs {} params ({} qubits × 2 × {} layers), got {}",
                params_needed,
                n_qubits,
                n_layers,
                params.len()
            )));
        }
        let mut c = Self::new(n_qubits);
        let mut idx = 0;
        for _ in 0..n_layers {
            // Rotation layer
            for q in 0..n_qubits {
                c.push("Ry", &[q], Some(Operator::ry(params[idx])));
                c.push("Rz", &[q], Some(Operator::rz(params[idx + 1])));
                idx += 2;
            }
            // Entanglement layer
            for q in 0..n_qubits.saturating_sub(1) {
                c.push("CNOT", &[q, q + 1], Some(Operator::cnot()));
            }
        }
        Ok(c)
    }

    /// Add a measurement marker on a qubit.
    ///
    /// When the circuit is executed with `execute_with_measurement`,
    /// this causes projective measurement and state collapse at this point.
    /// [`execute`](Self::execute) and [`execute_on`](Self::execute_on) skip it.
    pub fn measure(&mut self, target: usize) -> Result<()> {
        if target >= self.num_qubits {
            return Err(KanaError::invalid_qubit(target, self.num_qubits));
        }
        self.push(MEASURE, &[target], None);
        Ok(())
    }

    /// Return an optimized copy of this circuit.
    ///
    /// Optimizations applied (to adjacent gates only; measurements are barriers):
    /// - Adjacent single-qubit gates on the same target are fused (matrix multiply)
    /// - Adjacent gates on the same targets whose product is the identity are
    ///   cancelled (HH, XX, CNOT·CNOT, S·S†, CP(θ)·CP(−θ), …). The check uses the
    ///   operator matrices, not the gate names.
    /// - Identity fused gates are removed
    #[must_use]
    #[tracing::instrument(level = "trace", target = "kana", skip_all, fields(gates = self.gates.len()))]
    pub fn optimize(&self) -> Self {
        let mut optimized_gates: Vec<Gate> = Vec::with_capacity(self.gates.len());

        for gate in &self.gates {
            if let (Some(prev), Some(gate_op)) = (optimized_gates.last_mut(), &gate.operator)
                && !prev.is_measurement()
                && !gate.is_measurement()
                && prev.targets == gate.targets
                && let Some(prev_op) = &prev.operator
                && let Ok(product) = gate_op.multiply(prev_op)
            {
                if Self::is_near_identity(&product) {
                    // Inverse pair (or a fused run that became the identity).
                    optimized_gates.pop();
                    continue;
                }
                if gate.targets.len() == 1 {
                    // Fuse adjacent single-qubit gates.
                    prev.operator = Some(product);
                    prev.name.push('+');
                    prev.name.push_str(&gate.name);
                    continue;
                }
            }
            optimized_gates.push(gate.clone());
        }

        Self {
            num_qubits: self.num_qubits,
            gates: optimized_gates,
        }
    }

    /// Check if an operator is approximately the identity matrix.
    fn is_near_identity(op: &Operator) -> bool {
        let dim = op.dim();
        op.elements().iter().enumerate().all(|(idx, &(re, im))| {
            let expected = if idx / dim == idx % dim { 1.0 } else { 0.0 };
            (re - expected).abs() <= 1e-8 && im.abs() <= 1e-8
        })
    }

    /// Execute the circuit on the |0...0⟩ initial state.
    ///
    /// Measurement markers are skipped. Returns an error if the circuit has
    /// 0 or more than [`MAX_QUBITS`](crate::state::MAX_QUBITS) qubits.
    pub fn execute(&self) -> Result<StateVector> {
        self.execute_on(StateVector::try_zero(self.num_qubits)?)
    }

    /// Execute the circuit on a given initial state.
    ///
    /// Applies 1-, 2- and 3-qubit gates directly to the amplitudes, O(2^n) per
    /// gate. Measurement markers are skipped; use
    /// [`execute_on_with_measurement`](Self::execute_on_with_measurement) to
    /// collapse at them.
    #[tracing::instrument(level = "trace", target = "kana", skip_all, fields(num_qubits = self.num_qubits, gates = self.gates.len()))]
    pub fn execute_on(&self, mut state: StateVector) -> Result<StateVector> {
        self.check_state(&state)?;
        let mut gate_count = 0usize;
        for gate in &self.gates {
            if gate.is_measurement() {
                continue;
            }
            Self::apply_gate(&mut state, Self::operator_of(gate)?, &gate.targets)?;
            gate_count += 1;
            // Periodic renormalization to prevent floating-point drift
            if gate_count.is_multiple_of(RENORMALIZE_EVERY) {
                state.renormalize();
            }
        }
        Ok(state)
    }

    #[inline]
    fn check_state(&self, state: &StateVector) -> Result<()> {
        if state.num_qubits() != self.num_qubits {
            return Err(KanaError::dimension_mismatch(
                dimension_of(self.num_qubits),
                state.dimension(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn operator_of(gate: &Gate) -> Result<&Operator> {
        gate.operator.as_ref().ok_or_else(|| {
            KanaError::invalid(format!(
                "gate '{}' has no operator (deserialized circuits cannot be executed directly)",
                gate.name
            ))
        })
    }

    /// Execution loop with measurement: markers collapse the state, each
    /// consuming the next random value.
    fn run_measured(
        &self,
        mut state: StateVector,
        random_values: &[f64],
    ) -> Result<(StateVector, Vec<(usize, usize)>)> {
        self.check_state(&state)?;
        let mut measurements = Vec::new();
        let mut r_idx = 0;
        let mut gate_count = 0usize;
        for gate in &self.gates {
            if gate.is_measurement() {
                let r = random_values.get(r_idx).copied().ok_or_else(|| {
                    KanaError::invalid("not enough random values for measurements")
                })?;
                r_idx += 1;
                let target = gate.targets[0];
                let (bit, collapsed) = state.measure_qubit(target, r)?;
                state = collapsed;
                measurements.push((target, bit));
                continue;
            }
            Self::apply_gate(&mut state, Self::operator_of(gate)?, &gate.targets)?;
            gate_count += 1;
            if gate_count.is_multiple_of(RENORMALIZE_EVERY) {
                state.renormalize();
            }
        }
        Ok((state, measurements))
    }

    /// Apply one gate in place.
    ///
    /// With the `parallel` feature, statevectors of at least
    /// `parallel::PAR_THRESHOLD` amplitudes use the rayon kernels.
    #[inline]
    fn apply_gate(state: &mut StateVector, op: &Operator, targets: &[usize]) -> Result<()> {
        let n = state.num_qubits();
        let amps = state.amplitudes_mut();
        #[cfg(feature = "parallel")]
        let par = amps.len() >= crate::parallel::PAR_THRESHOLD;
        match (targets, op.dim()) {
            (&[t], 2) => {
                let bit = kernels::qubit_bit(n, t);
                let m = kernels::matrix_2x2(op.elements());
                if amps.len() <= kernels::SMALL_DIM {
                    kernels::apply_1q_indexed(amps, bit, &m);
                    return Ok(());
                }
                #[cfg(feature = "parallel")]
                if par {
                    crate::parallel::par_1q(amps, bit, &m);
                    return Ok(());
                }
                kernels::apply_1q(amps, bit, &m);
            }
            (&[q0, q1], 4) => Self::apply_2q_gate(amps, n, q0, q1, op),
            (&[q0, q1, q2], 8) => Self::apply_3q_gate(amps, n, [q0, q1, q2], op),
            _ => {
                return Err(KanaError::invalid(format!(
                    "{}-qubit gate with a {}×{} operator is not supported",
                    targets.len(),
                    op.dim(),
                    op.dim()
                )));
            }
        }
        Ok(())
    }

    /// Two-qubit arm of [`apply_gate`](Self::apply_gate), kept out of line so the
    /// single-qubit path stays small.
    #[inline(never)]
    fn apply_2q_gate(amps: &mut [C], n: usize, q0: usize, q1: usize, op: &Operator) {
        #[cfg(feature = "parallel")]
        if amps.len() >= crate::parallel::PAR_THRESHOLD {
            crate::parallel::par_2q(amps, &Layout2::new(n, q0, q1, op.elements()));
            return;
        }
        let bits = [kernels::qubit_bit(n, q0), kernels::qubit_bit(n, q1)];
        kernels::apply_indexed::<4>(amps, &bits, op.elements());
    }

    /// Three-qubit arm of [`apply_gate`](Self::apply_gate).
    #[inline(never)]
    fn apply_3q_gate(amps: &mut [C], n: usize, targets: [usize; 3], op: &Operator) {
        #[cfg(feature = "parallel")]
        if amps.len() >= crate::parallel::PAR_THRESHOLD {
            crate::parallel::par_3q(amps, &Layout3::new(n, targets, op.elements()));
            return;
        }
        let bits = targets.map(|q| kernels::qubit_bit(n, q));
        kernels::apply_indexed::<8>(amps, &bits, op.elements());
    }

    /// Execute the circuit with measurement, using provided random values.
    ///
    /// Returns `(final_state, measurement_results)` where measurement_results
    /// contains `(qubit_index, bit_value)` for each measurement gate in order.
    pub fn execute_with_measurement(
        &self,
        random_values: &[f64],
    ) -> Result<(StateVector, Vec<(usize, usize)>)> {
        self.execute_on_with_measurement(StateVector::try_zero(self.num_qubits)?, random_values)
    }

    /// Execute the circuit on a given state with measurement.
    ///
    /// Each measurement marker consumes the next value of `random_values`
    /// (each in \[0, 1)).
    #[tracing::instrument(level = "trace", target = "kana", skip_all, fields(num_qubits = self.num_qubits, gates = self.gates.len()))]
    pub fn execute_on_with_measurement(
        &self,
        state: StateVector,
        random_values: &[f64],
    ) -> Result<(StateVector, Vec<(usize, usize)>)> {
        self.run_measured(state, random_values)
    }

    /// Export the circuit as OpenQASM 2.0.
    ///
    /// Produces a QASM 2.0 program using the standard `qelib1.inc` gate
    /// library. Gates are exported from their operator matrices, not their
    /// names:
    /// - single-qubit gates as `id`/`h`/`x`/`y`/`z`/`s`/`sdg`/`t`/`tdg`,
    ///   `rx`/`ry`/`rz`/`u1` when the matrix has that form, otherwise `u3(θ,φ,λ)`
    ///   (global phase dropped, which is unobservable for an uncontrolled gate);
    /// - two-qubit gates as `cx`/`cz`/`swap`, or for any controlled-U (control on
    ///   either target) as `cu1(φ)` or `cu3(θ,φ,λ)` plus a `u1` on the control
    ///   that restores U's global phase (which is observable when controlled);
    /// - three-qubit gates as `ccx`/`cswap`.
    ///
    /// A gate with no `qelib1` equivalent short of full synthesis (a general
    /// entangling 4×4 or 8×8 unitary), or a parameterized gate from a
    /// deserialized circuit (whose matrix was not serialized), is written as a
    /// `// unsupported` comment and logged at `warn`.
    ///
    /// ```text
    /// OPENQASM 2.0;
    /// include "qelib1.inc";
    /// qreg q[2];
    /// creg c[2];
    /// h q[0];
    /// cx q[0], q[1];
    /// measure q[0] -> c[0];
    /// ```
    #[must_use]
    #[tracing::instrument(level = "trace", target = "kana", skip_all, fields(gates = self.gates.len()))]
    pub fn to_qasm(&self) -> String {
        use fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "OPENQASM 2.0;");
        let _ = writeln!(out, "include \"qelib1.inc\";");
        let _ = writeln!(out, "qreg q[{}];", self.num_qubits);

        // Count measurements to size classical register
        let n_meas = self.gates.iter().filter(|g| g.is_measurement()).count();
        if n_meas > 0 {
            let _ = writeln!(out, "creg c[{n_meas}];");
        }

        let mut meas_idx = 0;
        for gate in &self.gates {
            if gate.is_measurement() {
                let _ = writeln!(out, "measure q[{}] -> c[{meas_idx}];", gate.targets[0]);
                meas_idx += 1;
                continue;
            }
            let written = match (gate.targets.as_slice(), &gate.operator) {
                (&[t], Some(op)) => qasm::single(&mut out, t, op),
                (&[a, b], Some(op)) => qasm::two(&mut out, a, b, op),
                (&[a, b, c], Some(op)) => qasm::three(&mut out, [a, b, c], op),
                (targets, None) => qasm::by_name(&mut out, &gate.name, targets),
                _ => false,
            };
            if !written {
                let targets: Vec<String> = gate.targets.iter().map(|t| format!("q[{t}]")).collect();
                let targets = targets.join(", ");
                tracing::warn!(target: "kana", gate = %gate.name, %targets, "gate has no OpenQASM 2.0 equivalent");
                let _ = writeln!(out, "// unsupported: {} {}", gate.name, targets);
            }
        }
        out
    }
}

/// OpenQASM 2.0 emission helpers. Each returns `false` if the gate could not
/// be expressed in `qelib1.inc`.
mod qasm {
    use std::fmt::Write;

    use crate::linalg::{self, C};
    use crate::operator::Operator;

    /// Tolerance for recognizing a standard gate matrix.
    const MATCH_TOL: f64 = 1e-10;

    fn approx_eq(a: &[C], b: &[C]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x.0 - y.0).abs() <= MATCH_TOL && (x.1 - y.1).abs() <= MATCH_TOL)
    }

    /// Wrap an angle into (−π, π].
    fn wrap(angle: f64) -> f64 {
        let two_pi = 2.0 * std::f64::consts::PI;
        let w = angle - two_pi * (angle / two_pi).round();
        if w <= -std::f64::consts::PI {
            w + two_pi
        } else {
            w
        }
    }

    pub(super) fn single(out: &mut String, t: usize, op: &Operator) -> bool {
        let e = op.elements();
        let named = [
            ("id", Operator::identity(2)),
            ("h", Operator::hadamard()),
            ("x", Operator::pauli_x()),
            ("y", Operator::pauli_y()),
            ("z", Operator::pauli_z()),
            ("s", Operator::phase_s()),
            ("sdg", Operator::phase_s().dagger()),
            ("t", Operator::phase_t()),
            ("tdg", Operator::phase_t().dagger()),
        ];
        if let Some((name, _)) = named.iter().find(|(_, m)| approx_eq(e, m.elements())) {
            let _ = writeln!(out, "{name} q[{t}];");
            return true;
        }
        // Parameterized forms, verified by rebuilding the matrix.
        let rx = 2.0 * (-e[1].1).atan2(e[0].0);
        let ry = 2.0 * e[2].0.atan2(e[0].0);
        let rz = 2.0 * e[3].1.atan2(e[3].0);
        let candidates = [
            ("rx", rx, Operator::rx(rx)),
            ("ry", ry, Operator::ry(ry)),
            ("rz", rz, Operator::rz(rz)),
            ("u1", rz / 2.0, Operator::phase(rz / 2.0)),
        ];
        if let Some((name, angle, _)) = candidates
            .iter()
            .find(|(_, _, m)| approx_eq(e, m.elements()))
        {
            let _ = writeln!(out, "{name}({angle}) q[{t}];");
            return true;
        }
        match op.zyz_decomposition() {
            Ok((_, beta, gamma, delta)) => {
                let _ = writeln!(out, "u3({gamma},{beta},{delta}) q[{t}];");
                true
            }
            Err(_) => false,
        }
    }

    /// The 2×2 block U if `e` is |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ U (control = first qubit).
    fn controlled_block(e: &[C]) -> Option<[C; 4]> {
        let id_block = [e[0], e[1], e[4], e[5]];
        let zero_blocks = [e[2], e[3], e[6], e[7], e[8], e[9], e[12], e[13]];
        let is_id = approx_eq(
            &id_block,
            &[linalg::ONE, linalg::ZERO, linalg::ZERO, linalg::ONE],
        );
        let is_zero = zero_blocks
            .iter()
            .all(|z| z.0.abs() <= MATCH_TOL && z.1.abs() <= MATCH_TOL);
        (is_id && is_zero).then(|| [e[10], e[11], e[14], e[15]])
    }

    fn controlled(out: &mut String, c: usize, t: usize, u: [C; 4]) -> bool {
        let Ok(u_op) = Operator::new(2, u.to_vec()) else {
            return false;
        };
        if approx_eq(&u, Operator::pauli_x().elements()) {
            let _ = writeln!(out, "cx q[{c}], q[{t}];");
            return true;
        }
        if approx_eq(&u, Operator::pauli_z().elements()) {
            let _ = writeln!(out, "cz q[{c}], q[{t}];");
            return true;
        }
        let phi = u[3].1.atan2(u[3].0);
        if approx_eq(&u, Operator::phase(phi).elements()) {
            let _ = writeln!(out, "cu1({phi}) q[{c}], q[{t}];");
            return true;
        }
        let Ok((alpha, beta, gamma, delta)) = u_op.zyz_decomposition() else {
            return false;
        };
        // U = e^(iψ) U3(γ, β, δ) with ψ = α − (β+δ)/2; cu3 implements I ⊕ U3.
        let _ = writeln!(out, "cu3({gamma},{beta},{delta}) q[{c}], q[{t}];");
        let psi = wrap(alpha - (beta + delta) / 2.0);
        if psi.abs() > MATCH_TOL {
            let _ = writeln!(out, "u1({psi}) q[{c}];");
        }
        true
    }

    pub(super) fn two(out: &mut String, a: usize, b: usize, op: &Operator) -> bool {
        let e = op.elements();
        if approx_eq(e, Operator::swap().elements()) {
            let _ = writeln!(out, "swap q[{a}], q[{b}];");
            return true;
        }
        if let Some(u) = controlled_block(e) {
            return controlled(out, a, b, u);
        }
        // Control on the second target: conjugate by SWAP.
        let swap = [0, 2, 1, 3];
        let swapped: Vec<C> = (0..16).map(|i| e[swap[i / 4] * 4 + swap[i % 4]]).collect();
        if let Some(u) = controlled_block(&swapped) {
            return controlled(out, b, a, u);
        }
        false
    }

    pub(super) fn three(out: &mut String, t: [usize; 3], op: &Operator) -> bool {
        let e = op.elements();
        let name = if approx_eq(e, Operator::toffoli().elements()) {
            "ccx"
        } else if approx_eq(e, Operator::fredkin().elements()) {
            "cswap"
        } else {
            return false;
        };
        let _ = writeln!(out, "{name} q[{}], q[{}], q[{}];", t[0], t[1], t[2]);
        true
    }

    /// Fixed gates of a deserialized circuit (no operator), by name.
    pub(super) fn by_name(out: &mut String, name: &str, targets: &[usize]) -> bool {
        let qasm_name = match (name, targets.len()) {
            ("H", 1) => "h",
            ("X", 1) => "x",
            ("Y", 1) => "y",
            ("Z", 1) => "z",
            ("S", 1) => "s",
            ("T", 1) => "t",
            ("CNOT", 2) => "cx",
            ("CZ", 2) => "cz",
            ("SWAP", 2) => "swap",
            ("Toffoli", 3) => "ccx",
            ("Fredkin", 3) => "cswap",
            _ => return false,
        };
        let args: Vec<String> = targets.iter().map(|t| format!("q[{t}]")).collect();
        let _ = writeln!(out, "{qasm_name} {};", args.join(", "));
        true
    }
}

impl fmt::Display for Circuit {
    /// Render a text-based circuit diagram.
    ///
    /// ```text
    /// q0: ─H──●──────
    /// q1: ────X──●───
    /// q2: ───────X──M
    /// ```
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.num_qubits == 0 || self.gates.is_empty() {
            for q in 0..self.num_qubits {
                writeln!(f, "q{q}: ─")?;
            }
            return Ok(());
        }

        // Build columns: each gate is one column of per-qubit labels.
        let mut columns: Vec<Vec<String>> = Vec::with_capacity(self.gates.len());

        for gate in &self.gates {
            let mut col = vec!["──".to_string(); self.num_qubits];
            let mut set = |q: usize, label: &str| {
                if let Some(slot) = col.get_mut(q) {
                    *slot = label.to_string();
                }
            };

            match *gate.targets.as_slice() {
                [t] => {
                    set(
                        t,
                        if gate.is_measurement() {
                            "M─"
                        } else {
                            &gate.name
                        },
                    );
                }
                [q0, q1] => {
                    let (a, b) = match gate.name.as_str() {
                        "CNOT" => ("●─", "X─"),
                        "CZ" => ("●─", "●─"),
                        "SWAP" => ("×─", "×─"),
                        "CU" => ("●─", "U─"),
                        name => (name, name),
                    };
                    set(q0, a);
                    set(q1, b);
                }
                [q0, q1, q2] => {
                    let labels = match gate.name.as_str() {
                        "Toffoli" => ["●─", "●─", "X─"],
                        "Fredkin" => ["●─", "×─", "×─"],
                        name => [name, name, name],
                    };
                    set(q0, labels[0]);
                    set(q1, labels[1]);
                    set(q2, labels[2]);
                }
                _ => {}
            }
            // Draw vertical connections between the outermost targets.
            if gate.targets.len() > 1 {
                let lo = gate.targets.iter().copied().min().unwrap_or(0);
                let hi = gate.targets.iter().copied().max().unwrap_or(0);
                for (q, slot) in col.iter_mut().enumerate().take(hi).skip(lo + 1) {
                    if !gate.targets.contains(&q) {
                        *slot = "│─".to_string();
                    }
                }
            }
            columns.push(col);
        }

        // Pad every label in a column to the widest one so columns line up.
        let widths: Vec<usize> = columns
            .iter()
            .map(|col| {
                col.iter()
                    .map(|l| l.chars().count())
                    .max()
                    .unwrap_or(2)
                    .max(2)
            })
            .collect();

        // Determine label width for alignment
        let label_width = format!("q{}:", self.num_qubits - 1).len();

        for q in 0..self.num_qubits {
            write!(f, "{:>width$} ─", format!("q{q}:"), width = label_width)?;
            for (col, &w) in columns.iter().zip(&widths) {
                write!(f, "{:─<w$}─", col[q])?;
            }
            if q < self.num_qubits - 1 {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_circuit() {
        let c = Circuit::new(3);
        assert_eq!(c.num_qubits(), 3);
        assert_eq!(c.num_gates(), 0);
    }

    #[test]
    fn test_hadamard_circuit() {
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        let result = c.execute().unwrap();
        let p0 = result.probability(0).unwrap();
        let p1 = result.probability(1).unwrap();
        assert!((p0 - 0.5).abs() < 1e-10);
        assert!((p1 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_x_gate_circuit() {
        let mut c = Circuit::new(1);
        c.pauli_x(0).unwrap();
        let result = c.execute().unwrap();
        assert!((result.probability(1).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_double_x_identity() {
        let mut c = Circuit::new(1);
        c.pauli_x(0).unwrap();
        c.pauli_x(0).unwrap();
        let result = c.execute().unwrap();
        assert!((result.probability(0).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_invalid_qubit_index() {
        let mut c = Circuit::new(2);
        assert!(c.hadamard(5).is_err());
    }

    #[test]
    fn test_multi_qubit_circuit() {
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        let result = c.execute().unwrap();
        // H|0⟩⊗|0⟩ = (|0⟩+|1⟩)/√2 ⊗ |0⟩ = (|00⟩+|10⟩)/√2
        let p00 = result.probability(0).unwrap();
        let p10 = result.probability(2).unwrap();
        assert!((p00 - 0.5).abs() < 1e-10);
        assert!((p10 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_gate_count() {
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.pauli_x(1).unwrap();
        c.pauli_z(0).unwrap();
        assert_eq!(c.num_gates(), 3);
    }

    #[test]
    fn test_cnot_bell_state() {
        // H|0⟩ ⊗ |0⟩ → CNOT → |Φ+⟩ = (|00⟩ + |11⟩)/√2
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.cnot(0, 1).unwrap();
        let result = c.execute().unwrap();
        let p00 = result.probability(0).unwrap();
        let p11 = result.probability(3).unwrap();
        assert!((p00 - 0.5).abs() < 1e-10);
        assert!((p11 - 0.5).abs() < 1e-10);
        // |01⟩ and |10⟩ should be zero
        assert!(result.probability(1).unwrap().abs() < 1e-10);
        assert!(result.probability(2).unwrap().abs() < 1e-10);
    }

    #[test]
    fn test_cnot_reversed_targets() {
        // CNOT with control=1, target=0 on |10⟩ → |11⟩
        let mut c = Circuit::new(2);
        c.pauli_x(1).unwrap(); // prepare |01⟩ wait no...
        // |0⟩⊗|0⟩ → X on qubit 1 → |0⟩⊗|1⟩ = |01⟩
        // CNOT(1,0): control=1 is |1⟩, so flip target=0: |01⟩ → |11⟩
        c.cnot(1, 0).unwrap();
        let result = c.execute().unwrap();
        assert!((result.probability(3).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_cnot_non_adjacent_qubits() {
        // 3-qubit circuit: CNOT(0, 2)
        // |000⟩ → H(0) → (|0⟩+|1⟩)/√2 ⊗ |00⟩ → CNOT(0,2)
        // → (|000⟩ + |101⟩)/√2
        let mut c = Circuit::new(3);
        c.hadamard(0).unwrap();
        c.cnot(0, 2).unwrap();
        let result = c.execute().unwrap();
        let p000 = result.probability(0).unwrap(); // |000⟩ = index 0
        let p101 = result.probability(5).unwrap(); // |101⟩ = index 5
        assert!((p000 - 0.5).abs() < 1e-10);
        assert!((p101 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_swap_circuit() {
        // |01⟩ → SWAP → |10⟩
        let mut c = Circuit::new(2);
        c.pauli_x(1).unwrap(); // |00⟩ → |01⟩
        c.swap(0, 1).unwrap();
        let result = c.execute().unwrap();
        assert!((result.probability(2).unwrap() - 1.0).abs() < 1e-10); // |10⟩
    }

    #[test]
    fn test_cz_circuit() {
        // CZ only applies phase to |11⟩
        // Start with |11⟩, apply CZ, check phase
        let mut c = Circuit::new(2);
        c.pauli_x(0).unwrap();
        c.pauli_x(1).unwrap();
        c.cz(0, 1).unwrap();
        let result = c.execute().unwrap();
        // |11⟩ → −|11⟩, still prob 1 at index 3
        assert!((result.probability(3).unwrap() - 1.0).abs() < 1e-10);
        // Verify it's actually −|11⟩
        let (re, im) = result.amplitude(3).unwrap();
        assert!((re - (-1.0)).abs() < 1e-10);
        assert!(im.abs() < 1e-10);
    }

    #[test]
    fn test_two_qubit_gate_same_target_rejected() {
        let mut c = Circuit::new(2);
        assert!(c.cnot(0, 0).is_err());
    }

    #[test]
    fn test_two_qubit_gate_oob_rejected() {
        let mut c = Circuit::new(2);
        assert!(c.cnot(0, 5).is_err());
    }

    #[test]
    fn test_toffoli_circuit() {
        // |110⟩ → Toffoli → |111⟩
        let mut c = Circuit::new(3);
        c.pauli_x(0).unwrap();
        c.pauli_x(1).unwrap();
        c.toffoli(0, 1, 2).unwrap();
        let result = c.execute().unwrap();
        assert!((result.probability(7).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_toffoli_no_flip_circuit() {
        // |100⟩ → Toffoli → |100⟩ (only one control is set)
        let mut c = Circuit::new(3);
        c.pauli_x(0).unwrap();
        c.toffoli(0, 1, 2).unwrap();
        let result = c.execute().unwrap();
        assert!((result.probability(4).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_fredkin_circuit() {
        // |101⟩ → Fredkin(0,1,2) → |110⟩
        let mut c = Circuit::new(3);
        c.pauli_x(0).unwrap();
        c.pauli_x(2).unwrap();
        c.fredkin(0, 1, 2).unwrap();
        let result = c.execute().unwrap();
        assert!((result.probability(6).unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_controlled_u_circuit() {
        // Controlled-H on |10⟩ → H applied to qubit 1
        let mut c = Circuit::new(2);
        c.pauli_x(0).unwrap(); // |10⟩
        c.controlled_u(0, 1, &Operator::hadamard()).unwrap();
        let result = c.execute().unwrap();
        // Control=1, so H applied: |10⟩ → |1⟩(H|0⟩) = |1⟩(|+⟩) = (|10⟩+|11⟩)/√2
        let p10 = result.probability(2).unwrap();
        let p11 = result.probability(3).unwrap();
        assert!((p10 - 0.5).abs() < 1e-10);
        assert!((p11 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_three_qubit_gate_validation() {
        let mut c = Circuit::new(3);
        // Same targets
        assert!(c.toffoli(0, 0, 1).is_err());
        // OOB
        assert!(c.toffoli(0, 1, 5).is_err());
    }

    #[test]
    fn test_display_bell_circuit() {
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.cnot(0, 1).unwrap();
        c.measure(0).unwrap();
        c.measure(1).unwrap();
        let diagram = format!("{c}");
        assert!(diagram.contains("H─"));
        assert!(diagram.contains("●─"));
        assert!(diagram.contains("X─"));
        assert!(diagram.contains("M─"));
    }

    #[test]
    fn test_display_toffoli_circuit() {
        let mut c = Circuit::new(3);
        c.hadamard(0).unwrap();
        c.toffoli(0, 1, 2).unwrap();
        let diagram = format!("{c}");
        assert!(diagram.contains("●─"));
        assert!(diagram.contains("X─"));
    }

    #[test]
    fn test_circuit_measurement() {
        // Bell state, measure both qubits
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.cnot(0, 1).unwrap();
        c.measure(0).unwrap();
        c.measure(1).unwrap();
        // r=0.3 → qubit 0 measures 0 → qubit 1 should also be 0
        let (_state, results) = c.execute_with_measurement(&[0.3, 0.5]).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].1, results[1].1); // correlated
    }

    #[test]
    fn test_circuit_measurement_insufficient_random() {
        let mut c = Circuit::new(1);
        c.measure(0).unwrap();
        c.measure(0).unwrap();
        // Only one random value for two measurements
        assert!(c.execute_with_measurement(&[0.5]).is_err());
    }

    #[test]
    fn test_deutsch_jozsa_constant() {
        // Constant oracle: f(x) = 0 for all x (do nothing)
        let c = Circuit::deutsch_jozsa(2, |_circuit, _inputs, _output| {
            // f(x) = 0: no gates
        });
        let rs = vec![0.5; 2]; // random values for 2 measurements
        let (_state, results) = c.execute_with_measurement(&rs).unwrap();
        // All inputs should measure 0 (constant)
        for &(_, bit) in &results {
            assert_eq!(bit, 0);
        }
    }

    #[test]
    fn test_deutsch_jozsa_balanced() {
        // Balanced oracle: f(x) = x₀ (parity of first bit)
        // Implement as CNOT(input[0], output)
        let c = Circuit::deutsch_jozsa(2, |circuit, inputs, output| {
            circuit.cnot(inputs[0], output).unwrap();
        });
        let rs = vec![0.5; 2];
        let (_state, results) = c.execute_with_measurement(&rs).unwrap();
        // At least one input should measure 1 (balanced)
        let any_one = results.iter().any(|&(_, bit)| bit == 1);
        assert!(any_one);
    }

    #[test]
    fn test_qft_1qubit() {
        // QFT on 1 qubit = Hadamard
        let c = Circuit::qft(1);
        let result = c.execute().unwrap();
        // QFT|0⟩ = H|0⟩ = |+⟩
        assert!((result.probability(0).unwrap() - 0.5).abs() < 1e-10);
        assert!((result.probability(1).unwrap() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_qft_inverse_qft_identity() {
        // QFT followed by inverse QFT should give identity
        let qft = Circuit::qft(2);
        let state = qft.execute().unwrap();
        let iqft = Circuit::inverse_qft(2);
        let result = iqft.execute_on(state).unwrap();
        // Should be back to |00⟩
        assert!((result.probability(0).unwrap() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_vqe_ansatz_structure() {
        let params = vec![0.1; 4]; // 2 qubits × 2 × 1 layer
        let c = Circuit::vqe_ansatz(2, 1, &params).unwrap();
        assert_eq!(c.num_qubits(), 2);
        // 2 Ry + 2 Rz + 1 CNOT = 5 gates
        assert_eq!(c.num_gates(), 5);
    }

    #[test]
    fn test_vqe_ansatz_param_count() {
        // Wrong param count
        assert!(Circuit::vqe_ansatz(2, 1, &[0.1; 3]).is_err());
    }

    #[test]
    fn test_rotation_gates() {
        // Rx(π) should flip |0⟩ to |1⟩ (up to global phase)
        let rx_pi = Operator::rx(std::f64::consts::PI);
        let state = StateVector::zero(1);
        let result = rx_pi.apply(&state).unwrap();
        assert!((result.probability(1).unwrap() - 1.0).abs() < 1e-10);

        // Ry(π) should flip |0⟩ to |1⟩
        let ry_pi = Operator::ry(std::f64::consts::PI);
        let result = ry_pi.apply(&state).unwrap();
        assert!((result.probability(1).unwrap() - 1.0).abs() < 1e-10);

        // Rz(π)|+⟩ should give |−⟩
        let rz_pi = Operator::rz(std::f64::consts::PI);
        let plus = StateVector::plus();
        let result = rz_pi.apply(&plus).unwrap();
        // |−⟩ = (|0⟩ − |1⟩)/√2, probs still 0.5/0.5
        assert!((result.probability(0).unwrap() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_optimize_fuses_adjacent_single_qubit() {
        // H then Z on same qubit should fuse to 1 gate
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        c.pauli_z(0).unwrap();
        c.pauli_x(0).unwrap();
        assert_eq!(c.num_gates(), 3);

        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 1);

        // Results should match
        let orig = c.execute().unwrap();
        let optimized = opt.execute().unwrap();
        for i in 0..2 {
            let (a_re, a_im) = orig.amplitude(i).unwrap();
            let (b_re, b_im) = optimized.amplitude(i).unwrap();
            assert!((a_re - b_re).abs() < 1e-10);
            assert!((a_im - b_im).abs() < 1e-10);
        }
    }

    #[test]
    fn test_optimize_preserves_different_targets() {
        // H on q0, then X on q1 should NOT fuse
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.pauli_x(1).unwrap();
        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 2);
    }

    #[test]
    fn test_optimize_preserves_two_qubit_gates() {
        // H, CNOT, H should not fuse across the CNOT
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.cnot(0, 1).unwrap();
        c.hadamard(0).unwrap();
        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 3); // H, CNOT, H — no fusion possible

        let orig = c.execute().unwrap();
        let optimized = opt.execute().unwrap();
        for i in 0..4 {
            let (a_re, a_im) = orig.amplitude(i).unwrap();
            let (b_re, b_im) = optimized.amplitude(i).unwrap();
            assert!((a_re - b_re).abs() < 1e-10);
            assert!((a_im - b_im).abs() < 1e-10);
        }
    }

    #[test]
    fn test_optimize_preserves_measurements() {
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        c.measure(0).unwrap();
        c.pauli_x(0).unwrap();
        let opt = c.optimize();
        // H, M, X — measurement breaks the chain, no fusion
        assert_eq!(opt.num_gates(), 3);
    }

    #[test]
    fn test_optimize_cancels_inverse_pairs() {
        // H·H = I, should be cancelled
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        c.hadamard(0).unwrap();
        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 0);
    }

    #[test]
    fn test_optimize_cancels_cnot_pair() {
        let mut c = Circuit::new(2);
        c.cnot(0, 1).unwrap();
        c.cnot(0, 1).unwrap();
        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 0);
    }

    #[test]
    fn test_optimize_cancels_and_fuses_mixed() {
        // H, X, X, Z → H, I, Z → H, Z → fused single gate
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        c.pauli_x(0).unwrap();
        c.pauli_x(0).unwrap();
        c.pauli_z(0).unwrap();
        let opt = c.optimize();
        // XX cancels → H, Z → fused to 1 gate
        assert_eq!(opt.num_gates(), 1);
    }

    #[test]
    fn test_measure_in_x_basis() {
        // |+⟩ measured in X basis should always give 0
        let plus = StateVector::plus();
        let h = Operator::hadamard();
        let (bit, _) = plus.measure_in_basis(0, &h, 0.5).unwrap();
        assert_eq!(bit, 0);
    }

    #[test]
    fn test_measure_in_x_basis_minus() {
        // |−⟩ measured in X basis should always give 1
        let minus = StateVector::minus();
        let h = Operator::hadamard();
        let (bit, _) = minus.measure_in_basis(0, &h, 0.5).unwrap();
        assert_eq!(bit, 1);
    }

    #[test]
    fn test_qasm_bell_circuit() {
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.cnot(0, 1).unwrap();
        c.measure(0).unwrap();
        c.measure(1).unwrap();
        let qasm = c.to_qasm();
        assert!(qasm.contains("OPENQASM 2.0;"));
        assert!(qasm.contains("include \"qelib1.inc\";"));
        assert!(qasm.contains("qreg q[2];"));
        assert!(qasm.contains("creg c[2];"));
        assert!(qasm.contains("h q[0];"));
        assert!(qasm.contains("cx q[0], q[1];"));
        assert!(qasm.contains("measure q[0] -> c[0];"));
        assert!(qasm.contains("measure q[1] -> c[1];"));
    }

    #[test]
    fn test_qasm_rotation_gates() {
        let mut c = Circuit::new(1);
        c.rx(0, std::f64::consts::PI).unwrap();
        c.ry(0, std::f64::consts::FRAC_PI_2).unwrap();
        let qasm = c.to_qasm();
        assert!(qasm.contains("rx("));
        assert!(qasm.contains("ry("));
    }

    #[test]
    fn test_qasm_toffoli() {
        let mut c = Circuit::new(3);
        c.toffoli(0, 1, 2).unwrap();
        let qasm = c.to_qasm();
        assert!(qasm.contains("ccx q[0], q[1], q[2];"));
    }

    #[test]
    fn test_qasm_no_measurements() {
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        let qasm = c.to_qasm();
        assert!(!qasm.contains("creg"));
        assert!(!qasm.contains("measure"));
    }

    #[test]
    fn test_qasm_fused_gate_exports_u3() {
        // H then T fuses to T·H, which is not a single-axis rotation.
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        c.phase_t(0).unwrap();
        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 1);
        let qasm = opt.to_qasm();
        assert!(!qasm.contains("unsupported"), "{qasm}");
        let [theta, phi, lambda] = angles(&qasm, "u3(", 0);
        // u3(θ,φ,λ) = Rz(φ)Ry(θ)Rz(λ) up to global phase; must equal T·H.
        let expected = Operator::phase_t().multiply(&Operator::hadamard()).unwrap();
        assert!(equal_up_to_phase(
            &Operator::from_zyz(0.0, phi, theta, lambda),
            &expected
        ));

        // H then Z fuses to Z·H = Ry(−π/2) exactly.
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        c.pauli_z(0).unwrap();
        let qasm = c.optimize().to_qasm();
        let [angle] = angles(&qasm, "ry(", 0);
        assert!(
            (angle + std::f64::consts::FRAC_PI_2).abs() < 1e-12,
            "{qasm}"
        );
    }

    /// Parse the comma-separated angles after `prefix` on the `nth` matching line.
    fn angles<const K: usize>(qasm: &str, prefix: &str, nth: usize) -> [f64; K] {
        let line = qasm
            .lines()
            .filter(|l| l.starts_with(prefix))
            .nth(nth)
            .unwrap_or_else(|| panic!("no '{prefix}' line in:\n{qasm}"));
        let inner = &line[prefix.len()..line.find(')').unwrap()];
        let v: Vec<f64> = inner
            .split(',')
            .map(|x| x.trim().parse().unwrap())
            .collect();
        std::array::from_fn(|i| v[i])
    }

    /// |Tr(A†B)| = dim ⇔ A = e^{iφ}B for unitaries.
    fn equal_up_to_phase(a: &Operator, b: &Operator) -> bool {
        let (mut re, mut im) = (0.0, 0.0);
        for (x, y) in a.elements().iter().zip(b.elements()) {
            re += x.0 * y.0 + x.1 * y.1;
            im += x.0 * y.1 - x.1 * y.0;
        }
        (re.hypot(im) - a.dim() as f64).abs() < 1e-10
    }

    #[test]
    fn test_qasm_rotation_angles_keep_their_sign() {
        let mut c = Circuit::new(1);
        c.rx(0, -0.5).unwrap();
        c.ry(0, -1.2).unwrap();
        c.rz(0, -2.0).unwrap();
        c.rx(0, 3.5).unwrap();
        let qasm = c.to_qasm();
        assert!(
            (angles::<1>(&qasm, "rx(", 0)[0] + 0.5).abs() < 1e-12,
            "{qasm}"
        );
        assert!(
            (angles::<1>(&qasm, "ry(", 0)[0] + 1.2).abs() < 1e-12,
            "{qasm}"
        );
        assert!(
            (angles::<1>(&qasm, "rz(", 0)[0] + 2.0).abs() < 1e-12,
            "{qasm}"
        );
        assert!(
            (angles::<1>(&qasm, "rx(", 1)[0] - 3.5).abs() < 1e-12,
            "{qasm}"
        );
    }

    #[test]
    fn test_qasm_uses_matrix_not_name() {
        let mut c = Circuit::new(2);
        c.add_gate("H", 0, Operator::pauli_x()).unwrap(); // mislabeled
        c.add_gate("MyS", 1, Operator::phase_s().dagger()).unwrap();
        let qasm = c.to_qasm();
        assert!(qasm.contains("x q[0];"), "{qasm}");
        assert!(!qasm.contains("h q[0];"), "{qasm}");
        assert!(qasm.contains("sdg q[1];"), "{qasm}");
    }

    #[test]
    fn test_qasm_controlled_gates() {
        let mut c = Circuit::new(2);
        c.controlled_u(0, 1, &Operator::pauli_x()).unwrap();
        let qasm = c.to_qasm();
        assert!(
            qasm.contains("cx q[0], q[1];"),
            "CU(X) must be a CNOT:\n{qasm}"
        );

        // Control on the second target: CNOT with control q1, target q0.
        let rev = Operator::swap()
            .multiply(&Operator::cnot())
            .unwrap()
            .multiply(&Operator::swap())
            .unwrap();
        let mut c = Circuit::new(2);
        c.add_two_qubit_gate("RevCNOT", [0, 1], rev).unwrap();
        assert!(c.to_qasm().contains("cx q[1], q[0];"));

        // General controlled-U keeps U's global phase via u1 on the control.
        let u = Operator::from_zyz(0.4, 0.3, 1.1, -0.7);
        let mut c = Circuit::new(2);
        c.controlled_u(0, 1, &u).unwrap();
        let qasm = c.to_qasm();
        let [theta, phi, lambda] = angles(&qasm, "cu3(", 0);
        let [psi] = angles(&qasm, "u1(", 0);
        // Rebuild I ⊕ e^{iψ}·U3(θ,φ,λ), with U3 = e^{i(φ+λ)/2} Rz(φ)Ry(θ)Rz(λ).
        let rebuilt = Operator::from_zyz(psi + (phi + lambda) / 2.0, phi, theta, lambda);
        for (x, y) in rebuilt.elements().iter().zip(u.elements()) {
            assert!(
                (x.0 - y.0).abs() < 1e-10 && (x.1 - y.1).abs() < 1e-10,
                "{qasm}"
            );
        }
    }

    #[test]
    fn test_qasm_unsupported_and_deserialized() {
        // √SWAP has no qelib1 equivalent without synthesis.
        let half = (0.5, 0.5);
        let half_c = (0.5, -0.5);
        let sqrt_swap = Operator::new(
            4,
            vec![
                (1.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                half,
                half_c,
                (0.0, 0.0),
                (0.0, 0.0),
                half_c,
                half,
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (1.0, 0.0),
            ],
        )
        .unwrap();
        let mut c = Circuit::new(2);
        c.add_two_qubit_gate("SQSWAP", [0, 1], sqrt_swap).unwrap();
        assert!(c.to_qasm().contains("// unsupported: SQSWAP q[0], q[1]"));

        // Deserialized circuits keep fixed gates; rotation angles are lost.
        let mut c = Circuit::new(2);
        c.hadamard(0).unwrap();
        c.cnot(0, 1).unwrap();
        c.rx(1, 0.3).unwrap();
        c.measure(1).unwrap();
        let back: Circuit = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        let qasm = back.to_qasm();
        assert!(qasm.contains("h q[0];"), "{qasm}");
        assert!(qasm.contains("cx q[0], q[1];"), "{qasm}");
        assert!(qasm.contains("// unsupported: Rx q[1]"), "{qasm}");
        assert!(qasm.contains("measure q[1] -> c[0];"), "{qasm}");
    }

    #[test]
    fn test_circuit_deserialize_validates_targets() {
        let bad = r#"{"num_qubits":2,"gates":[{"name":"H","targets":[5]}]}"#;
        assert!(serde_json::from_str::<Circuit>(bad).is_err());
        let bad = r#"{"num_qubits":2,"gates":[{"name":"M","targets":[0,1]}]}"#;
        assert!(serde_json::from_str::<Circuit>(bad).is_err());
        let bad = r#"{"num_qubits":2,"gates":[{"name":"CNOT","targets":[1,1]}]}"#;
        assert!(serde_json::from_str::<Circuit>(bad).is_err());
        let bad = r#"{"num_qubits":2,"gates":[{"name":"X","targets":[]}]}"#;
        assert!(serde_json::from_str::<Circuit>(bad).is_err());
        let ok = r#"{"num_qubits":2,"gates":[{"name":"M","targets":[1]}]}"#;
        let c: Circuit = serde_json::from_str(ok).unwrap();
        assert_eq!(c.num_gates(), 1);
        // A deserialized circuit with a gate cannot be executed.
        let c: Circuit =
            serde_json::from_str(r#"{"num_qubits":1,"gates":[{"name":"H","targets":[0]}]}"#)
                .unwrap();
        assert!(c.execute().is_err());
    }

    /// Multi-controlled Z on 4 data qubits using ancilla qubit 4.
    fn mcz4(c: &mut Circuit, q: &[usize]) {
        c.hadamard(q[3]).unwrap();
        c.toffoli(q[0], q[1], 4).unwrap();
        c.toffoli(q[2], 4, q[3]).unwrap();
        c.toffoli(q[0], q[1], 4).unwrap();
        c.hadamard(q[3]).unwrap();
    }

    #[test]
    fn test_grover_4_qubits_finds_marked_state() {
        // Mark |1011⟩: X on the 0 bits, multi-controlled Z, X back.
        let marked = [1usize, 0, 1, 1];
        let c = Circuit::grover(4, 3, |c, q| {
            for (i, &b) in marked.iter().enumerate() {
                if b == 0 {
                    c.pauli_x(q[i]).unwrap();
                }
            }
            mcz4(c, q);
            for (i, &b) in marked.iter().enumerate() {
                if b == 0 {
                    c.pauli_x(q[i]).unwrap();
                }
            }
        });
        assert_eq!(c.num_qubits(), 5); // 4 data + 1 ancilla
        let state = c.execute().unwrap();
        // |1011⟩ data, ancilla |0⟩ → index 0b10110
        let p = state.probability(0b10110).unwrap();
        assert!(p > 0.95, "P(marked) = {p}");
    }

    #[test]
    fn test_grover_ancillas_return_to_zero() {
        for n in 4..=6 {
            let c = Circuit::grover(n, 1, |c, q| c.pauli_z(q[0]).unwrap());
            assert_eq!(c.num_qubits(), n + n - 3);
            let state = c.execute().unwrap();
            let ancilla_mask = (1usize << (n - 3)) - 1; // ancillas are the low bits
            let clean: f64 = state
                .probabilities()
                .iter()
                .enumerate()
                .filter(|(i, _)| i & ancilla_mask == 0)
                .map(|(_, p)| p)
                .sum();
            assert!(
                (clean - 1.0).abs() < 1e-10,
                "n={n}: ancilla population {clean}"
            );
        }
    }

    #[test]
    fn test_grover_zero_qubits_is_empty() {
        let c = Circuit::grover(0, 3, |_, _| panic!("oracle must not be called"));
        assert_eq!(c.num_qubits(), 0);
        assert_eq!(c.num_gates(), 0);
    }

    #[test]
    fn test_execute_rejects_invalid_qubit_counts() {
        assert!(Circuit::new(0).execute().is_err());
        assert!(Circuit::new(29).execute().is_err());
        assert!(Circuit::new(0).execute_with_measurement(&[]).is_err());
    }

    #[test]
    fn test_add_gate_validation() {
        let mut c = Circuit::new(2);
        assert!(c.add_gate("M", 0, Operator::pauli_x()).is_err());
        assert!(c.add_gate("U", 0, Operator::cnot()).is_err());
        assert!(
            c.add_two_qubit_gate("U", [0, 1], Operator::hadamard())
                .is_err()
        );
        assert!(c.add_two_qubit_gate("M", [0, 1], Operator::cnot()).is_err());
        assert_eq!(c.num_gates(), 0);
    }

    #[test]
    fn test_qft_is_the_dft() {
        let n = 3;
        let dim = 1usize << n;
        for j in 0..dim {
            let mut amps = vec![(0.0, 0.0); dim];
            amps[j] = (1.0, 0.0);
            let out = Circuit::qft(n)
                .execute_on(StateVector::new(amps).unwrap())
                .unwrap();
            for k in 0..dim {
                let angle = 2.0 * std::f64::consts::PI * (j * k) as f64 / dim as f64;
                let s = 1.0 / (dim as f64).sqrt();
                let (re, im) = out.amplitude(k).unwrap();
                assert!(
                    (re - s * angle.cos()).abs() < 1e-12 && (im - s * angle.sin()).abs() < 1e-12,
                    "j={j} k={k}"
                );
            }
        }
    }

    #[test]
    fn test_optimize_checks_operators_not_names() {
        // Two "H"-named gates that are really Rx(0.3): must fuse, not cancel.
        let mut c = Circuit::new(1);
        c.add_gate("H", 0, Operator::rx(0.3)).unwrap();
        c.add_gate("H", 0, Operator::rx(0.3)).unwrap();
        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 1);
        let a = c.execute().unwrap();
        let b = opt.execute().unwrap();
        for (x, y) in a.amplitudes().iter().zip(b.amplitudes()) {
            assert!((x.0 - y.0).abs() < 1e-12 && (x.1 - y.1).abs() < 1e-12);
        }

        // Inverse pairs cancel whatever their names.
        let mut c = Circuit::new(2);
        c.phase_s(0).unwrap();
        c.add_gate("Sdg", 0, Operator::phase_s().dagger()).unwrap();
        c.add_two_qubit_gate("CP", [0, 1], Operator::controlled_phase(0.7))
            .unwrap();
        c.add_two_qubit_gate("CP", [0, 1], Operator::controlled_phase(-0.7))
            .unwrap();
        assert_eq!(c.optimize().num_gates(), 0);

        // Same name, different 2-qubit operators: kept.
        let mut c = Circuit::new(2);
        c.add_two_qubit_gate("CNOT", [0, 1], Operator::cz())
            .unwrap();
        c.cnot(0, 1).unwrap();
        assert_eq!(c.optimize().num_gates(), 2);
    }

    #[test]
    fn test_optimize_long_runs() {
        let mut c = Circuit::new(1);
        for i in 0..5000 {
            c.rz(0, 0.001 * i as f64).unwrap();
        }
        let opt = c.optimize();
        assert_eq!(opt.num_gates(), 1);
        let a = c.execute().unwrap();
        let b = opt.execute().unwrap();
        let (re, im) = a.inner_product(&b).unwrap();
        assert!((re.hypot(im) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_display_aligns_columns() {
        let mut c = Circuit::new(3);
        c.rx(0, 0.1).unwrap();
        c.hadamard(1).unwrap();
        c.pauli_x(1).unwrap();
        let c = c.optimize(); // q1 label becomes "H+X"
        c.to_string();
        let mut c2 = c.clone();
        c2.toffoli(0, 1, 2).unwrap();
        c2.add_three_qubit_gate("CCZ3", [2, 0, 1], Operator::toffoli())
            .unwrap();
        for circuit in [&c, &c2] {
            let text = circuit.to_string();
            let widths: Vec<usize> = text.lines().map(|l| l.chars().count()).collect();
            assert!(widths.windows(2).all(|w| w[0] == w[1]), "{text}");
        }
    }

    #[test]
    fn test_measurement_marker_skipped_by_execute() {
        let mut c = Circuit::new(1);
        c.hadamard(0).unwrap();
        c.measure(0).unwrap();
        let s = c.execute().unwrap();
        assert!((s.probability(0).unwrap() - 0.5).abs() < 1e-12);
        let (s, m) = c.execute_with_measurement(&[0.9]).unwrap();
        assert_eq!(m, vec![(0, 1)]);
        assert!((s.probability(1).unwrap() - 1.0).abs() < 1e-12);
    }
}
