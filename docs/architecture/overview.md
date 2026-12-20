# Kana — Architecture Overview

## Modules

No file in `src/` includes another: the order is `[lib] modules` in `cyrius.cyml`, and each stands on those above it.

```
constants     tolerances and limits
mathx         the correctly rounded functions, through ganita, and Rust's float rules
owned         KanaBuf: owned, growable memory, and regions that are given back at once
error         KanaError: a code, and the text
logging       KANA_LOG, spans and events            (compiled with -D KANA_LOGGING)
json          the parts every codec is made of
linalg        products, the complex Jacobi eigen-solver, singular values, the determinant
kernels       a gate on the amplitudes of a register
state         KanaStateVector: products, measurement, the Bloch sphere
operator      KanaOperator: gates, algebra, ZYZ and KAK; KanaSparseOperator
entanglement  KanaDensityMatrix: measures, distances, tomography; KanaNoiseChannel
dynamics      KanaHamiltonian: Schrödinger's and Lindblad's equations
circuit       KanaCircuit: gates, algorithms, the optimizer, running, OpenQASM, diagrams
safe          KanaQuantumBuilder: circuits through handles that are used once
--------------------------------------------------------------------------------------
parallel      gates and samples on threads          (dist/kana-parallel.cyr, with `thread`)
ai            registration with daimon              (dist/kana-ai.cyr, with `sandhi`)
bridge        kana's types as hisab's, and back;    (dist/kana-bridge.cyr, after hisab's dist/hisab.cyr)
              hisab's algebra on operators
```

The bridge stands on hisab, which kana's own tree has for its tests alone ([ADR 0008](../adr/0008-hisab-bridge.md)). What a bridge `to`
function gives is hisab's, in the caller's `hisab_alloc_scope`; its four operations put hisab's working memory in a region of kana's, freed
before they return, unless the caller has set a scope.

## Rules that every function keeps

- **A fallible function returns a code**, `KANA_ERR_NONE` when it succeeded. Its last argument, which may be left out, is a `*KanaError`
  for the values and the text.
- **An `out` record is initialised before** (`kana_state_init` and the like), because a local record starts with whatever the stack held.
  On success what it held is freed and replaced; on failure it is as it was. So it may be one of the operands.
- **A record owns its memory**, and gives it back to the allocator it came from: the freelist, or one that its `_init` was given.
- **No function aborts.** A refused allocation is `KANA_ERR_OUT_OF_MEMORY`.

## Data

A complex number is two f64s, the real part first; a vector or a matrix, row by row, is an array of them. Qubit 0 is the most significant
bit of a basis index: of two qubits, index 1 is |01⟩.

## How a gate is applied

Group g of an n-qubit register is the 2^k amplitudes whose index is g with the k targets' bits put in. `_kana_plan` looks at the gate's
matrix once:

- a gate on one qubit, and every controlled gate, SWAP, Toffoli and Fredkin, changes at most **two** amplitudes of a group: a 2 × 2 matrix
  on that pair. Neighbouring groups are neighbours in memory, so a run of them is two lanes walked together. There is a loop for any
  matrix, for a real one, for a diagonal one and for the exchange;
- any other gate is kept as its rows that are not the identity's, and their entries that are not 0.

Up to five qubits the search is left out. `parallel` gives each thread a range of groups: no two have an amplitude in common, so the
result is the same to the last bit.

## Threads

Without `KANA_LOGGING` the core has no state of its own: threads may use it freely on records of their own, and read one record
together. Two must not use one record while either writes it. sakshi's spans are one stack for the process, so a program that defines
`KANA_LOGGING` calls kana from one thread at a time. Set `kana_parallel_set_threads` before starting threads. hisab's allocation scope is
one for the process too: while a bridge operation runs, no other thread calls hisab.

## Boundaries

| Domain | Whose | Not kana's |
|---|---|---|
| General linear algebra | hisab, ganita | kana has the few kernels its functions stand on |
| Scheduling of simulations | joshua | kana gives the primitives |
| Quantum chemistry | a library to come | kana is general quantum mechanics |
