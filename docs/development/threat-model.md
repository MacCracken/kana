# Kana — Threat Model

## Trust Boundaries

Kana is a library: its inputs come from the program that calls it. Only `ai`, a bundle of its own, is on the network.

## What is checked

- **States, operators, density matrices, channels**: shape, size (with no overflow), and that every number is finite; a state's norm, and a
  channel's Σ E†E = I. `kana_density_validate` adds Hermiticity, the trace and the eigenvalues' signs.
- **JSON** goes through the same checks. `tests/json.fcyr` reads 40,000 damaged documents of the seven types under the poison mode: none
  may write outside a block, leave one behind, or change its output when it is refused.
- **Counts, indices and dimensions** are signed, so each is checked for being negative.
- **Circuits**: targets in range and distinct, the operator's dimension, the reserved name `M`; 1 to 28 qubits to run.
- **Randomness** comes from the caller and must be in [0, 1). An outcome with no probability is never found.
- **Gates' names**, which a JSON document gives: in OpenQASM only in a comment, and there, in a diagram and in the text of an error, their control
  characters are `?`. A document could otherwise add statements, or speak to a terminal, which 1.1.1 allowed.

## Memory

Cyrius does not check memory as Rust does. What stands in its place: every suite runs with the freelist's poison mode and with subscripts
checked (`--bounds`), each ends by counting live blocks, and allocations are made to fail one by one. A caller can still go wrong where
1.1.1's could not: a record that was not initialised, two threads on one record, or an address with fewer numbers behind it than was said.

## The hisab bridge

- A hisab value given to the bridge is a handle, trusted as hisab trusts its own: 0, what hisab gives for a refusal, is refused; any other
  is read, a ComplexMatrix at hisab's documented layout. Its entries go through the same checks as any operator's or density matrix's.
- Matrices past hisab's cap, 65,536 entries, are refused before hisab is called, and so is an exponential of a norm past 2^52. The most a
  bridge call takes is an exponential of 8 qubits: three matrices of 1 MiB for each of its 20 terms and one for each squaring, which the
  region keeps until it returns. With 8 squarings that asked for 74.4 MB and held 133 MB of the freelist; 52, the most the guard leaves, ask some 118 MB.
- What hisab allocates for one of the four operations is freed before it returns, unless the caller has set a scope. hisab's scope is the
  process's: another thread's hisab call during a bridge operation would take memory that is then freed.

## Denial of service

- A state takes 16 · 2^n bytes, 4 GiB at most; `kana_state_memory_bytes` says beforehand.
- The Jacobi iterations end after 64 sweeps. e^(−iHt) takes one decomposition, or 30 terms and 61 squarings; ‖Ht‖₁ past 2^60 is refused.
- `evolve_density` takes as many steps as it is told, and a circuit as many gates as it has.
- A document of 50 bytes can name 10^18 qubits. No such circuit can run, and a diagram past 2^28 characters is refused before it is begun.
- No recursion, but for bayan's on nested JSON, which it limits.

## The daimon client

- The key is in the request's header alone: never in a message, an event, or the text of a config.
- A control character in the key or the endpoint is refused before a connection is made.
- One request, 30 s at most, no redirect followed. The answer's status and its `id` are checked.
- Use an `https` endpoint with a key.
