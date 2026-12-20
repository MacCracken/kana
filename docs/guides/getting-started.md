# Getting started with kana

## Use it

A program vendors the bundle, `dist/kana.cyr`, as `cyrius deps` does with any library, and lists the stdlib leaves that
`dist/kana.deps` names. Then:

```cyrius
include "dist/kana.cyr"

fn main(): i64 {
    alloc_init();
    var err: KanaError;
    var c: KanaCircuit;
    var s: KanaStateVector;
    kana_error_init(&err);
    kana_circuit_init(&c, 2);
    kana_state_init(&s);
    kana_circuit_hadamard(&c, 0, &err);
    kana_circuit_cnot(&c, 0, 1, &err);
    kana_circuit_execute(&s, &c, &err);              # (|00⟩ + |11⟩)/√2
    var there, p = kana_state_probability(&s, 3);    # 0.5
    kana_state_drop(&s);
    kana_circuit_drop(&c);
    return 0;
}
```

Every record is initialised before it is used and dropped after. [`docs/examples/`](../examples/) has five whole programs, which the
gate builds and runs on three targets:

| Example | Shows |
|---|---|
| `bell.cyr` | a circuit, its diagram, entanglement, measurement, OpenQASM |
| `algorithms.cyr` | Deutsch–Jozsa, the Fourier transform, Grover, an ansatz; oracles |
| `noise.cyr` | channels, purity, entropy, fidelities |
| `evolution.cyr` | Schrödinger's and Lindblad's equations |
| `builder.cyr` | qubit handles, and a copy that is refused |

Coming from the Rust crate: [migration to 2.0](migration-2.0.md).

## Options

| Define | Gives | Needs |
|---|---|---|
| `KANA_LOGGING` | events, spans, and `kana_log_init`, which reads `KANA_LOG` | `sakshi` |
| `KANA_PARALLEL` | threads for gates on 17 qubits or more | `thread`, and `dist/kana-parallel.cyr` after the core |

`dist/kana-ai.cyr`, also after the core, registers kana with daimon. It needs `sandhi` and the leaves that asks for.

## Work on it

```sh
cyrius deps                                           # vendors lib/
python3 -I -B scripts/oracle/gen.py --corpus .        # writes the truth gate's corpus, once: some three minutes
cyrius test                                           # tests/*.tcyr
bash scripts/gates.sh                                 # everything, on three targets: what CI runs
bash scripts/bench-history.sh                         # on a quiet machine
```
