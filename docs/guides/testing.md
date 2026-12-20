# Kana — Testing Guide

```sh
cyrius test                                    # every suite; `cyrius test tests/state.tcyr` is one
cyrius test --bounds                           # every subscript checked
cyrius test --aarch64                          # under qemu
WINEDEBUG=-all cyrius test --win               # under wine: never two at once
cyrius fuzz --poison=ab --bounds               # damaged JSON for every type
bash scripts/gates.sh                          # all of these and the rest
```

Read the summary lines and not the exit status alone: wine can lose a program's output and still give 0. The gate counts them.

## What there is

| File | Holds the library to |
|---|---|
| `tests/truth.tcyr` | the exact value of every numeric function ([ADR 0005](../adr/0005-truth-gate.md)), and the same bits on every target |
| `tests/linalg.tcyr`, `kernels.tcyr` | A v = λ v, V†V = I; every order of targets against explicit index arithmetic |
| `tests/state.tcyr`, `operator.tcyr`, `entanglement.tcyr`, `dynamics.tcyr`, `circuit.tcyr` | closed forms, known gates and states, what each function refuses and says |
| `tests/safe.tcyr` | no handle is good twice |
| `tests/json.tcyr` | serde_json's bytes, and what it refuses |
| `tests/foundation.tcyr`, `logging.tcyr` | memory, the errors' text, events and spans |
| `tests/parallel.tcyr` | several threads give one thread's bits |
| `tests/ai.tcyr` | the request on the wire, against a daimon on the loopback |
| `tests/bridge.tcyr` | hisab's types there and back to the bit, hisab's layout and cap, and where hisab's memory goes |
| `tests/integration.tcyr` | the modules together |

Most suites end by asserting that no block is left over and none was overrun, and make allocations fail one by one.

hisab, the bridge's, is a dependency of the test scope: `cyrius deps` vendors it to `lib/hisab.cyr`, and every suite has it in front.

## Writing one

- An expected value comes from a closed form, a definition or an independent computation in the test. It is never what a run printed.
- A tolerance is what the arithmetic allows, 1e-14 and less. When one has to be raised, the truth gate is what says whether it may.
- `# rust src/state.rs: test_a, test_b` above a function names the tests of 1.1.1 that it ports; `scripts/test_ledger.py` wants each of them.
- A new numeric function gets its truth, from its definition, in `scripts/oracle/gen.py`, and a call in `tests/truth.tcyr`. Write the corpus
  again with `--write`, and put a worse formula in the library to see the gate catch it.
