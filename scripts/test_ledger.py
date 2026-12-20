"""Every test of Rust 1.1.1 is ported, or has a reason here: the ledger.

    python3 -I -B scripts/test_ledger.py .

scripts/oracle/rust_tests.txt records the tests' names, once and for all. A suite names those a function ports in a comment above
it, `# rust src/state.rs: test_a, test_b`. A name that is neither there nor below, or that 1.1.1 has not, is a problem.
"""
import re
import sys
from pathlib import Path

# What is not ported: why.
NOT_PORTED = {
    "src/lib.rs public_types_are_send_sync": "Cyrius has no Send or Sync: what may be shared is in docs/architecture/overview.md",
}
# What waits for hisab to have the function the test calls (the roadmap's V2.1).
HELD = {
    "src/bridge.rs test_is_unitary_hadamard": "hisab has no is_unitary yet",
    "src/bridge.rs test_eigenvalues_pure_state": "hisab has no eigen_hermitian yet",
}


def main(root):
    want = set(Path(root, "scripts/oracle/rust_tests.txt").read_text().split("\n")) - {""}
    have, problems = set(), []
    for path in sorted(Path(root, "tests").glob("*.*cyr")):
        for n, line in enumerate(path.read_text().split("\n"), 1):
            m = re.match(r"\s*# rust (\S+): (.+)$", line)
            for name in m.group(2).split(", ") if m else ():
                key = f"{m.group(1)} {name}"
                if key not in want:
                    problems.append(f"{path.name}:{n}: 1.1.1 has no test {key}")
                have.add(key)
    held = set(HELD) & want
    problems += [f"{k} is held and ported" for k in sorted(set(HELD) & have)]
    missing = want - have - held - set(NOT_PORTED)
    problems += [f"not ported: {k}" for k in sorted(missing)]
    print("\n".join(problems + [f"test ledger: {len(want)} Rust tests: {len(want & have)} ported, {len(held)} held for hisab, "
                                f"{len(NOT_PORTED)} with no counterpart; {len(problems)} problems"]))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
