"""What the examples must print, from the closed forms of what they compute and never from a run.

    python3 -I -B scripts/oracle/examples.py --write .     # writes docs/examples/*.expected
    python3 -I -B scripts/oracle/examples.py --check .
"""
import math
import sys
from pathlib import Path


def h(p):
    return sum(-x * math.log2(x) for x in (p, 1 - p) if x > 0)


def f(x, places=4):
    text = f"{x:.{places}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def bell():
    return ("q0: ─H──●──\nq1: ────X──\nP(00) = 0.5000\nP(01) = 0.0000\nP(10) = 0.0000\nP(11) = 0.5000\nconcurrence: 1.0000\n"
            "Schmidt rank: 2\nmeasured 1, and P(11) is now 1.0000\nOPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\nh q[0];\n"
            "cx q[0], q[1];\n\n")


def algorithms():
    most = (math.cos(0.25) * math.cos(0.35)) ** 2                  # |00⟩ after Ry(0.5) and Ry(0.7): the CNOT leaves it
    return (f"constant function: 00\nbalanced function: 10\nafter the transform of |000>, P(101) = {f(1 / 8)}\n"
            f"after its inverse, P(000) = 1.0000\nGrover finds 11\nthe ansatz is most often 00, with P = {f(most)}\n")


def noise():
    out = ""
    for p in (0.1, 0.3, 0.5, 1.0):
        r = 1 - p                                                  # the Bloch vector's length
        out += f"depolarized by {f(p, 1)}: purity {f((1 + r * r) / 2)}, entropy {f(h((1 + r) / 2))}\n"
        out += f"  decayed: P(0) {f(p)}; dephased: coherence {f(math.sqrt(1 - p) / 2)}\n"
    x, z = 0.9 * math.sqrt(0.9), 0.1
    return out + (f"process fidelity: {f(1 - 0.75 * 0.1)}\naverage gate fidelity: {f(1 - 0.5 * 0.1)}\n"
                  f"both, one after the other: purity {f((1 + x * x + z * z) / 2)}\n")


def evolution():
    out = ""
    for k in range(1, 5):
        out += f"t = {f(k / 2, 1)}: ({f(math.cos(k))}, {f(math.sin(k))}, 0.0000)\n"          # Z turns the vector by 2t
    for k in range(1, 5):
        c = math.exp(-k) / 2                                       # dephasing at the rate γ: e^(−2γt)
        out += f"t = {k}: coherence {f(c)}, purity {f(0.5 + 2 * c * c)}\n"
    return out


def builder():
    return ("a copy is refused: invalid parameter: qubit 0 was already consumed by another gate\nq0: ─H──●──●──\nq1: ────X──│──\n"
            "q2: ───────X──\nP(000) = 0.5000\nP(111) = 0.5000\n")


def bridge():
    out = "[X, Y] at (0, 0): (0.0000, 2.0000)\n[X, Y] at (1, 1): (0.0000, -2.0000)\n{X, Z} at (0, 1): (0.0000, 0.0000)\n"
    for k in range(1, 5):
        out += f"theta = {f(k / 2, 1)}: P(1) = {f(math.sin(k / 4) ** 2)}\n"           # Ry(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩
    return out + "H ⊗ H on |00>: P(00) = 0.2500, P(11) = 0.2500\nhisab's X on |0>, back in kana: P(1) = 1.0000\n"


def main(argv):
    if len(argv) != 3 or argv[1] not in ("--write", "--check"):
        print(__doc__, file=sys.stderr)
        return 2
    bad = 0
    for make in (bell, algorithms, noise, evolution, builder, bridge):
        path = Path(argv[2], "docs/examples", make.__name__ + ".expected")
        if argv[1] == "--write":
            path.write_text(make())
        elif not path.is_file() or path.read_text() != make():
            print(f"not current: {path}")
            bad += 1
    print(f"examples {argv[1]}: 6 outputs, {bad} not current")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
