"""The truth gate's corpus: calls of kana's numeric functions on pseudo-random and edge inputs, each with its exact value.

    python3 -I -B scripts/oracle/gen.py --write .      # writes tests/golden/truth.tsv and scripts/oracle/digests.txt
    python3 -I -B scripts/oracle/gen.py --corpus .     # writes the corpus alone, which must have the committed digest
    python3 -I -B scripts/oracle/gen.py --digest .     # makes nothing: the corpus that is there must have it

A truth is written from the definition that the function's comment gives, never from Rust's formula nor from the port's, and
worked out in 256-bit MPFR on the very binary64 inputs that the port gets. No value here was printed by any implementation.

One row a call, tab-separated: the function, its integers, its f64 inputs, the exact outputs rounded once, and the bound. f64s
are 16 hex digits. The outputs of a row are one vector, and the bound is on the length of its error:

    K · (1 ulp of the vector's length + the spread)

where the spread is how far the exact result moves, summed over the inputs, when each moves by half an ulp. So a question that is
ill-conditioned is not blamed on the formula, and a formula that loses digits is not excused. K = 16 for every function (ADR 0005).
"""
import hashlib
import math
import multiprocessing
import os
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mp  # noqa: E402
from mp import C, Real  # noqa: E402

K = 16.0


# ── the truths: integers and Reals in, a list of Reals out ──────────────────────────────────────────────────────────

def eigenvalues(ints, xs):
    return mp.eigen(mp.matrix(xs, ints[0]))[0]


def shannon(values):
    total = Real(0)
    for p in values:
        if p > 0:
            total = total - p * mp.log2(p)
    return total


def entropy(ints, xs):
    return [shannon(eigenvalues(ints, xs))]


def positive_root(x):
    return mp.sqrt(x) if x > 0 else Real(0)


def fidelity(ints, xs):
    n = ints[0]
    rho, sigma = mp.matrix(xs, n), mp.matrix(xs[2 * n * n:], n)
    root = mp.function_of(rho, positive_root)
    total = Real(0)
    for x in mp.eigen(mp.mul(mp.mul(root, sigma), root))[0]:
        total = total + positive_root(x)
    total = total * total
    return [total if total < 1 else Real(1)]


def trace_norm(m):
    total = Real(0)
    for x in mp.eigen(m)[0]:
        total = total + abs(x)
    return total


def trace_distance(ints, xs):
    n = ints[0]
    return [trace_norm(mp.add(mp.matrix(xs, n), mp.matrix(xs[2 * n * n:], n), -1)) / 2]


def negativity(ints, xs):
    da, db = ints
    m = mp.matrix(xs, da * db)
    pt = [[m[(j // db) * db + i % db][(i // db) * db + j % db] for j in range(da * db)] for i in range(da * db)]
    x = (trace_norm(pt) - 1) / 2
    return [x if x > 0 else Real(0)]


def log_negativity(ints, xs):
    return [mp.log2(2 * negativity(ints, xs)[0] + 1)]


def mutual_information(ints, xs):
    da, db = ints
    m = mp.matrix(xs, da * db)
    a = [[C(0) for _ in range(da)] for _ in range(da)]
    b = [[C(0) for _ in range(db)] for _ in range(db)]
    for i in range(da * db):
        for j in range(da * db):
            if i % db == j % db:
                a[i // db][j // db] = a[i // db][j // db] + m[i][j]
            if i // db == j // db:
                b[i % db][j % db] = b[i % db][j % db] + m[i][j]
    return [shannon(mp.eigen(a)[0]) + shannon(mp.eigen(b)[0]) - shannon(mp.eigen(m)[0])]


def schmidt(ints, xs):
    da, db = ints
    m = mp.matrix(xs, da, db)
    gram = mp.mul(m, mp.dagger(m)) if da <= db else mp.mul(mp.dagger(m), m)
    return [positive_root(x) for x in mp.eigen(gram)[0]]


def concurrence(ints, xs):
    a, b, c, d = mp.matrix(xs, 1, 4)[0]
    return [2 * (a * d - b * c).size()]


def formation(ints, xs):
    """h((1 + √(1 − C²))/2). 1 − C² needs 2 log₂(1/C) bits more than the result: 1,024 are enough down to C = 1e-100."""
    c, half_ulp = xs
    with mp.at(1024):
        c = Real(c) + Real(half_ulp)
        x = (1 + mp.sqrt((1 - c) * (1 + c))) / 2
        total = shannon([x, 1 - x])
        digits = mp.text(total)
    return [Real(digits)]


def bloch_vector(ints, xs):
    a, b = mp.matrix(xs, 1, 2)[0]
    w = a.size() * a.size() + b.size() * b.size()
    z = a.conj() * b
    return [2 * z.re / w, 2 * z.im / w, (a.size() * a.size() - b.size() * b.size()) / w]


def bloch_angles(ints, xs):
    a, b = mp.matrix(xs, 1, 2)[0]
    z = a.conj() * b
    phi = mp.atan2(z.im, z.re)
    return [2 * mp.atan2(b.size(), a.size()), phi + 2 * mp.pi() if phi < 0 else phi]


def pauli_entries(k):
    """X, Y or Z: the eight f64s of its entries."""
    return [float(x) for x in [[0, 0, 1, 0, 1, 0, 0, 0], [0, 0, 0, -1, 0, 1, 0, 0], [1, 0, 0, 0, 0, 0, -1, 0]][k]]


def pauli(k):
    return mp.matrix(pauli_entries(k), 2)


def turn(k, theta):
    """e^(−iθP/2) = cos(θ/2) I − i sin(θ/2) P."""
    half = theta / 2
    return mp.add([[z.scale(mp.cos(half)) for z in row] for row in mp.eye(2)],
                  [[z * C(0, -mp.sin(half)) for z in row] for row in pauli(k)])


def rotation(ints, xs):
    return mp.flat(turn(ints[0], xs[0]))


def from_zyz(ints, xs):
    m = mp.mul(mp.mul(turn(2, xs[1]), turn(1, xs[2])), turn(2, xs[3]))
    return mp.flat([[z * mp.cis(xs[0]) for z in row] for row in m])


def same_matrix(ints, xs):
    """The inputs themselves: what a decomposition and its inverse must give back."""
    return list(xs)


def evolution(ints, xs):
    n = ints[0]
    t = xs[2 * n * n]
    return mp.flat(mp.exponential([[z * C(0, -t) for z in row] for row in mp.matrix(xs, n)]))


def lindblad(ints, xs):
    """The classic Runge–Kutta steps themselves, without rounding: their method is the function, and not the solution."""
    n, steps = ints
    size = 2 * n * n
    h, l, rho = (mp.matrix(xs[k * size:], n) for k in range(3))
    gamma, t = xs[3 * size], xs[3 * size + 1]
    ld = mp.dagger(l)
    ldl = mp.mul(ld, l)

    def slope(r):
        hr = mp.add(mp.mul(h, r), mp.mul(r, h), -1)
        out = [[z * C(0, -1) for z in row] for row in hr]
        jump = mp.add(mp.mul(mp.mul(l, r), ld), mp.add(mp.mul(ldl, r), mp.mul(r, ldl)), Real(-1) / 2)
        return mp.add(out, jump, gamma)

    dt = t / steps
    for _ in range(steps):
        k1 = slope(rho)
        k2 = slope(mp.add(rho, k1, dt / 2))
        k3 = slope(mp.add(rho, k2, dt / 2))
        k4 = slope(mp.add(rho, k3, dt))
        total = mp.add(mp.add(k1, k2, 2), mp.add([[z.scale(2) for z in row] for row in k3], k4))
        rho = mp.add(rho, total, dt / 6)
    return mp.flat(rho)


def channel(ints, xs):
    kind, p = ints[0], xs[0]
    rho = mp.matrix(xs[1:], 2)
    if kind == 0:                                        # (1 − 3p/4) ρ + (p/4) Σ PρP
        out = [[z.scale(1 - 3 * p / 4) for z in row] for row in rho]
        for k in range(3):
            out = mp.add(out, mp.mul(mp.mul(pauli(k), rho), pauli(k)), p / 4)
        return mp.flat(out)
    root = mp.sqrt(1 - p)
    out = [[rho[0][0], rho[0][1].scale(root)], [rho[1][0].scale(root), rho[1][1]]]
    if kind == 1:                                        # the population of |1⟩ falls to |0⟩ too
        out[0][0] = rho[0][0] + rho[1][1].scale(p)
        out[1][1] = rho[1][1].scale(1 - p)
    return mp.flat(out)


def expectation(ints, xs):
    n = ints[0]
    m = mp.mul(mp.matrix(xs, n), mp.matrix(xs[2 * n * n:], n))
    total = C(0)
    for i in range(n):
        total = total + m[i][i]
    return [total.re, total.im]


def inner(ints, xs):
    n = ints[0]
    a, b = mp.matrix(xs, 1, n)[0], mp.matrix(xs[2 * n:], 1, n)[0]
    total = C(0)
    for x, y in zip(a, b):
        total = total + x.conj() * y
    return [total.re, total.im]


def collapsed(ints, xs):
    """The state after qubit `q` of n is found to be `bit`."""
    n, q, bit = ints
    keep = [x if (i // 2 >> (n - 1 - q)) & 1 == bit else Real(0) for i, x in enumerate(xs)]
    size = mp.norm(keep)
    return [x / size for x in keep]


def fourier(ints, xs):
    """The discrete Fourier transform of a state of n qubits, by its definition."""
    n = 1 << ints[0]
    a = mp.matrix(xs, 1, n)[0]
    roots = [mp.cis(2 * mp.pi() * k / n) for k in range(n)]
    out = []
    for k in range(n):
        total = C(0)
        for j in range(n):
            total = total + a[j] * roots[j * k % n]
        out.append(total.scale(1 / mp.sqrt(n)))
    return mp.flat([out])


def kronecker(ints, xs):
    """A ⊗ B, entry (i n_B + k, j n_B + l) being A_ij B_kl: the bridge's, through hisab."""
    na, nb = ints
    return mp.flat(mp.kron(mp.matrix(xs, na), mp.matrix(xs[2 * na * na:], nb)))


def matrix_exp(ints, xs):
    """e^A, the sum of Aᵏ/k!: the bridge's, through hisab."""
    return mp.flat(mp.exponential(mp.matrix(xs, ints[0])))


def bracket(ints, xs):
    """AB − BA, the commutator, or AB + BA, the anticommutator, for the integer 1: the bridge's, through hisab."""
    n, anti = ints
    a, b = mp.matrix(xs, n), mp.matrix(xs[2 * n * n:], n)
    return mp.flat(mp.add(mp.mul(a, b), mp.mul(b, a), 1 if anti else -1))


def circuit(ints, xs):
    """|0…0⟩ after the gates (kind, a, b, c): H, Rx, Ry, Rz, CNOT, a controlled Ry, or Toffoli. Each has one angle."""
    n, gates = ints[0], [ints[k:k + 4] for k in range(1, len(ints), 4)]
    state = [C(int(i == 0)) for i in range(1 << n)]
    h = [[z.scale(1 / mp.sqrt(2)) for z in row] for row in mp.matrix([1, 0, 1, 0, 1, 0, -1, 0], 2)]
    for (kind, a, b, c), theta in zip(gates, xs):
        m = h if kind == 0 else turn(kind - 1, theta) if kind <= 3 else turn(1, theta) if kind == 5 else pauli(0)
        controls, target = ([], a) if kind <= 3 else ([a], b) if kind <= 5 else ([a, b], c)
        bit = 1 << (n - 1 - target)
        for i in range(1 << n):
            if i & bit == 0 and all(i >> (n - 1 - q) & 1 for q in controls):
                x, y = state[i], state[i | bit]
                state[i] = m[0][0] * x + m[0][1] * y
                state[i | bit] = m[1][0] * x + m[1][1] * y
    return mp.flat([state])


# ── the inputs ──────────────────────────────────────────────────────────────────────────────────────────────────────

def unit(r, n):
    v = [r.gauss(0, 1) for _ in range(2 * n)]
    size = math.sqrt(math.fsum(x * x for x in v))
    return [x / size for x in v]


def hermitian(r, n, size=1.0):
    m = [0.0] * (2 * n * n)
    for i in range(n):
        m[2 * (i * n + i)] = size * r.gauss(0, 1)
        for j in range(i + 1, n):
            x, y = size * r.gauss(0, 1), size * r.gauss(0, 1)
            m[2 * (i * n + j)], m[2 * (i * n + j) + 1] = x, y
            m[2 * (j * n + i)], m[2 * (j * n + i) + 1] = x, -y
    return m


def mixed(r, n, rank, spread=0.0):
    """A density matrix of `rank` pseudo-random states, their weights over up to 10^spread."""
    w = [10 ** (-spread * r.random()) for _ in range(rank)]
    total = math.fsum(w)
    m = [0.0] * (2 * n * n)
    for k in range(rank):
        v = unit(r, n)
        for i in range(n):
            for j in range(n):
                ar, ai, br, bi = v[2 * i], v[2 * i + 1], v[2 * j], v[2 * j + 1]
                m[2 * (i * n + j)] += w[k] / total * (ar * br + ai * bi)
                m[2 * (i * n + j) + 1] += w[k] / total * (ai * br - ar * bi)
    for i in range(n):
        m[2 * (i * n + i) + 1] = 0.0
        for j in range(i):
            m[2 * (i * n + j)], m[2 * (i * n + j) + 1] = m[2 * (j * n + i)], -m[2 * (j * n + i) + 1]
    return m


def general(r, n, size=1.0):
    """An n × n matrix of pseudo-random complex entries, neither Hermitian nor unitary."""
    return [size * r.gauss(0, 1) for _ in range(2 * n * n)]


def unitary2(r):
    a = [Real(r.uniform(-7, 7)) for _ in range(4)]
    return [float(x) for x in from_zyz([], a)]


def kak_case(r, coords):
    """(U, coordinates): the gate exp(i(x XX + y YY + z ZZ)) between pseudo-random gates on one qubit, rounded once."""
    total = [[C(0)] * 4 for _ in range(4)]
    for k, c in enumerate(coords):
        total = mp.add(total, mp.kron(pauli(k), pauli(k)), Real(c))
    core = mp.exponential([[z * C(0, 1) for z in row] for row in total])
    sides = [mp.kron(*(mp.matrix(from_zyz([], [Real(r.uniform(-7, 7)) for _ in range(4)]), 2) for _ in range(2))) for _ in range(2)]
    return [float(x) for x in mp.flat(mp.mul(mp.mul(sides[0], core), sides[1]))]


def cases():
    """(function, truth, integers, inputs[, the outputs when they are known from how the inputs were made])"""
    r = random.Random(20261220)
    for n, rows in ((2, 60), (3, 40), (4, 24), (6, 2), (8, 1)):
        for k in range(rows):
            yield "eigenvalues", eigenvalues, [n], hermitian(r, n, 10.0 ** r.randint(-8, 8)) if k % 2 else mixed(r, n, 1 + k % n, 6)
    for n, rows in ((2, 60), (3, 24), (4, 8)):
        for k in range(rows):
            yield "entropy", entropy, [n], mixed(r, n, 1 + k % n, 12)
            yield "fidelity", fidelity, [n], mixed(r, n, 1 + k % n, 8) + mixed(r, n, n, 8)
            yield "trace_distance", trace_distance, [n], mixed(r, n, n, 4) + mixed(r, n, 1 + k % n, 4)
    for k in range(60):                                  # a qubit that is pure, or nearly: what is left of its second eigenvalue
        a = unit(r, 2)
        rho = mixed(r, 2, 1)
        rho = [a[0] ** 2 + a[1] ** 2, 0.0, a[0] * a[2] + a[1] * a[3], a[1] * a[2] - a[0] * a[3]] if k % 2 else rho
        if k % 2:
            x = 10 ** r.uniform(-18, -3)                 # (1 − x)|ψ⟩⟨ψ| + x I/2
            rho = [(1 - x) * rho[0] + x / 2, 0.0, (1 - x) * rho[2], (1 - x) * rho[3], (1 - x) * rho[2], -(1 - x) * rho[3],
                   (1 - x) * (a[2] ** 2 + a[3] ** 2) + x / 2, 0.0]
        yield "eigenvalues", eigenvalues, [2], rho
        yield "entropy", entropy, [2], rho
    for x in (1e-3, 1e-6, 5e-11, 1e-12, 1e-15, 1e-30):          # nearly pure, diagonal: every digit of x counts
        yield "entropy", entropy, [2], [1 - x, 0.0, 0.0, 0.0, 0.0, 0.0, x, 0.0]
        yield "fidelity", fidelity, [2], [1 - x, 0.0, 0.0, 0.0, 0.0, 0.0, x, 0.0] + [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0]
    for da, db, rows in ((2, 2, 48), (2, 3, 4), (3, 2, 4)):
        for k in range(rows):
            rho = mixed(r, da * db, 1 + k % 4, 3)
            yield "negativity", negativity, [da, db], rho
            yield "log_negativity", log_negativity, [da, db], rho
            yield "mutual_information", mutual_information, [da, db], rho
    for da, db, rows in ((2, 2, 40), (2, 4, 20), (4, 2, 20), (3, 3, 12), (4, 4, 4)):
        for k in range(rows):
            yield "schmidt", schmidt, [da, db], unit(r, da * db)
    for k in range(100):
        v = unit(r, 4)
        if k % 2:                                        # nearly a product: ad − bc is small
            a, b = unit(r, 2), unit(r, 2)
            z = [complex(a[2 * i], a[2 * i + 1]) * complex(b[2 * j], b[2 * j + 1]) for i in range(2) for j in range(2)]
            v = [x + 1e-9 * r.gauss(0, 1) for c in z for x in (c.real, c.imag)]
        yield "concurrence", concurrence, [], v
    yield "concurrence", concurrence, [], [1.0, 0.0, 1e-200, 0.0, 1e-200, 0.0, 1e-170, 0.0]
    for c in [1.0, 1 - 2 ** -53, 0.999999, 0.5, 1e-3, 1e-5, 1e-8, 1e-9, 1e-11, 1e-20, 1e-100] + [r.random() for _ in range(100)] \
            + [10 ** r.uniform(-12, 0) for _ in range(100)]:
        yield "formation", formation, [], [c]
    for k in range(120):
        v = unit(r, 2)
        if k % 4 == 1:                                   # near a pole
            v = [v[0], v[1], v[2] * 1e-7, v[3] * 1e-7]
        if k % 4 == 3:
            v = [v[0] * 1e-7, v[1] * 1e-7, v[2], v[3]]
        size = math.sqrt(math.fsum(x * x for x in v))
        v = [x / size for x in v]
        yield "bloch_vector", bloch_vector, [], v
        yield "bloch_angles", bloch_angles, [], v
    for k in range(90):
        yield "rotation", rotation, [k % 3], [r.uniform(-20, 20) * 10.0 ** r.randint(-6, 4)]
    for k in range(60):
        yield "from_zyz", from_zyz, [], [r.uniform(-7, 7) for _ in range(4)]
        yield "zyz", same_matrix, [], unitary2(r)
    q = math.pi / 4
    for k in range(60):
        x, y, z = sorted((r.uniform(0.01, 0.78) for _ in range(3)), reverse=True)
        coords = [(x, y, z), (x, y, -z), (x, y, 0.0), (q, y, z), (x, x, x), (q, q, 0.0)][k % 6]
        u = kak_case(r, coords)
        yield "kak", None, [], u, list(coords)
    for n, rows in ((2, 60), (3, 20), (4, 20)):
        for k in range(rows):
            h = hermitian(r, n)
            if k % 3 == 2:                               # not Hermitian: scaling and squaring
                h = [x + 0.5 * r.gauss(0, 1) for x in h]
            yield "evolution", evolution, [n], h + [r.uniform(-3, 3) * (100.0 if k % 3 == 1 else 1.0)]
    for k in range(12):
        n = 2 + k % 2
        yield "lindblad", lindblad, [n, 8], hermitian(r, n) + hermitian(r, n, 0.5) + mixed(r, n, n) + [r.random(), 0.5]
    for k in range(60):
        yield "channel", channel, [k % 3], [r.random()] + mixed(r, 2, 1 + k % 2)
    for k in range(40):
        n = 2 + k % 3
        yield "expectation", expectation, [n], hermitian(r, n) + mixed(r, n, n)
        yield "inner", inner, [2 ** (1 + k % 4)], unit(r, 2 ** (1 + k % 4)) + unit(r, 2 ** (1 + k % 4))
        n = 1 + k % 4
        yield "collapsed", collapsed, [n, r.randrange(n), k // 4 % 2], unit(r, 2 ** n)
    for k in range(20):
        yield "fourier", fourier, [1 + k % 4], unit(r, 2 ** (1 + k % 4))
    for k in range(40):
        n, ints, xs = 3, [3], []
        for _ in range(12):
            a, b, c = r.sample(range(n), 3)
            ints += [r.randrange(7), a, b, c]
            xs.append(r.uniform(-4, 4))
        yield "circuit", circuit, ints, xs
    for k, (na, nb) in enumerate([(1, 1), (1, 4), (2, 2), (2, 3), (3, 2), (2, 4), (4, 2), (1, 8)] * 4):
        yield "kronecker", kronecker, [na, nb], general(r, na, 10.0 ** r.randint(-3, 3)) + general(r, nb)
    for n, rows in ((1, 8), (2, 32), (3, 16), (4, 16)):
        for k in range(rows):
            if k % 4 == 0:                               # any matrix, of norm 1e-3 to some 3n
                a = general(r, n, 10 ** r.uniform(-3, 0.5))
            elif k % 4 == 3:                             # Hermitian: e^A is positive
                a = hermitian(r, n, 10 ** r.uniform(-2, 0.5))
            else:                                        # −iHt, the evolution: e^A is unitary, and squared often for t of 100s
                t = r.uniform(-3, 3) * (100.0 if k % 4 == 2 else 1.0)
                h = hermitian(r, n)
                a = [x for i in range(0, len(h), 2) for x in (t * h[i + 1], -t * h[i])]
            yield "matrix_exp", matrix_exp, [n], a
    yield "matrix_exp", matrix_exp, [2], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]
    for k, t in enumerate([1e3, 1e6, 1e9, 1e12, 3e14] * 2):    # −iHt squared up to 50 times, below the bridge's 2^52
        h = hermitian(r, 2 + k // 5)
        yield "matrix_exp", matrix_exp, [2 + k // 5], [x for i in range(0, len(h), 2) for x in (t * h[i + 1], -t * h[i])]
    for n, rows in ((2, 24), (3, 12), (4, 8), (6, 4)):
        for k in range(rows):
            pair = general(r, n) + general(r, n) if k % 2 else hermitian(r, n) + hermitian(r, n)
            yield "commutator", bracket, [n, 0], pair
            yield "anticommutator", bracket, [n, 1], pair
    yield "commutator", bracket, [2, 0], pauli_entries(0) + pauli_entries(1)
    yield "anticommutator", bracket, [2, 1], pauli_entries(0) + pauli_entries(0)


# ── a row ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def hexed(x):
    return struct.pack(">d", x).hex()


def row(case):
    name, truth, ints, xs = case[:4]
    if truth is None:                                    # known from how the inputs were made, whose entries were rounded once
        want = [Real(x) for x in case[4]]
        spread = sum(math.ulp(x) / 2 for x in xs)
    else:
        want = truth(ints, [Real(x) for x in xs] if truth is not formation else [xs[0], 0.0])
        spread = 0.0
        for k, x in enumerate(xs):
            if x == 0.0:
                continue                                 # an exact 0 stays one
            if truth is formation:
                near = [x, -math.ulp(x) / 2]             # down: a concurrence is at most 1
            else:
                near = [Real(y) for y in xs]
                near[k] = near[k] + Real(math.ulp(x)) / 2
            moved = truth(ints, near)
            spread += float(mp.norm([a - b for a, b in zip(moved, want)]))
    bound = K * (math.ulp(float(mp.norm(want))) + spread)
    return "\t".join((name, " ".join(map(str, ints)) or "-", " ".join(map(hexed, xs)),
                      " ".join(hexed(float(x)) for x in want), hexed(bound)))


TRUTHS = None


def _numbered(k):
    global TRUTHS
    if TRUTHS is None:
        TRUTHS = list(cases())
    return row(TRUTHS[k])


def corpus(workers):
    count = sum(1 for _ in cases())
    with multiprocessing.Pool(workers) as pool:
        rows = pool.map(_numbered, range(count), chunksize=4)
    return "# kana truth corpus, format 1: scripts/oracle/gen.py\n" + "\n".join(rows) + "\n"


def main(argv):
    if len(argv) != 3 or argv[1] not in ("--write", "--corpus", "--digest"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    root = Path(argv[2])
    golden, digests = root / "tests/golden/truth.tsv", root / "scripts/oracle/digests.txt"
    if argv[1] == "--digest":
        text = golden.read_text() if golden.is_file() else ""
    else:
        text = corpus(int(os.environ.get("KANA_WORKERS", 0)) or max(1, (multiprocessing.cpu_count() or 2) // 2))
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(text)
    digest = f"{hashlib.sha256(text.encode()).hexdigest()}  tests/golden/truth.tsv\n"
    if argv[1] == "--write":
        digests.write_text(digest)
    same = digests.read_text() == digest
    print(f"gen {argv[1]}: {max(0, text.count(chr(10)) - 1)} rows, {'the recorded digest' if same else 'NOT the recorded digest'}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
