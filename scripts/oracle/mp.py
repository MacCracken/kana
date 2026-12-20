"""Real and complex numbers for the truth gate: MPFR at 256 bits through ctypes, with Python's operators.

A Real takes an int, a float (exactly), a decimal text or another Real. Each operation is rounded once at PREC bits, so the
truth's own error is far below the last bit of a binary64 result. The binding is falak 2.0.1's scripts/oracle/truth/real.py,
cut to what kana's truths call, with the complex numbers and matrices added. Python's standard library and libmpfr alone.
"""
import contextlib
import ctypes
import ctypes.util
import math

_m = ctypes.CDLL(ctypes.util.find_library("mpfr") or "libmpfr.so.6")
_T = ctypes.c_byte * 32
_P = ctypes.c_void_p
PREC = 256


def _f(name, *args, res=ctypes.c_int):
    fn = getattr(_m, name)
    fn.argtypes, fn.restype = args, res
    return fn


_init2 = _f("mpfr_init2", _P, ctypes.c_long, res=None)
_set_d = _f("mpfr_set_d", _P, ctypes.c_double, ctypes.c_int)
_set_str = _f("mpfr_set_str", _P, ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
_get_d = _f("mpfr_get_d", _P, ctypes.c_int, res=ctypes.c_double)
_cmp = _f("mpfr_cmp", _P, _P)
_BIN = {k: _f(f"mpfr_{k}", _P, _P, _P, ctypes.c_int) for k in ("add", "sub", "mul", "div", "atan2", "hypot")}
_UN = {k: _f(f"mpfr_{k}", _P, _P, ctypes.c_int) for k in ("neg", "abs", "sqrt", "sin", "cos", "log2")}
_const_pi = _f("mpfr_const_pi", _P, ctypes.c_int)
_free = []                      # numbers no longer used, to be written over: most of an operation was allocating


class Real:
    __slots__ = ("v", "pool")

    def __init__(self, x=None):
        self.pool = _free
        if _free:
            self.v = _free.pop()
        else:
            self.v = _T()
            _init2(self.v, PREC)
        if x is None:
            return
        if isinstance(x, float):
            _set_d(self.v, x, 0)
        elif isinstance(x, (int, str)):
            if _set_str(self.v, str(x).encode(), 10, 0):
                raise ValueError(x)
        else:
            raise TypeError(type(x))

    def __del__(self):
        self.pool.append(self.v)

    def __add__(self, o): return _bin("add", self, o)
    def __radd__(self, o): return _bin("add", o, self)
    def __sub__(self, o): return _bin("sub", self, o)
    def __rsub__(self, o): return _bin("sub", o, self)
    def __mul__(self, o): return _bin("mul", self, o)
    def __rmul__(self, o): return _bin("mul", o, self)
    def __truediv__(self, o): return _bin("div", self, o)
    def __rtruediv__(self, o): return _bin("div", o, self)
    def __neg__(self): return _un("neg", self)
    def __abs__(self): return _un("abs", self)

    def _c(self, o):
        o = real(o)                          # named, so that its limbs outlive the call
        return _cmp(self.v, o.v)

    def __lt__(self, o): return self._c(o) < 0
    def __le__(self, o): return self._c(o) <= 0
    def __gt__(self, o): return self._c(o) > 0
    def __ge__(self, o): return self._c(o) >= 0
    def __eq__(self, o): return self._c(o) == 0
    __hash__ = None

    def __float__(self): return _get_d(self.v, 0)
    def __repr__(self): return f"Real({float(self)!r})"


@contextlib.contextmanager
def at(bits):
    """The same arithmetic at another precision, for a truth whose definition cancels past 256 bits. What comes out of it is
    to be used inside, or rounded to a float first."""
    global PREC, _free
    old, PREC, _free = (PREC, _free), bits, []
    try:
        yield
    finally:
        PREC, _free = old


def real(x):
    return x if type(x) is Real else Real(x)


def _bin(name, a, b):
    a, b, r = real(a), real(b), Real()
    _BIN[name](r.v, a.v, b.v, 0)
    return r


def _un(name, a):
    a, r = real(a), Real()
    _UN[name](r.v, a.v, 0)
    return r


def sqrt(a): return _un("sqrt", a)
def sin(a): return _un("sin", a)
def cos(a): return _un("cos", a)
def log2(a): return _un("log2", a)
def atan2(y, x): return _bin("atan2", y, x)
def hypot(a, b): return _bin("hypot", a, b)


def pi():
    r = Real()
    _const_pi(r.v, 0)
    return r


_free_str = _f("mpfr_free_str", _P, res=None)
_get_str = _f("mpfr_get_str", _P, _P, ctypes.c_int, ctypes.c_size_t, _P, ctypes.c_int, res=_P)


def text(x):
    """x as a decimal text of 90 digits, which reads back at another precision."""
    e = ctypes.c_long()
    p = _get_str(None, ctypes.byref(e), 10, 90, x.v, 0)
    digits = ctypes.string_at(p).decode()
    _free_str(p)
    sign, digits = ("-", digits[1:]) if digits[0] == "-" else ("", digits)
    return f"{sign}0.{digits}e{e.value}"


def norm(xs):
    total = Real(0)
    for x in xs:
        total = total + x * x
    return sqrt(total)


class C:
    """A complex number of two Reals."""
    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re, self.im = real(re), real(im)

    def __add__(self, o): return C(self.re + o.re, self.im + o.im)
    def __sub__(self, o): return C(self.re - o.re, self.im - o.im)
    def __mul__(self, o): return C(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    def scale(self, r): return C(self.re * r, self.im * r)
    def conj(self): return C(self.re, -self.im)
    def size(self): return hypot(self.re, self.im)


def cis(t):
    return C(cos(t), sin(t))


# ── matrices: lists of rows ─────────────────────────────────────────────────────────────────────────────────────────

def matrix(xs, rows, cols=None):
    cols = cols or rows
    return [[C(xs[2 * (i * cols + j)], xs[2 * (i * cols + j) + 1]) for j in range(cols)] for i in range(rows)]


def flat(m):
    return [x for row in m for z in row for x in (z.re, z.im)]


def eye(n):
    return [[C(int(i == j)) for j in range(n)] for i in range(n)]


def mul(a, b):
    cols = list(zip(*b))
    out = []
    for row in a:
        line = []
        for col in cols:
            t = C(0)
            for x, y in zip(row, col):
                t = t + x * y
            line.append(t)
        out.append(line)
    return out


def dagger(a):
    return [[z.conj() for z in col] for col in zip(*a)]


def add(a, b, w=1):
    return [[x + y.scale(w) for x, y in zip(r, s)] for r, s in zip(a, b)]


def kron(a, b):
    return [[x * y for x in ra for y in rb] for ra in a for rb in b]


TINY = Real(1) / Real(2 ** 220)


def eigen(a):
    """(values from the largest down, vectors as columns) of the Hermitian part of `a`. It is checked by its residual, so it does
    not matter that it too is a Jacobi iteration: every value is within max |A v − λ v| of one of A's (Weyl)."""
    n = len(a)
    half = Real(1) / 2
    m = [[(a[i][j] + a[j][i].conj()).scale(half) for j in range(n)] for i in range(n)]
    h = [row[:] for row in m]
    v = eye(n)
    size = norm(flat(m)) + TINY * TINY
    for _ in range(200):
        off = norm([x for i in range(n) for j in range(n) if i != j for x in (m[i][j].re, m[i][j].im)])
        if off <= TINY * size:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                b = m[p][q].size()
                if b <= TINY * TINY * size:
                    continue
                e = m[p][q].scale(1 / b).conj()
                tau = (m[q][q].re - m[p][p].re) / (2 * b)
                t = 1 / (abs(tau) + sqrt(tau * tau + 1))
                t = -t if tau < 0 else t
                c = 1 / sqrt(t * t + 1)
                s = t * c
                for rows in (m, v):                      # columns p and q of both
                    for r in range(n):
                        x, y = rows[r][p], rows[r][q] * e
                        rows[r][p], rows[r][q] = x.scale(c) - y.scale(s), x.scale(s) + y.scale(c)
                for r in range(n):                       # rows p and q of m, conjugated
                    x, y = m[p][r], m[q][r] * e.conj()
                    m[p][r], m[q][r] = x.scale(c) - y.scale(s), x.scale(s) + y.scale(c)
    order = sorted(range(n), key=lambda i: _Key(m[i][i].re))
    values = [m[i][i].re for i in order]
    vectors = [[v[r][i] for i in order] for r in range(n)]
    left, right = mul(h, vectors), [[vectors[r][k].scale(values[k]) for k in range(n)] for r in range(n)]
    worst = norm(flat(add(left, right, -1)))
    if worst > size / Real(2 ** 180):
        raise ArithmeticError(f"eigen: residual {float(worst)}")
    return values, vectors


class _Key:
    """Sorts Reals from the largest down."""
    __slots__ = ("x",)

    def __init__(self, x): self.x = x
    def __lt__(self, o): return self.x > o.x


def function_of(a, f):
    """V f(λ) V† of the Hermitian part of `a`."""
    values, v = eigen(a)
    w = [f(x) for x in values]
    return mul([[z.scale(w[k]) for k, z in enumerate(row)] for row in v], dagger(v))


def exponential(a):
    """e^a by scaling, Taylor's series and squaring, to some 200 bits."""
    n, big = len(a), float(norm(flat(a)))
    s = max(0, math.ceil(math.log2(big)) + 8) if big > 0 else 0
    x = [[z.scale(1 / Real(2 ** s)) for z in row] for row in a]
    total, term = eye(n), eye(n)
    for k in range(1, 60):
        term = [[z.scale(1 / Real(k)) for z in row] for row in mul(term, x)]
        total = add(total, term)
    for _ in range(s):
        total = mul(total, total)
    return total


if __name__ == "__main__":
    # The self-checks: identities that do not go through what they check.
    one = matrix([2.0, 0.0, 0.0, 1.0, 0.0, -1.0, 2.0, 0.0], 2)
    assert [float(x) for x in eigen(one)[0]] == [3.0, 1.0]
    r = function_of(one, sqrt)
    assert float(norm(flat(add(mul(r, r), one, -1)))) < 1e-60
    x = [[z * C(0, -1) for z in row] for row in matrix([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0], 2)]
    u = exponential(x)                                   # e^(−iX) = cos 1 − i sin 1 X
    assert float(abs(u[0][0].re - cos(1))) < 1e-60 and float(abs(u[0][1].im + sin(1))) < 1e-60
    with at(1024):
        tiny = text(1 - sqrt(1 - Real("1e-200")))            # 5e-201, which 256 bits would give as 0
    assert abs(float(Real(tiny)) / 5e-201 - 1) < 1e-15
    print("mp: self-checks pass")
