#!/usr/bin/env python3
"""Checks for "Two-site traps and the speed of walks in Dirichlet environment
at the critical parameter".  Standard library only, one thread.

  python check.py constants    the numbers printed in the paper
  python check.py tail         the exact law of the counts against sampling
  python check.py paths        the pathwise inequality on simulated walks
  python check.py strip        the plane counting rule on simulated strip walks
"""
import math
import random
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import lru_cache

getcontext().prec = 60

# ---------------------------------------------------------------- log Gamma
def _bernoulli(n):
    B = [Fraction(1)]
    for m in range(1, n + 1):
        B.append(-sum(math.comb(m + 1, k) * B[k] for k in range(m)) / (m + 1))
    return B


BERN = _bernoulli(42)


def _atan_inv(n):
    x = Decimal(1) / n
    total, term, k = x, x, 1
    while abs(term) > Decimal(10) ** -65:
        term = -term / (n * n)
        total += term / (2 * k + 1)
        k += 1
    return total


PI = 16 * _atan_inv(5) - 4 * _atan_inv(239)


def dec(q):
    return Decimal(q.numerator) / Decimal(q.denominator)


@lru_cache(maxsize=None)
def lgamma(q):
    """log Gamma(q) for rational q > 0, and a bound for the truncation error."""
    shift, terms = 60, 20
    z = dec(q) + shift
    value = (z - Decimal("0.5")) * z.ln() - z + (2 * PI).ln() / 2
    for m in range(1, terms + 1):
        value += dec(BERN[2 * m]) / (2 * m * (2 * m - 1) * z ** (2 * m - 1))
    m = terms + 1
    err = abs(dec(BERN[2 * m]) / (2 * m * (2 * m - 1) * z ** (2 * m - 1)))
    for k in range(shift):
        value -= dec(q + k).ln()
    return value, err


def gamma_ratio(num, den):
    v = sum((lgamma(x)[0] for x in num), Decimal(0))
    v -= sum((lgamma(x)[0] for x in den), Decimal(0))
    e = sum((lgamma(x)[1] for x in num + den), Decimal(0))
    assert e < Decimal(10) ** -40
    return v.exp()


# ---------------------------------------------------------------- the example
# parameters in the order E, N, W, S
def example(lam):
    return [lam * Fraction(2, 9), lam * Fraction(2, 9),
            lam * Fraction(1, 9), lam * Fraction(1, 9)]


E, N_, W, S_ = 0, 1, 2, 3


def step_data(i):
    """Vertex i of the zigzag path of a two-layer strip: (right direction,
    left direction).  Even i is in the lower layer."""
    return (E, N_) if i % 2 == 0 else (S_, W)


def opposite(d):
    return (d + 2) % 4


def histories(alpha, horizon):
    """All histories of the strip walk up to time `horizon`.  Returns a dict
    mark class -> expected number of such marks.  A class is
    (axis, parity of the marked vertex x, n), n = None for a root mark."""
    S = sum(alpha)
    out = {}
    for d in (E, N_):                      # the two root marks
        out[(d % 2, 0, None)] = Fraction(1)

    def walk(pos, t, lo, hi, cnt, p):
        if t == horizon:
            return
        right, left = step_data(pos)
        total = S + sum(cnt.get(pos, (0, 0)))
        for move, d in ((1, right), (-1, left)):
            c = cnt.get(pos, (0, 0))
            used = c[0] if move == 1 else c[1]
            q = p * (alpha[d] + used) / total
            new = pos + move
            cnt[pos] = (c[0] + (move == 1), c[1] + (move == -1))
            if new < lo or new > hi:       # first visit to x = new
                # w = pos, x = new, y = new + move
                axis = step_data(new)[0 if move == 1 else 1] % 2
                n = sum(cnt[pos]) - 1
                key = (axis, new % 2, n)
                out[key] = out.get(key, 0) + q
            walk(new, t + 1, min(lo, new), max(hi, new), cnt, q)
            cnt[pos] = c

    walk(0, 0, 0, 0, {}, Fraction(1))
    return out


def satellite(alpha, axis, parity):
    """(c, d): weight from x to the satellite w and from w back to x."""
    # the other axis; from a lower vertex the satellite is up, else down
    up = 1 - axis                          # E or N
    c_dir = up if parity == 0 else opposite(up)
    return alpha[c_dir], alpha[opposite(c_dir)]


def central(alpha, axis, parity):
    up = axis
    a_dir = up if parity == 0 else opposite(up)
    return alpha[a_dir], alpha[opposite(a_dir)]


def rising(x, n):
    r = Fraction(1)
    for k in range(n):
        r *= x + k
    return r


def adjustment(S, c, d, n):
    return (rising(S, n + 1) * rising(S - c - d, n)
            / (rising(S - c, n + 1) * rising(S - d, n)))


def critical_F(alpha, axis):
    S = sum(alpha)
    c, d = satellite(alpha, axis, 0)
    return gamma_ratio((S, S - c - d), (S - c, S - d))


def D_axis(alpha, axis):
    S = sum(alpha)
    a, b = central(alpha, axis, 0)
    return gamma_ratio((S, S), (a, b)) * critical_F(alpha, axis) ** 2


def slope_bound(horizon):
    """1/(2 C_N) for the example, and R = sum of weighted marks."""
    alpha = example(Fraction(1))
    S = sum(alpha)
    R = [Fraction(0), Fraction(0)]
    for (axis, parity, n), p in histories(alpha, horizon).items():
        if n is None:
            R[axis] += p
        else:
            c, d = satellite(alpha, axis, parity)
            R[axis] += p * adjustment(S, c, d, n)
    C = sum(dec(R[i]) * D_axis(alpha, i) for i in (0, 1))
    return 1 / (2 * C), R[0] + R[1]


def m_lower(lam, horizon, rmax=64, jmax=16):
    """A lower bound for m_N(lambda) = E Y_0, lambda > 1."""
    alpha = example(lam)
    S = float(sum(alpha))
    lf = float(lam)

    def terms(c, d, t):
        c, d, t = float(c), float(d), float(t)
        # base_j = (c)_j (d)_j / ((t)_j j!)
        base, v = [], 1.0
        for j in range(jmax + 1):
            base.append(v)
            v *= (c + j) * (d + j) / ((t + j) * (j + 1))
        return base

    def H(base, r):
        total, v = 0.0, 1.0
        for j, x in enumerate(base):
            total += v * x
            v *= (r + j) / (S + r + j)
        return total

    total = 0.0
    for (axis, parity, n), p in histories(alpha, horizon).items():
        a, b = central(alpha, axis, parity)
        c, d = satellite(alpha, axis, parity)
        c2, d2 = satellite(alpha, axis, 1 - parity)
        S_ex = sum(alpha)
        if n is None:
            bx = terms(c, d, S_ex)
        else:
            bx = terms(c, d + 1, S_ex + n + 1)
        by = terms(c2, d2, S_ex)
        a_, b_ = float(a), float(b)
        Q, s = 1.0, 0.0
        for r in range(1, rmax + 1):
            Q *= (a_ + r - 1) * (b_ + r - 1) / (S + r - 1) ** 2
            s += Q * H(bx, r) * H(by, r)
        # r > rmax: H_r >= H_{rmax+1} and Q_r >= K (r+S)^(-lambda)
        assert 0 < S - a_ < 1 and 0 < S - b_ < 1
        K = math.exp(2 * math.lgamma(S) - math.lgamma(a_) - math.lgamma(b_))
        s += (H(bx, rmax + 1) * H(by, rmax + 1) * K
              * (rmax + 1 + S) ** (1 - lf) / (lf - 1))
        total += float(p) * s
    return total


def constants():
    alpha = example(Fraction(1))
    S = sum(alpha)
    kappa = 2 * S - max(alpha[0] + alpha[2], alpha[1] + alpha[3])
    print("S =", S, " kappa =", kappa)
    print("F =", critical_F(alpha, 0).quantize(Decimal("1.000000000000")))
    print("C  =", (D_axis(alpha, 0) + D_axis(alpha, 1)).quantize(
        Decimal("1.000000000000")))
    D0 = D_axis(alpha, 0) / critical_F(alpha, 0) ** 2
    print("without satellites 1/(4 D0) =",
          (1 / (4 * D0)).quantize(Decimal("1.000000")))
    for N in (0, 2, 4, 6, 10, 14, 16):
        b, R = slope_bound(N)
        print("N = %2d   1/(2 C_N) = %s   R_N = %.9f" %
              (N, b.quantize(Decimal("1.000000000")), float(R)))
        if N == 14:
            print("         R_14 =", R)
    print("speed bounds 1/(1+2 m_N(lambda)), lower sums, floating point")
    for lam in ("101/100", "105/100", "11/10", "5/4"):
        lam_q = Fraction(lam)
        b0 = 1 / (1 + 2 * m_lower(lam_q, 0))
        b14 = 1 / (1 + 2 * m_lower(lam_q, 14))
        print("lambda = %.2f   N=0: %.7f   N=14: %.7f" % (float(lam_q), b0, b14))


# ---------------------------------------------------------------- sampling
def dirichlet(rng, params):
    g = [rng.gammavariate(float(a), 1.0) for a in params]
    s = sum(g)
    return [x / s for x in g]


def tail():
    """P(Z >= r) = (a)_r (b)_r/(S)_r^2 H_r^x H_r^y for a root mark, in d = 3,
    where x and y each have two satellites.  Sampling is over environments."""
    rng = random.Random(1)
    # order +1,+2,+3,-1,-2,-3 ; all axis sums equal to 1/5, kappa = 1
    al = [Fraction(3, 20)] * 3 + [Fraction(1, 20)] * 3
    S = sum(al)
    a, b = al[0], al[3]
    cx = [(al[1], al[4]), (al[2], al[5])]     # (x->w, w->x)
    cy = [(al[4], al[1]), (al[5], al[2])]     # (y->z, z->y)

    def H(pairs, r, jmax=60):
        S_ = float(S)
        conv = [1.0] + [0.0] * jmax
        for c, d in pairs:
            c, d = float(c), float(d)
            t, v = [], 1.0
            for j in range(jmax + 1):
                t.append(v)
                v *= (c + j) * (d + j) / ((S_ + j) * (j + 1))
            conv = [sum(conv[i] * t[m - i] for i in range(m + 1))
                    for m in range(jmax + 1)]
        total, v = 0.0, 1.0
        for m in range(jmax + 1):
            total += v * conv[m]
            v *= (r + m) / (S_ + r + m)
        return total

    # P(Z >= r) = E[p^r] E[q^r]; the two factors use disjoint rows and are
    # sampled separately.
    samples = 200000
    for side, pairs, first in (("x", cx, a), ("y", cy, b)):
        acc = {r: [0.0, 0.0] for r in (1, 2, 4, 8)}
        for _ in range(samples):
            row = dirichlet(rng, [first, pairs[0][0], pairs[1][0],
                                  S - first - pairs[0][0] - pairs[1][0]])
            back = 0.0
            for k, (c, d) in enumerate(pairs):
                back += row[1 + k] * dirichlet(rng, (d, S - d))[0]
            p = row[0] / (1 - back)
            for r in acc:
                v = p ** r
                acc[r][0] += v
                acc[r][1] += v * v
        for r, (s1, s2) in sorted(acc.items()):
            mean = s1 / samples
            se = math.sqrt(max(s2 / samples - mean ** 2, 0) / samples)
            formula = float(rising(first, r) / rising(S, r)) * H(pairs, r, 200)
            print("%s  r = %d  sampled %.6f (se %.6f)  formula %.6f"
                  % (side, r, mean, se, formula))


def paths():
    """Simulate the annealed walk (directed edge reinforcement) and test
    T_L >= L + 2 sum Y_k with root counts, d = 2 and d = 3."""
    rng = random.Random(2)
    for d, al in ((2, [2 / 9, 2 / 9, 1 / 9, 1 / 9]),
                  (3, [0.15] * 3 + [0.05] * 3)):
        S = sum(al)
        L, runs, worst, tot_y, n_y, skipped = 40, 400, None, 0, 0, 0
        for _ in range(runs):
            used, pos = {}, (0,) * d
            path = [pos]
            h = 0
            while h < L + 2 and len(path) < 200000:
                u = used.setdefault(pos, [0] * (2 * d))
                x = rng.random() * (S + sum(u))
                acc = 0.0
                for k in range(2 * d):
                    acc += al[k] + u[k]
                    if x < acc:
                        break
                u[k] += 1
                step = 1 if k < d else -1
                pos = pos[:k % d] + (pos[k % d] + step,) + pos[k % d + 1:]
                h += step
                path.append(pos)
            if h < L + 2:
                skipped += 1
                continue
            first = {}
            for t, v in enumerate(path):
                first.setdefault(sum(v), t)

            def add(v, k, s):
                return v[:k] + (v[k] + s,) + v[k + 1:]

            credit = 0
            for k in range(L - 1):
                t0 = first[k]
                o = path[t0]
                y_count = 0
                for i in range(d):
                    y = add(o, i, 1)
                    edges = {frozenset((o, y))}
                    for j in range(d):
                        if j != i:
                            edges.add(frozenset((o, add(o, j, 1))))
                            edges.add(frozenset((y, add(y, j, -1))))
                    t = t0
                    while t + 1 < len(path) and frozenset((path[t], path[t + 1])) in edges:
                        if path[t] == y and path[t + 1] == o:
                            y_count += 1
                        t += 1
                    assert t <= first[k + 2]
                credit += y_count
                tot_y += y_count
                n_y += 1
            slack = first[L] - L - 2 * credit
            worst = slack if worst is None else min(worst, slack)
        print("d = %d: %d walks to level %d (%d not reached), least slack "
              "T_L - L - 2 sum Y = %s, mean Y = %.4f"
              % (d, runs - skipped, L, skipped, worst, tot_y / max(n_y, 1)))


def strip():
    """The first-visit marks of the plane, N = 14: the expected number of
    marks with Z >= r, from the formula and from simulated strip walks
    (annealed law)."""
    alpha = example(Fraction(1))
    S = float(sum(alpha))
    al = [float(x) for x in alpha]
    N = 14
    rs = (1, 2, 4, 8)

    def H(c, d, t, r, jmax=4000):
        total, v = 0.0, 1.0
        for j in range(jmax + 1):
            total += v
            v *= (c + j) * (d + j) * (r + j) / ((t + j) * (S + r + j) * (j + 1))
        return total

    exact = {r: 0.0 for r in rs}
    for (axis, parity, n), p in histories(alpha, N).items():
        a, b = (float(x) for x in central(alpha, axis, parity))
        c, d = (float(x) for x in satellite(alpha, axis, parity))
        c2, d2 = (float(x) for x in satellite(alpha, axis, 1 - parity))
        for r in rs:
            Q = 1.0
            for k in range(r):
                Q *= (a + k) * (b + k) / (S + k) ** 2
            hx = H(c, d, S, r) if n is None else H(c, d + 1, S + n + 1, r)
            exact[r] += float(p) * Q * hx * H(c2, d2, S, r)

    rng = random.Random(3)
    runs = 300000
    acc = {r: [0, 0] for r in rs}
    for _ in range(runs):
        used = {}

        def move(i):
            u = used.setdefault(i, [0, 0, 0, 0])
            right, left = step_data(i)
            dirs = (right, left, opposite(right), opposite(left))
            w = [al[k] + u[k] for k in dirs]
            x = rng.random() * sum(w)
            for k, weight in zip(dirs, w):
                x -= weight
                if x < 0:
                    break
            u[k] += 1
            if k == right:
                return i + 1
            if k == left:
                return i - 1
            return None                          # leaves the strip

        counts = []
        live = [[0, 1, -1, 2, 0], [0, -1, 1, -2, 0]]   # x, y, w, z, count
        pos, t, lo, hi = 0, 0, 0, 0
        while True:
            new = move(pos)
            t += 1
            keep = []
            for m in live:
                x, y, w, z, _ = m
                allowed = {x: (y, w), y: (x, z), w: (x,), z: (y,)}
                if new is not None and new in allowed.get(pos, ()):
                    if pos == y and new == x:
                        m[4] += 1
                    keep.append(m)
                else:
                    counts.append(m[4])
            live = keep
            if new is None:
                break
            if (new < lo or new > hi) and t <= N:
                step = new - pos
                live.append([new, new + step, pos, new + 2 * step, 0])
            lo, hi, pos = min(lo, new), max(hi, new), new
            if not live and t >= N:
                break
        counts.extend(m[4] for m in live)
        for r in rs:
            k = sum(1 for c in counts if c >= r)
            acc[r][0] += k
            acc[r][1] += k * k
    for r in rs:
        mean = acc[r][0] / runs
        se = math.sqrt(max(acc[r][1] / runs - mean ** 2, 0) / runs)
        print("r = %d  simulated %.5f (se %.5f)  formula %.5f"
              % (r, mean, se, exact[r]))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "constants"
    {"constants": constants, "tail": tail, "paths": paths,
     "strip": strip}[what]()
