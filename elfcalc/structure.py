"""Hidden-structure detection.

Many puzzles are generated from hidden values H: several targets are
near-multiples t = k*H + e with small k and small e (approximate common
divisor), or exact multiples (gcd). Building H first ("hub") makes each
related target ~2-4 instructions via the residual move t = H*k +/- e.
"""
from fractions import Fraction
from math import gcd


def _cover(H, targets, kmax, tol):
    out = []
    for t in targets:
        k = (t + H // 2) // H
        if 1 <= k <= kmax:
            e = abs(t - k * H)
            if e <= tol:
                out.append(t)
    return out


def find_hubs(puzzle, kmax=256, tol=2000, min_cover=3, max_hubs=6, min_hub=10 ** 4):
    """Return a list of hub values, best first."""
    starts = set(puzzle.starting_values)
    T = sorted(t for t in set(puzzle.targets) - starts if t >= min_hub)
    if len(T) < min_cover:
        return []
    cands = set()
    n = len(T)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = T[i], T[j]
            g = gcd(a, b)
            if g >= min_hub and g not in starts:
                cands.add(g)
            f = Fraction(a, b).limit_denominator(kmax)
            num, den = f.numerator, f.denominator
            if num:
                H = (b + den // 2) // den
                if H >= min_hub and H >= 50 * tol and abs(a - num * H) <= tol:
                    cands.add(H)
    scored = []
    for H in cands:
        cov = _cover(H, T, kmax, tol)
        if len(cov) >= min_cover:
            scored.append((len(cov), -H, H, frozenset(cov)))
    scored.sort(reverse=True)
    hubs, covered = [], set()
    for c, _, H, cov in scored:
        new = cov - covered
        if len(new) >= min_cover and H not in puzzle.targets:
            hubs.append(H)
            covered |= cov
        if len(hubs) >= max_hubs:
            break
    return hubs


def find_factor_hubs(puzzle, min_factor=1000, min_cover=2, max_hubs=12):
    """Exact shared factors of any size (no limit on the cofactor).

    Candidates are pairwise gcds of targets (and gcds of those gcds, so a factor
    shared by many targets is found even when pairs share more). A hub is kept
    if it divides at least `min_cover` targets that no earlier hub already
    covers better. Returns hubs smallest first (so small hubs can help build
    the larger ones)."""
    from math import gcd
    starts = set(puzzle.starting_values)
    T = sorted(t for t in set(puzzle.targets) - starts if t >= min_factor)
    cands = set()
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            g = gcd(T[i], T[j])
            if g >= min_factor and g not in (T[i], T[j]):
                cands.add(g)
    for g in list(cands):           # gcds of gcds: factors shared more widely
        for h in list(cands):
            k = gcd(g, h)
            if k >= min_factor:
                cands.add(k)
    scored = []
    for H in cands:
        cov = frozenset(t for t in T if t % H == 0 and t != H)
        if len(cov) >= min_cover:
            # value: digits saved ~ log10(H) per covered target beyond the first
            scored.append(((len(cov) - 1) * len(str(H)), H, cov))
    scored.sort(reverse=True)
    hubs, chosen = [], []
    for score, H, cov in scored:
        if H in puzzle.targets or H in starts:
            continue
        # redundant: a factor of an already chosen hub that covers the same targets
        if any(cov <= cov2 and H2 % H == 0 for H2, cov2 in chosen):
            continue
        hubs.append(H)
        chosen.append((H, cov))
        if len(hubs) >= max_hubs:
            break
    return sorted(hubs)
