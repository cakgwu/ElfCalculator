"""Program builder.

Greedy over targets on a shared value pool:
  1. quick hits  - any remaining target one instruction away is emitted at once
  2. two-step    - t = y op c where y is one step away
  3. backward beam search - peel t = q*B +/- r (B a pool value, 2 by doubling,
     or q itself by squaring) until q is cheap; then replay forward.
Every intermediate joins the pool, so later targets reuse earlier work.
"""
import math
import random
from math import gcd
from functools import reduce

from .machine import Machine


class BuildError(Exception):
    pass


class Builder:
    def __init__(self, puzzle, beam_width=8, weight=1.5, max_depth=200, policy="cheap",
                 gcd_seed=False, rng=None, scan_limit=48, kit=0, div_scan=64):
        self.p = puzzle
        self.m = Machine(puzzle)
        self.W = beam_width
        self.weight = weight
        self.max_depth = max_depth
        self.policy = policy
        self.gcd_seed = gcd_seed
        self.rng = rng or random.Random(0)
        self.scan_limit = scan_limit
        self.kit = kit
        self.div_scan = div_scan

    # ---------------------------------------------------------------- plan
    def term_cost(self, x):
        m = self.m
        if m.has(x):
            return 0
        if m.one_step(x) is not None:
            return 1
        if m.two_step(x) is not None:
            return 2
        return None

    def plan(self, v, width=None):
        """Backward beam search. Returns (cost, base, steps) - steps applied in reverse."""
        m = self.m
        width = width or self.W
        limit = m.limit
        pool = [b for b in m.pool if b >= 2]
        maxb = max(pool + [3])
        lnb = math.log(maxb)
        wgt = self.weight

        def h(q):
            return 0.0 if q in m.pool else wgt * math.log(q) / lnb

        best = None
        frontier = [(0, v, ())]
        for _ in range(self.max_depth):
            cand = {}
            for g, x, steps in frontier:
                if best is not None and g + 1 >= best[0]:
                    continue
                if x != v or g > 0:
                    t = self.term_cost(x)
                    if t is not None:
                        if best is None or g + t < best[0]:
                            best = (g + t, x, steps)
                        continue
                children = []
                for B in pool:
                    if B * 2 > x + B:  # q would be < 2 for both options
                        continue
                    q, r = divmod(x, B)
                    children.append(("mul", B, q, r, "+"))
                    if r and (q + 1) * B <= limit:
                        children.append(("mul", B, q + 1, B - r, "-"))
                # small exact divisors that are one step away (cost +1 to build)
                for d in range(3, self.div_scan):
                    if x % d == 0 and d not in m.pool and x // d >= 2:
                        if m.one_step(d) is not None:
                            children.append(("mulb", d, x // d, 0, "+"))
                if 2 not in m.pool and x >= 4:
                    q, r = divmod(x, 2)
                    children.append(("dbl", 2, q, r, "+"))
                    if r and (q + 1) * 2 <= limit:
                        children.append(("dbl", 2, q + 1, 1, "-"))
                s = math.isqrt(x)
                if s >= 2:
                    children.append(("sq", 0, s, x - s * s, "+"))
                    if (s + 1) * (s + 1) <= limit and (s + 1) * (s + 1) != x:
                        children.append(("sq", 0, s + 1, (s + 1) * (s + 1) - x, "-"))
                for kind, B, q, rr, sign in children:
                    if q < 2 or q >= x:
                        continue
                    if rr == 0:
                        if sign == "-":
                            continue
                        c = 2 if kind == "mulb" else 1
                    else:
                        rc = m.cheap(rr)
                        if rc is None:
                            continue
                        c = 2 + rc
                    ng = g + c
                    if best is not None and ng >= best[0]:
                        continue
                    old = cand.get(q)
                    if old is None or ng < old[1]:
                        cand[q] = (ng + h(q), ng, q, steps + ((kind, B, rr, sign),))
            if not cand:
                break
            ranked = sorted(cand.values(), key=lambda s: (s[0], s[2]))[:width]
            frontier = [(s[1], s[2], s[3]) for s in ranked]
        if best is None:
            raise BuildError(f"no plan for {v}")
        return best

    # --------------------------------------------------------------- build
    def _protect(self, values):
        added = [x for x in values if x not in self.m.protected]
        self.m.protected.update(added)
        return added

    def _unprotect(self, added):
        self.m.protected.difference_update(added)

    def build(self, v, depth=0):
        m = self.m
        if m.has(v):
            return
        if depth > 8:
            raise BuildError("recursion too deep")
        if m.emit_one_step(v):
            return
        ts = m.two_step(v)
        if ts is not None:
            y, op, a, b = ts
            added = self._protect([a, b])
            try:
                self.build(y, depth + 1)
                for z in (a, b):
                    if not m.has(z):
                        self.build(z, depth + 1)
                m.emit(op, a, b)
            finally:
                self._unprotect(added)
            return
        _, base, steps = self.plan(v)
        self.replay(base, steps, depth)

    def replay(self, base, steps, depth=0):
        m = self.m
        keep = [base] + [s[1] for s in steps if s[0] == "mul"] + [s[2] for s in steps if s[2]]
        added = self._protect([k for k in keep if m.has(k)])
        try:
            self.build(base, depth + 1)
            acc = base
            for kind, B, rr, sign in reversed(steps):
                m.protected.add(acc)
                if rr and not m.has(rr):
                    self.build(rr, depth + 1)
                if kind in ("mul", "mulb"):
                    if not m.has(B):
                        self.build(B, depth + 1)
                    nxt = m.emit("*", acc, B)
                elif kind == "dbl":
                    nxt = m.emit("+", acc, acc)
                else:
                    nxt = m.emit("*", acc, acc)
                if acc not in added:
                    m.protected.discard(acc)
                acc = nxt
                if rr:
                    if not m.has(rr):
                        m.protected.add(acc)
                        self.build(rr, depth + 1)
                        m.protected.discard(acc)
                    acc = m.emit(sign, acc, rr)
        finally:
            self._unprotect(added)
        return acc

    # --------------------------------------------------------------- solve
    def _choose(self):
        m = self.m
        rem = sorted(m.remaining)
        if self.policy == "asc":
            return rem[0]
        if self.policy == "desc":
            return rem[-1]
        if self.policy == "random":
            return self.rng.choice(rem)
        # "cheap": cheapest estimated target first (ties -> smaller value)
        if len(rem) > self.scan_limit:
            rem = sorted(self.rng.sample(rem, self.scan_limit))
        best, best_c = None, None
        for t in rem:
            if m.two_step(t) is not None:
                return t
        for t in rem:
            try:
                c = self.plan(t, width=max(2, self.W // 2))[0]
            except BuildError:
                continue
            if best_c is None or c < best_c:
                best, best_c = t, c
        return best if best is not None else rem[0]

    def build_kit(self, k):
        """Seed small values 1..k so that remainders/digits become one-step values.
        Pays ~k instructions up front; worth it when many large targets remain."""
        m = self.m
        if k <= 0 or k > m.limit:
            return
        for x in range(1, k + 1):
            if not m.has(x):
                self.build(x)
        self._protect(list(range(1, k + 1)))  # kit values stay resident

    def solve(self):
        m = self.m
        if self.gcd_seed and m.remaining:
            g = reduce(gcd, m.remaining)
            if g > 1:
                self.build(g)
        if self.kit:
            self.build_kit(self.kit)
        while m.remaining:
            progress = True
            while progress and m.remaining:
                progress = False
                for t in sorted(m.remaining):
                    if t in m.remaining and m.emit_one_step(t):
                        progress = True
            if not m.remaining:
                break
            self.build(self._choose())
            if len(m.program) > 4096:
                raise BuildError("program too long")
        return m.program
