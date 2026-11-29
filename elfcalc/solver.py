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
from bisect import bisect_left

from .machine import Machine


# Named digit kits for Builder(kit=...). Small values built first so that
# remainders and digits are one step away. 'wide' is the default.
KITS = {
    # named digit kits: chosen so one-step sums/products densely cover small values
    "dec": list(range(1, 11)) + [20, 30, 40, 50, 60, 70, 80, 90, 100],
    "pow2": list(range(1, 9)) + [16, 32, 64, 128, 256, 512],
    "sq": list(range(1, 13)) + [24, 36, 48, 72, 96, 144],
    "wide": list(range(1, 9)) + [10, 13, 17, 23, 31, 41, 53, 71, 97],
    "wide2": list(range(1, 7)) + [9, 13, 19, 28, 41, 60, 88, 129, 189, 277],
    "wide3": list(range(1, 9)) + [11, 15, 21, 29, 40, 55, 76, 105, 145, 200, 276, 381],
    "wide4": [1, 2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 56, 80, 113, 160, 226, 320],
}


class BuildError(Exception):
    """Raised when the builder cannot construct a value within its limits."""
    pass


class Builder:
    """Builds a program for one puzzle with one set of search settings.

    Works greedily over targets on a shared value pool: quick hits, two- and
    three-step closers, a backward beam search, factor moves and tree splits.
    The portfolio in optimize.py runs many Builders with different settings.
    """
    def __init__(self, puzzle, beam_width=8, weight=1.5, max_depth=200, policy="cheap",
                 gcd_seed=False, rng=None, scan_limit=48, kit=0, div_scan=64, residual=True, res_weight=0.6, closer3=True,
                 split=True, split_min=10 ** 6, split_tries=12, split_margin=0,
                 keep_targets=False, hubs=None, wide_res=False, wide_min=10 ** 10,
                 wide_keep=6, cong=0, factor_move=True, factor_min=1000,
                 joint=False, joint_owners=8, joint_min_gain=1):
        """Configure the builder.

        Args:
            puzzle (Puzzle): The puzzle to solve.
            beam_width (int): Beam width of the backward plan search.
            weight (float): Heuristic weight for quotient moves.
            max_depth (int): Maximum plan depth.
            policy (str): Target order: "cheap", "asc", "desc" or "random".
            gcd_seed (bool): Build the gcd of all targets first.
            rng (random.Random | None): Random source (default: seeded with 0).
            scan_limit (int): Maximum targets estimated per step.
            kit (int | str): Digit kit: 1..k for an int, or a named kit from KITS.
            div_scan (int): Upper bound for small-divisor moves.
            residual (bool): Enable near-product residual moves.
            res_weight (float): Heuristic weight for residual moves.
            closer3 (bool): Enable the exhaustive three-step closer.
            split (bool): Enable the tree split for large targets.
            split_min (int): Smallest value for the tree split.
            split_tries (int): Number of split bases tried.
            split_margin (int): Required gain of a split over the chain plan.
            keep_targets (bool): Evict built targets last.
            hubs (list[int] | None): Values to build before the targets.
            wide_res (bool): Enable u*w +- r near-products of two one-step values.
            wide_min (int): Smallest value for wide residual moves.
            wide_keep (int): Wide candidates kept per node.
            cong (int): Congruence search width for quotient moves (0 = off).
            factor_move (bool): Enable the exact factor move t = H * (t / H).
            factor_min (int): Smallest register value used as a factor.
            joint (bool): Enable joint helper selection across targets.
            joint_owners (int): Targets whose plans supply joint candidates.
            joint_min_gain (int): Minimum estimated gain to build a joint helper.
        """
        self.p = puzzle
        self.m = Machine(puzzle)
        self.m.keep_targets = keep_targets
        self.W = beam_width
        self.weight = weight
        self.max_depth = max_depth
        self.policy = policy
        self.gcd_seed = gcd_seed
        self.rng = rng or random.Random(0)
        self.scan_limit = scan_limit
        self.kit = kit
        self.div_scan = div_scan
        self.residual = residual
        self.res_weight = res_weight
        self._cidx = None
        self.hubs = list(hubs or [])
        self.wide_res = wide_res
        self.wide_min = wide_min
        self.wide_keep = wide_keep
        self.cong = cong
        self.factor_move = factor_move
        self.factor_min = factor_min
        self.joint = joint
        self.joint_owners = joint_owners
        self.joint_min_gain = joint_min_gain
        self._use3 = False
        self.closer3 = closer3
        self.split = split
        self.split_min = split_min
        self.split_tries = split_tries
        self.split_margin = split_margin

    # ---------------------------------------------------------------- plan
    def term_cost(self, x):
        """Cost to finish a value directly: 0, 1, 2 or (if enabled) 3 instructions.

        Args:
            x (int): Value.

        Returns:
            int | None: Instructions needed, or None if more than the closers can reach.
        """
        m = self.m
        if m.has(x):
            return 0
        if m.one_step(x) is not None:
            return 1
        if m.two_step(x) is not None:
            return 2
        return None

    def three_step(self, t):
        """Find t = u op w with u and w each in the pool or one step away.

        Args:
            t (int): Wanted value.

        Returns:
            tuple[str, int, int] | None: (op, u, w), or None.
        """
        vals, cost = self.cheap_index()
        limit = self.m.limit
        for u in vals:
            if u >= t:
                w = u - t
                if w in cost:
                    return ("-", u, w)
                if u % t == 0 and u // t in cost:
                    return ("/", u, u // t)
                continue
            w = t - u
            if w in cost:
                return ("+", u, w)
            if t % u == 0 and t // u in cost:
                return ("*", u, t // u)
            if t * u <= limit and t * u in cost:
                return ("/", t * u, u)
        return None

    def cheap_index(self):
        """Sorted list of cheap values and their cost (cached until the program changes).

        Returns:
            tuple[list[int], dict[int, int]]: Sorted values, and cost per value
            (0 = in the pool, 1 = one step away).
        """
        m = self.m
        key = len(m.program)
        if self._cidx is not None and self._cidx[0] == key:
            return self._cidx[1], self._cidx[2]
        cost = {}
        w = m.pool
        for val, (_, a, b) in m.r1.items():
            if a in w and b in w:
                cost[val] = 1
        for val in w:
            cost[val] = 0
        vals = sorted(cost)
        self._cidx = (key, vals, cost)
        return vals, cost

    def plan(self, v, width=None):
        """Backward beam search for a value.

        Reduces v step by step with quotient moves (v = q*B +- r, child q) and residual
        moves (v = p +- r, child r) until the remaining value can be finished directly.

        Args:
            v (int): Value to plan.
            width (int | None): Beam width (default: the builder's beam_width).

        Returns:
            tuple[int, int, tuple]: (estimated cost, base value, steps). The base is built
            first; the steps are then applied in reverse order.

        Raises:
            BuildError: If no plan is found.
        """
        m = self.m
        width = width or self.W
        limit = m.limit
        pool = [b for b in m.pool if b >= 2]
        maxb = max(pool + [3])
        lnb = math.log(maxb)
        wgt = self.weight
        rw = self.res_weight
        cvals, ccost = self.cheap_index()
        ncv = len(cvals)

        def h(q):
            """Heuristic remaining cost of a value inside the beam.

            Args:
                q (int): Value still to build.

            Returns:
                float: Estimated instructions (0 if q is in the pool).
            """
            if q in m.pool:
                return 0.0
            return min(wgt * math.log(q) / lnb, rw * math.log10(q))

        def near(t):
            """Cheap values closest to t (the neighbours on each side).

            Args:
                t (int): Value to look up.

            Yields:
                int: Up to two cheap values bracketing t.
            """
            i = bisect_left(cvals, t)
            if i < ncv:
                yield cvals[i]
            if i > 0:
                yield cvals[i - 1]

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
                    # congruence search: same residue class, larger remainder
                    for k in range(1, self.cong + 1):
                        if q - k >= 2:
                            rr = r + k * B
                            if rr in ccost:
                                children.append(("mul", B, q - k, rr, "+"))
                        if (q + 1 + k) * B <= limit:
                            rr = (q + 1 + k) * B - x
                            if rr in ccost:
                                children.append(("mul", B, q + 1 + k, rr, "-"))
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
                # residual moves (child = remainder r)
                if self.residual:
                    res = []
                    for A in near(x):
                        if A != x and abs(x - A) < x:
                            res.append((abs(x - A), ccost[A] + 1, ("rsum", A, 0, "-" if A > x else "+")))
                    for X in pool:
                        if X * X > x * 4 and X > x:
                            continue
                        for y in near(x // X):
                            for yy in (y,):
                                p = X * yy
                                if yy < 2 or p > limit or p == x:
                                    continue
                                r = abs(x - p)
                                if r >= x:
                                    continue
                                res.append((r, ccost[yy] + 2, ("res", X, yy, "-" if p > x else "+")))
                    if self.wide_res and x >= self.wide_min:
                        wide = []
                        for u in cvals:
                            if u < 2 or u * u > x:
                                continue
                            for w2 in near(x // u):
                                p = u * w2
                                if w2 < 2 or p > limit or p == x:
                                    continue
                                c = ccost[u] + ccost[w2] + 2
                                if u in m.pool or w2 in m.pool:
                                    continue  # already covered by the X*y move
                                wide.append((abs(x - p), c, ("res2", u, w2, "-" if p > x else "+")))
                        wide.sort()
                        res.extend(wide[:self.wide_keep])
                    for r, c, step in res:
                        ng = g + c
                        if best is not None and ng >= best[0]:
                            continue
                        old = cand.get(r)
                        if old is None or ng < old[1]:
                            cand[r] = (ng + h(r), ng, r, steps + (step,))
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
        """Protect values from eviction.

        Args:
            values (list[int]): Values to protect.

        Returns:
            list[int]: The values that were newly protected (to undo later).
        """
        added = [x for x in values if x not in self.m.protected]
        self.m.protected.update(added)
        return added

    def _unprotect(self, added):
        """Undo a _protect call.

        Args:
            added (list[int]): Values returned by _protect.

        Returns:
            None
        """
        self.m.protected.difference_update(added)

    def build(self, v, depth=0):
        """Build a value into the machine using the cheapest method found.

        Tries, in order: already present, one step, two steps, three steps, the exact
        factor move, the tree split, and the beam plan.

        Args:
            v (int): Value to build.
            depth (int): Recursion depth (guards against runaway recursion).

        Returns:
            None

        Raises:
            BuildError: If the recursion gets too deep or no plan exists.
        """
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
        if self.closer3:
            t3 = self.three_step(v)
            if t3 is not None:
                op, u, w = t3
                extra = []
                for z in (u, w):
                    e = None if m.has(z) else m.one_step(z)
                    if e:
                        extra += [e[1], e[2]]
                added = self._protect([z for z in [u, w] + extra if m.has(z)])
                try:
                    for z in (u, w):
                        if not m.has(z):
                            self.build(z, depth + 1)
                        if z not in m.protected:
                            m.protected.add(z)
                            added.append(z)
                    m.emit(op, u, w)
                finally:
                    self._unprotect(added)
                return
        self._use3 = self.closer3
        try:
            cost, base, steps = self.plan(v)
        finally:
            self._use3 = False
        if self.factor_move and depth < 6:
            fm = self.best_factor(v, cost)
            if fm is not None:
                H, q = fm
                added = self._protect([H])
                try:
                    self.build(q, depth + 1)
                    if not m.has(H):
                        self.build(H, depth + 1)
                    m.emit("*", q, H)
                finally:
                    self._unprotect(added)
                return
        if self.split and depth < 4 and v > self.split_min:
            sp = self.best_split(v, cost)
            if sp is not None:
                self.build_split(v, sp, depth)
                return
        self.replay(base, steps, depth)

    def best_factor(self, v, chain_cost):
        """Best exact factor move v = H * (v / H) with H a register value.

        Args:
            v (int): Value to build.
            chain_cost (int): Cost of the beam plan, which the move must beat.

        Returns:
            tuple[int, int] | None: (H, q) with v == H * q, or None.
        """
        m = self.m
        best = None
        for H in m.pool:
            if H >= self.factor_min and H < v and v % H == 0:
                q = v // H
                try:
                    c = 1 + self.est(q)
                except BuildError:
                    continue
                if c < chain_cost and (best is None or c < best[0]):
                    best = (c, H, q)
        return None if best is None else best[1:]

    def best_split(self, v, chain_cost):
        """Best tree split v = q*B +- r with B a mid-sized register value.

        Args:
            v (int): Value to build.
            chain_cost (int): Cost of the beam plan, which the split must beat.

        Returns:
            tuple[int, int, int, str] | None: (B, q, r, sign), or None.
        """
        m = self.m
        lv = math.log(v)
        cands = [B for B in m.pool if B >= 2 and 0.25 * lv <= math.log(B) <= 0.75 * lv]
        if not cands:
            return None
        cands.sort(key=lambda B: abs(math.log(B) - 0.5 * lv))
        best = None
        for B in cands[:self.split_tries]:
            q, r = divmod(v, B)
            opts = [(q, r, "+")]
            if r and (q + 1) * B <= m.limit:
                opts.append((q + 1, B - r, "-"))
            for qq, rr, sign in opts:
                try:
                    c = 1 + self.est(qq) + (self.est(rr) + 1 if rr else 0)
                except BuildError:
                    continue
                if c < chain_cost - self.split_margin and (best is None or c < best[0]):
                    best = (c, B, qq, rr, sign)
        return None if best is None else best[1:]

    def est(self, x):
        """Estimated cost of building a value from the current pool.

        Args:
            x (int): Value.

        Returns:
            int: Estimated instructions.

        Raises:
            BuildError: If no plan exists.
        """
        if self.m.has(x):
            return 0
        t = self.term_cost(x)
        if t is not None:
            return t
        return self.plan(x, width=max(2, self.W // 2))[0]

    def build_split(self, v, sp, depth):
        """Execute a tree split: build q and r, then emit q*B and +- r.

        Args:
            v (int): Value being built.
            sp (tuple[int, int, int, str]): Split from best_split (B, q, r, sign).
            depth (int): Recursion depth.

        Returns:
            None
        """
        m = self.m
        B, q, r, sign = sp
        added = self._protect([B])
        try:
            self.build(q, depth + 1)
            m.protected.add(q)
            if r:
                self.build(r, depth + 1)
                m.protected.add(r)
            for z in (B,):
                if not m.has(z):
                    self.build(z, depth + 1)
            if not m.has(q):
                self.build(q, depth + 1)
            p = m.emit("*", q, B)
            if r:
                if not m.has(r):
                    m.protected.add(p)
                    self.build(r, depth + 1)
                m.emit(sign, p, r)
        finally:
            for z in (q, r):
                if z not in added:
                    m.protected.discard(z)
            self._unprotect(added)

    def replay(self, base, steps, depth=0):
        """Execute a beam plan forward: build the base, then apply each step.

        Args:
            base (int): Value the plan starts from.
            steps (tuple): Plan steps (kind, B, rr, sign), applied in reverse order.
            depth (int): Recursion depth.

        Returns:
            int: The value produced by the last step.
        """
        m = self.m
        keep = [base] + [s[1] for s in steps if s[0] in ("mul", "res", "res2", "rsum")] \
            + [s[2] for s in steps if s[2]]
        extra = []
        for k in keep:  # also keep the operands of one-step values we will build
            if not m.has(k):
                e = m.one_step(k)
                if e is not None:
                    extra += [e[1], e[2]]
        added = self._protect([k for k in keep + extra if m.has(k)])
        try:
            self.build(base, depth + 1)
            acc = base
            for kind, B, rr, sign in reversed(steps):
                m.protected.add(acc)
                if kind in ("res", "res2", "rsum"):
                    if kind in ("res", "res2"):
                        for z in (B, rr):
                            if not m.has(z):
                                self.build(z, depth + 1)
                        p = m.emit("*", B, rr)
                    else:
                        if not m.has(B):
                            self.build(B, depth + 1)
                        p = B
                    m.protected.add(p)
                    nxt = m.emit(sign, p, acc)
                    if p not in added:
                        m.protected.discard(p)
                    if acc not in added:
                        m.protected.discard(acc)
                    acc = nxt
                    continue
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
        """Pick the next target according to the policy.

        Returns:
            int: The chosen remaining target.
        """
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
        """Build the digit kit and keep it resident.

        Args:
            k (int | str): 1..k for an int, or a named kit from KITS.

        Returns:
            None
        """
        m = self.m
        vals = KITS[k] if isinstance(k, str) else list(range(1, k + 1))
        vals = [x for x in vals if x <= m.limit]
        for x in vals:
            if not m.has(x):
                self.build(x)
        self._protect(vals)  # kit values stay resident

    # ------------------------------------------------------------ joint search
    def _ok_new(self, y):
        """Check whether a value is a new one-step helper.

        Args:
            y (int): Candidate helper.

        Returns:
            bool: True if y is in range, not in the pool, and one step away.
        """
        m = self.m
        return 0 < y <= m.limit and y not in m.pool and m.one_step(y) is not None

    def _two_step_all(self, t, cap=8):
        """All helpers that would make t one step away.

        Args:
            t (int): Target.
            cap (int): Maximum number of helpers returned.

        Returns:
            set[int]: Helpers y (one step from the pool, not in it).
        """
        m = self.m
        out = set()
        if t % 2 == 0 and self._ok_new(t // 2):
            out.add(t // 2)
        r = math.isqrt(t)
        if r * r == t and self._ok_new(r):
            out.add(r)
        for c in m.pool:
            for y in (t - c, t + c, c - t, t // c if t % c == 0 else 0, t * c,
                      c // t if c % t == 0 else 0):
                if self._ok_new(y):
                    out.add(y)
                    if len(out) >= cap:
                        return out
        return out

    def _one_with(self, t, h):
        """Check whether t would be one step away if h were added to the pool.

        Args:
            t (int): Target.
            h (int): Hypothetical new value.

        Returns:
            bool: True if t is then one instruction away.
        """
        m = self.m
        w = m.pool
        if m.one_step(t) is not None:
            return True
        if t == 2 * h or t == h * h or t == 1:
            return True
        return ((t - h) in w or (h - t) in w or (t % h == 0 and t // h in w)
                or (t * h) in w or (h % t == 0 and h // t in w) or (t + h) in w)

    def _two_with(self, t, h):
        """Check whether t would be at most two steps away with h added.

        Args:
            t (int): Target.
            h (int): Hypothetical new value.

        Returns:
            int | None: 1 or 2 instructions, or None if further.
        """
        m = self.m
        if self._one_with(t, h):
            return 1
        lim = m.limit
        for c in list(m.pool) + [h]:
            for y in (t - c, t + c, c - t, t // c if t % c == 0 else 0, t * c,
                      c // t if c % t == 0 else 0):
                if 0 < y <= lim and self._one_with(y, h):
                    return 2
        return None

    def _plan_helpers(self, plan):
        """First values a plan would create (candidate shared helpers).

        Args:
            plan (tuple[int, int, tuple]): Result of plan().

        Returns:
            list[int]: Candidate helper values.
        """
        m = self.m
        _, base, steps = plan
        out = []
        if not m.has(base) and m.one_step(base) is not None:
            out.append(base)
        acc = base
        for kind, B, rr, sign in reversed(steps[-2:]):
            if kind in ("res", "res2"):
                for z in (B, rr):
                    if not m.has(z) and m.one_step(z) is not None:
                        out.append(z)
                if m.has(B) and m.has(rr) and B * rr <= m.limit:
                    out.append(B * rr)
            elif kind == "mul" and m.has(B) and m.has(acc) and acc * B <= m.limit:
                out.append(acc * B)
            if rr and kind not in ("res", "res2", "rsum") and not m.has(rr) \
                    and m.one_step(rr) is not None:
                out.append(rr)
            break
        return out

    def _joint_step(self):
        """Build the helper that helps the most remaining targets, if one pays.

        Level 1: a helper that makes several targets one step away. Level 2: a helper
        from the cheapest plans, scored by how many other targets it brings within two
        steps.

        Returns:
            bool: True if a helper was built; False to fall back to normal target choice.
        """
        m = self.m
        rem = sorted(m.remaining)
        if len(rem) > self.scan_limit:
            rem = sorted(self.rng.sample(rem, self.scan_limit))
        # level 1: a helper that makes several targets one step away
        count = {}
        for t in rem:
            for y in self._two_step_all(t):
                count[y] = count.get(y, 0) + 1
        if count:
            h, c = max(count.items(), key=lambda kv: (kv[1], -kv[0]))
            if c >= 2:
                self.build(h)
                return True
        # level 2: helpers on the cheapest plans, scored over all targets
        plans = {}
        for t in rem:
            if m.two_step(t) is not None:
                continue
            try:
                plans[t] = self.plan(t, width=max(2, self.W // 2))
            except BuildError:
                continue
        if not plans:
            return False
        owners = sorted(plans, key=lambda t: plans[t][0])[:self.joint_owners]
        best = None
        for owner in owners:
            for h in self._plan_helpers(plans[owner]):
                if not self._ok_new(h):
                    continue
                gain = 0
                for t, pl in plans.items():
                    if t == owner or pl[0] <= 2:
                        continue
                    k = self._two_with(t, h)
                    if k is not None:
                        gain += pl[0] - k
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, h)
        if best is not None and best[0] >= self.joint_min_gain:
            self.build(best[1])
            return True
        return False

    def solve(self):
        """Build the full program for the puzzle.

        Returns:
            list[list]: Instructions [op, i, j, d] covering every target.

        Raises:
            BuildError: If a target cannot be built or the program exceeds 4,096 instructions.
        """
        m = self.m
        if self.gcd_seed and m.remaining:
            g = reduce(gcd, m.remaining)
            if g > 1:
                self.build(g)
        if self.kit:
            self.build_kit(self.kit)
        for H in sorted(self.hubs):
            if m.remaining and not m.has(H):
                self.build(H)
        if self.hubs:
            self._protect([H for H in self.hubs if m.has(H)])
        while m.remaining:
            progress = True
            while progress and m.remaining:
                progress = False
                for t in sorted(m.remaining):
                    if t in m.remaining and m.emit_one_step(t):
                        progress = True
            if not m.remaining:
                break
            if not (self.joint and self._joint_step()):
                self.build(self._choose())
            if len(m.program) > 4096:
                raise BuildError("program too long")
        return m.program
