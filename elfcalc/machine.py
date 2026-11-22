"""Register machine used while *building* programs.

Tracks register contents, the value pool, an incremental one-step closure (R1)
and register allocation (LRU, never evicting protected values).
"""
from .validator import apply_op


class Machine:
    def __init__(self, puzzle):
        self.R = puzzle.registers
        self.limit = puzzle.value_limit
        self.regs = [None] * self.R
        self.where = {}               # value -> set of register indices
        self.stamp = [0] * self.R     # last-use clock per register
        self.clock = 0
        self.program = []
        self.protected = set()        # values that must not be evicted
        self.r1 = {}                  # value -> (op, a, b); superset, validated lazily
        for k, v in enumerate(puzzle.starting_values):
            self._place(k, v)
        pool = list(self.where)
        for a in pool:
            for b in pool:
                self._add_pair(a, b)
        self.remaining = set(puzzle.targets) - set(puzzle.starting_values)
        self.sticky = set()      # values evicted last (e.g. built targets)
        self.keep_targets = False
        self._targets = set(puzzle.targets)

    # ---------------------------------------------------------------- pool
    @property
    def pool(self):
        return self.where

    def has(self, v):
        return v in self.where

    def _place(self, d, v):
        old = self.regs[d]
        if old is not None:
            s = self.where[old]
            s.discard(d)
            if not s:
                del self.where[old]
        self.regs[d] = v
        self.where.setdefault(v, set()).add(d)
        self.clock += 1
        self.stamp[d] = self.clock

    def _add_pair(self, a, b):
        limit, r1 = self.limit, self.r1
        s = a + b
        if s <= limit and s not in r1:
            r1[s] = ("+", a, b)
        if a > b:
            s = a - b
            if s not in r1:
                r1[s] = ("-", a, b)
        s = a * b
        if s <= limit and s not in r1:
            r1[s] = ("*", a, b)
        if a % b == 0:
            s = a // b
            if s not in r1:
                r1[s] = ("/", a, b)

    def one_step(self, t):
        """(op, a, b) with a op b == t and a, b in pool, else None."""
        e = self.r1.get(t)
        if e is None:
            return None
        if e[1] in self.where and e[2] in self.where:
            return e
        # stale entry -> rescan the live pool
        w = self.where
        for a in w:
            b = t - a
            if b > 0 and b in w:
                e = ("+", a, b)
                break
            b = a - t
            if b > 0 and b in w:
                e = ("-", a, b)
                break
            if t % a == 0 and t // a in w:
                e = ("*", a, t // a)
                break
            if t * a in w:
                e = ("/", t * a, a)
                break
        else:
            del self.r1[t]
            return None
        self.r1[t] = e
        return e

    def cheap(self, v):
        """0 if in pool, 1 if one step away, else None."""
        if v in self.where:
            return 0
        if self.one_step(v) is not None:
            return 1
        return None

    def two_step(self, t):
        """Find y with y in R1 and t = y op c (c in pool, or y op y). Returns (y, op, a, b) or None."""
        limit = self.limit
        w = self.where
        one = self.one_step
        if t % 2 == 0:
            y = t // 2
            if one(y):
                return (y, "+", y, y)
        r = _isqrt(t)
        if r * r == t and one(r):
            return (r, "*", r, r)
        for c in list(w):
            y = t - c
            if y > 0 and one(y):
                return (y, "+", y, c)
            y = t + c
            if y <= limit and one(y):
                return (y, "-", y, c)
            y = c - t
            if y > 0 and one(y):
                return (y, "-", c, y)
            if t % c == 0:
                y = t // c
                if one(y):
                    return (y, "*", y, c)
            y = t * c
            if y <= limit and one(y):
                return (y, "/", y, c)
            if c % t == 0:
                y = c // t
                if one(y):
                    return (y, "/", c, y)
        return None

    # ---------------------------------------------------------- allocation
    def _alloc(self, keep):
        best, best_key = None, None
        for d in range(self.R):
            v = self.regs[d]
            if v is None:
                return d
            dup = len(self.where[v]) > 1
            locked = (v in keep or v in self.protected) and not dup
            # prefer: duplicates, unlocked, non-remaining-target... then LRU
            sticky = self.keep_targets and (v in self._targets or v in self.sticky)
            key = (locked, not dup, sticky, self.stamp[d])
            if best_key is None or key < best_key:
                best, best_key = d, key
        return best

    def emit(self, op, a, b):
        """Emit a op b into a register. a, b must be in the pool. Returns result."""
        res = apply_op(op, a, b)
        if res is None or res <= 0 or res > self.limit:
            raise ValueError(f"illegal emit {a}{op}{b}")
        ra = min(self.where[a], key=lambda r: -self.stamp[r])
        rb = min(self.where[b], key=lambda r: -self.stamp[r])
        d = self._alloc((a, b))
        self.program.append([op, ra, rb, d])
        self.clock += 1
        self.stamp[ra] = self.stamp[rb] = self.clock
        new = res not in self.where
        self._place(d, res)
        if new:
            for x in list(self.where):
                self._add_pair(res, x)
                self._add_pair(x, res)
        self.remaining.discard(res)
        return res

    def emit_one_step(self, t):
        e = self.one_step(t)
        if e is None:
            return False
        self.emit(*e)
        return True


def _isqrt(n):
    import math
    return math.isqrt(n)
