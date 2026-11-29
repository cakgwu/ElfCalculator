"""Register machine used while *building* programs.

Tracks register contents, the value pool, an incremental one-step closure (R1)
and register allocation (LRU, never evicting protected values).
"""
from .validator import apply_op


class Machine:
    """Register machine used while building a program.

    Tracks register contents, the pool of available values, an incremental one-step
    closure (R1) and register allocation. Every emitted instruction is legal by
    construction.

    Attributes:
        R (int): Number of registers.
        limit (int): Value limit of the puzzle.
        regs (list[int | None]): Value per register (None = undefined).
        where (dict[int, set[int]]): Registers that currently hold each value.
        stamp (list[int]): Last-use clock per register (for LRU eviction).
        clock (int): Logical time, advanced on every register use.
        program (list[list]): Instructions emitted so far.
        protected (set[int]): Values that must not be evicted.
        r1 (dict[int, tuple[str, int, int]]): Superset of values one instruction away,
            with a recipe each. Validated lazily against the live pool.
        remaining (set[int]): Targets not produced yet.
    """
    def __init__(self, puzzle):
        """Load the starting values and build the initial one-step closure.

        Args:
            puzzle (Puzzle): The puzzle to build for.
        """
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
        """Values currently held in some register.

        Returns:
            dict[int, set[int]]: Value -> registers holding it (usable as a set of values).
        """
        return self.where

    def has(self, v):
        """Check whether a value is in a register.

        Args:
            v (int): Value.

        Returns:
            bool: True if some register holds v.
        """
        return v in self.where

    def _place(self, d, v):
        """Write a value into a register and update the bookkeeping.

        Args:
            d (int): Destination register.
            v (int): Value to store.

        Returns:
            None
        """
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
        """Add the results of a op b (all four ops) to the one-step closure.

        Args:
            a (int): First operand (in the pool).
            b (int): Second operand (in the pool).

        Returns:
            None
        """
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
        """Find one instruction that produces t from values in registers.

        Args:
            t (int): Wanted value.

        Returns:
            tuple[str, int, int] | None: (op, a, b) with a op b == t and a, b in the pool,
            or None if t is not one step away.
        """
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
        """Cost class of a value: in a register, one step away, or neither.

        Args:
            v (int): Value.

        Returns:
            int | None: 0 if in the pool, 1 if one step away, otherwise None.
        """
        if v in self.where:
            return 0
        if self.one_step(v) is not None:
            return 1
        return None

    def two_step(self, t):
        """Find a two-instruction construction of t.

        Looks for t = y op c with y one step away and c in the pool, plus y + y and y * y.

        Args:
            t (int): Wanted value.

        Returns:
            tuple[int, str, int, int] | None: (y, op, a, b), where y is built first and
            then a op b == t; or None.
        """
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
        """Choose a destination register.

        Prefers an empty register, then a duplicate copy, then an unprotected value,
        then the least recently used one.

        Args:
            keep (tuple[int, ...]): Values the current instruction reads (not evicted).

        Returns:
            int: Register index.
        """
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
        """Emit one instruction a op b into a newly allocated register.

        Args:
            op (str): "+", "-", "*" or "/".
            a (int): Left operand value (must be in the pool).
            b (int): Right operand value (must be in the pool).

        Returns:
            int: The result value.

        Raises:
            ValueError: If the operation is illegal or exceeds the value limit.
        """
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
        """Emit t in one instruction if it is one step away.

        Args:
            t (int): Wanted value.

        Returns:
            bool: True if an instruction was emitted.
        """
        e = self.one_step(t)
        if e is None:
            return False
        self.emit(*e)
        return True


def _isqrt(n):
    """Integer square root.

    Args:
        n (int): Non-negative integer.

    Returns:
        int: floor(sqrt(n)).
    """
    import math
    return math.isqrt(n)
