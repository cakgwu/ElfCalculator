"""Dependency-graph rewriting ("polish").

A finished program is lifted to the value level: the ordered list of distinct
values it computes. For every value we list *all* ways to derive it from
earlier values (a op b), not just the one the builder used. Then:

  1. drop  - remove a non-target value if every later value that used it can
             be re-derived from what remains (re-derivation, not just
             dead-code removal);
  2. merge - replace two helper values by one new value from a single
             instruction, when that keeps everything derivable;
  3. lower - registers are reassigned from scratch with liveness analysis and
             the result is replay-validated. Invalid or longer -> keep original.
"""
import math
from .validator import apply_op, is_valid

OPS = ("+", "-", "*", "/")


def _values(puzzle, program):
    """Distinct non-start values in order of first appearance."""
    regs = [None] * puzzle.registers
    for k, v in enumerate(puzzle.starting_values):
        regs[k] = v
    seen = set(puzzle.starting_values)
    order = []
    for op, i, j, d in program:
        r = apply_op(op, regs[i], regs[j])
        regs[d] = r
        if r not in seen:
            seen.add(r)
            order.append(r)
    return order


def _derivs(t, avail_list, avail_set, limit):
    """All (op, a, b) with a, b in avail_set and a op b == t."""
    out = []
    for a in avail_list:
        b = t - a
        if 0 < b <= a and b in avail_set:
            out.append(("+", a, b))
        b = a - t
        if b > 0 and b in avail_set:
            out.append(("-", a, b))
        if t % a == 0:
            b = t // a
            if a <= b and b in avail_set:
                out.append(("*", a, b))
        b = t * a
        if b <= limit and b in avail_set:
            out.append(("/", b, a))
    return out


class _Graph:
    """Values in program order, with every derivation from earlier values cached
    and indexed by operand (so a removal only re-checks the values it touches)."""

    def __init__(self, puzzle, order):
        self.p = puzzle
        self.limit = puzzle.value_limit
        self.starts = list(dict.fromkeys(puzzle.starting_values))
        self.sset = set(self.starts)
        self.order = list(order)
        self.targets = set(puzzle.targets)
        self.alld = {}
        self.users = {}
        avail = list(self.starts)
        aset = set(avail)
        for v in self.order:
            ds = _derivs(v, avail, aset, self.limit)
            self.alld[v] = ds
            for d in ds:
                for x in (d[1], d[2]):
                    self.users.setdefault(x, set()).add(v)
            avail.append(v)
            aset.add(v)

    def _ok(self, v, kept):
        s = self.sset
        for _, a, b in self.alld[v]:
            if (a in kept or a in s) and (b in kept or b in s):
                return True
        return False

    def ok_without(self, kept, removed):
        k2 = kept.difference(removed)
        touched = set()
        for r in removed:
            touched |= self.users.get(r, set())
        return all(self._ok(v, k2) for v in touched if v in k2)

    def insert_before(self, x, u, kept):
        """Insert new value x just before u; add its derivations and the new
        derivations it enables for later values."""
        i = self.order.index(u)
        before = self.starts + self.order[:i]
        bset = set(before)
        ds = _derivs(x, before, bset, self.limit)
        self.order.insert(i, x)
        self.alld[x] = ds
        for d in ds:
            for y in (d[1], d[2]):
                self.users.setdefault(y, set()).add(x)
        avail = set(before) | {x}
        added = []
        for v in self.order[i + 1:]:
            new = _derivs_using(v, x, avail, self.limit)
            for d in new:
                if d not in self.alld[v]:
                    self.alld[v].append(d)
                    added.append((v, d))
                    for y in (d[1], d[2]):
                        self.users.setdefault(y, set()).add(v)
            avail.add(v)
        return added

    def remove_inserted(self, x, added):
        self.order.remove(x)
        del self.alld[x]
        for v, d in added:
            self.alld[v].remove(d)
        for y, us in self.users.items():
            us.discard(x)
        self.users.pop(x, None)


def _derivs_using(t, x, avail, limit):
    """Derivations of t where x is one operand and the other is in avail."""
    out = []
    if t > x and (t - x) in avail:
        out.append(("+", x, t - x) if x >= t - x else ("+", t - x, x))
    if (t + x) in avail:
        out.append(("-", t + x, x))
    if x > t and (x - t) in avail:
        out.append(("-", x, x - t))
    if t % x == 0 and (t // x) in avail:
        out.append(("*", x, t // x))
    if x % t == 0 and (x // t) in avail:
        out.append(("/", x, x // t))
    if t * x <= limit and (t * x) in avail:
        out.append(("/", t * x, x))
    return out


def lower(puzzle, values):
    """Values (topologically ordered, each derivable from earlier) -> register program.
    Returns None if register pressure exceeds the machine."""
    starts = list(puzzle.starting_values)
    R = puzzle.registers
    limit = puzzle.value_limit
    avail_set = set(starts)
    avail_list = list(dict.fromkeys(starts))
    plan = []
    for v in values:
        ds = _derivs(v, avail_list, avail_set, limit)
        if not ds:
            return None
        # prefer operands produced most recently (shorter live ranges)
        pos = {x: i for i, x in enumerate(avail_list)}
        ds.sort(key=lambda d: -(min(pos[d[1]], pos[d[2]])))
        plan.append((v,) + ds[0])
        avail_set.add(v)
        avail_list.append(v)
    last_use = {}
    for k, (v, op, a, b) in enumerate(plan):
        last_use[a] = k
        last_use[b] = k
    reg_of = {}
    free = list(range(R))
    for k, v in enumerate(starts):
        if v not in reg_of:
            reg_of[v] = k
            free.remove(k)
    for v in list(reg_of):           # starts never used -> free their register
        if v not in last_use:
            free.append(reg_of.pop(v))
    free.sort(reverse=True)
    prog = []
    for k, (v, op, a, b) in enumerate(plan):
        ra, rb = reg_of[a], reg_of[b]
        for x in {a, b}:
            if last_use.get(x) == k:
                free.append(reg_of.pop(x))
        if v in reg_of:               # cannot happen (values distinct), guard anyway
            return None
        if not free:
            return None
        d = free.pop()
        prog.append([op, ra, rb, d])
        if last_use.get(v, -1) > k:
            reg_of[v] = d
        else:
            free.append(d)
    return prog


def polish(puzzle, program, merge=False, max_merge_pairs=400):
    """Return a program no longer than `program` (replay-validated)."""
    if not program:
        return program
    order = _values(puzzle, program)
    g = _Graph(puzzle, order)
    kept = set(order)
    helpers = lambda: [v for v in g.order if v in kept and v not in g.targets]

    # 1. drop: remove helpers that can be re-derived around
    changed = True
    while changed:
        changed = False
        for v in reversed(helpers()):
            if g.ok_without(kept, [v]):
                kept.discard(v)
                changed = True

    # 2. merge: two helpers -> one new value
    if merge:
        tries = 0
        changed = True
        while changed and tries < max_merge_pairs:
            changed = False
            hs = helpers()
            for i in range(len(hs)):
                for j in range(i + 1, len(hs)):
                    tries += 1
                    if tries > max_merge_pairs:
                        break
                    u, w = hs[i], hs[j]
                    new = _merge(g, kept, u, w)
                    if new is not None:
                        kept = new
                        changed = True
                        break
                if changed or tries > max_merge_pairs:
                    break

    values = [v for v in g.order if v in kept]
    prog = lower(puzzle, values)
    if prog is not None and len(prog) < len(program) and is_valid(puzzle, prog):
        return prog
    return program


def _merge(g, kept, u, w):
    """Replace helpers u, w by one new value x (one instruction from values before
    the earlier of u, w) if every kept value stays derivable."""
    if g.order.index(w) < g.order.index(u):
        u, w = w, u
    k2 = kept - {u, w}
    broken = [v for v in (g.users.get(u, set()) | g.users.get(w, set()))
              if v in k2 and not g._ok(v, k2)]
    if not broken:
        return k2  # plain double drop
    iu = g.order.index(u)
    before = g.starts + [a for a in g.order[:iu] if a in kept]
    bset = set(before)
    limit = g.limit
    v = min(broken, key=g.order.index)
    iv = g.order.index(v)
    avail = before + [a for a in g.order[iu:iv] if a in k2]
    cand = set()
    for a in avail:
        for x in (v - a, v + a, a - v):
            if 0 < x <= limit:
                cand.add(x)
        if v * a <= limit:
            cand.add(v * a)
        if v % a == 0:
            cand.add(v // a)
        if a % v == 0:
            cand.add(a // v)
    if v % 2 == 0:
        cand.add(v // 2)
    for x in cand:
        if x in bset or x in g.alld or x <= 0:
            continue
        if not _derivs(x, before, bset, limit):
            continue
        added = g.insert_before(x, u, kept)
        trial = k2 | {x}
        if all(g._ok(y, trial) for y in broken):
            return trial
        g.remove_inserted(x, added)
    return None


# --------------------------------------------------------------------------
# Rebuild-from-final-pool (large-neighbourhood step)
# --------------------------------------------------------------------------
def _r1_map(values, limit, cap=3):
    """value -> up to `cap` derivations (op, a, b) from pairs of `values`."""
    m = {}
    vals = list(values)

    def add(r, d):
        lst = m.get(r)
        if lst is None:
            m[r] = [d]
        elif len(lst) < cap:
            lst.append(d)
    for i, a in enumerate(vals):
        for b in vals[i:]:
            hi, lo = (a, b) if a >= b else (b, a)
            s = hi + lo
            if s <= limit:
                add(s, ("+", hi, lo))
            if hi > lo:
                add(hi - lo, ("-", hi, lo))
            p = hi * lo
            if p <= limit:
                add(p, ("*", hi, lo))
            if hi % lo == 0:
                add(hi // lo, ("/", hi, lo))
    return m


def _one(t, avail, r1):
    for op, a, b in r1.get(t, ()):
        if a in avail and b in avail:
            return (op, a, b)
    return None


def _two(t, avail, r1, limit):
    """t = y op c with y one step from avail (y new), c in avail (or y op y)."""
    if t % 2 == 0:
        y = t // 2
        if y not in avail and _one(y, avail, r1):
            return y, ("+", y, y)
    for c in avail:
        for y, d in ((t - c, ("+", None, c)), (t + c, ("-", None, c)), (c - t, ("-", c, None)),
                     (t // c if t % c == 0 else 0, ("*", None, c)),
                     (t * c, ("/", None, c)), (c // t if c % t == 0 else 0, ("/", c, None))):
            if 0 < y <= limit and y not in avail and _one(y, avail, r1):
                op, a, b = d
                return y, (op, y if a is None else a, y if b is None else b)
    return None


def rebuild(puzzle, program, rounds=3):
    """For each target: drop it and the helpers only it needed, then rebuild it
    at the end of the program from the final value pool in 1-2 instructions."""
    best = program
    for _ in range(rounds):
        order = _values(puzzle, best)
        starts = list(dict.fromkeys(puzzle.starting_values))
        limit = puzzle.value_limit
        r1 = _r1_map(starts + order, limit)
        g = _Graph(puzzle, order)
        kept = set(order)
        tail = []          # (value, op, a, b) appended at the end
        improved = False
        for t in sorted(set(puzzle.targets) - set(starts), key=lambda v: -order.index(v)):
            if t not in kept:
                continue
            # t must not be needed by any other kept value
            if any(u in kept and not g._ok(u, kept - {t}) for u in g.users.get(t, ())):
                continue
            k1 = kept - {t}
            changed = True
            while changed:                     # drop helpers t no longer justifies
                changed = False
                for v in reversed([v for v in g.order if v in k1 and v not in g.targets]):
                    if not g.users.get(v) or all(u not in k1 for u in g.users[v]):
                        if not any(v in (d[1], d[2]) for d in tail_derivs(tail)):
                            k1.discard(v)
                            changed = True
            saved = len(kept) - len(k1)       # includes t itself
            avail = set(starts) | k1 | {x[0] for x in tail}
            d1 = _one(t, avail, r1)
            if d1 is not None and saved > 1:
                kept = k1
                tail.append((t,) + d1)
                improved = True
                continue
            if saved > 2:
                d2 = _two(t, avail, r1, limit)
                if d2 is not None:
                    y, dt = d2
                    dy = _one(y, avail, r1)
                    kept = k1
                    tail.append((y,) + dy)
                    tail.append((t,) + dt)
                    improved = True
        if not improved:
            break
        values = [v for v in g.order if v in kept] + [x[0] for x in tail]
        prog = lower(puzzle, values)
        if prog is None or len(prog) >= len(best) or not is_valid(puzzle, prog):
            break
        best = polish(puzzle, prog)
    return best


def tail_derivs(tail):
    return [(op, a, b) for _, op, a, b in tail]


# --------------------------------------------------------------------------
# Window re-optimizer: replace internal helpers by fewer new ones
# --------------------------------------------------------------------------
def _one_from(t, S):
    """Is t one instruction from the set S?"""
    for a in S:
        b = t - a
        if 0 < b <= a and b in S:
            return True
        b = a - t
        if b > 0 and b in S:
            return True
        if t % a == 0 and t // a in S:
            return True
        if t * a in S:
            return True
    return False


def _closure(outputs, S):
    """Can every value in `outputs` be produced (in some order) from S plus each other?"""
    S = set(S)
    pending = list(outputs)
    progress = True
    while pending and progress:
        progress = False
        for o in list(pending):
            if _one_from(o, S):
                S.add(o)
                pending.remove(o)
                progress = True
    return not pending


def _helper_candidates(outputs, S, limit, cap):
    """Values y one step from S that make some output one step away."""
    cand = []
    seen = set()
    Sl = list(S)
    for o in outputs:
        for a in Sl + list(outputs):
            for y in (o - a, o + a, a - o, o * a if o * a <= limit else 0,
                      o // a if o % a == 0 else 0, a // o if a % o == 0 else 0):
                if y > 0 and y not in S and y not in seen:
                    seen.add(y)
                    if _one_from(y, S):
                        cand.append(y)
                        if len(cand) >= cap:
                            return cand
        for y in ((o // 2) if o % 2 == 0 else 0, math.isqrt(o)):
            if y > 0 and y not in S and y not in seen and _one_from(y, S):
                seen.add(y)
                cand.append(y)
    return cand


def reopt(puzzle, program, window=6, cap=300, time_limit=None):
    """Slide a window over the program's values. Inside it, the values that must
    survive are targets and values used after the window; the rest are internal
    helpers. Try to rebuild the survivors with fewer helpers (0, then 1) placed
    at the window start. Every accepted change keeps the whole program derivable;
    the final program is lowered and replay-validated."""
    import time as _t
    t0 = _t.time()
    order = _values(puzzle, program)
    g = _Graph(puzzle, order)
    kept = list(order)
    targets = set(puzzle.targets)
    starts = list(dict.fromkeys(puzzle.starting_values))
    limit = puzzle.value_limit
    i = 0
    changed_any = False
    while i < len(kept):
        if time_limit and _t.time() - t0 > time_limit:
            break
        win = kept[i:i + window]
        later = kept[i + window:]
        S = set(starts) | set(kept[:i])
        # values needed after the window: targets, and operands of later values
        # a window helper must survive if some later value has no derivation without it
        outputs = [v for v in win if v in targets]
        helpers = [v for v in win if v not in targets]
        hs = set(helpers)
        must = set()
        for v in later:
            ds = g.alld.get(v, [])
            uses = [{a, b} & hs for _, a, b in ds]
            if ds and all(uses):
                if len(ds) == 1 or len(set().union(*uses)) == 1:
                    must |= set().union(*uses)
                else:
                    must |= uses[0]
        outputs += [h for h in helpers if h in must]
        internal = [v for v in helpers if v not in outputs]
        if len(internal) < 1:
            i += 1
            continue
        best = None
        if _closure(outputs, S):
            best = []
        elif len(internal) >= 2:
            for y in _helper_candidates([o for o in outputs if not _one_from(o, S)][:3], S, limit, cap):
                if _closure(outputs, S | {y}):
                    best = [y]
                    break
        if best is not None and len(best) < len(internal):
            new_win = best + _order_outputs(outputs, S | set(best))
            trial = kept[:i] + new_win + later
            if _valid_order(trial, starts):
                kept = trial
                g = _Graph(puzzle, kept)
                changed_any = True
                continue          # re-examine the same position
        i += 1
    if not changed_any:
        return program
    prog = lower(puzzle, kept)
    if prog is not None and len(prog) < len(program) and is_valid(puzzle, prog):
        return prog
    return program


def _ops_of(v, g):
    out = set()
    for _, a, b in g.alld.get(v, []):
        out.add(a)
        out.add(b)
    return out


def _order_outputs(outputs, S):
    S = set(S)
    res = []
    pending = list(outputs)
    while pending:
        for o in list(pending):
            if _one_from(o, S):
                res.append(o)
                S.add(o)
                pending.remove(o)
                break
        else:
            return res + pending
    return res


def _valid_order(values, starts):
    S = set(starts)
    for v in values:
        if v not in S and not _one_from(v, S):
            return False
        S.add(v)
    return True
