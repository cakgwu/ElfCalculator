"""Recombination: pick the fewest values from the union of many programs.

Every program for a puzzle is lifted to the set of values it computes. The
union of those sets is a "recipe graph": each value has every one-instruction
derivation (a op b) whose operands are also in the union or are starting values.
A mixed-integer program then chooses the smallest set of values that

  * contains every missing target,
  * gives each chosen value at least one derivation whose operands are chosen
    (or are starting values),
  * has no cycles (lazy cycle cuts are added until the choice can be ordered).

The chosen values are ordered, lowered to registers and replay-validated.
Different programs often share good partial results, so the union can contain
a shorter program than any single one ("recombine instead of only re-running").

Solver: scipy.optimize.milp (HiGHS). Install with `pip install scipy`.
"""
import json
import math
import time

from .rewrite import _one_from, _values, lower
from .submission import load_submission
from .validator import is_valid

try:  # optional dependency
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    HAVE_SCIPY = True
except ImportError:  # pragma: no cover - depends on the user's environment
    HAVE_SCIPY = False


def value_pool(puzzle, programs):
    """Union of the values computed by several programs.

    Args:
        puzzle (Puzzle): The puzzle.
        programs (list[list[list]]): Valid programs for this puzzle.

    Returns:
        set[int]: Values computed by any program (starting values excluded).
    """
    starts = set(puzzle.starting_values)
    pool = set()
    for prog in programs:
        pool.update(v for v in _values(puzzle, prog) if v not in starts)
    return pool


def build_pools(puzzles, paths, log=print):
    """Read many program files and keep, per puzzle, the union of valid values.

    Only value sets are kept, not the programs, so dozens of 2 MB submission files
    fit in memory. Invalid programs are skipped (they would add illegal values).

    Args:
        puzzles (list[Puzzle]): All puzzles.
        paths (list[str]): Submission CSVs and/or best-store JSON files.
        log (callable): Progress printer.

    Returns:
        tuple[dict[str, set[int]], dict[str, list]]: (value pool per puzzle id,
        shortest valid program seen per puzzle id).
    """
    by_id = {p.id: p for p in puzzles}
    pools = {p.id: set() for p in puzzles}
    best = {}
    for path in paths:
        try:
            if path.lower().endswith(".json"):
                with open(path, encoding="utf-8") as f:
                    progs = json.load(f)
            else:
                progs = load_submission(path)
        except (ValueError, OSError) as e:
            log(f"{path}: cannot read ({e}) - skipped")
            continue
        ok = bad = 0
        for pid, prog in progs.items():
            p = by_id.get(pid)
            if p is None:
                continue
            if not is_valid(p, prog):
                bad += 1
                continue
            ok += 1
            pools[pid].update(_values(p, prog))
            if pid not in best or len(prog) < len(best[pid]):
                best[pid] = prog
        log(f"{path}: {ok} valid programs" + (f", {bad} invalid skipped" if bad else ""))
    for p in puzzles:
        pools[p.id] -= set(p.starting_values)
    return pools, best


def recipe_edges(puzzle, pool):
    """All one-instruction derivations inside the pool.

    Args:
        puzzle (Puzzle): The puzzle (starting values, value limit).
        pool (set[int]): Candidate values (starting values excluded).

    Returns:
        dict[int, list[tuple[str, int, int]]]: For each value v, every (op, a, b)
        with a op b == v, a and b in pool or starting values, a != v and b != v.
    """
    limit = puzzle.value_limit
    avail = set(pool) | set(puzzle.starting_values)
    av = sorted(avail)
    edges = {}
    for v in pool:
        out = []
        for a in av:
            if a != v:
                b = v - a                       # a + b = v
                if 0 < b <= a and b != v and b in avail:
                    out.append(("+", a, b))
                b = a - v                       # a - b = v
                if b > 0 and b != v and b in avail:
                    out.append(("-", a, b))
                if v % a == 0:                  # a * b = v
                    b = v // a
                    if a <= b and b != v and b in avail:
                        out.append(("*", a, b))
                if a % v == 0 and a <= limit:   # a / b = v
                    b = a // v
                    if b != v and b in avail:
                        out.append(("/", a, b))
        edges[v] = out
    return edges


def _prune_unreachable(puzzle, edges):
    """Drop values that can never be built from the starting values.

    Args:
        puzzle (Puzzle): The puzzle.
        edges (dict[int, list[tuple[str, int, int]]]): Recipe graph (changed in place).

    Returns:
        dict[int, list[tuple[str, int, int]]]: The same dictionary, restricted to
        reachable values and edges whose operands are reachable.
    """
    built = set(puzzle.starting_values)
    pending = set(edges)
    progress = True
    while progress:
        progress = False
        for v in list(pending):
            if any(a in built and b in built for _, a, b in edges[v]):
                built.add(v)
                pending.discard(v)
                progress = True
    for v in pending:
        del edges[v]
    for v in edges:
        edges[v] = [e for e in edges[v] if e[1] in built and e[2] in built]
    return edges


def _order(puzzle, chosen):
    """Put chosen values into an order where each is one step from earlier ones.

    Args:
        puzzle (Puzzle): The puzzle.
        chosen (set[int]): Chosen values.

    Returns:
        list[int] | None: A valid order, or None if some value cannot be placed.
    """
    S = set(puzzle.starting_values)
    pending = sorted(chosen)
    order = []
    while pending:
        nxt = [v for v in pending if _one_from(v, S)]
        if not nxt:
            return None
        for v in nxt:
            S.add(v)
            order.append(v)
        pending = [v for v in pending if v not in S]
    return order


def _stuck(puzzle, chosen, edges):
    """Chosen values that cannot be placed in any valid order (a cycle).

    Args:
        puzzle (Puzzle): The puzzle.
        chosen (set[int]): Chosen values.
        edges (dict[int, list[tuple[str, int, int]]]): Recipe graph.

    Returns:
        set[int]: Values that are only supported through each other (empty if the
        choice is a valid program).
    """
    S = set(puzzle.starting_values)
    pending = set(chosen)
    progress = True
    while progress:
        progress = False
        for v in list(pending):
            if any(a in S and b in S for _, a, b in edges[v]):
                S.add(v)
                pending.discard(v)
                progress = True
    return pending


def recombine(puzzle, incumbent, pool, time_limit=60.0, verbose=False, max_rounds=50,
              extra=None):
    """Shortest program that uses only values from a value pool.

    The model is solved without ordering constraints first. If the chosen values
    support each other in a cycle, a cut is added for that set W (some member of W
    must be built from values outside W) and the model is solved again.

    Args:
        puzzle (Puzzle): The puzzle.
        incumbent (list[list]): Current best valid program; only strictly shorter
            results are searched for. Its values are always added to the pool.
        pool (set[int]): Candidate values, e.g. from value_pool over many programs.
        time_limit (float): Total solver time limit in seconds.
        verbose (bool): Print model size and solver status.
        max_rounds (int): Maximum number of cut rounds.
        extra (set[int] | None): Additional candidate values (e.g. from expand_pool).

    Returns:
        tuple[list[list] | None, dict]: (shorter valid program or None, info) where info
        has keys pool, edges, rounds, status ("improved", "proved", "timeout",
        "no-gain", "lower-failed", "no-scipy") and seconds. "proved" means no shorter
        program exists inside this pool.
    """
    t0 = time.time()
    info = {"pool": 0, "edges": 0, "rounds": 0, "status": "", "seconds": 0.0}
    if not HAVE_SCIPY:
        info["status"] = "no-scipy"
        return None, info
    best_len = len(incumbent)
    missing = set(puzzle.missing)

    pool = set(pool) | value_pool(puzzle, [incumbent]) | set(extra or ())
    pool -= set(puzzle.starting_values)
    edges = _prune_unreachable(puzzle, recipe_edges(puzzle, pool))
    if not missing <= set(edges) | set(puzzle.starting_values):
        info["status"] = "no-gain"
        return None, info
    vals = sorted(edges)
    idx = {v: k for k, v in enumerate(vals)}
    E = [(v, a, b) for v in vals for _, a, b in edges[v]]
    nV, nE = len(vals), len(E)
    info["pool"], info["edges"] = nV, nE

    # variable layout: x (nV binary, value chosen) | y (nE binary, edge used)
    nX = nV + nE
    rows, cols, data, lo, hi = [], [], [], [], []
    nrow = [0]

    def add(coefs, lower_b, upper_b):
        """Append one sparse constraint row.

        Args:
            coefs (list[tuple[int, float]]): (column, coefficient) pairs.
            lower_b (float): Row lower bound.
            upper_b (float): Row upper bound.

        Returns:
            None
        """
        for c, w in coefs:
            rows.append(nrow[0])
            cols.append(c)
            data.append(w)
        lo.append(lower_b)
        hi.append(upper_b)
        nrow[0] += 1

    into = {v: [] for v in vals}
    for e, (v, a, b) in enumerate(E):
        into[v].append(e)
        for o in {a, b}:
            if o in idx:
                add([(nV + e, 1.0), (idx[o], -1.0)], -np.inf, 0.0)    # y_e <= x_o
    for v in vals:                                                    # x_v <= sum y_e
        add([(idx[v], 1.0)] + [(nV + e, -1.0) for e in into[v]], -np.inf, 0.0)
    add([(idx[v], 1.0) for v in vals], 0.0, best_len - 1.0)           # strictly shorter

    c = np.zeros(nX)
    c[:nV] = 1.0
    lb = np.zeros(nX)
    ub = np.ones(nX)
    for t in missing:
        if t in idx:
            lb[idx[t]] = 1.0
    integrality = np.ones(nX)
    while True:
        info["rounds"] += 1
        remaining = time_limit - (time.time() - t0)
        if remaining <= 0.5 or info["rounds"] > max_rounds:
            info["status"] = "timeout"
            break
        A = coo_matrix((data, (rows, cols)), shape=(nrow[0], nX)).tocsr()
        res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integrality,
                   bounds=Bounds(lb, ub), options={"time_limit": remaining, "disp": False})
        if verbose:
            print(f"  {puzzle.id}: round {info['rounds']} pool={nV} edges={nE} "
                  f"rows={nrow[0]} status={res.status} obj={res.fun}", flush=True)
        if res.x is None or res.status not in (0, 1):
            info["status"] = "proved" if res.status == 2 else "timeout"
            break
        chosen = {v for v in vals if res.x[idx[v]] > 0.5}
        W = _stuck(puzzle, chosen, edges)
        if not W:
            order = _order(puzzle, chosen)
            prog = lower(puzzle, order) if order is not None else None
            info["seconds"] = time.time() - t0
            if prog is None or not is_valid(puzzle, prog) or len(prog) >= best_len:
                info["status"] = "lower-failed"
                return None, info
            info["status"] = "improved"
            return prog, info
        # cycle cut: each w in W needs an edge whose operands are all outside W
        for w in W:
            enter = [e for e in into[w] if E[e][1] not in W and E[e][2] not in W]
            add([(idx[w], 1.0)] + [(nV + e, -1.0) for e in enter], -np.inf, 0.0)
    info["seconds"] = time.time() - t0
    return None, info


def expand_pool(puzzle, pool, min_hits=2, cap=400, time_limit=20.0):
    """New helper values that serve several targets at once.

    A candidate y must be one instruction from the pool (or starting values) and
    make at least `min_hits` missing targets one instruction away (t = y op a or
    a op y with a in the pool, or y op y). Those shared helpers are what a shorter
    program needs, and they are often absent from every existing program.

    Args:
        puzzle (Puzzle): The puzzle.
        pool (set[int]): Current value pool (starting values excluded).
        min_hits (int): Minimum number of targets a candidate must serve.
        cap (int): Maximum number of new values returned (best first).
        time_limit (float): Seconds to spend.

    Returns:
        set[int]: New helper values not already in the pool.
    """
    t0 = time.time()
    limit = puzzle.value_limit
    S = set(pool) | set(puzzle.starting_values)
    Sl = sorted(S)
    hits = {}
    for t in puzzle.missing:
        if time.time() - t0 > time_limit:
            break
        cand = set()
        for a in Sl:
            for y in (t - a, a - t, t + a, t // a if t % a == 0 else 0,
                      t * a if t * a <= limit else 0, a // t if a % t == 0 else 0):
                if 0 < y <= limit and y not in S:
                    cand.add(y)
        if t % 2 == 0:
            cand.add(t // 2)
        r = _isqrt(t)
        if r * r == t:
            cand.add(r)
        for y in cand:
            hits[y] = hits.get(y, 0) + 1
    good = [y for y, h in hits.items() if h >= min_hits and y not in S]
    good.sort(key=lambda y: -hits[y])
    out = set()
    for y in good:
        if time.time() - t0 > time_limit or len(out) >= cap:
            break
        if _one_from(y, S):
            out.add(y)
    return out


def _isqrt(n):
    """Integer square root.

    Args:
        n (int): Non-negative integer.

    Returns:
        int: floor(sqrt(n)).
    """
    return math.isqrt(n)
