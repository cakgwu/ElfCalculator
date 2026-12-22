"""Exact search for short programs (proves optimality on small puzzles).

A program of length L for a puzzle with m missing targets uses h = L - m helper
values (values that are not targets). The search works on value sets and uses
two exact rules:

  1. Closure: a missing target that is one instruction away is produced at once.
     Producing a needed value earlier never hurts, so this loses no solutions.
  2. Iterative deepening on helpers: try h = 0, 1, 2, ... helpers. Only helper
     choices branch. The last helper is generated backward from the targets (it
     must make some pending target one step away), the others forward (every
     value one instruction from the current set).

If every helper count below the current one is searched to the end without a
solution, the current program is optimal (ignoring the 48-register limit, which
can only make programs longer). A solution is lowered to registers and
replay-validated before it is returned.
"""
import math
import time

from .rewrite import _one_from, lower
from .validator import is_valid


class _Budget(Exception):
    """Raised when the time or node budget is used up."""


def _closure(S, pending, order):
    """Add every pending target that is one instruction away, repeatedly.

    Args:
        S (set[int]): Available values (changed in place).
        pending (set[int]): Missing targets (changed in place).
        order (list[int]): Value order (changed in place).

    Returns:
        None
    """
    progress = True
    while progress and pending:
        progress = False
        for t in sorted(pending):
            if _one_from(t, S):
                S.add(t)
                pending.discard(t)
                order.append(t)
                progress = True


def _forward(S, limit):
    """Every new value one instruction from S.

    Args:
        S (set[int]): Available values.
        limit (int): Value limit.

    Returns:
        list[int]: Candidate values (not in S), smallest first.
    """
    Sl = sorted(S)
    out = set()
    for i, a in enumerate(Sl):
        for b in Sl[:i + 1]:          # b <= a
            for y in (a + b, a - b, a * b, a // b if a % b == 0 else 0):
                if 0 < y <= limit and y not in S:
                    out.add(y)
    return sorted(out)


def _backward(S, pending, limit):
    """Values y one step from S that make some pending target one step away.

    Args:
        S (set[int]): Available values.
        pending (set[int]): Missing targets.
        limit (int): Value limit.

    Returns:
        list[int]: Candidate helpers.
    """
    cand = set()
    for t in pending:
        for a in S:
            for y in (t - a, a - t, t + a, t * a,
                      t // a if t % a == 0 else 0, a // t if a % t == 0 else 0):
                if 0 < y <= limit and y not in S:
                    cand.add(y)
        if t % 2 == 0:
            cand.add(t // 2)
        r = math.isqrt(t)
        if r * r == t:
            cand.add(r)
    return [y for y in sorted(cand) if y not in S and _one_from(y, S)]


def exact_search(puzzle, max_helpers, time_limit=60.0, node_limit=10 ** 7):
    """Find a value order with the fewest helpers, up to max_helpers.

    Args:
        puzzle (Puzzle): The puzzle.
        max_helpers (int): Largest helper count to try.
        time_limit (float): Seconds before giving up.
        node_limit (int): Search nodes before giving up.

    Returns:
        tuple[list[int] | None, int, bool]: (value order of the best solution or None,
        helper counts fully searched without a solution, budget_hit). If the order is
        None and budget_hit is False, no solution exists with <= max_helpers helpers.
    """
    t0 = time.time()
    limit = puzzle.value_limit
    targets = set(puzzle.targets)
    nodes = [0]

    def dfs(S, pending, order, h_left, seen):
        """Depth-first search over helper choices.

        Args:
            S (set[int]): Available values.
            pending (set[int]): Missing targets not yet produced.
            order (list[int]): Values produced so far.
            h_left (int): Helpers still allowed.
            seen (set[frozenset]): Helper sets already explored at this depth.

        Returns:
            list[int] | None: A complete value order, or None.
        """
        nodes[0] += 1
        if nodes[0] > node_limit or (nodes[0] & 255) == 0 and time.time() - t0 > time_limit:
            raise _Budget()
        S, pending, order = set(S), set(pending), list(order)
        _closure(S, pending, order)
        if not pending:
            return order
        if h_left == 0:
            return None
        cands = _backward(S, pending, limit) if h_left == 1 else _forward(S, limit)
        for y in cands:
            key = frozenset(v for v in order if v not in targets) | {y}
            if key in seen:
                continue
            seen.add(key)
            res = dfs(S | {y}, pending, order + [y], h_left - 1, seen)
            if res is not None:
                return res
        return None

    searched = -1
    try:
        for h in range(max_helpers + 1):
            res = dfs(set(puzzle.starting_values), set(puzzle.missing), [], h, set())
            if res is not None:
                return res, searched, False
            searched = h
    except _Budget:
        return None, searched, True
    return None, searched, False


def exact(puzzle, incumbent, time_limit=60.0, node_limit=10 ** 7):
    """Try to shorten a program by exact search, or prove it optimal.

    Args:
        puzzle (Puzzle): The puzzle.
        incumbent (list[list]): Current valid program.
        time_limit (float): Seconds before giving up.
        node_limit (int): Search nodes before giving up.

    Returns:
        tuple[list[list] | None, dict]: (shorter valid program or None, info) where
        info has keys status ("improved", "optimal", "budget", "lower-failed"),
        searched_helpers (helper counts fully ruled out), lower_bound, seconds.
    """
    t0 = time.time()
    m = len(puzzle.missing)
    h_cur = len(incumbent) - m
    info = {"status": "", "searched_helpers": -1, "lower_bound": m, "seconds": 0.0}
    if h_cur <= 0:
        info["status"] = "optimal"
        info["lower_bound"] = len(incumbent)
        return None, info
    order, searched, hit = exact_search(puzzle, h_cur - 1, time_limit, node_limit)
    info["searched_helpers"] = searched
    info["lower_bound"] = m + searched + 1
    info["seconds"] = time.time() - t0
    if order is not None:
        prog = lower(puzzle, order)
        if prog is not None and is_valid(puzzle, prog) and len(prog) < len(incumbent):
            info["status"] = "improved"
            info["lower_bound"] = len(prog)
            return prog, info
        info["status"] = "lower-failed"
        return None, info
    info["status"] = "budget" if hit else "optimal"
    return None, info
