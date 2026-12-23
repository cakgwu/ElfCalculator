"""Exhaustive two-for-one helper swaps.

For every pair of helper values (non-targets) in a program:

  1. remove both helpers;
  2. collect every later value that can no longer be built (the "lost" values);
  3. look for one new value y that, together with everything still available,
     makes all lost values buildable again.

A hit makes the program one instruction shorter. The sweep is exhaustive: every
pair and every candidate y is tried, so a completed sweep with no hit proves
that no two-for-one swap exists for that program.

The expensive part is reused. A derivation table is built once per program:
every value one instruction away from the program's values, with the operand
pairs that produce it. Checking whether a candidate y can be built after a
removal is then a table lookup instead of a scan.
"""
import math
import time
from itertools import combinations

from .lns import _complete, _reach
from .rewrite import _values, lower
from .validator import is_valid


def derivation_table(values, limit):
    """All values one instruction from the given values, with their operands.

    Args:
        values (set[int]): Available values (starting values plus program values).
        limit (int): Value limit.

    Returns:
        dict[int, list[tuple[int, int]]]: For each reachable value, the operand pairs
        (a, b) that produce it with one of + - * /.
    """
    vl = sorted(values)
    table = {}
    for i, a in enumerate(vl):
        for b in vl[:i + 1]:              # b <= a
            outs = [a + b, a * b]
            if a != b:
                outs.append(a - b)
            if a % b == 0:
                outs.append(a // b)
            for y in outs:
                if 0 < y <= limit:
                    table.setdefault(y, []).append((a, b))
    return table


def _backward(S, t, limit):
    """Values y that make t one instruction from S plus y.

    Args:
        S (set[int]): Available values.
        t (int): The value to rebuild.
        limit (int): Value limit.

    Returns:
        set[int]: Candidate values (not yet checked for buildability).
    """
    cand = set()
    for a in S:
        for y in (t - a, a - t, t + a, t * a,
                  t // a if t % a == 0 else 0, a // t if a % t == 0 else 0):
            if 0 < y <= limit:
                cand.add(y)
    if t % 2 == 0:
        cand.add(t // 2)
    r = math.isqrt(t)
    if r * r == t:
        cand.add(r)
    cand -= S
    return cand


def _buildable(y, S, table):
    """True if y is one instruction from S, using the derivation table.

    Args:
        y (int): Candidate value.
        S (set[int]): Available values.
        table (dict[int, list[tuple[int, int]]]): From derivation_table.

    Returns:
        bool: Whether some operand pair of y lies entirely in S.
    """
    for a, b in table.get(y, ()):
        if a in S and b in S:
            return True
    return False


def swap_sweep(puzzle, program, time_limit=600.0, log=None, progress=None, every=30.0):
    """Apply two-for-one swaps until none is left (or time runs out).

    Every improvement restarts the sweep on the shorter program, because the
    pairs and the derivation table change.

    Args:
        puzzle (Puzzle): The puzzle.
        program (list[list]): A valid program.
        time_limit (float): Seconds to spend.
        log (callable | None): Called with a message on every improvement.
        progress (callable | None): Called with a status message when a sweep
            starts and every `every` seconds while it runs.
        every (float): Seconds between progress messages.

    Returns:
        tuple[list[list], dict]: (best valid program, info with keys start, end,
        pairs_checked, pairs_total (of the last sweep), improvements, complete
        (True if the last sweep tried every pair, proving no swap remains),
        reg_rejects (swaps found that did not fit 48 registers), seconds).
    """
    t0 = time.time()
    t_end = t0 + time_limit
    starts = set(puzzle.starting_values)
    targets = set(puzzle.targets)
    limit = puzzle.value_limit
    best = program
    info = {"start": len(program), "end": len(program), "pairs_checked": 0,
            "pairs_total": 0, "improvements": 0, "complete": False,
            "reg_rejects": 0, "seconds": 0.0}
    restart = True
    while restart and time.time() < t_end:
        restart = False
        cur = [v for v in _values(puzzle, best) if v not in starts]
        table = derivation_table(starts | set(cur), limit)
        helpers = [i for i, v in enumerate(cur) if v not in targets]
        pairs = list(combinations(helpers, 2))
        info["pairs_total"] = len(pairs)
        done = 0
        if progress:
            progress(f"{puzzle.id}: sweeping {len(best)} instructions, {len(pairs):,} pairs")
        next_report = time.time() + every
        for i, j in pairs:
            if (done & 63) == 0:
                now = time.time()
                if now > t_end:
                    break
                if progress and now >= next_report:
                    progress(f"{puzzle.id}: {done:,}/{len(pairs):,} pairs "
                             f"({100 * done // max(len(pairs), 1)}%), {now - t0:.0f}s")
                    next_report = now + every
            done += 1
            info["pairs_checked"] += 1
            prefix = cur[:i]
            rest = [v for k, v in enumerate(cur) if k > i and k != j]
            kept, S, lost = _reach(rest, starts | set(prefix))
            kept = prefix + kept
            if not lost:
                fix = []                  # both helpers were unnecessary
            else:
                fix = None
                for y in _backward(S, lost[0], limit):
                    if y == cur[i] or y == cur[j] or not _buildable(y, S, table):
                        continue
                    tail = _complete(S | {y}, lost)
                    if tail is not None:
                        fix = [y] + tail
                        break
            if fix is None:
                continue
            new = kept + fix
            prog = lower(puzzle, new)
            if prog is None or not is_valid(puzzle, prog) or len(prog) >= len(best):
                info["reg_rejects"] += prog is None
                continue
            if log:
                log(f"{puzzle.id}: {len(best)} -> {len(prog)}")
            best = prog
            info["improvements"] += 1
            restart = True
            break
        else:
            info["complete"] = not restart
    info["end"] = len(best)
    info["seconds"] = time.time() - t0
    return best, info
