"""Large neighborhood search with sideways moves (LNS).

The program is kept as an ordered list of values. One move:

  1. Destroy: remove k helper values (non-targets) chosen near each other in the
     program (1 <= k <= k_max; k = 1 is a one-helper swap, the basic sideways
     move). Later values that are no longer derivable without them stay in the
     program and become pending (programs are deep chains, so this can be many).
  2. Repair: add as few new helpers as possible so that every pending value is
     derivable again (one helper exhaustively, two helpers by sampling). The
     length changes by (new helpers - k).
  3. Accept: a shorter result always; an equal-length one with probability
     p_sideways (default 0.3).
  4. Kick: after `stall` moves without a new best, insert up to `kick` new shared
     helpers (each makes two or more targets one step away). The program gets
     longer for a moment, and later destroy moves can use the new helpers to free
     several old ones.

Every accepted state must lower to 48 registers. The best valid program seen is
returned. Earlier tools (polish, rebuild, reopt, recombine) only accept strictly
shorter programs, so they stop at the first local optimum; sideways moves and
kicks are what let LNS walk across plateaus.
"""
import math
import random
import time

from .recombine import expand_pool
from .rewrite import _one_from, _values, lower
from .validator import is_valid


def _reach(values, starts):
    """Split values into those derivable from the given set and those that are not.

    Args:
        values (list[int]): Candidate values in their current order.
        starts (set[int]): Values already available (starting values plus an
            unchanged program prefix).

    Returns:
        tuple[list[int], set[int], list[int]]: (derivable values in a valid order,
        the available set, values that cannot be derived).
    """
    S = set(starts)
    kept, pend = [], []
    for v in values:
        if _one_from(v, S):
            S.add(v)
            kept.append(v)
        else:
            pend.append(v)
    progress = True
    while pend and progress:
        progress = False
        for v in list(pend):
            if _one_from(v, S):
                S.add(v)
                kept.append(v)
                pend.remove(v)
                progress = True
    return kept, S, pend


def _complete(S, pending):
    """Order the pending values if all become derivable from S in turn.

    Args:
        S (set[int]): Available values.
        pending (list[int]): Values that must be produced.

    Returns:
        list[int] | None: A valid order of the pending values, or None.
    """
    S = set(S)
    out = []
    pend = list(pending)
    progress = True
    while pend and progress:
        progress = False
        for v in list(pend):
            if _one_from(v, S):
                S.add(v)
                out.append(v)
                pend.remove(v)
                progress = True
    return None if pend else out


def _backward(S, t, limit):
    """Values y one step from S that make t one step from S plus y.

    Args:
        S (set[int]): Available values.
        t (int): A pending target.
        limit (int): Value limit.

    Returns:
        list[int]: Candidate helpers (unchecked for derivability).
    """
    cand = set()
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
    cand.discard(t)
    return list(cand)


def _repair1(S, pending, limit, rng, deadline, cap=400):
    """Find one helper y such that all pending values become derivable.

    Args:
        S (set[int]): Available values.
        pending (list[int]): Values that must be produced.
        limit (int): Value limit.
        rng (random.Random): Random generator (candidate order).
        deadline (float): time.time() limit.
        cap (int): Maximum candidates tried (a random sample; keeps moves fast on
            large programs, and other moves sample other candidates).

    Returns:
        list[int] | None: [y] followed by the pending values in a valid order.
    """
    first = pending[0]
    cands = _backward(S, first, limit)
    rng.shuffle(cands)
    cands = cands[:cap]
    for n, y in enumerate(cands):
        if (n & 63) == 0 and time.time() > deadline:
            return None
        S2 = S | {y}
        # cheap tests first: every pending value must eventually be derivable
        if not _one_from(first, S2) and len(pending) == 1:
            continue
        if not _one_from(y, S):
            continue
        tail = _complete(S2, pending)
        if tail is not None:
            return [y] + tail
    return None


def _repair2(S, pending, focus, limit, rng, deadline, samples):
    """Find two helpers by sampling the first one near the destroyed region.

    Args:
        S (set[int]): Available values.
        pending (list[int]): Values that must be produced.
        focus (list[int]): Values near the destroyed region (operand pool for y1).
        limit (int): Value limit.
        rng (random.Random): Random generator.
        deadline (float): time.time() limit.
        samples (int): Number of first helpers to try.

    Returns:
        list[int] | None: [y1, y2] followed by the pending values in a valid order.
    """
    Sl = list(S)
    for _ in range(samples):
        if time.time() > deadline:
            return None
        a = rng.choice(focus) if focus and rng.random() < 0.7 else rng.choice(Sl)
        b = rng.choice(Sl)
        a, b = max(a, b), min(a, b)
        op = rng.randrange(4)
        y = (a + b, a - b, a * b, a // b if a % b == 0 else 0)[op]
        if not (0 < y <= limit) or y in S:
            continue
        S1 = S | {y}
        tail = _complete(S1, pending)
        if tail is not None:
            return [y] + tail
        res = _repair1(S1, pending, limit, rng, deadline)
        if res is not None:
            return [y] + res
    return None


def lns(puzzle, program, time_limit=60.0, seed=0, k_max=5, p_sideways=0.3, stall=200,
        kick=2, samples=12, log=None):
    """Improve a program by large neighborhood search with sideways moves.

    Args:
        puzzle (Puzzle): The puzzle.
        program (list[list]): A valid program.
        time_limit (float): Seconds to spend.
        seed (int): Random seed.
        k_max (int): Largest number of helpers destroyed per move.
        p_sideways (float): Probability of accepting an equal-length result.
        stall (int): Moves without a new best before a kick is allowed.
        kick (int): Number of shared helpers inserted by a kick.
        samples (int): First-helper samples for two-helper repairs.
        log (callable | None): Called with a short message on every new best.

    Returns:
        tuple[list[list], dict]: (best valid program, info with keys moves, accepted,
        sideways, kicks, start, end, seconds).
    """
    t0 = time.time()
    t_end = t0 + time_limit
    rng = random.Random(seed)
    starts = set(puzzle.starting_values)
    targets = set(puzzle.targets)
    limit = puzzle.value_limit
    cur = [v for v in _values(puzzle, program) if v not in starts]
    best_prog = program
    best_len = len(program)
    info = {"moves": 0, "accepted": 0, "sideways": 0, "kicks": 0,
            "start": len(program), "end": len(program), "seconds": 0.0}
    since_best = 0
    kick_armed = False
    while time.time() < t_end:
        info["moves"] += 1
        if kick_armed:
            kick_armed = False
            since_best = 0
            S = starts | set(cur)
            shared = list(expand_pool(puzzle, set(cur), min_hits=2, cap=40,
                                      time_limit=min(2.0, max(0.1, t_end - time.time()))))
            rng.shuffle(shared)
            added = [y for y in shared if _one_from(y, S)][:kick]
            if added and lower(puzzle, cur + added) is not None:
                cur = cur + added
                info["kicks"] += 1
            continue
        helpers = [i for i, v in enumerate(cur) if v not in targets]
        if not helpers:
            break
        k = 1 if rng.random() < 0.4 else rng.randint(2, max(2, min(k_max, len(helpers))))
        k = min(k, len(helpers))
        # destroy: k helpers close together in the program (positional window)
        j = rng.randrange(len(helpers))
        span = helpers[max(0, j - 2 * k):j + 2 * k + 1]
        drop_idx = set(rng.sample(span, min(k, len(span))))
        dropped = [cur[i] for i in drop_idx]
        i0 = min(drop_idx)
        prefix = cur[:i0]
        rest = [v for i, v in enumerate(cur) if i > i0 and i not in drop_idx]
        kept, S, pending = _reach(rest, starts | set(prefix))
        kept = prefix + kept
        removed = len(drop_idx)                               # helpers gone
        near = set(cur[max(0, min(drop_idx) - 6):max(drop_idx) + 6])
        focus = [v for v in kept if v in near]
        focus = focus or kept[-12:]
        deadline = min(t_end, time.time() + 0.5)
        repair = None
        if not pending:
            repair = []
        else:
            repair = _repair1(S, pending, limit, rng, deadline)
            if repair is None and (removed >= 3 or rng.random() < p_sideways):
                repair = _repair2(S, pending, focus, limit, rng, deadline, samples)
        if repair is None:
            since_best += 1
            if since_best >= stall:
                kick_armed = True
            continue
        if repair and repair[0] in dropped and len(repair) - len(pending) == removed:
            continue                                          # rebuilt the same thing
        new = kept + repair
        delta = len(new) - len(cur)
        accept = delta < 0 or (delta == 0 and rng.random() < p_sideways)
        if not accept:
            since_best += 1
            if since_best >= stall:
                kick_armed = True
            continue
        if len(new) < best_len:
            prog = lower(puzzle, new)
            if prog is None or not is_valid(puzzle, prog):
                continue                                      # register wall: reject
            best_prog, best_len = prog, len(prog)
            since_best = 0
            kick_armed = False
            if log:
                log(f"{puzzle.id}: {info['start']} -> {best_len} (move {info['moves']})")
        else:
            if lower(puzzle, new) is None:
                continue
            since_best += 1
            if delta == 0:
                info["sideways"] += 1
            if since_best >= stall:
                kick_armed = True
        info["accepted"] += 1
        cur = new
        if len(cur) > best_len + kick + 2:                    # drifted too far: restart
            cur = [v for v in _values(puzzle, best_prog) if v not in starts]
    info["end"] = best_len
    info["seconds"] = time.time() - t0
    return best_prog, info
