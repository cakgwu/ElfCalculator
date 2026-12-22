"""Focus runner: spend a large time budget on one puzzle.

Each round does three things, keeping the shortest valid program:

  1. fresh construction - a new solver run with a new seed, then polish and
     rebuild. Its values join the puzzle's value bank even if it is longer,
     because recombination can reuse parts of it ("prefer fresh starts").
  2. recombination - the MILP over the bank plus expanded helpers
     (expand_pool), alternating between shared helpers (serve >= 2 targets)
     and single-target helpers.
  3. window re-optimization - reopt with a window that grows by round.

Used by `main.py focus` on the puzzles the gap report ranks worst.
"""
import time

from .optimize import solve_puzzle
from .recombine import HAVE_SCIPY, expand_pool, recombine
from .rewrite import _values, polish, rebuild, reopt
from .validator import is_valid


def focus(puzzle, incumbent, pool, seconds=600.0, seed=0, window=8, cap=600, chunk=60.0,
          log=None):
    """Improve one program with a large time budget.

    Args:
        puzzle (Puzzle): The puzzle.
        incumbent (list[list]): Current best valid program.
        pool (set[int]): Starting value bank (e.g. from build_pools).
        seconds (float): Total time budget for this puzzle.
        seed (int): Base random seed (each round uses a new one).
        window (int): Starting reopt window (grows by 0-2 per round).
        cap (int): Candidate cap for reopt.
        chunk (float): Maximum seconds per step within a round.
        log (callable | None): Called with a short message on every improvement.

    Returns:
        tuple[list[list], dict]: (best program found, info with keys rounds, start,
        end, bank, improvements).
    """
    t_end = time.time() + seconds
    best = incumbent
    bank = set(pool) | set(_values(puzzle, incumbent))
    info = {"rounds": 0, "start": len(incumbent), "end": len(incumbent), "bank": 0,
            "improvements": []}

    def left():
        """Seconds remaining in the budget.

        Returns:
            float: Remaining seconds (may be negative).
        """
        return t_end - time.time()

    def take(prog, how):
        """Keep a candidate if it is valid and shorter.

        Args:
            prog (list[list] | None): Candidate program.
            how (str): Step name for the log.

        Returns:
            None
        """
        nonlocal best
        if prog is None:
            return
        bank.update(_values(puzzle, prog))
        if len(prog) < len(best) and is_valid(puzzle, prog):
            info["improvements"].append((info["rounds"], how, len(best), len(prog)))
            if log:
                log(f"{puzzle.id}: {how} {len(best)} -> {len(prog)}")
            best = prog

    while left() > 1.0:
        info["rounds"] += 1
        r = info["rounds"]
        # 1. fresh construction (its values feed the bank)
        prog, _ = solve_puzzle(puzzle, time_limit=min(chunk, max(1.0, left() / 3)),
                               seed=seed * 1000 + r)
        if prog:
            take(prog, "fresh")
            take(rebuild(puzzle, polish(puzzle, prog)), "fresh+polish")
        if left() <= 1.0:
            break
        # 2. recombination over the bank plus new helpers
        if HAVE_SCIPY:
            extra = expand_pool(puzzle, bank, min_hits=2 if r % 2 else 1,
                                cap=600 + 300 * (r % 4), time_limit=min(20.0, left() / 4))
            prog, _ = recombine(puzzle, best, bank, extra=extra,
                                time_limit=min(chunk, max(1.0, left() / 2)))
            take(prog, "recombine")
        if left() <= 1.0:
            break
        # 3. window re-optimizer with a growing window
        prog = reopt(puzzle, best, window=window + (r % 3), cap=cap,
                     time_limit=min(chunk, max(1.0, left())))
        take(prog, "reopt")
    info["end"] = len(best)
    info["bank"] = len(bank)
    return best, info
