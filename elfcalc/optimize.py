"""Portfolio driver and post-pass pruning."""
import random
import time

from .solver import Builder, BuildError
from .validator import is_valid

BASE_VARIANTS = [
    dict(policy="cheap", beam_width=8, weight=1.5, gcd_seed=False, kit=0),
    dict(policy="cheap", beam_width=8, weight=1.5, gcd_seed=True, kit=0),
    dict(policy="cheap", beam_width=16, weight=1.5, gcd_seed=False, kit=12),
    dict(policy="cheap", beam_width=16, weight=1.5, gcd_seed=False, kit=24),
    dict(policy="asc", beam_width=8, weight=1.5, gcd_seed=False, kit=0),
    dict(policy="desc", beam_width=8, weight=1.5, gcd_seed=False, kit=0),
    dict(policy="cheap", beam_width=16, weight=1.2, gcd_seed=False, kit=0),
    dict(policy="cheap", beam_width=4, weight=2.0, gcd_seed=False, kit=0),
]


def prune(puzzle, program, max_passes=3):
    """Drop any instruction whose removal keeps the program valid (replay-checked)."""
    prog = list(program)
    for _ in range(max_passes):
        changed = False
        i = len(prog) - 1
        while i >= 0:
            trial = prog[:i] + prog[i + 1:]
            if is_valid(puzzle, trial):
                prog = trial
                changed = True
            i -= 1
        if not changed:
            break
    return prog


def random_variant(rng):
    return dict(
        policy=rng.choice(["cheap", "cheap", "random", "asc", "desc"]),
        beam_width=rng.choice([3, 4, 6, 8, 12, 16, 24]),
        weight=rng.uniform(0.8, 2.5),
        gcd_seed=rng.random() < 0.3,
        kit=rng.choice([0, 0, 4, 8, 12, 16, 20, 24, 32]),
    )


def solve_puzzle(puzzle, time_limit=5.0, seed=0, max_variants=None, incumbent=None):
    """Run a portfolio of builder variants; return (best_program, info dict)."""
    rng = random.Random(f"{puzzle.id}:{seed}")
    t0 = time.time()
    best = incumbent if incumbent is not None and is_valid(puzzle, incumbent) else None
    tried, failures, wins = 0, 0, []
    k = 0
    while True:
        if max_variants is not None and tried >= max_variants:
            break
        if tried > 0 and time.time() - t0 > time_limit:
            break
        params = BASE_VARIANTS[k] if k < len(BASE_VARIANTS) else random_variant(rng)
        k += 1
        tried += 1
        try:
            b = Builder(puzzle, rng=random.Random(rng.random()), **params)
            prog = b.solve()
        except (BuildError, ValueError, RecursionError):
            failures += 1
            continue
        if not is_valid(puzzle, prog):
            failures += 1
            continue
        if best is None or len(prog) < len(best) + 3:  # prune near-misses too
            prog = prune(puzzle, prog)
            if best is None or len(prog) < len(best):
                best = prog
                wins.append((params, len(prog)))
    return best, dict(tried=tried, failures=failures, seconds=time.time() - t0, wins=wins)
