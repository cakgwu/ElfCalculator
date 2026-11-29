"""Portfolio driver and post-pass pruning."""
import random
import time

from .solver import Builder, BuildError
from .structure import find_hubs, find_factor_hubs
from .rewrite import polish, rebuild
from .validator import is_valid

# Fixed builder settings tried first (seed 0), before random variants.
# Each dict is passed to Builder; "hubs" names an entry of HUB_SETTINGS or "factor".
BASE_VARIANTS = [
    dict(policy="cheap", beam_width=8, kit="wide"),
    dict(policy="cheap", beam_width=8, kit="wide2"),
    dict(policy="cheap", beam_width=8, kit="pow2"),
    dict(policy="cheap", beam_width=8, kit=16),
    dict(policy="cheap", beam_width=12, kit="wide", gcd_seed=True),
    dict(policy="cheap", beam_width=8, kit=8),
    dict(policy="asc", beam_width=8, kit="wide"),
    dict(policy="desc", beam_width=8, kit="wide"),
    dict(policy="cheap", beam_width=16, kit="wide3"),
    dict(policy="cheap", beam_width=8, kit=0),
    dict(policy="cheap", beam_width=8, kit="wide", hubs="auto"),
    dict(policy="cheap", beam_width=8, kit="wide2", hubs="auto2"),
    dict(policy="cheap", beam_width=8, kit="wide", split=False),
    dict(policy="cheap", beam_width=8, kit="wide", hubs="factor"),
    dict(policy="cheap", beam_width=12, kit="wide2", hubs="factor"),
    dict(policy="cheap", beam_width=8, kit="wide", joint=True),
]


# find_hubs() settings per hub variant name.
HUB_SETTINGS = {
    "auto": dict(kmax=256, tol=2000, min_cover=3),
    "auto2": dict(kmax=64, tol=500, min_cover=2, max_hubs=10),
}


def prune(puzzle, program, max_passes=3):
    """Drop every instruction whose removal keeps the program valid.

    Each removal is checked by a full replay, so the result is always valid.

    Args:
        puzzle (Puzzle): The puzzle.
        program (list[list]): A valid program.
        max_passes (int): Maximum number of backward sweeps.

    Returns:
        list[list]: A valid program no longer than the input.
    """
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
    """Draw random builder settings for portfolio diversity.

    Args:
        rng (random.Random): Random source.

    Returns:
        dict: Keyword arguments for Builder (policy, beam width, weights, kit, hubs, ...).
    """
    return dict(
        policy=rng.choice(["cheap", "cheap", "cheap", "random", "asc", "desc"]),
        beam_width=rng.choice([4, 6, 8, 12, 16]),
        weight=rng.uniform(1.0, 2.2),
        res_weight=rng.uniform(0.4, 0.9),
        gcd_seed=rng.random() < 0.2,
        kit=rng.choice([0, 8, 16, "wide", "wide", "wide2", "wide2", "wide3", "wide4", "pow2", "dec", "sq"]),
        split=rng.random() < 0.85,
        split_tries=rng.choice([6, 12, 24]),
        keep_targets=rng.random() < 0.15,
        hubs=rng.choice([None, None, "auto", "auto2", "factor", "factor"]),
        cong=rng.choice([0, 0, 0, 0, 2, 4]),
        joint=rng.random() < 0.25,
    )


def solve_puzzle(puzzle, time_limit=5.0, seed=0, max_variants=None, incumbent=None):
    """Run a portfolio of builder variants on one puzzle and keep the best program.

    With seed 0 the fixed variants run first; any other seed starts with random
    variants. Each result is pruned and polished; the best is finally rebuilt from
    its own final pool.

    Args:
        puzzle (Puzzle): The puzzle.
        time_limit (float): Time budget in seconds (at least one variant always runs).
        seed (int): Variant seed (0 = fixed variants first).
        max_variants (int | None): Stop after this many variants.
        incumbent (list[list] | None): Current best program; kept if nothing beats it.

    Returns:
        tuple[list[list] | None, dict]: Best valid program (None if none was found) and
        run info with keys tried, failures, seconds and wins.
    """
    rng = random.Random(f"{puzzle.id}:{seed}")
    t0 = time.time()
    best = incumbent if incumbent is not None and is_valid(puzzle, incumbent) else None
    tried, failures, wins = 0, 0, []
    hub_cache = {}
    k = 0 if seed == 0 else len(BASE_VARIANTS)  # seed > 0: random variants only
    while True:
        if max_variants is not None and tried >= max_variants:
            break
        if tried > 0 and time.time() - t0 > time_limit:
            break
        params = BASE_VARIANTS[k] if k < len(BASE_VARIANTS) else random_variant(rng)
        k += 1
        tried += 1
        params = dict(params)
        hk = params.pop("hubs", None)
        if hk:
            if hk not in hub_cache:
                hub_cache[hk] = (find_factor_hubs(puzzle) if hk == "factor"
                                 else find_hubs(puzzle, **HUB_SETTINGS[hk]))
            params["hubs"] = hub_cache[hk]
            if not params["hubs"]:
                continue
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
            prog = polish(puzzle, prune(puzzle, prog))
            if best is None or len(prog) < len(best):
                best = prog
                wins.append((params, len(prog)))
    if best is not None:
        best = rebuild(puzzle, polish(puzzle, best))
    return best, dict(tried=tried, failures=failures, seconds=time.time() - t0, wins=wins)
