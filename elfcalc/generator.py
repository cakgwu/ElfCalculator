"""Synthetic puzzles for local testing when the Kaggle data is not present.

Loosely mimics the practice families (independent, shared, multiplicative,
mixed, tiny). These are NOT the scored puzzles - use them only to smoke-test.
"""
import random

from .puzzle import Puzzle


def make_puzzle(pid, family, rng):
    """Create one synthetic puzzle that loosely mimics a practice family.

    Args:
        pid (str): Puzzle id.
        family (str): "tiny", "independent", "shared", "multiplicative" or "mixed".
        rng (random.Random): Random source.

    Returns:
        Puzzle: Synthetic puzzle (not a scored puzzle; for testing only).
    """
    limit = 10 ** rng.choice([6, 9, 12, 15, 18])
    starts = sorted(rng.sample(range(2, 20), rng.randint(1, 3)))
    if family == "tiny":
        limit = 10 ** 4
        targets = rng.sample(range(2, 2000), rng.randint(2, 6))
    elif family == "independent":
        targets = [rng.randint(limit // 1000, limit) for _ in range(rng.randint(5, 25))]
    elif family == "shared":
        base = rng.randint(limit // 10 ** 6, limit // 10 ** 3)
        targets = [base * rng.randint(2, 999) + rng.randint(0, 50) for _ in range(rng.randint(10, 40))]
    elif family == "multiplicative":
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        targets = []
        for _ in range(rng.randint(5, 30)):
            v = 1
            while True:
                f = rng.choice(primes) ** rng.randint(1, 4)
                if v * f > limit:
                    break
                v *= f
            targets.append(max(v, 2))
    else:  # mixed
        targets = [rng.randint(2, limit) for _ in range(rng.randint(3, 15))]
        targets += [t * rng.randint(2, 9) for t in targets[:5] if t * 9 <= limit]
    targets = sorted(set(t for t in targets if 1 <= t <= limit))
    return Puzzle(pid, starts, targets, limit, 48, family, "synthetic")


def make_puzzles(n=50, seed=2026):
    """Create a reproducible set of synthetic puzzles, cycling through the families.

    Args:
        n (int): Number of puzzles.
        seed (int): Random seed.

    Returns:
        list[Puzzle]: Puzzles with ids synth_0001, synth_0002, ...
    """
    rng = random.Random(seed)
    fams = ["independent", "shared", "multiplicative", "mixed", "tiny"]
    return [make_puzzle(f"synth_{i + 1:04d}", fams[i % len(fams)], rng) for i in range(n)]
