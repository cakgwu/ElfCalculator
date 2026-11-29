"""Integer factorization for targets up to ~10^18 (works well beyond).

Deterministic Miller-Rabin (exact for n < 3.3e24) + Pollard's rho (Brent).
Typical 18-digit number: a few milliseconds in pure Python.
"""
import math
import random
from functools import lru_cache

# Primes removed by trial division before Pollard rho runs.
_SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71]
# Miller-Rabin bases; deterministic for every n < 3.3e24.
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def is_prime(n):
    """Deterministic Miller-Rabin primality test.

    Exact for n < 3.3e24, which covers every competition value.

    Args:
        n (int): Number to test.

    Returns:
        bool: True if n is prime.
    """
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n, rng):
    """Find a non-trivial factor of a composite number (Brent's Pollard rho).

    Args:
        n (int): Composite number (must not be prime).
        rng (random.Random): Random source for the iteration constants.

    Returns:
        int: A factor d with 1 < d < n.
    """
    if n % 2 == 0:
        return 2
    while True:
        y, c, m = rng.randrange(1, n), rng.randrange(1, n), 128
        g = r = q = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        if g != n:
            return g


@lru_cache(maxsize=1 << 16)
def factorize(n):
    """Prime factorization (cached).

    Args:
        n (int): Positive integer.

    Returns:
        tuple[tuple[int, int], ...]: Sorted (prime, exponent) pairs; empty for n = 1.

    Raises:
        ValueError: If n < 1.
    """
    if n < 1:
        raise ValueError("n must be positive")
    out = {}
    for p in _SMALL_PRIMES:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    stack = [n] if n > 1 else []
    rng = random.Random(n)
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            out[m] = out.get(m, 0) + 1
            continue
        d = _rho(m, rng)
        stack += [d, m // d]
    return tuple(sorted(out.items()))


def divisors(n, limit=None):
    """All divisors of n, smallest first.

    Args:
        n (int): Positive integer.
        limit (int | None): Return only the first `limit` divisors.

    Returns:
        list[int]: Divisors in ascending order.
    """
    divs = [1]
    for p, e in factorize(n):
        divs = [d * p ** k for d in divs for k in range(e + 1)]
    divs.sort()
    return divs if limit is None else divs[:limit]


def fmt(n):
    """Human-readable factorization.

    Args:
        n (int): Positive integer.

    Returns:
        str: e.g. "2^2 × 3 × 5", or "1" for n = 1.
    """
    return " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in factorize(n)) or "1"
