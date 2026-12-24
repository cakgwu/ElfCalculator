"""GPU-batched two-for-one swap sweep (`swap --gpu`).

The default `swap` (elfcalc/swap.py) handles one helper pair, and then one
replacement candidate, at a time in Python. Most of its time goes into checking,
candidate by candidate, whether all lost values can be rebuilt. This module does
the same exhaustive search in large batches on an array backend:

  1. Recipe graph. Every value of the program gets a column. An edge (v, a, b)
     says v = a op b for program values (or starting values) a and b. The graph
     is built once per program.
  2. Phase A, per pair. For thousands of helper pairs at once, compute which
     values stay buildable when the pair is removed: start from the starting
     values and repeatedly mark every value with an edge from two marked values
     (one matrix product per round). Unmarked program values are "lost".
  3. Phase B, per candidate. Candidate replacements y come from the same rule as
     the CPU code (values that make the first lost value one step away and can
     be built themselves). For all (pair, y) rows at once, add the edges that use
     y (v = y op p, or y op y) and repeat the marking. A row where every lost
     value ends up marked is a two-for-one swap.
  4. Every hit is rebuilt and validated by the same CPU code as before (value
     order, 48-register lowering, replay), so the GPU only decides where to look.

The sweep is exhaustive, like the CPU version: a finished sweep with no hit
proves that no two-for-one swap exists.

Backends:
    --gpu            CuPy on an NVIDIA GPU (pip install cupy-cuda12x)
    ELF_ACCEL=numpy  the same code with NumPy on the CPU, for testing without a GPU

All values fit in signed 64-bit integers (the largest value limit is about 1e18);
products are only formed where they cannot exceed the largest program value.
"""
import os
import time
from itertools import combinations

from .lns import _complete, _reach
from .rewrite import _values, lower
from .swap import _backward, _buildable, derivation_table
from .validator import is_valid

try:  # optional: GPU backend
    import cupy
    HAVE_CUPY = True
except Exception:  # ImportError, or a CUDA library problem at import time
    cupy = None
    HAVE_CUPY = False

try:  # NumPy comes with scipy; used for the CPU test backend
    import numpy
except ImportError:  # pragma: no cover - depends on the user's environment
    numpy = None

_BACKEND = None   # (xp, name), one per process (each worker has its own CUDA context)


def get_backend():
    """The array backend for --gpu in this process.

    Returns:
        tuple[module, str]: (cupy or numpy, description such as the GPU model).

    Raises:
        RuntimeError: CuPy or a CUDA GPU is not available.
    """
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    if os.environ.get("ELF_ACCEL") == "numpy":
        if numpy is None:
            raise RuntimeError("ELF_ACCEL=numpy needs NumPy: pip install numpy")
        _BACKEND = (numpy, "NumPy (CPU test backend)")
        return _BACKEND
    if not HAVE_CUPY:
        raise RuntimeError("--gpu needs CuPy and an NVIDIA GPU. Install CuPy for CUDA 12 with:\n"
                           "    pip install cupy-cuda12x")
    try:
        count = cupy.cuda.runtime.getDeviceCount()
        props = cupy.cuda.runtime.getDeviceProperties(0)
    except Exception as e:      # driver or runtime problems
        raise RuntimeError(f"--gpu: CUDA is not usable ({type(e).__name__}: {e})") from e
    if count < 1:
        raise RuntimeError("--gpu: no CUDA GPU found")
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    _BACKEND = (cupy, f"CuPy on {name}")
    return _BACKEND


class _Graph:
    """Recipe graph of one program on the array backend.

    Columns 0..ns-1 are the starting values, ns..n-1 the program values in order,
    and column n is a constant "always available" column.

    Attributes:
        values (list[int]): Value of each column 0..n-1.
        col (dict[int, int]): Column of each value.
        n (int): Number of value columns.
        ns (int): Number of starting values.
        inc (array): (E, n+1) float32 incidence matrix: row e has a 1 in the
            column of the value edge e produces.
        ea, eb (array): (E,) operand columns of each edge.
        sorted_vals, sorted_cols (array): Values sorted, with their columns.
    """

    def __init__(self, xp, starts, cur, table):
        """Build the graph.

        Args:
            xp (module): numpy or cupy.
            starts (list[int]): Starting values.
            cur (list[int]): Program values in order (starting values excluded).
            table (dict[int, list[tuple[int, int]]]): From swap.derivation_table.

        Returns:
            None
        """
        self.xp = xp
        self.values = list(starts) + list(cur)
        self.col = {v: k for k, v in enumerate(self.values)}
        self.n = len(self.values)
        self.ns = len(starts)
        ev, ea, eb = [], [], []
        for v in cur:
            for a, b in table.get(v, ()):
                if a != v and b != v and a in self.col and b in self.col:
                    ev.append(self.col[v])
                    ea.append(self.col[a])
                    eb.append(self.col[b])
        E = max(1, len(ev))
        inc = numpy.zeros((E, self.n + 1), dtype=numpy.float32)
        if ev:
            inc[numpy.arange(len(ev)), ev] = 1.0
        self.inc = xp.asarray(inc)
        self.ea = xp.asarray(ea or [self.n], dtype=xp.int64)
        self.eb = xp.asarray(eb or [self.n], dtype=xp.int64)
        order = sorted(range(self.n), key=lambda k: self.values[k])
        self.sorted_vals = xp.asarray([self.values[k] for k in order], dtype=xp.int64)
        self.sorted_cols = xp.asarray(order, dtype=xp.int64)
        self.vmax = max(self.values)

    def close(self, alive, blocked, extra=None):
        """Mark every value buildable from the marked ones, until nothing changes.

        Args:
            alive (array): (R, n+1) bool, initially marked values (changed in place).
            blocked (array): (R, n+1) bool, values that may never be marked.
            extra (list[array] | None): (R, n) int arrays of extra partner columns:
                value v is buildable in row r if column extra[k][r, v] >= 0 is marked
                (edges that use the row's new value y).

        Returns:
            array: The final alive matrix.
        """
        xp = self.xp
        while True:
            hit = (alive[:, self.ea] & alive[:, self.eb]).astype(xp.float32)
            new = (hit @ self.inc) > 0
            if extra:
                n = self.n
                for part in extra:
                    ok = part >= 0
                    got = xp.take_along_axis(alive, xp.where(ok, part, 0), axis=1) & ok
                    new[:, :n] |= got
            new &= ~blocked
            grown = new & ~alive
            if not bool(grown.any()):
                return alive
            alive |= grown

    def partners(self, y, lost):
        """Columns p with v = y op p (or y op y) for each lost value v.

        Args:
            y (array): (R,) candidate values.
            lost (array): (R, n) bool, lost value columns per row.

        Returns:
            list[array]: (R, n) int arrays of partner columns (-1 where none); the
            constant column n stands for "y itself" (v = y + y, y * y, y / y).
        """
        xp = self.xp
        n = self.n
        vals = xp.asarray(self.values, dtype=xp.int64)[None, :]
        yy = y[:, None]
        last = self.n - 1

        def lookup(p, valid):
            """Column of value p where valid and lost, else -1.

            Args:
                p (array): (R, n) partner values.
                valid (array): (R, n) bool, where p is a real value.

            Returns:
                array: (R, n) partner columns or -1.
            """
            pos = xp.minimum(xp.searchsorted(self.sorted_vals, xp.where(valid, p, 0)), last)
            found = valid & (self.sorted_vals[pos] == p)
            return xp.where(found & lost, self.sorted_cols[pos], -1)

        out = [
            lookup(vals - yy, vals > yy),                              # v = y + p
            lookup(yy - vals, yy > vals),                              # v = y - p
            lookup(vals + yy, xp.ones_like(lost)),                     # v = p - y
            lookup(vals // yy, vals % yy == 0),                        # v = y * p
            lookup(yy // vals, yy % vals == 0),                        # v = y / p
        ]
        fits = vals <= self.vmax // yy                                 # v * y <= max value
        out.append(lookup(xp.where(fits, vals * yy, 0), fits))         # v = p / y
        same = (vals == 2 * yy) | (vals == 1) | ((yy <= 3_037_000_499) & (vals == yy * yy))
        out.append(xp.where(same & lost, n, -1))                       # v = y op y
        return out


def swap_sweep_gpu(puzzle, program, time_limit=600.0, log=None, progress=None, every=30.0,
                   chunk=2048, rows_per_batch=8192):
    """Exhaustive two-for-one swap sweep, batched on the GPU (same result as swap_sweep).

    Args:
        puzzle (Puzzle): The puzzle.
        program (list[list]): A valid program.
        time_limit (float): Seconds to spend.
        log (callable | None): Called with a message on every improvement.
        progress (callable | None): Called with a status message when a sweep starts
            and about every `every` seconds.
        every (float): Seconds between progress messages.
        chunk (int): Helper pairs processed per batch.
        rows_per_batch (int): (pair, candidate) rows checked per batch.

    Returns:
        tuple[list[list], dict]: (best valid program, info with keys start, end,
        pairs_checked, pairs_total, improvements, complete, reg_rejects, seconds,
        backend).
    """
    xp, name = get_backend()
    t0 = time.time()
    t_end = t0 + time_limit
    starts_l = list(puzzle.starting_values)
    starts = set(starts_l)
    targets = set(puzzle.targets)
    limit = puzzle.value_limit
    best = program
    info = {"start": len(program), "end": len(program), "pairs_checked": 0, "pairs_total": 0,
            "improvements": 0, "complete": False, "reg_rejects": 0, "seconds": 0.0,
            "backend": name}
    skip = set()          # hits that did not fit 48 registers, for this program
    restart = True
    while restart and time.time() < t_end:
        restart = False
        cur = [v for v in _values(puzzle, best) if v not in starts]
        table = derivation_table(starts | set(cur), limit)
        g = _Graph(xp, starts_l, cur, table)
        n, ns = g.n, g.ns
        helpers = [ns + k for k, v in enumerate(cur) if v not in targets]
        pairs = list(combinations(helpers, 2))
        info["pairs_total"] = len(pairs)
        if progress:
            progress(f"{puzzle.id}: sweeping {len(best)} instructions, {len(pairs):,} pairs "
                     f"[{name}]")
        next_report = time.time() + every
        prog_cols = xp.zeros(n + 1, dtype=bool)
        prog_cols[ns:n] = True
        found = None
        done = 0
        for c0 in range(0, len(pairs), chunk):
            now = time.time()
            if now > t_end:
                break
            if progress and now >= next_report:
                progress(f"{puzzle.id}: {done:,}/{len(pairs):,} pairs "
                         f"({100 * done // max(len(pairs), 1)}%), {now - t0:.0f}s")
                next_report = now + every
            batch = pairs[c0:c0 + chunk]
            B = len(batch)
            pa = xp.asarray(batch, dtype=xp.int64)
            # phase A: what stays buildable without the pair
            blocked = xp.zeros((B, n + 1), dtype=bool)
            rows = xp.arange(B)
            blocked[rows, pa[:, 0]] = True
            blocked[rows, pa[:, 1]] = True
            alive = xp.zeros((B, n + 1), dtype=bool)
            alive[:, :ns] = True
            alive[:, n] = True
            alive = g.close(alive, blocked)
            lost = (~alive) & prog_cols[None, :] & ~blocked
            alive_h = (alive.get() if hasattr(alive, "get") else alive)[:, :n]
            lost_h = (lost.get() if hasattr(lost, "get") else lost)[:, :n]
            done += B
            info["pairs_checked"] += B
            # pairs with nothing lost, then candidate rows for the others
            row_pair, row_y = [], []
            for r in range(B):
                lcols = lost_h[r].nonzero()[0]
                i, j = batch[r]
                if len(lcols) == 0 and (i, j, None) not in skip:
                    found = (i, j, None)
                    break
                if len(lcols) == 0:
                    continue
                S = {g.values[k] for k in alive_h[r].nonzero()[0]}
                first = g.values[int(lcols[0])]
                removed = (g.values[i], g.values[j])
                for y in _backward(S, first, limit):
                    if y not in removed and _buildable(y, S, table):
                        row_pair.append(r)
                        row_y.append(y)
            if found:
                break
            # phase B: all (pair, candidate) rows, in batches
            for s0 in range(0, len(row_y), rows_per_batch):
                rp = xp.asarray(row_pair[s0:s0 + rows_per_batch], dtype=xp.int64)
                yv = xp.asarray(row_y[s0:s0 + rows_per_batch], dtype=xp.int64)
                lost_r = lost[rp][:, :n]
                extra = g.partners(yv, lost_r)
                a2 = alive[rp].copy()
                a2 = g.close(a2, blocked[rp], extra)
                ok = ~((lost_r & ~a2[:, :n]).any(axis=1))
                hits = ok.nonzero()[0]
                hits = hits.get() if hasattr(hits, "get") else hits
                for h in hits.tolist():
                    r = row_pair[s0 + h]
                    i, j = batch[r]
                    if (i, j, row_y[s0 + h]) in skip:
                        continue
                    found = (i, j, row_y[s0 + h])
                    break
                if found:
                    break
            if found:
                break
        else:
            info["complete"] = True
        if found is None:
            break
        # rebuild and validate the hit with the CPU code
        i, j, y = found
        ki, kj = i - ns, j - ns
        prefix = cur[:ki]
        rest = [v for k, v in enumerate(cur) if k > ki and k != kj]
        kept, S, lost_list = _reach(rest, starts | set(prefix))
        kept = prefix + kept
        if y is None:
            fix = [] if not lost_list else None
        else:
            tail = _complete(S | {y}, lost_list)
            fix = None if tail is None else [y] + tail
        prog = lower(puzzle, kept + fix) if fix is not None else None
        if prog is None or not is_valid(puzzle, prog) or len(prog) >= len(best):
            info["reg_rejects"] += prog is None
            skip.add(found)                 # e.g. needs more than 48 registers
            restart = True                  # sweep again, skipping this hit
            info["complete"] = False
            continue
        skip = set()
        if log:
            log(f"{puzzle.id}: {len(best)} -> {len(prog)}")
        best = prog
        info["improvements"] += 1
        restart = True
        info["complete"] = False
    info["end"] = len(best)
    info["seconds"] = time.time() - t0
    return best, info
