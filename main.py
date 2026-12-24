"""ElfCalculator - Kaggle Santa 2026: The Elf Calculator.

Commands (run `python main.py <command> -h` for options):
  solve     run the solver portfolio, update the best store, write a submission
  validate  replay a submission CSV against the official rules and score it
  analyze   factor every target, report shared factors per puzzle
  polish    rewrite stored programs (re-derive values, drop redundant ones)
  reopt     window re-optimizer on stored programs (shorter helper chains)
  restore   list / restore automatic store backups (made before merge, polish, solve, reopt)
  merge     fold other submission CSVs into the best store (keeps shorter valid)
  export    write a submission from the best store (sample_submission fills gaps)
  stats     score breakdown of the best store (by family when practice data)
  gap       rank puzzles by how long their programs are for their kind (writes a CSV)
  recombine shortest program from the union of many programs' values (needs scipy)
  exact     exact search: prove small programs optimal or shorten them
  focus     long multi-method run on the worst puzzles from the gap report
  lns       large neighborhood search with sideways moves (walks across plateaus)
  swap      exhaustive two-for-one helper swaps (proves when none is left)
  swap3     three-for-two swaps among nearby helpers (NumPy on CPU, or --gpu)
  demo      solve synthetic puzzles - no Kaggle data needed
"""
import argparse
import glob
import multiprocessing as mp
import os
import shutil
import signal
import sys
import time
from collections import defaultdict
from math import gcd
from multiprocessing import Pool

from elfcalc import __version__
from elfcalc.accel import get_backend, swap3_sweep, swap_sweep_gpu
from elfcalc.exact import exact
from elfcalc.factor import fmt
from elfcalc.focus import focus
from elfcalc.gapreport import (gap_rows, load_proofs, save_proof, worst_ids,
                               write_gap_csv)
from elfcalc.generator import make_puzzles
from elfcalc.lns import lns
from elfcalc.optimize import solve_puzzle
from elfcalc.puzzle import load_puzzles
from elfcalc.recombine import HAVE_SCIPY, build_pools, expand_pool, recombine
from elfcalc.rewrite import polish, rebuild, reopt
from elfcalc.spinner import Spinner, clear_line
from elfcalc.structure import find_factor_hubs
from elfcalc.submission import (BestStore, load_submission, score_submission,
                                write_submission)
from elfcalc.swap import swap_sweep

# Default paths, relative to the project folder.
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
D_PUZZLES = os.path.join(DATA, "puzzles.csv")
D_SAMPLE = os.path.join(DATA, "sample_submission.csv")
D_STORE = os.path.join(ROOT, "results", "best_programs.json")
D_OUT = os.path.join(ROOT, "submissions", "submission.csv")
D_PROOFS = os.path.join(ROOT, "results", "proofs.json")
D_GAP = os.path.join(ROOT, "results", "gap_report.csv")
STOP_FILE = os.path.join(ROOT, "results", "STOP")  # create this file to stop a long run


# ------------------------------------------------------------------ helpers
def _worker(args):
    """Solve one puzzle in a worker process.

    Args:
        args (tuple): (puzzle, seconds, seed, incumbent program or None).

    Returns:
        tuple[str, list[list] | None, dict]: Puzzle id, best program and run info.
    """
    puzzle, seconds, seed, incumbent = args
    prog, info = solve_puzzle(puzzle, time_limit=seconds, seed=seed, incumbent=incumbent)
    return puzzle.id, prog, info


def _gap(store, p):
    """Distance of a puzzle's stored program from its lower bound.

    Args:
        store (BestStore): Program store.
        p (Puzzle): Puzzle.

    Returns:
        int: Program length minus lower bound (very large if no program is stored).
    """
    cur = store.programs.get(p.id)
    lb = p.lower_bound if p.lower_bound >= 0 else p.trivial_lower_bound
    return (len(cur) if cur is not None else 10 ** 9) - lb


def _size(store, p):
    """Size of a puzzle for time budgeting.

    Args:
        store (BestStore): Program store.
        p (Puzzle): Puzzle.

    Returns:
        int: Stored program length, or a rough guess from the target sizes.
    """
    cur = store.programs.get(p.id)
    if cur is not None:
        return len(cur)
    return sum(max(1, len(str(t)) - 4) for t in p.missing)  # rough cost guess


def _budgets(todo, store, seconds, flat=False, lo=0.25, hi=6.0):
    """Split the total time budget in proportion to puzzle size.

    Args:
        todo (list[Puzzle]): Puzzles to solve.
        store (BestStore): Program store (gives current sizes).
        seconds (float): Average seconds per puzzle.
        flat (bool): Give every puzzle the same time instead.
        lo (float): Minimum share (multiple of `seconds`).
        hi (float): Maximum share (multiple of `seconds`).

    Returns:
        dict[str, float]: Seconds per puzzle id.
    """
    if flat or not todo:
        return {p.id: seconds for p in todo}
    sizes = {p.id: _size(store, p) for p in todo}
    mean = sum(sizes.values()) / len(sizes)
    return {pid: min(hi * seconds, max(lo * seconds, seconds * s / mean))
            for pid, s in sizes.items()}


def _export(puzzles, store, out, sample_path):
    """Write a submission from the store, filling gaps from the sample file.

    Nothing is written if any program is missing or invalid.

    Args:
        puzzles (list[Puzzle]): All puzzles.
        store (BestStore): Program store.
        out (str): Output CSV path.
        sample_path (str | None): Sample submission used for missing puzzles.

    Returns:
        int | None: The score, or None if the submission was not written.
    """
    programs = dict(store.programs)
    missing = [p.id for p in puzzles if p.id not in programs]
    if missing and sample_path and os.path.exists(sample_path):
        sample = load_submission(sample_path)
        for pid in missing:
            if pid in sample:
                programs[pid] = sample[pid]
    missing = [p.id for p in puzzles if p.id not in programs]
    if missing:
        print(f"! {len(missing)} puzzles have no program - submission not written "
              f"(first: {missing[:5]})")
        return None
    total, errors = score_submission(puzzles, programs)
    if errors:
        print(f"! {len(errors)} invalid programs - submission not written. First: {errors[:3]}")
        return None
    write_submission(out, puzzles, programs)
    print(f"wrote {out}  score={total:,}")
    return total


# ----------------------------------------------------------------- commands
def cmd_solve(a):
    """`solve`: run the portfolio search and update the store.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, seconds,
            workers, seed, ids, worst, limit, no_export, flat).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    todo = puzzles
    if a.ids:
        want = set(a.ids.split(","))
        todo = [p for p in todo if p.id in want]
    if a.worst:
        todo = sorted(todo, key=lambda p: -_gap(store, p))[:a.worst]
    if a.limit:
        todo = todo[:a.limit]
    bk = store.backup("solve")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    print(f"ElfCalculator {__version__}: {len(todo)} puzzles, {a.seconds}s each, "
          f"{a.workers} worker(s), store total={before:,}")
    budgets = _budgets(todo, store, a.seconds, a.flat)
    jobs = [(p, budgets[p.id], a.seed, store.programs.get(p.id)) for p in todo]
    jobs.sort(key=lambda j: -j[1])  # longest first keeps all workers busy
    by_id = {p.id: p for p in puzzles}
    t0, improved, done = time.time(), 0, 0
    pool = _start_pool(a.workers)
    results = _results(pool, _worker, jobs)
    try:
        for pid, prog, info in results:
            done += 1
            old = store.programs.get(pid)
            before_len = len(old) if old else None
            better = prog is not None and store.offer(by_id[pid], prog)
            if better:
                improved += 1
                result = f"{before_len if before_len else '-'} -> {len(prog)}  IMPROVED"
            elif prog is None:
                result = "no valid program"
            else:
                result = f"{before_len} (no gain)"
            elapsed = time.time() - t0
            eta = elapsed / done * (len(todo) - done)
            print(f"  [{done}/{len(todo)}] {pid}: {result}  ({info['tried']} variants, "
                  f"{info['seconds']:.1f}s)  total={store.total(puzzles):,}  "
                  f"elapsed {elapsed / 60:.1f}m  ETA {eta / 60:.1f}m", flush=True)
            if done % 25 == 0:
                store.save()
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,} "
          f"({improved} improved, {time.time() - t0:.0f}s)")
    if not a.no_export:
        _export(puzzles, store, a.out, a.sample)


def _polish_job(args):
    """Polish and rebuild one program in a worker process.

    Args:
        args (tuple): (puzzle, program, merge flag).

    Returns:
        tuple[str, list[list]]: Puzzle id and the rewritten program.
    """
    puzzle, prog, merge = args
    return puzzle.id, rebuild(puzzle, polish(puzzle, prog, merge=merge))


def cmd_polish(a):
    """`polish`: rewrite every stored program (no new search).

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, workers,
            merge, no_export).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    todo = [p for p in puzzles if p.id in store.programs]
    bk = store.backup("polish")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    print(f"ElfCalculator {__version__}: polishing {len(todo)} stored programs "
          f"(merge={'on' if a.merge else 'off'}), total={before:,}")
    by_id = {p.id: p for p in puzzles}
    jobs = [(p, store.programs[p.id], a.merge) for p in todo]
    t0, done, improved = time.time(), 0, 0
    pool = _start_pool(a.workers)
    results = _results(pool, _polish_job, jobs, chunksize=4)
    try:
        for pid, prog in results:
            done += 1
            old = len(store.programs[pid])
            if store.offer(by_id[pid], prog):
                improved += 1
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  "
                      f"total={store.total(puzzles):,}", flush=True)
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,} "
          f"({improved} improved, {time.time() - t0:.0f}s)")
    if not a.no_export:
        _export(puzzles, store, a.out, a.sample)


def cmd_analyze(a):
    """`analyze`: factor every target and report shared factors per puzzle.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, ids, min_factor, verbose).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    if a.ids:
        want = set(a.ids.split(","))
        puzzles = [p for p in puzzles if p.id in want]
    tot_t = tot_s = 0
    for p in puzzles:
        T = sorted(set(p.targets) - set(p.starting_values))
        shared = 0
        for i, t in enumerate(T):
            if t >= 10 ** 6 and any(gcd(t, u) >= a.min_factor for j, u in enumerate(T) if j != i):
                shared += 1
        hubs = find_factor_hubs(p, min_factor=a.min_factor)
        tot_t += len(T)
        tot_s += shared
        if a.verbose or a.ids:
            print(f"{p.id}  starts={p.starting_values}  targets={len(T)}  sharing a factor>={a.min_factor}: {shared}")
            for t in T:
                print(f"    {t} = {fmt(t)}")
            for H in hubs:
                cov = [t for t in T if t % H == 0 and t != H]
                print(f"  hub {H} = {fmt(H)} divides {len(cov)} targets")
    print(f"{len(puzzles)} puzzles, {tot_t:,} targets, {tot_s:,} large targets share an exact "
          f"factor >= {a.min_factor:,} with another target ({100 * tot_s / max(tot_t, 1):.1f}%)")


def cmd_restore(a):
    """`restore`: list store backups, or restore one (default: the latest).

    The current store is backed up before it is replaced.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, list, n).

    Returns:
        None
    """
    folder = os.path.join(os.path.dirname(os.path.abspath(a.store)), "backups")
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not files:
        print(f"no backups in {folder}")
        return
    puzzles = load_puzzles(a.puzzles)
    for k, f in enumerate(files, 1):
        print(f"  [{k}] {os.path.basename(f)}  total={BestStore(f).total(puzzles):,}")
    if a.list:
        return
    pick = files[-1] if a.n is None else files[a.n - 1]
    cur = BestStore(a.store)
    keep = cur.backup("restore")
    shutil.copy2(pick, a.store)
    print(f"restored {os.path.basename(pick)} -> {a.store}"
          + (f"  (current store saved as {os.path.basename(keep)})" if keep else ""))
    _export(puzzles, BestStore(a.store), a.out, a.sample)


def _reopt_job(args):
    """Run the window re-optimizer on one program in a worker process.

    Args:
        args (tuple): (puzzle, program, seconds).

    Returns:
        tuple[str, list[list]]: Puzzle id and the rewritten program.
    """
    puzzle, prog, seconds = args
    return puzzle.id, reopt(puzzle, prog, time_limit=seconds)


def cmd_reopt(a):
    """`reopt`: window re-optimizer over all stored programs.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, seconds,
            workers, limit).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    todo = [p for p in puzzles if p.id in store.programs]
    if a.limit:
        todo = todo[:a.limit]
    bk = store.backup("reopt")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    print(f"ElfCalculator {__version__}: window re-optimizing {len(todo)} programs, "
          f"up to {a.seconds}s each, total={before:,}")
    by_id = {p.id: p for p in puzzles}
    jobs = [(p, store.programs[p.id], a.seconds) for p in todo]
    t0, done, improved = time.time(), 0, 0
    pool = _start_pool(a.workers)
    results = _results(pool, _reopt_job, jobs)
    try:
        for pid, prog in results:
            done += 1
            old = len(store.programs[pid])
            if store.offer(by_id[pid], prog):
                improved += 1
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  "
                      f"total={store.total(puzzles):,}", flush=True)
            if done % 25 == 0:
                store.save()
                print(f"  ... {done}/{len(todo)} done, total={store.total(puzzles):,}, "
                      f"{time.time() - t0:.0f}s", flush=True)
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,} ({improved} improved, "
          f"{time.time() - t0:.0f}s)")
    _export(puzzles, store, a.out, a.sample)


def cmd_validate(a):
    """`validate`: replay a submission CSV under the official rules and score it.

    Exits with status 1 if any program is invalid or missing.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, submission).

    Returns:
        None
    """
    if not os.path.exists(a.submission):
        sys.exit(f"submission not found: {a.submission}\n"
                 f"Run 'solve' (or 'export') first - it writes this file.")
    puzzles = load_puzzles(a.puzzles)
    with Spinner("validate"):
        programs = load_submission(a.submission)
        total, errors = score_submission(puzzles, programs)
    if errors:
        print(f"INVALID - Kaggle would reject this file. {len(errors)} problem(s):")
        for pid, msg in errors[:20]:
            print(f"  {pid}: {msg}")
        sys.exit(1)
    lb = sum(p.lower_bound if p.lower_bound >= 0 else p.trivial_lower_bound for p in puzzles)
    print(f"VALID  score={total:,}  (trivial lower bound {lb:,})")


def cmd_merge(a):
    """`merge`: fold other submission CSVs into the store.

    The shortest valid program per puzzle wins. Missing or unreadable files are
    skipped with a warning.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, files).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    by_id = {p.id: p for p in puzzles}
    store = BestStore(a.store)
    bk = store.backup("merge")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    with Spinner("merge") as spin:
        for k, path in enumerate(a.files, 1):
            spin.status(f"file {k}/{len(a.files)}")
            n = 0
            if not os.path.exists(path):
                spin.write(f"{path}: NOT FOUND - skipped")
                continue
            try:
                sub = load_submission(path)
            except (ValueError, OSError) as e:
                spin.write(f"{path}: cannot read ({e}) - skipped")
                continue
            for pid, prog in sub.items():
                if pid in by_id and store.offer(by_id[pid], prog):
                    n += 1
            spin.write(f"{path}: {n} improvements")
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,}")
    _export(puzzles, store, a.out, a.sample)


def cmd_export(a):
    """`export`: write a submission from the store.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample).

    Returns:
        None
    """
    _export(load_puzzles(a.puzzles), BestStore(a.store), a.out, a.sample)


def cmd_stats(a):
    """`stats`: score breakdown by family and tier, plus the largest gaps.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    groups = defaultdict(lambda: [0, 0, 0])
    for p in puzzles:
        prog = store.programs.get(p.id)
        if prog is None:
            continue
        g = groups[(p.family or "-", p.design_tier or "-")]
        g[0] += 1
        g[1] += len(prog)
        g[2] += p.lower_bound if p.lower_bound >= 0 else p.trivial_lower_bound
    print(f"{'family':<16}{'tier':<8}{'n':>6}{'instr':>10}{'lb':>8}{'ratio':>8}")
    for (fam, tier), (n, s, lb) in sorted(groups.items()):
        print(f"{fam:<16}{tier:<8}{n:>6}{s:>10,}{lb:>8,}{s / max(lb, 1):>8.2f}")
    print(f"solved {sum(g[0] for g in groups.values())}/{len(puzzles)}  "
          f"total={store.total(puzzles):,}")
    worst = sorted(puzzles, key=lambda p: -_gap(store, p))[:10]
    print("largest gaps:", ", ".join(f"{p.id}({_gap(store, p)})" for p in worst
                                     if p.id in store.programs))


def cmd_demo(a):
    """`demo`: solve synthetic puzzles (no Kaggle data needed).

    Args:
        a (argparse.Namespace): Parsed arguments (n, seconds, seed).

    Returns:
        None
    """
    puzzles = make_puzzles(a.n, seed=a.seed)
    total = lb = 0
    t0 = time.time()
    for p in puzzles:
        prog, info = solve_puzzle(p, time_limit=a.seconds, seed=a.seed)
        total += len(prog)
        lb += p.trivial_lower_bound
        print(f"{p.id} {p.family:<15} targets={len(p.missing):>3}  instr={len(prog):>4}  "
              f"variants={info['tried']}")
    print(f"demo total={total:,}  trivial lb={lb:,}  {time.time() - t0:.1f}s - all programs validated")



def _ignore_sigint():
    """Worker-process initializer: leave Ctrl+C to the main process.

    Returns:
        None
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _start_pool(workers):
    """Create a worker pool, or None for a single worker.

    Args:
        workers (int): Number of worker processes.

    Returns:
        multiprocessing.pool.Pool | None: The pool, or None when workers <= 1.
    """
    if workers <= 1:
        return None
    return Pool(workers, initializer=_ignore_sigint)


def _results(pool, fn, jobs, chunksize=1):
    """Yield job results, staying responsive to Ctrl+C and to the stop file.

    While waiting, a braille spinner shows the command, how many jobs are done
    and the elapsed time (on an interactive console only; see elfcalc/spinner.py).

    On Windows, Ctrl+C cannot interrupt a wait on the pool that has no timeout, so
    results are polled every half second. Creating results/STOP (for example with
    `type nul > results\\STOP` in Command Prompt or `New-Item results\\STOP` in
    PowerShell, from another window) stops the run the same way.

    Args:
        pool (multiprocessing.pool.Pool | None): Pool from _start_pool, or None.
        fn (callable): Job function.
        jobs (list): Job arguments.
        chunksize (int): Jobs sent to a worker at a time.

    Yields:
        object: Each job's result, in completion order.

    Raises:
        KeyboardInterrupt: On Ctrl+C or when the stop file appears.
    """
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)                     # stale file from an earlier run
    it = map(fn, jobs) if pool is None else pool.imap_unordered(fn, jobs, chunksize)
    total, done = len(jobs), 0
    label = fn.__name__.strip("_").replace("_job", "").replace("worker", "solve")
    spin = Spinner(label)
    spin.status(f"0/{total} done")
    spin.start()
    try:
        while True:
            if os.path.exists(STOP_FILE):
                os.remove(STOP_FILE)
                spin.write("stop file found")
                raise KeyboardInterrupt
            try:
                result = next(it) if pool is None else it.next(timeout=0.5)
            except mp.TimeoutError:
                continue
            except StopIteration:
                return
            done += 1
            spin.pause()                         # the caller prints this result
            yield result
            spin.status(f"{done}/{total} done")
            spin.resume()
    finally:
        spin.stop()


def _select(puzzles, store, a):
    """Pick the puzzles a command works on: --ids, else --worst N, else all.

    Args:
        puzzles (list[Puzzle]): All puzzles.
        store (BestStore): Program store.
        a (argparse.Namespace): Parsed arguments (ids, worst, proofs).

    Returns:
        list[Puzzle]: Selected puzzles that have a stored program.
    """
    have = [p for p in puzzles if p.id in store.programs]
    if getattr(a, "ids", None):
        want = set(a.ids.split(","))
        return [p for p in have if p.id in want]
    if getattr(a, "worst", None):
        rows = gap_rows(have, store.programs, load_proofs(a.proofs))
        want = worst_ids(rows, a.worst)
        by_id = {p.id: p for p in have}
        return [by_id[i] for i in want]
    return have


def _expand_files(patterns):
    """Expand file names and glob patterns (Windows shells do not expand them).

    Args:
        patterns (list[str]): Paths or patterns such as pub/**/*.csv.

    Returns:
        list[str]: Existing files, sorted, without duplicates.
    """
    out = []
    for pat in patterns:
        hits = glob.glob(pat, recursive=True)
        out.extend(hits if hits else [pat])
    return sorted(dict.fromkeys(out))


def cmd_gap(a):
    """`gap`: rank puzzles by excess over their peers and write a CSV report.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, proofs, report, top).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    with Spinner("gap report"):
        rows = gap_rows(puzzles, store.programs, load_proofs(a.proofs))
        write_gap_csv(a.report, rows)
    opt = sum(1 for r in rows if r["optimal"] == "yes")
    pos = sum(r["excess"] for r in rows if r["excess"] > 0 and r["optimal"] != "yes")
    print(f"ElfCalculator {__version__}: {len(rows)} programs, total={store.total(puzzles):,}, "
          f"trivial lower bound={sum(r['lb'] for r in rows):,}")
    print(f"proved optimal: {opt}   sum of positive excess over peers: {pos:,.0f}")
    print(f"{'rank':>4} {'id':<13}{'len':>5}{'lb':>5}{'tgts':>5}{'digits':>7}{'peers':>7}"
          f"{'excess':>8}{'pct':>7}")
    for r in rows[:a.top]:
        print(f"{r['rank']:>4} {r['id']:<13}{r['length']:>5}{r['lb']:>5}{r['missing']:>5}"
              f"{r['digits']:>7.1f}{r['peer_median']:>7.0f}{r['excess']:>8.0f}{r['excess_pct']:>6.0f}%")
    print(f"report: {a.report}")


def _recombine_job(args):
    """Recombine one puzzle in a worker process.

    Args:
        args (tuple): (puzzle, incumbent, pool, seconds, expand levels, min_hits, cap).

    Returns:
        tuple[str, list[list] | None, dict]: Puzzle id, shorter program or None, info.
    """
    puzzle, inc, pool, seconds, levels, min_hits, cap = args
    extra = set()
    for _ in range(levels):
        extra |= expand_pool(puzzle, pool | extra, min_hits=min_hits, cap=cap)
    prog, info = recombine(puzzle, inc, pool, extra=extra, time_limit=seconds)
    info["extra"] = len(extra)
    return puzzle.id, prog, info


def cmd_recombine(a):
    """`recombine`: shortest program from the union of many programs' values.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, proofs,
            files, ids, worst, seconds, workers, expand, min_hits, cap).

    Returns:
        None
    """
    if not HAVE_SCIPY:
        sys.exit("recombine needs scipy:  pip install scipy")
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    files = _expand_files(a.files)
    with Spinner(f"reading {len(files)} program files") as spin:
        pools, best = build_pools(puzzles, files, log=spin.write)
    by_id = {p.id: p for p in puzzles}
    bk = store.backup("recombine")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    merged = sum(1 for pid, prog in best.items() if store.offer(by_id[pid], prog))
    if merged:
        print(f"{merged} shorter programs taken straight from the files")
    todo = _select(puzzles, store, a)
    print(f"ElfCalculator {__version__}: recombining {len(todo)} puzzles from {len(files)} files, "
          f"expand={a.expand} level(s), up to {a.seconds}s each, total={store.total(puzzles):,}")
    jobs = [(p, store.programs[p.id], pools[p.id], a.seconds, a.expand, a.min_hits, a.cap)
            for p in todo]
    t0, done, improved = time.time(), 0, 0
    counts = defaultdict(int)
    pool = _start_pool(a.workers)
    results = _results(pool, _recombine_job, jobs)
    try:
        for pid, prog, info in results:
            done += 1
            counts[info["status"]] += 1
            old = len(store.programs[pid])
            if prog is not None and store.offer(by_id[pid], prog):
                improved += 1
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  "
                      f"total={store.total(puzzles):,}", flush=True)
            elif info["status"] == "proved":
                save_proof(a.proofs, pid, old, "recombine",
                           f"pool={info['pool']} extra={info['extra']} files={len(files)}")
            if done % 25 == 0:
                store.save()
                print(f"  ... {done}/{len(todo)}, total={store.total(puzzles):,}, "
                      f"{time.time() - t0:.0f}s", flush=True)
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print("status: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"store total {before:,} -> {store.total(puzzles):,} ({improved} improved, "
          f"{time.time() - t0:.0f}s)")
    _export(puzzles, store, a.out, a.sample)


def _exact_job(args):
    """Run the exact search on one puzzle in a worker process.

    Args:
        args (tuple): (puzzle, incumbent, seconds).

    Returns:
        tuple[str, list[list] | None, dict]: Puzzle id, shorter program or None, info.
    """
    puzzle, inc, seconds = args
    prog, info = exact(puzzle, inc, time_limit=seconds)
    return puzzle.id, prog, info


def cmd_exact(a):
    """`exact`: prove small programs optimal or shorten them.

    By default runs on every puzzle whose stored program is at most --max-len long.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, proofs,
            ids, max_len, seconds, workers).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    by_id = {p.id: p for p in puzzles}
    if a.ids:
        want = set(a.ids.split(","))
        todo = [p for p in puzzles if p.id in want and p.id in store.programs]
    else:
        todo = [p for p in puzzles if p.id in store.programs
                and len(store.programs[p.id]) <= a.max_len]
    bk = store.backup("exact")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    print(f"ElfCalculator {__version__}: exact search on {len(todo)} puzzles, "
          f"up to {a.seconds}s each")
    jobs = [(p, store.programs[p.id], a.seconds) for p in todo]
    counts = defaultdict(int)
    pool = _start_pool(a.workers)
    results = _results(pool, _exact_job, jobs)
    try:
        for pid, prog, info in results:
            counts[info["status"]] += 1
            old = len(store.programs[pid])
            if prog is not None and store.offer(by_id[pid], prog):
                print(f"  {pid}: {old} -> {len(prog)} (exact optimum)", flush=True)
                save_proof(a.proofs, pid, len(prog), "exact", "optimal")
            elif info["status"] == "optimal":
                save_proof(a.proofs, pid, old, "exact", "optimal")
                print(f"  {pid}: {old} proved optimal", flush=True)
            elif info["status"] == "budget":
                print(f"  {pid}: {old}, proved lower bound {info['lower_bound']} "
                      f"(budget used)", flush=True)
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print("status: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"store total {before:,} -> {store.total(puzzles):,}")
    _export(puzzles, store, a.out, a.sample)


def _focus_job(args):
    """Run the focus runner on one puzzle in a worker process.

    Args:
        args (tuple): (puzzle, incumbent, pool, seconds, seed, window).

    Returns:
        tuple[str, list[list], dict]: Puzzle id, best program, info.
    """
    puzzle, inc, pool, seconds, seed, window = args
    prog, info = focus(puzzle, inc, pool, seconds=seconds, seed=seed, window=window)
    return puzzle.id, prog, info


def cmd_focus(a):
    """`focus`: long multi-method run on the worst puzzles of the gap report.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, proofs,
            files, ids, worst, seconds, workers, seed, window).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    by_id = {p.id: p for p in puzzles}
    files = _expand_files(a.files) if a.files else []
    if files:
        with Spinner(f"reading {len(files)} program files") as spin:
            pools, best = build_pools(puzzles, files, log=spin.write)
    else:
        pools, best = {p.id: set() for p in puzzles}, {}
    for pid, prog in best.items():
        store.offer(by_id[pid], prog)
    todo = _select(puzzles, store, a)
    bk = store.backup("focus")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    hours = len(todo) * a.seconds / max(a.workers, 1) / 3600
    print(f"ElfCalculator {__version__}: focus on {len(todo)} puzzles, {a.seconds:.0f}s each, "
          f"{a.workers} worker(s) - about {hours:.1f} h.")
    print("  Stop safely with Ctrl+C, or create the file results\\STOP from another window")
    if not HAVE_SCIPY:
        print("  (scipy not installed - recombination step skipped; pip install scipy)")
    jobs = [(p, store.programs[p.id], pools[p.id], a.seconds, a.seed, a.window) for p in todo]
    t0, done, improved = time.time(), 0, 0
    pool = _start_pool(a.workers)
    results = _results(pool, _focus_job, jobs)
    try:
        for pid, prog, info in results:
            done += 1
            old = len(store.programs[pid])
            if store.offer(by_id[pid], prog):
                improved += 1
                how = ", ".join(f"{h} {x}->{y}" for _, h, x, y in info["improvements"])
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  ({how})  "
                      f"total={store.total(puzzles):,}", flush=True)
            else:
                print(f"  [{done}/{len(todo)}] {pid}: no gain ({info['rounds']} rounds, "
                      f"bank {info['bank']} values)", flush=True)
            store.save()
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,} ({improved} improved, "
          f"{time.time() - t0:.0f}s)")
    _export(puzzles, store, a.out, a.sample)


def _lns_job(args):
    """Run LNS on one puzzle in a worker process.

    Args:
        args (tuple): (puzzle, incumbent, seconds, seed, k_max, p_sideways, stall).

    Returns:
        tuple[str, list[list], dict]: Puzzle id, best program, info.
    """
    puzzle, inc, seconds, seed, k_max, p_side, stall = args
    prog, info = lns(puzzle, inc, time_limit=seconds, seed=seed, k_max=k_max,
                     p_sideways=p_side, stall=stall)
    return puzzle.id, prog, info


def cmd_lns(a):
    """`lns`: large neighborhood search with sideways moves on selected puzzles.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, proofs,
            ids, worst, seconds, workers, seed, k_max, sideways, stall).

    Returns:
        None
    """
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    by_id = {p.id: p for p in puzzles}
    todo = _select(puzzles, store, a)
    bk = store.backup("lns")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    hours = len(todo) * a.seconds / max(a.workers, 1) / 3600
    print(f"ElfCalculator {__version__}: LNS on {len(todo)} puzzles, {a.seconds:.0f}s each, "
          f"{a.workers} worker(s) - about {hours:.1f} h.")
    print("  Stop safely with Ctrl+C, or create the file results\\STOP from another window")
    jobs = [(p, store.programs[p.id], a.seconds, a.seed * 100003 + k, a.k_max, a.sideways,
             a.stall) for k, p in enumerate(todo)]
    t0, done, improved = time.time(), 0, 0
    pool = _start_pool(a.workers)
    results = _results(pool, _lns_job, jobs)
    try:
        for pid, prog, info in results:
            done += 1
            old = len(store.programs[pid])
            tag = (f"{info['moves']} moves, {info['sideways']} sideways, "
                   f"{info['kicks']} kicks")
            if store.offer(by_id[pid], prog):
                improved += 1
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  ({tag})  "
                      f"total={store.total(puzzles):,}", flush=True)
            else:
                print(f"  [{done}/{len(todo)}] {pid}: no gain ({tag})", flush=True)
            store.save()
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,} ({improved} improved, "
          f"{time.time() - t0:.0f}s)")
    _export(puzzles, store, a.out, a.sample)


def _swap_job(args):
    """Run the two-for-one swap sweep on one puzzle in a worker process.

    Progress lines are printed by the worker itself, so they appear while a
    puzzle is still being swept.

    Args:
        args (tuple): (puzzle, incumbent, seconds, progress interval in seconds
            (0 = off), gpu (True for the batched GPU sweep)).

    Returns:
        tuple[str, list[list], dict]: Puzzle id, best program, info.
    """
    puzzle, inc, seconds, every, gpu = args

    def say(msg):
        """Print a progress line from the worker.

        Args:
            msg (str): Message.

        Returns:
            None
        """
        print(f"{clear_line()}    ... {msg}", flush=True)

    sweep = swap_sweep_gpu if gpu else swap_sweep
    prog, info = sweep(puzzle, inc, time_limit=seconds, log=say,
                       progress=say if every > 0 else None, every=every or 30.0)
    return puzzle.id, prog, info


def cmd_swap(a):
    """`swap`: exhaustive two-for-one helper swaps on selected puzzles.

    Puzzles already swept to the end at their current length (recorded in the
    proofs file) are skipped, so a rerun only does new work.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, proofs,
            ids, worst, seconds, workers, redo, progress, gpu).

    Returns:
        None
    """
    if a.gpu:
        try:
            _, backend = get_backend()
        except RuntimeError as e:
            sys.exit(str(e))
        print(f"GPU mode: {backend}")
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    by_id = {p.id: p for p in puzzles}
    proofs = load_proofs(a.proofs)
    if a.ids:
        want = set(a.ids.split(","))
        todo = [p for p in puzzles if p.id in want and p.id in store.programs]
    else:
        have = [p for p in puzzles if p.id in store.programs]
        todo = sorted(have, key=lambda p: -(len(store.programs[p.id]) - p.trivial_lower_bound))
        todo = todo[:a.worst]
    if not a.redo:
        skip = [p for p in todo
                if proofs.get(p.id, {}).get("swap", {}).get("length") == len(store.programs[p.id])]
        todo = [p for p in todo if p not in skip]
        if skip:
            print(f"skipping {len(skip)} puzzles already swept at their current length "
                  f"(--redo to sweep again)")
    if not todo:
        print("nothing to sweep")
        return
    bk = store.backup("swap")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    print(f"ElfCalculator {__version__}: two-for-one swap sweep on {len(todo)} puzzles "
          f"(most overhead first), up to {a.seconds:.0f}s each, {a.workers} worker(s).")
    print("  Stop safely with Ctrl+C, or create the file results\\STOP from another window")
    jobs = [(p, store.programs[p.id], a.seconds, a.progress, a.gpu) for p in todo]
    t0, done, improved, complete = time.time(), 0, 0, 0
    pool = _start_pool(a.workers)
    results = _results(pool, _swap_job, jobs)
    try:
        for pid, prog, info in results:
            done += 1
            old = len(store.programs[pid])
            tag = (f"{info['pairs_checked']:,} pairs, {info['seconds']:.0f}s"
                   + ("" if info["complete"] else ", not finished"))
            if store.offer(by_id[pid], prog):
                improved += 1
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  ({tag})  "
                      f"total={store.total(puzzles):,}", flush=True)
            else:
                print(f"  [{done}/{len(todo)}] {pid}: no swap ({tag})", flush=True)
            if info["complete"]:
                complete += 1
                save_proof(a.proofs, pid, len(prog), "swap",
                           f"no two-for-one swap; {info['pairs_total']} pairs")
            store.save()
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,} ({improved} improved, "
          f"{complete} swept to the end, {time.time() - t0:.0f}s)")
    _export(puzzles, store, a.out, a.sample)


def _swap3_job(args):
    """Run the three-for-two sweep on one puzzle in a worker process.

    Args:
        args (tuple): (puzzle, incumbent, seconds, window, gpu, progress interval
            in seconds (0 = off)).

    Returns:
        tuple[str, list[list], dict]: Puzzle id, best program, info.
    """
    puzzle, inc, seconds, window, gpu, every = args

    def say(msg):
        """Print a progress line from the worker.

        Args:
            msg (str): Message.

        Returns:
            None
        """
        print(f"{clear_line()}    ... {msg}", flush=True)

    prog, info = swap3_sweep(puzzle, inc, time_limit=seconds, window=window, gpu=gpu,
                             log=say, progress=say if every > 0 else None,
                             every=every or 30.0)
    return puzzle.id, prog, info


def cmd_swap3(a):
    """`swap3`: three-for-two helper swaps among nearby helpers.

    Puzzles already swept at their current length with at least this window
    (recorded in the proofs file) are skipped unless --redo is given.

    Args:
        a (argparse.Namespace): Parsed arguments (puzzles, store, out, sample, proofs,
            ids, worst, seconds, workers, window, gpu, redo, progress).

    Returns:
        None
    """
    try:
        _, backend = get_backend(a.gpu)
    except RuntimeError as e:
        sys.exit(str(e))
    puzzles = load_puzzles(a.puzzles)
    store = BestStore(a.store)
    by_id = {p.id: p for p in puzzles}
    proofs = load_proofs(a.proofs)
    if a.ids:
        want = set(a.ids.split(","))
        todo = [p for p in puzzles if p.id in want and p.id in store.programs]
    else:
        have = [p for p in puzzles if p.id in store.programs]
        todo = sorted(have, key=lambda p: -(len(store.programs[p.id]) - p.trivial_lower_bound))
        todo = todo[:a.worst]
    if not a.redo:
        def swept(p):
            """Whether a puzzle was already swept at its length with at least this window.

            Args:
                p (Puzzle): The puzzle.

            Returns:
                bool: True to skip it.
            """
            rec = proofs.get(p.id, {}).get("swap3", {})
            return (rec.get("length") == len(store.programs[p.id])
                    and int(rec.get("window", 0)) >= a.window)
        skip = [p for p in todo if swept(p)]
        todo = [p for p in todo if not swept(p)]
        if skip:
            print(f"skipping {len(skip)} puzzles already swept at their current length "
                  f"(--redo to sweep again)")
    if not todo:
        print("nothing to sweep")
        return
    bk = store.backup("swap3")
    if bk:
        print(f"backup: {bk}")
    before = store.total(puzzles)
    print(f"ElfCalculator {__version__}: three-for-two sweep (window {a.window}) on {len(todo)} "
          f"puzzles, up to {a.seconds:.0f}s each, {a.workers} worker(s), {backend}.")
    print("  Stop safely with Ctrl+C, or create the file results\\STOP from another window")
    jobs = [(p, store.programs[p.id], a.seconds, a.window, a.gpu, a.progress) for p in todo]
    t0, done, improved, complete = time.time(), 0, 0, 0
    pool = _start_pool(a.workers)
    results = _results(pool, _swap3_job, jobs)
    try:
        for pid, prog, info in results:
            done += 1
            old = len(store.programs[pid])
            tag = (f"{info['triples_checked']:,} triples, {info['rows2']:,} candidate pairs, "
                   f"{info['seconds']:.0f}s" + ("" if info["complete"] else ", not finished"))
            if store.offer(by_id[pid], prog):
                improved += 1
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  ({tag})  "
                      f"total={store.total(puzzles):,}", flush=True)
            else:
                print(f"  [{done}/{len(todo)}] {pid}: no swap ({tag})", flush=True)
            if info["complete"]:
                complete += 1
                save_proof(a.proofs, pid, len(prog), "swap3",
                           f"no three-for-two among {info['triples_total']} triples",
                           window=a.window)
            store.save()
    except KeyboardInterrupt:
        print("stopped - saving")
    finally:
        if pool:
            pool.terminate()
        store.save()
    print(f"store total {before:,} -> {store.total(puzzles):,} ({improved} improved, "
          f"{complete} swept to the end, {time.time() - t0:.0f}s)")
    _export(puzzles, store, a.out, a.sample)


def main(argv=None):
    """Command-line entry point.

    Args:
        argv (list[str] | None): Arguments (default: sys.argv[1:]).

    Returns:
        None
    """
    ap = argparse.ArgumentParser(prog="ElfCalculator", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"ElfCalculator {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(s, out=True):
        """Add the options shared by most commands to a subparser.

        Args:
            s (argparse.ArgumentParser): Subparser.
            out (bool): Also add --out and --sample.

        Returns:
            None
        """
        s.add_argument("--puzzles", default=D_PUZZLES)
        s.add_argument("--store", default=D_STORE)
        if out:
            s.add_argument("--out", default=D_OUT)
            s.add_argument("--sample", default=D_SAMPLE,
                           help="fallback programs for puzzles not yet solved")

    s = sub.add_parser("solve")
    common(s)
    s.add_argument("--seconds", type=float, default=5.0, help="time budget per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--seed", type=int, default=0, help="change to explore new random variants")
    s.add_argument("--ids", help="comma-separated puzzle ids")
    s.add_argument("--worst", type=int, help="only the N puzzles with the largest gap to lower bound")
    s.add_argument("--limit", type=int, help="only the first N puzzles")
    s.add_argument("--no-export", action="store_true")
    s.add_argument("--flat", action="store_true",
                   help="same time for every puzzle (default: scaled by puzzle size)")
    s.set_defaults(fn=cmd_solve)

    s = sub.add_parser("polish", help="rewrite stored programs (no new search)")
    common(s)
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--merge", action="store_true", help="also try 2-for-1 merges (much slower)")
    s.add_argument("--no-export", action="store_true")
    s.set_defaults(fn=cmd_polish)

    s = sub.add_parser("restore", help="list or restore store backups")
    common(s)
    s.add_argument("--list", action="store_true", help="only list backups")
    s.add_argument("--n", type=int, help="backup number from --list (default: latest)")
    s.set_defaults(fn=cmd_restore)

    s = sub.add_parser("reopt", help="window re-optimizer on stored programs")
    common(s)
    s.add_argument("--seconds", type=float, default=30.0, help="max time per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--limit", type=int)
    s.set_defaults(fn=cmd_reopt)

    s = sub.add_parser("analyze", help="factor targets; report shared factors")
    s.add_argument("--puzzles", default=D_PUZZLES)
    s.add_argument("--ids", help="comma-separated puzzle ids (prints full factorizations)")
    s.add_argument("--min-factor", type=int, default=1000)
    s.add_argument("--verbose", action="store_true", help="print every puzzle")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("validate")
    s.add_argument("--puzzles", default=D_PUZZLES)
    s.add_argument("--submission", default=D_OUT)
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("merge")
    common(s)
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_merge)

    s = sub.add_parser("export")
    common(s)
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("stats")
    common(s, out=False)
    s.set_defaults(fn=cmd_stats)

    s = sub.add_parser("gap", help="rank puzzles by excess over their peers")
    common(s, out=False)
    s.add_argument("--proofs", default=D_PROOFS)
    s.add_argument("--report", default=D_GAP, help="CSV report path")
    s.add_argument("--top", type=int, default=25, help="rows to print")
    s.set_defaults(fn=cmd_gap)

    s = sub.add_parser("recombine", help="shortest program from many programs' values")
    common(s)
    s.add_argument("files", nargs="*", help="submission CSVs / store JSONs (globs allowed)")
    s.add_argument("--proofs", default=D_PROOFS)
    s.add_argument("--ids", help="comma-separated puzzle ids")
    s.add_argument("--worst", type=int, help="only the N worst puzzles of the gap report")
    s.add_argument("--seconds", type=float, default=60.0, help="solver time per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--expand", type=int, default=1, help="rounds of new-helper expansion (0 = off)")
    s.add_argument("--min-hits", type=int, default=2, help="targets a new helper must serve")
    s.add_argument("--cap", type=int, default=600, help="new helpers per expansion round")
    s.set_defaults(fn=cmd_recombine)

    s = sub.add_parser("exact", help="prove small programs optimal or shorten them")
    common(s)
    s.add_argument("--proofs", default=D_PROOFS)
    s.add_argument("--ids", help="comma-separated puzzle ids")
    s.add_argument("--max-len", type=int, default=20, help="programs up to this length")
    s.add_argument("--seconds", type=float, default=60.0, help="time per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.set_defaults(fn=cmd_exact)

    s = sub.add_parser("focus", help="long multi-method run on the worst puzzles")
    common(s)
    s.add_argument("files", nargs="*", help="extra program files for the value bank (globs allowed)")
    s.add_argument("--proofs", default=D_PROOFS)
    s.add_argument("--ids", help="comma-separated puzzle ids")
    s.add_argument("--worst", type=int, default=50, help="N worst puzzles of the gap report")
    s.add_argument("--seconds", type=float, default=600.0, help="time budget per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--seed", type=int, default=1, help="change for new fresh constructions")
    s.add_argument("--window", type=int, default=8, help="starting reopt window")
    s.set_defaults(fn=cmd_focus)

    s = sub.add_parser("lns", help="large neighborhood search with sideways moves")
    common(s)
    s.add_argument("--proofs", default=D_PROOFS)
    s.add_argument("--ids", help="comma-separated puzzle ids")
    s.add_argument("--worst", type=int, default=100, help="N worst puzzles of the gap report")
    s.add_argument("--seconds", type=float, default=600.0, help="time budget per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--seed", type=int, default=1, help="change for a different search path")
    s.add_argument("--k-max", type=int, default=5, help="largest number of helpers destroyed per move")
    s.add_argument("--sideways", type=float, default=0.3, help="chance to accept an equal-length move")
    s.add_argument("--stall", type=int, default=200, help="moves without progress before a kick")
    s.set_defaults(fn=cmd_lns)

    s = sub.add_parser("swap", help="exhaustive two-for-one helper swaps")
    common(s)
    s.add_argument("--proofs", default=D_PROOFS)
    s.add_argument("--ids", help="comma-separated puzzle ids")
    s.add_argument("--worst", type=int, default=1000,
                   help="N puzzles with the most overhead (length - lower bound)")
    s.add_argument("--seconds", type=float, default=900.0, help="time limit per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--redo", action="store_true", help="sweep puzzles already swept again")
    s.add_argument("--progress", type=float, default=30.0,
                   help="seconds between progress lines per worker (0 = only results)")
    s.add_argument("--gpu", action="store_true",
                   help="batched sweep on an NVIDIA GPU (needs: pip install cupy-cuda12x)")
    s.set_defaults(fn=cmd_swap)

    s = sub.add_parser("swap3", help="three-for-two swaps among nearby helpers")
    common(s)
    s.add_argument("--proofs", default=D_PROOFS)
    s.add_argument("--ids", help="comma-separated puzzle ids")
    s.add_argument("--worst", type=int, default=1000,
                   help="N puzzles with the most overhead (length - lower bound)")
    s.add_argument("--seconds", type=float, default=900.0, help="time limit per puzzle")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--window", type=int, default=12,
                   help="the three helpers lie within this many consecutive helpers")
    s.add_argument("--gpu", action="store_true", help="run on an NVIDIA GPU (CuPy)")
    s.add_argument("--redo", action="store_true", help="sweep puzzles already swept again")
    s.add_argument("--progress", type=float, default=30.0,
                   help="seconds between progress lines per worker (0 = only results)")
    s.set_defaults(fn=cmd_swap3)

    s = sub.add_parser("demo")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seconds", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=2026)
    s.set_defaults(fn=cmd_demo)

    a = ap.parse_args(argv)
    for d in ("results", "submissions", "data"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    if getattr(a, "puzzles", None) and a.cmd != "demo" and not os.path.exists(a.puzzles):
        sys.exit(f"puzzles file not found: {a.puzzles}\n"
                 f"Download with:  kaggle competitions download -c santa-2026 -p data\n"
                 f"then unzip puzzles.csv, practice_puzzles.csv, sample_submission.csv into data/")
    a.fn(a)


if __name__ == "__main__":
    main()
