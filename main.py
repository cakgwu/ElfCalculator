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
  demo      solve synthetic puzzles - no Kaggle data needed
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

from elfcalc import __version__
from elfcalc.generator import make_puzzles
from elfcalc.optimize import solve_puzzle
from elfcalc.puzzle import load_puzzles
from elfcalc.submission import (BestStore, load_submission, score_submission,
                                write_submission)

# Default paths, relative to the project folder.
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
D_PUZZLES = os.path.join(DATA, "puzzles.csv")
D_SAMPLE = os.path.join(DATA, "sample_submission.csv")
D_STORE = os.path.join(ROOT, "results", "best_programs.json")
D_OUT = os.path.join(ROOT, "submissions", "submission.csv")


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
    pool = Pool(a.workers) if a.workers > 1 else None
    results = pool.imap_unordered(_worker, jobs) if pool else map(_worker, jobs)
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
    from elfcalc.rewrite import polish, rebuild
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
    pool = Pool(a.workers) if a.workers > 1 else None
    results = pool.imap_unordered(_polish_job, jobs, chunksize=4) if pool else map(_polish_job, jobs)
    try:
        for pid, prog in results:
            done += 1
            old = len(store.programs[pid])
            if store.offer(by_id[pid], prog):
                improved += 1
                print(f"  [{done}/{len(todo)}] {pid}: {old} -> {len(prog)}  "
                      f"total={store.total(puzzles):,}", flush=True)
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
    from math import gcd
    from elfcalc.factor import fmt
    from elfcalc.structure import find_factor_hubs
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
    import glob
    import shutil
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
    from elfcalc.rewrite import reopt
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
    pool = Pool(a.workers) if a.workers > 1 else None
    results = pool.imap_unordered(_reopt_job, jobs) if pool else map(_reopt_job, jobs)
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
    for path in a.files:
        n = 0
        if not os.path.exists(path):
            print(f"{path}: NOT FOUND - skipped")
            continue
        try:
            sub = load_submission(path)
        except (ValueError, OSError) as e:
            print(f"{path}: cannot read ({e}) - skipped")
            continue
        for pid, prog in sub.items():
            if pid in by_id and store.offer(by_id[pid], prog):
                n += 1
        print(f"{path}: {n} improvements")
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
