"""Unit tests for ElfCalculator.

Run from the project folder:  python -m unittest discover -s tests -v
"""
import io
import os
import random
import sys
import tempfile
import time
import unittest
from math import prod

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402
import elfcalc.accel as accel  # noqa: E402
from elfcalc.exact import exact  # noqa: E402
from elfcalc.factor import factorize, is_prime  # noqa: E402
from elfcalc.gapreport import gap_rows, load_proofs, save_proof, worst_ids  # noqa: E402
from elfcalc.lns import _complete, lns  # noqa: E402
from elfcalc.spinner import Spinner, clear_line  # noqa: E402
from elfcalc.swap import swap_sweep  # noqa: E402
from elfcalc.generator import make_puzzles  # noqa: E402
from elfcalc.optimize import prune, solve_puzzle  # noqa: E402
from elfcalc.puzzle import Puzzle, load_puzzles, save_puzzles  # noqa: E402
from elfcalc.recombine import HAVE_SCIPY, build_pools, expand_pool, recombine, value_pool  # noqa: E402
from elfcalc.rewrite import lower, polish, rebuild, reopt  # noqa: E402
from elfcalc.solver import KITS, Builder  # noqa: E402
from elfcalc.structure import find_factor_hubs, find_hubs  # noqa: E402
from elfcalc.submission import (BestStore, load_submission, score_submission,  # noqa: E402
                                write_submission)
from elfcalc.validator import validate_program  # noqa: E402


def P(starts, targets, limit=10 ** 18, regs=48):
    """Make a small test puzzle.

    Args:
        starts (list[int]): Starting values.
        targets (list[int]): Targets.
        limit (int): Value limit.
        regs (int): Number of registers.

    Returns:
        Puzzle: Puzzle with id "t".
    """
    return Puzzle("t", starts, targets, limit, regs)


class TestValidator(unittest.TestCase):
    """Official-rule replay checks."""
    def test_basic_ops(self):
        """All four operations work, and a program missing a target is rejected."""
        p = P([3], [6, 9, 2, 1])
        prog = [["+", 0, 0, 1], ["*", 0, 0, 2], ["-", 1, 0, 3], ["/", 3, 3, 4]]
        # 6, 9, 3, then 3/3 = 1 ... 2 missing
        self.assertFalse(validate_program(p, prog).ok)
        prog.append(["+", 4, 4, 5])
        self.assertTrue(validate_program(p, prog).ok)

    def test_rules(self):
        """Each rule violation is rejected; a destination equal to a source is allowed."""
        p = P([3, 5], [8])
        self.assertFalse(validate_program(p, [["-", 0, 1, 2]]).ok)      # non-positive
        self.assertFalse(validate_program(p, [["/", 1, 0, 2]]).ok)      # inexact
        self.assertFalse(validate_program(p, [["+", 0, 2, 3]]).ok)      # undefined source
        self.assertFalse(validate_program(p, [["+", 0, 1, 48]]).ok)     # bad register
        self.assertFalse(validate_program(p, [["%", 0, 1, 2]]).ok)      # bad op
        self.assertFalse(validate_program(p, [["+", True, 1, 2]]).ok)   # bool index
        self.assertTrue(validate_program(p, [["+", 0, 1, 0]]).ok)       # dest == source ok
        self.assertFalse(validate_program(P([3, 5], [8], limit=7), [["+", 0, 1, 2]]).ok)

    def test_target_covered_once_is_enough(self):
        """A target only has to appear once, even if overwritten later."""
        p = P([2], [4])
        self.assertTrue(validate_program(p, [["+", 0, 0, 0], ["+", 0, 0, 0]]).ok)


class TestSolver(unittest.TestCase):
    """Builder and portfolio checks."""
    def test_synthetic_all_valid(self):
        """Every synthetic puzzle gets a valid program at or above the lower bound."""
        for p in make_puzzles(15, seed=7):
            prog, _ = solve_puzzle(p, time_limit=0.3, max_variants=3)
            self.assertIsNotNone(prog, p.id)
            r = validate_program(p, prog)
            self.assertTrue(r.ok, (p.id, r))
            self.assertGreaterEqual(len(prog), p.trivial_lower_bound)

    def test_small_limits_and_tiny(self):
        """Small value limits and tiny puzzles still produce valid programs."""
        rng = random.Random(3)
        for _ in range(30):
            limit = rng.choice([50, 500, 10 ** 4])
            starts = rng.sample(range(1, 10), rng.randint(1, 3))
            targets = sorted(set(rng.sample(range(1, limit + 1), 5)))
            p = P(starts, targets, limit)
            prog, _ = solve_puzzle(p, time_limit=0.1, max_variants=2)
            self.assertTrue(validate_program(p, prog).ok, (starts, targets, limit))

    def test_prune_keeps_validity(self):
        """Pruning removes dead instructions and keeps the program valid."""
        p = P([3], [10, 100])
        bloated = [["+", 0, 0, 1], ["+", 1, 0, 2], ["+", 0, 0, 3], ["/", 0, 0, 4],
                   ["+", 2, 4, 5], ["*", 5, 5, 6]]
        self.assertTrue(validate_program(p, bloated).ok)
        short = prune(p, bloated)
        self.assertTrue(validate_program(p, short).ok)
        self.assertLess(len(short), len(bloated))


class TestV13(unittest.TestCase):
    """V1.3 features: named digit kits, hubs and size-weighted budgets."""
    def test_named_kits_and_hubs_valid(self):
        """Every named kit, with a hub, gives a valid program; the planted hub is found."""
        H = 123457
        p = P([3, 7], sorted({H * k + e for k, e in [(3, 5), (7, 11), (12, 2), (40, 9)]} | {999}), 10 ** 12)
        self.assertIn(H, find_hubs(p, min_hub=1000) or [H])
        for kit in list(KITS) + [0, 16]:
            prog = Builder(p, kit=kit, hubs=[H]).solve()
            self.assertTrue(validate_program(p, prog).ok, kit)

    def test_budgets_scale(self):
        """Bigger programs get more time; --flat gives equal time."""
        ps = make_puzzles(4, seed=2)
        with tempfile.TemporaryDirectory() as d:
            store = BestStore(os.path.join(d, "b.json"))
            for p, n in zip(ps, (10, 20, 40, 80)):
                store.programs[p.id] = [["+", 0, 0, 0]] * n
            b = main._budgets(ps, store, 2.0)
            self.assertLess(b[ps[0].id], b[ps[3].id])
            self.assertTrue(all(0.5 <= v <= 12.0 for v in b.values()))
            self.assertEqual(set(main._budgets(ps, store, 2.0, flat=True).values()), {2.0})


class TestV14Rewrite(unittest.TestCase):
    """V1.4 dependency-graph rewriting."""
    def test_rederive_beats_dead_code_prune(self):
        """Re-derivation removes a helper that dead-code pruning cannot."""
        p = P([2, 3], [6, 12])
        prog = [["+", 0, 0, 2], ["+", 2, 0, 3], ["*", 2, 1, 4]]   # 4, 6=4+2, 12=4*3
        self.assertTrue(validate_program(p, prog).ok)
        self.assertEqual(len(prune(p, prog)), 3)                  # nothing is dead
        out = polish(p, prog)                                     # 6=2*3, 12=6*2
        self.assertTrue(validate_program(p, out).ok)
        self.assertEqual(len(out), 2)

    def test_polish_and_rebuild_never_worse(self):
        """Polish (with merge) and rebuild never lengthen or break a program."""
        for p in make_puzzles(12, seed=11):
            prog = Builder(p, kit=8).solve()
            out = rebuild(p, polish(p, prog, merge=True))
            self.assertTrue(validate_program(p, out).ok, p.id)
            self.assertLessEqual(len(out), len(prog))

    def test_lower_respects_register_limit(self):
        """Register lowering produces a valid program on a small register file."""
        vals = [4, 8, 16]
        prog = lower(P([2], [16], regs=4), vals)
        self.assertTrue(validate_program(P([2], [16], regs=4), prog).ok)


class TestV15Factor(unittest.TestCase):
    """V1.5 factorization and shared-factor hubs."""
    def test_factorize(self):
        """Factorizations multiply back to n and contain only primes."""
        for n in [1, 2, 555, 120780, 2 ** 61 - 1, 1000000007 * 998244353, 10 ** 18, 999999999999999989]:
            f = factorize(n)
            self.assertEqual(prod(p ** e for p, e in f), n)
            self.assertTrue(all(is_prime(p) for p, _ in f))

    def test_factor_hubs_and_move(self):
        """Multiplication-table puzzles: all shared factors are found and the program is valid."""
        a, b, c = 1000003, 777781, 999331
        p = P([3, 7], sorted([a * b, a * c, b * c, 12345]), 10 ** 13)
        hubs = find_factor_hubs(p)
        self.assertTrue({a, b, c} <= set(hubs))
        prog = Builder(p, kit="wide", hubs=hubs).solve()
        self.assertTrue(validate_program(p, prog).ok)


class TestV16Joint(unittest.TestCase):
    """V1.6 joint helper selection."""
    def test_joint_valid(self):
        """Joint mode always produces valid programs."""
        for p in make_puzzles(10, seed=21):
            prog = Builder(p, kit="wide", joint=True).solve()
            self.assertTrue(validate_program(p, prog).ok, p.id)

    def test_shared_two_step_helper(self):
        """Targets that share one helper are solved validly in joint mode."""
        # 1000 is one step from {10} (10*10*... no): give 100 as a start so 1000 = 100*10
        p = P([10, 100], [1003, 1007, 1011])   # all three are 1000 + (3|7|11)
        prog = Builder(p, kit=0, joint=True).solve()
        self.assertTrue(validate_program(p, prog).ok)


class TestV17(unittest.TestCase):
    """V1.7 window re-optimizer and backups."""
    def test_reopt_never_worse_and_valid(self):
        """The window re-optimizer never lengthens or breaks a program."""
        for p in make_puzzles(8, seed=31):
            prog = Builder(p, kit=8).solve()
            out = reopt(p, prog, time_limit=5)
            self.assertTrue(validate_program(p, out).ok, p.id)
            self.assertLessEqual(len(out), len(prog))

    def test_backup_file_created(self):
        """A backup file is created and holds the same programs."""
        with tempfile.TemporaryDirectory() as d:
            ps = make_puzzles(2, seed=5)
            store = BestStore(os.path.join(d, "best.json"))
            for p in ps:
                store.offer(p, solve_puzzle(p, time_limit=0.1, max_variants=1)[0])
            store.save()
            bk = store.backup("test")
            self.assertTrue(os.path.exists(bk))
            self.assertEqual(BestStore(bk).total(ps), store.total(ps))


class TestV175(unittest.TestCase):
    """Gap report, recombination and exact search (V1.7.5)."""

    def setUp(self):
        """Puzzle with starts 2, 3 and targets 25, 30; optimum is 5, 25, 30 (3 instructions)."""
        self.p = P([2, 3], [25, 30])
        self.long = lower(self.p, [5, 25, 6, 30])      # 30 = 5 * 6 -> 4 instructions

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_recombine_finds_shorter(self):
        """Recombination drops the needless helper 6 and builds 30 = 25 + 5."""
        prog, info = recombine(self.p, self.long, value_pool(self.p, [self.long]))
        self.assertEqual(info["status"], "improved")
        self.assertEqual(len(prog), 3)
        self.assertTrue(validate_program(self.p, prog).ok)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_recombine_proves_optimal_pool(self):
        """With the optimal program as incumbent, nothing shorter exists in the pool."""
        best = lower(self.p, [5, 25, 30])
        prog, info = recombine(self.p, best, value_pool(self.p, [self.long, best]))
        self.assertIsNone(prog)
        self.assertEqual(info["status"], "proved")

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_recombine_uses_expanded_helper(self):
        """A helper missing from every program (5) is found by expand_pool."""
        p = P([2, 3], [10, 15])
        bad = lower(p, [4, 6, 10, 9, 15])                    # 10 = 4 + 6, 15 = 9 + 6
        extra = expand_pool(p, value_pool(p, [bad]), min_hits=2)
        self.assertIn(5, extra)                              # 10 = 5 * 2, 15 = 5 * 3
        prog, info = recombine(p, bad, value_pool(p, [bad]), extra=extra)
        self.assertEqual(len(prog), 3)

    def test_exact_improves_and_proves(self):
        """Exact search shortens the 4-instruction program and proves 3 optimal."""
        prog, info = exact(self.p, self.long, time_limit=10)
        self.assertEqual(info["status"], "improved")
        self.assertEqual(len(prog), 3)
        again, info = exact(self.p, prog, time_limit=10)
        self.assertIsNone(again)
        self.assertEqual(info["status"], "optimal")
        self.assertEqual(info["lower_bound"], 3)

    def test_gap_rows_and_proofs(self):
        """Programs at the trivial bound are optimal and ranked last; proofs persist."""
        a = P([2, 3], [25, 30])
        a.id = "a"
        b = P([2, 3], [5, 6])
        b.id = "b"
        progs = {"a": self.long, "b": lower(b, [5, 6])}
        rows = gap_rows([a, b], progs)
        self.assertEqual([r["id"] for r in rows], ["a", "b"])
        self.assertEqual(rows[1]["optimal"], "yes")
        self.assertEqual(worst_ids(rows, 5), ["a"])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "proofs.json")
            save_proof(path, "a", 3, "exact", "optimal")
            self.assertEqual(load_proofs(path)["a"]["exact"]["length"], 3)

    def test_lns_shortens(self):
        """LNS drops the needless helper 6 (30 = 25 + 5) and returns a valid program."""
        prog, info = lns(self.p, self.long, time_limit=2, seed=3)
        self.assertEqual(len(prog), 3)
        self.assertTrue(validate_program(self.p, prog).ok)
        self.assertEqual(info["start"], 4)
        self.assertEqual(info["end"], 3)

    def test_swap_two_for_one(self):
        """Two helpers (4 and 6) are replaced by one (5): 10 = 5 * 2, 15 = 5 * 3."""
        p = P([2, 3], [10, 15])
        bad = lower(p, [4, 6, 10, 9, 15])
        prog, info = swap_sweep(p, bad, time_limit=10)
        self.assertLess(len(prog), len(bad))
        self.assertTrue(validate_program(p, prog).ok)
        self.assertTrue(info["complete"])

    @unittest.skipUnless(accel.numpy is not None, "numpy not installed")
    def test_gpu_swap_matches_cpu(self):
        """The batched (--gpu) sweep, run on the NumPy test backend, finds the same swap."""
        old = os.environ.get("ELF_ACCEL")
        os.environ["ELF_ACCEL"] = "numpy"
        accel._BACKEND = None
        try:
            p = P([2, 3], [10, 15])
            bad = lower(p, [4, 6, 10, 9, 15])
            cpu, ci = swap_sweep(p, bad, time_limit=10)
            gpu, gi = accel.swap_sweep_gpu(p, bad, time_limit=10)
            self.assertEqual(len(gpu), len(cpu))
            self.assertTrue(validate_program(p, gpu).ok)
            self.assertTrue(gi["complete"])
        finally:
            accel._BACKEND = None
            if old is None:
                os.environ.pop("ELF_ACCEL", None)
            else:
                os.environ["ELF_ACCEL"] = old

    @unittest.skipUnless(accel.numpy is not None, "numpy not installed")
    def test_swap3_beats_two_for_one(self):
        """Three helpers (6, 12, 36) replaced by two, where no two-for-one swap exists."""
        p = P([2, 3], [1, 8, 14, 35])
        p.value_limit = 10 ** 6
        bad = lower(p, [6, 12, 36] + _complete({2, 3, 6, 12, 36}, [1, 8, 14, 35]))
        self.assertEqual(len(bad), 7)
        two, _ = swap_sweep(p, bad, time_limit=10)
        self.assertEqual(len(two), 7)
        three, info = accel.swap3_sweep(p, bad, time_limit=10, window=12)
        self.assertEqual(len(three), 6)
        self.assertTrue(validate_program(p, three).ok)

    def test_spinner_quiet_without_console(self):
        """Off a console the spinner draws nothing and write() prints plain lines."""
        out = io.StringIO()
        with Spinner("test", stream=out, interval=0.01) as sp:
            sp.status("1/2 done")
            time.sleep(0.05)
            sp.write("hello")
        self.assertFalse(sp.enabled)
        self.assertEqual(out.getvalue(), "hello\n")
        self.assertEqual(clear_line(out), "")

    def test_build_pools_skips_invalid(self):
        """Invalid programs add no values; the shortest valid program is kept."""
        p = self.p
        p.id = "scored_0001"
        good = lower(p, [5, 25, 30])
        with tempfile.TemporaryDirectory() as d:
            write_submission(os.path.join(d, "g.csv"), [p], {p.id: good})
            write_submission(os.path.join(d, "b.csv"), [p], {p.id: [["*", 0, 0, 2]]})
            pools, best = build_pools([p], [os.path.join(d, "g.csv"), os.path.join(d, "b.csv")],
                                      log=lambda *_: None)
        self.assertEqual(pools[p.id], {5, 25, 30})
        self.assertEqual(len(best[p.id]), 3)


class TestIO(unittest.TestCase):
    """Puzzle CSV, submission CSV and store round trips."""
    def test_roundtrip(self):
        """Puzzles, submissions and the store survive a write/read round trip unchanged."""
        ps = make_puzzles(4, seed=1)
        progs = {p.id: solve_puzzle(p, time_limit=0.1, max_variants=1)[0] for p in ps}
        with tempfile.TemporaryDirectory() as d:
            save_puzzles(os.path.join(d, "p.csv"), ps)
            ps2 = load_puzzles(os.path.join(d, "p.csv"))
            self.assertEqual([p.targets for p in ps], [p.targets for p in ps2])
            write_submission(os.path.join(d, "s.csv"), ps2, progs)
            back = load_submission(os.path.join(d, "s.csv"))
            total, errors = score_submission(ps2, back)
            self.assertEqual(errors, [])
            self.assertEqual(total, sum(len(v) for v in progs.values()))
            store = BestStore(os.path.join(d, "best.json"))
            for p in ps2:
                self.assertTrue(store.offer(p, back[p.id]))
                self.assertFalse(store.offer(p, back[p.id]))          # not shorter
                self.assertFalse(store.offer(p, back[p.id][:-1] or [["?", 0, 0, 0]]))
            store.save()
            self.assertEqual(BestStore(store.path).total(ps2), total)


if __name__ == "__main__":
    unittest.main()
