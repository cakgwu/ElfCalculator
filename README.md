# ElfCalculator V1.7.3

Solver toolkit for Kaggle **Santa 2026 – The Elf Calculator**.
Pure Python 3.10+ standard library. No third-party packages.

## 1. Problem

- 1,000 puzzles (`scored_0001` … `scored_1000`).
- Each puzzle gives `starting_values` (registers 0..k-1), sorted `targets`, a `value_limit` (≤ 10^18) and 48 registers.
- Instruction: `[op, i, j, d]`, op ∈ `+ - * /`. Computes `reg[i] op reg[j]` and writes it to `reg[d]`. Both sources are read before `d` is overwritten.
- Every value must be a positive integer ≤ `value_limit`. Subtraction needs `a > b`. Division must be exact. Sources must be defined.
- A target counts once it appears in any register, even if it is overwritten later.
- Limits: 4,096 instructions and 131,072 UTF-8 bytes per program cell.
- **Score = total instruction count. Lower is better.**
- **One invalid program rejects the whole submission.** No partial credit.
- Submission: UTF-8 CSV, header `id,program`. `program` is a JSON array, e.g. `[["+",0,1,2],["*",2,2,3]]`.

Reference points: the official sample submission scores 1,490,379. The trivial lower bound (one instruction per missing target) is 26,898.

## 2. Setup

1. Open the `ElfCalculator` folder in PyCharm (**File → Open**). Choose a Python 3.10+ interpreter.
2. Accept the competition rules on Kaggle, then download the data:
   ```
   kaggle competitions download -c santa-2026 -p data
   ```
3. Unzip `puzzles.csv`, `practice_puzzles.csv` and `sample_submission.csv` into `data/`.

The run configurations appear in the PyCharm toolbar:

| Config | Command |
|---|---|
| 1 Demo (no data needed) | `python main.py demo` |
| 2 Solve all puzzles | `python main.py solve --seconds 5` |
| 3 Solve worst 100 | `python main.py solve --worst 100 --seconds 30 --seed 1` |
| 4 Validate submission | `python main.py validate` |
| 5 Stats | `python main.py stats` |
| 6 Export submission | `python main.py export` |
| 7 Unit tests | `python -m unittest discover -s tests -v` |

## 3. Workflow

1. **First pass.** `solve --seconds 5`. Uses all cores but one (`--workers` to change). Writes `submissions/submission.csv`.
   `--seconds` is the *average* budget: each puzzle gets time in proportion to its current program length (0.25×–6×). Big puzzles, where the instructions are, get more. `--flat` restores equal time.
2. **Polish (fast, no search).** `polish` rewrites every stored program (steps 10–11). Takes about a minute. New `solve` runs polish every result automatically.
3. **Validate.** `validate` replays every program under the official rules. Upload only after `VALID`.
4. **Improve.** `solve --seconds 60 --seed N` with N = 1, 2, 3, … (or `--worst 100` for the puzzles furthest from their lower bound). Seed 0 runs the fixed variants; every other seed runs only new random variants.
5. **Undo.** `merge`, `polish`, `solve` and `reopt` first copy the store to `results/backups/` (timestamped). `restore --list` shows them with totals. `restore` puts back the latest, or `restore --n K` a chosen one. The current store is backed up first, so a restore can be undone too.
6. **Window re-optimizer.** `reopt --seconds 30` slides a 6-value window over each stored program. Inside it, targets and values used later must survive. The other helpers are rebuilt with fewer new ones (none, or one) if that keeps everything derivable. Never worse; replay-validated.
7. **Merge.** `merge other.csv ...` folds in programs from any other submission. The shorter valid program wins per puzzle.
8. **Practice data.** `solve --puzzles data/practice_puzzles.csv --store results/practice.json --out submissions/practice.csv`, then `stats` with the same paths. Reports instructions vs. `lower_bound` by family and tier.

The store `results/best_programs.json` only ever accepts a program that is valid **and** shorter. Runs are safe to interrupt. Progress is saved every 25 puzzles and on exit.

Export never writes an invalid file. Puzzles without a program are filled from `sample_submission.csv`. If any program is still missing or invalid, nothing is written.

## 4. Method

Per puzzle, a **portfolio** of builder variants runs until the time budget is spent. The shortest valid program is kept.

Each builder grows a shared value pool on a 48-register machine:

1. **Quick hits.** Any remaining target one instruction away is emitted at once. An incremental one-step closure (R1) is kept for O(1) lookups.
2. **Two-step.** `t = y op c`, with `y` one step away and `c` in a register (or `y+y`, `y*y`).
3. **Three-step closer.** `t = u op w`, with `u` and `w` each in a register or one step away.
4. **Backward beam search.** Reduce `t` until what is left is cheap. Moves:
   - Quotient: `t = q·B ± r`, child `q`. `B` = register value, 2 (doubling), small one-step divisor, or `q` itself (squaring). `r` must be cheap.
   - Residual (near-product): `t = X·y ± r` or `t = A ± r`, child `r`. `X` in a register; `y`, `A` in a register or one step away. Removes many digits per step on large targets.
   - The plan is replayed forward.
5. **Tree split.** For targets ≥ 10^6: `t = q·B ± r` with `B` a mid-sized register value. `q` and `r` are built independently (recursively). Used when the estimate beats the beam plan.
6. **Target order.** `cheap` (lowest estimated cost first), `asc`, `desc` or `random`.
7. **Seeds.** Optional `gcd` seed (build the gcd of the targets first). Digit `kit`: small values built first so remainders become one-step values. Either `1..k` or a named spread-out kit (`wide`, `wide2`, `pow2`, …; default `wide` = 1..8 plus 10, 13, 17, 23, 31, 41, 53, 71, 97).
   Optional `hubs` (`elfcalc/structure.py`): hidden values `H` that several targets are near-multiples of (`t ≈ k·H + e`), found from approximate common divisors and gcds. Built first, then reused.
8. **Register allocation.** LRU. Values the current plan still needs are protected.
9. **Prune.** Drop any instruction whose removal keeps the program valid. Every removal is checked by full replay.
10. **Polish** (`elfcalc/rewrite.py`). Dependency-graph rewriting. The program is lifted to its list of values. Every value gets *all* its derivations from earlier values, not just the one used. A helper value is dropped if everything that used it can be re-derived from what remains. Registers are reassigned from scratch with liveness analysis, then the program is replay-validated. Optional `--merge` replaces two helpers by one new value (slow, small gain).
11. **Factoring** (`elfcalc/factor.py`). Every target is prime-factored (Miller-Rabin + Pollard rho; all 32,196 targets in about 2 s). `find_factor_hubs` finds exact factors shared by 2+ targets, of any size and with any cofactor. Portfolio variants build those first. The factor move `t = H × (t/H)` is tried for any register value `H ≥ 1000` that divides the target. `analyze` shows the structure.
12. **Joint helper selection** (`joint=True` variants). Before building the next target, look for a helper value that makes *several* remaining targets one step away, or that brings other targets within two steps of the pool. Build it if it pays across targets.
13. **Window re-optimizer** (`reopt`, `rewrite.reopt`). See workflow step 6.
14. **Rebuild.** For each target: remove it and the helpers only it needed, then rebuild it at the end of the program from the *final* value pool in 1–2 instructions. Early targets were built from a small pool; the final pool is much richer.

## 5. Project layout

```
main.py              CLI (solve / validate / merge / export / stats / demo)
elfcalc/puzzle.py    Puzzle model, CSV loading
elfcalc/validator.py Exact replay validator (official rules)
elfcalc/submission.py Submission IO, scoring, BestStore
elfcalc/machine.py   Register machine, one-step closure, allocation
elfcalc/solver.py    Builder: quick hits, two-step, beam search, replay
elfcalc/optimize.py  Portfolio variants, pruning
elfcalc/rewrite.py   Dependency-graph rewriting: polish, rebuild, register lowering
elfcalc/structure.py Hidden-hub detection (approximate and exact shared factors)
elfcalc/factor.py    Prime factorization (Miller-Rabin, Pollard rho)
elfcalc/generator.py Synthetic puzzles for testing without data
tests/               unittest suite
data/                Kaggle CSVs (not included - competition data)
results/             best_programs.json (best valid program per puzzle)
submissions/         submission.csv
```

## 6. Tuning knobs

- `--seconds`. Budget per puzzle. At least one full variant always runs, so slow puzzles can exceed it.
- `BASE_VARIANTS` and `random_variant()` in `elfcalc/optimize.py`. Policy, `beam_width`, `weight` (beam heuristic), `gcd_seed`, `kit`.
- `Builder` options: `div_scan` (divisor scan, 64), `residual` (near-product moves, on), `res_weight` (0.6), `split` / `split_min` / `split_tries` (tree split, on / 10^6 / 12), `closer3` (on), `keep_targets` (evict built targets last, off), `wide_res` (u·w ± r near-products of two one-step values for x ≥ 10^10; off – slower, no gain measured), `hubs`.

## 7. Public submission merge log

Merged public Kaggle notebook outputs into the store with `merge`. Every program is replay-validated, and the shortest valid program per puzzle is kept.

| Date | Source notebook | Author | Public LB | Files merged |
|---|---|---|---|---|
| 2026-11-22 | Santa 2026, Source-Aware Frontier, LB 130,890 | goodpjw2008 | 130,890 | `submission.csv` (saved as `pub_frontier.csv`), `submission_live_merge.csv` (saved as `pub_live_merge.csv`) |

Command:
```
python main.py merge pub_frontier.csv pub_live_merge.csv
python main.py polish
python main.py validate
```

Rules note (Kaggle Rules C5d, B7, C14): code shared publicly with all participants may be used, so merged programs are fine for leaderboard ranking. A prize claim needs code that generates the winning submission and a warranty that the submission is the participant's own original work. A merged public submission alone would not satisfy that.

## 8. Version history

- **V1.0** – Initial release. Validator, best store, portfolio builder (quick hits, two-step, backward beam with multiply/double/square/divisor moves, gcd and digit-kit seeds), pruning, CLI, PyCharm run configurations, tests.
- **V1.1** – Windows fix: store save retries when Defender/PyCharm briefly locks `best_programs.json` (WinError 5/32), then falls back to a direct write. `results/`, `submissions/`, `data/` created automatically. `validate` explains a missing submission file.
- **V1.2** – Tuned on the real practice data. Near-product residual moves, tree split for large targets, three-step closer, new portfolio defaults (digit kit 16). Practice set, one variant per puzzle: 63,633 → 42,136 (−34%).
- **V1.3** – Time budget scaled by puzzle size (`--flat` to disable); longest puzzles scheduled first. Spread-out digit kits (`wide` default: −3% instructions on hard families). Hidden-hub detection (`elfcalc/structure.py`) as portfolio variants. Optional wide residual move. Practice set at 2 s/puzzle: 41,789 → 41,384.
- **V1.3.1** – `solve` prints one line per puzzle (result, variants, running total, elapsed, ETA). `--seed 0` runs the fixed variants first; any other seed goes straight to new random variants, so repeated runs explore new ground.
- **V1.4** – Dependency-graph rewriting (`polish`): re-derive values from any earlier value, drop redundant helpers, reassign registers, replay-validate. Rebuild step: re-make each target from the final value pool. New `polish` command. Both run automatically inside `solve`. Measured: practice −1.7%, scored store 201,239 → 197,530 in under a minute. Congruence search added as a rare random variant (no measured gain). Exact search for small puzzles evaluated and dropped: only 11 puzzles are within 3 instructions of the floor.
- **V1.5** – Prime factorization of all targets; exact shared-factor hubs with no cofactor limit; factor move in the solver; `analyze` command. Measured: 11% of scored large targets share an exact factor ≥ 1,000 with another target, but 59% of those factors have only 4 digits, so savings are small. Single variant on structured families −0.9%; full portfolio within noise (best-of-both −0.06%). Kept as extra variants.
- **V1.6** – Joint helper selection across targets as a portfolio variant (−0.4% single-variant). Measured finding: a helper built for one target brings another target within two steps only about 1% of the time (3 of 251 decisions), so shared shortcuts are rare in this data. A full re-planning lookahead was tested and rejected: worse on 5 of 6 puzzles, because it steers by rough cost estimates.
- **V1.7** – Automatic store backups before `merge`, `polish`, `solve`, `reopt`; new `restore` command. New `reopt` window re-optimizer for already-strong programs: on 30 of my scored programs (197k store) −0.47%, about 3.6 s per puzzle; on public-merged programs still to be measured.
- **V1.7.1** – `merge` skips missing or unreadable files with a warning instead of stopping, so improvements from the other files are still saved.
- **V1.7.2** – Documentation only: every module, class, method and function has a full docstring (purpose, arguments, return values, exceptions), constants are commented, and every test has a docstring. No behavior change.
- **V1.7.3** – Code cleanup, no behavior change (verified: identical programs before and after). All imports moved to the top of each file, merged, de-duplicated and sorted (standard library first, then project). Removed dead code: unused `_ops_of` helper, unused `OPS` constant in `rewrite.py`, unused loop variables. American English throughout ("neighbors"). Every class, function, parameter, return value and exception documented (147 checked automatically).
