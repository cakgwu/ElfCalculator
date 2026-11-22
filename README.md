# ElfCalculator V1.3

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
2. **Validate.** `validate` replays every program under the official rules. Upload only after `VALID`.
3. **Improve.** `solve --worst 100 --seconds 30 --seed N`. Targets the puzzles furthest from their lower bound. Change `--seed` each run to explore new random variants.
4. **Merge.** `merge other.csv ...` folds in programs from any other submission. The shorter valid program wins per puzzle.
5. **Practice data.** `solve --puzzles data/practice_puzzles.csv --store results/practice.json --out submissions/practice.csv`, then `stats` with the same paths. Reports instructions vs. `lower_bound` by family and tier.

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

## 5. Project layout

```
main.py              CLI (solve / validate / merge / export / stats / demo)
elfcalc/puzzle.py    Puzzle model, CSV loading
elfcalc/validator.py Exact replay validator (official rules)
elfcalc/submission.py Submission IO, scoring, BestStore
elfcalc/machine.py   Register machine, one-step closure, allocation
elfcalc/solver.py    Builder: quick hits, two-step, beam search, replay
elfcalc/optimize.py  Portfolio variants, pruning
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

## 7. Version history

- **V1.0** – Initial release. Validator, best store, portfolio builder (quick hits, two-step, backward beam with multiply/double/square/divisor moves, gcd and digit-kit seeds), pruning, CLI, PyCharm run configurations, tests.
- **V1.1** – Windows fix: store save retries when Defender/PyCharm briefly locks `best_programs.json` (WinError 5/32), then falls back to a direct write. `results/`, `submissions/`, `data/` created automatically. `validate` explains a missing submission file.
- **V1.2** – Tuned on the real practice data. Near-product residual moves, tree split for large targets, three-step closer, new portfolio defaults (digit kit 16). Practice set, one variant per puzzle: 63,633 → 42,136 (−34%).
- **V1.3** – Time budget scaled by puzzle size (`--flat` to disable); longest puzzles scheduled first. Spread-out digit kits (`wide` default: −3% instructions on hard families). Hidden-hub detection (`elfcalc/structure.py`) as portfolio variants. Optional wide residual move. Practice set at 2 s/puzzle: 41,789 → 41,384.
