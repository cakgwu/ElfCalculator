# ElfCalculator V1.7.13

Solver toolkit for Kaggle **Santa 2026 – The Elf Calculator**.
Pure Python 3.10+ standard library. Optional packages: `scipy` for `recombine` (and the recombination step of `focus`): `pip install scipy`; CuPy for `--gpu` (`swap`, `swap3`) on an NVIDIA GPU: `pip install "cupy-cuda12x[ctk]"` (the `[ctk]` extra brings NVIDIA's CUDA libraries, including NVRTC and cuBLAS, which CuPy needs).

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
| 8 Polish stored programs | `python main.py polish` |
| 9 Gap report | `python main.py gap` |
| 10 Recombine public CSVs | `python main.py recombine "pub/**/*.csv" --seconds 60` |
| 11 Exact (small puzzles) | `python main.py exact --max-len 20 --seconds 60` |
| 12 Focus worst 50 | `python main.py focus "pub/**/*.csv" --worst 50 --seconds 600` |
| 13 LNS worst 100 | `python main.py lns --worst 100 --seconds 600` |
| 14 Swap sweep (all puzzles) | `python main.py swap` |
| 15 Three-for-two sweep | `python main.py swap3` |

## 3. Workflow

1. **First pass.** `solve --seconds 5`. Uses all cores but one (`--workers` to change). Writes `submissions/submission.csv`.
   `--seconds` is the *average* budget: each puzzle gets time in proportion to its current program length (0.25×–6×). Big puzzles, where the instructions are, get more. `--flat` restores equal time.
2. **Polish (fast, no search).** `polish` rewrites every stored program (steps 10–11). Takes about a minute. New `solve` runs polish every result automatically.
3. **Validate.** `validate` replays every program under the official rules. Upload only after `VALID`.
4. **Improve.** `solve --seconds 60 --seed N` with N = 1, 2, 3, … (or `--worst 100` for the puzzles furthest from their lower bound). Seed 0 runs the fixed variants; every other seed runs only new random variants.
5. **Undo.** `merge`, `polish`, `solve` and `reopt` first copy the store to `results/backups/` (timestamped). `restore --list` shows them with totals. `restore` puts back the latest, or `restore --n K` a chosen one. The current store is backed up first, so a restore can be undone too.
6. **Window re-optimizer.** `reopt --seconds 30` slides a 6-value window over each stored program. Inside it, targets and values used later must survive. The other helpers are rebuilt with fewer new ones (none, or one) if that keeps everything derivable. Never worse; replay-validated.
7. **Merge.** `merge other.csv ...` folds in programs from any other submission. The shorter valid program wins per puzzle.
8. **Gap report.** `gap` ranks every puzzle by *excess*: program length minus the median length of its 15 nearest peers (same number of missing targets and similar mean target digits). Writes `results/gap_report.csv` (rank, length, trivial lower bound, peers, excess, proved-optimal flag). `--worst N` in `recombine` and `focus` takes the top N rows. Target size explains length much better than the value limit: on the 124,450 store the positive excess sums to about 3,900 instructions.
9. **Recombine.** `recombine "pub/**/*.csv"` reads any number of submission CSVs or store JSONs (patterns are expanded by the program, so they work on Windows). Per puzzle it keeps the union of all values of all valid programs, adds new helper values that make at least `--min-hits` targets one step away (`--expand` rounds, `--cap` per round), and solves a mixed-integer program (scipy/HiGHS) for the fewest values that still build every target. Cycles are removed with lazy cuts, which keeps the model small (about 0.5 s for a 700-value pool). Only strictly shorter programs are accepted. A "proved" result means no shorter program exists *inside that pool*, and is recorded in `results/proofs.json`.
10. **Exact.** `exact` runs an exact search on programs up to `--max-len` instructions. Targets are produced as soon as they are one step away, and only helper values branch (iterative deepening on the helper count; the last helper is generated backward from the targets). It proves programs optimal or shortens them; when the time budget runs out it reports a proven lower bound. Proofs go to `results/proofs.json` and the gap report ranks proven puzzles last.
11. **Focus.** `focus "pub/**/*.csv" --worst 50 --seconds 600` spends a large budget on each of the worst puzzles. Every round: a fresh construction with a new seed (its values join the puzzle's value bank even if it is longer), recombination over the bank plus new helpers, then `reopt` with a window that grows by round. Saves after every puzzle; Ctrl+C stops safely. Meant for overnight runs.
12. **LNS.** `lns --worst 100 --seconds 600` runs a large neighborhood search with sideways moves. A move removes k nearby helper values (k = 1 is a one-helper swap), keeps the later values, and adds as few new helpers as possible so everything is derivable again (one helper exhaustively, two by sampling). Shorter results are always kept, equal-length ones with probability `--sideways` (0.3), and after `--stall` moves without progress a kick inserts shared helpers (each serving two or more targets) so the search can leave a local optimum. Every state must fit in 48 registers. The other tools accept only strictly shorter programs and stop at the first local optimum; LNS walks across plateaus. Change `--seed` for a different search path.
13. **Swap.** `swap` tries every two-for-one helper swap: for each pair of helper values it removes both, collects every later value that can no longer be built, and searches all candidates for one new value that makes them buildable again. A hit shortens the program by one and the sweep restarts on the shorter program. A derivation table (every value one instruction from the program's values, with its operands) is built once per program, so each candidate check is a lookup. A sweep that finishes with no hit proves that no two-for-one swap exists and is recorded in `results/proofs.json`; reruns skip those puzzles unless `--redo` is given. Puzzles are processed most overhead (length − lower bound) first. With `--gpu` the same exhaustive sweep runs batched on an NVIDIA GPU (elfcalc/accel.py, needs CuPy): the program's recipe graph is built once, then thousands of helper pairs, and all their replacement candidates, are checked at once with matrix operations; every hit is still rebuilt and validated by the CPU code. Without `--gpu` nothing changes. Each worker prints a line when it starts a puzzle and every `--progress` seconds while it sweeps (default 30; 0 prints only results). About 15 s for a 100-instruction program and 1.5 min for 185 instructions.
14. **Swap3.** `swap3` removes three helpers that lie within `--window` consecutive helpers (default 12, about 8,000 triples for a 185-instruction program) and looks for at most two new values that make every lost value buildable again: the first must make the earliest lost value one step away, the second the earliest value still lost; both must be buildable from the remaining values (the second may use the first). Three-for-one and three-for-zero hits are found too. It runs batched on NumPy (CPU) by default, or on CuPy with `--gpu`; hits are rebuilt and validated by the CPU code. Restricted search, not a proof; completed sweeps are recorded with their window in `results/proofs.json` and skipped on reruns unless `--redo`.
15. **Practice data.** `solve --puzzles data/practice_puzzles.csv --store results/practice.json --out submissions/practice.csv`, then `stats` with the same paths. Reports instructions vs. `lower_bound` by family and tier.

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
main.py              CLI (solve / validate / merge / export / stats / gap / recombine / exact / focus / lns / swap / demo)
elfcalc/puzzle.py    Puzzle model, CSV loading
elfcalc/validator.py Exact replay validator (official rules)
elfcalc/submission.py Submission IO, scoring, BestStore
elfcalc/machine.py   Register machine, one-step closure, allocation
elfcalc/solver.py    Builder: quick hits, two-step, beam search, replay
elfcalc/optimize.py  Portfolio variants, pruning
elfcalc/rewrite.py   Dependency-graph rewriting: polish, rebuild, register lowering
elfcalc/structure.py Hidden-hub detection (approximate and exact shared factors)
elfcalc/gapreport.py Gap report: excess over peer puzzles, proofs file
elfcalc/recombine.py Value pools from many programs, helper expansion, MILP recombination
elfcalc/exact.py     Exact search on helper counts (optimality proofs, lower bounds)
elfcalc/focus.py     Long multi-method run on one puzzle (fresh build, recombine, reopt)
elfcalc/lns.py       Large neighborhood search with sideways moves and kicks
elfcalc/swap.py      Exhaustive two-for-one helper swaps with a reusable derivation table
elfcalc/accel.py     Batched swap sweeps: swap --gpu (two-for-one) and swap3 (three-for-two), CuPy or NumPy
elfcalc/factor.py    Prime factorization (Miller-Rabin, Pollard rho)
elfcalc/generator.py Synthetic puzzles for testing without data
tests/               unittest suite
data/                Kaggle CSVs (not included - competition data)
results/             best_programs.json (best valid program per puzzle), proofs.json, gap_report.csv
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
| 2026-12-12 | Santa 2026, Source-Aware Frontier (`goodpjw2008/santa-2026-source-aware-frontier-lb-130-885`) | goodpjw2008 | newer version | output folder `pub\frontier` |
| 2026-12-12 | Santa 2026, Best Public Score, a Gift per Run (`asteriospanoras/santa-2026-best-public-score-a-gift-per-run`) | asteriospanoras | newer version | output folder `pub\gift` |
| 2026-12-12 | Santa 2026, Where Your Instructions Go Missing (`asteriospanoras/santa-2026-where-your-instructions-go-missing`) | asteriospanoras | newer version | output folder `pub\missing` |
| 2026-12-12 | Rudolph the Red-Nosed Register Allocator (`alexchilton/rudolph-the-red-nosed-register-allocator`) | alexchilton | 124,509 | output folder `pub\rudolph` |
| 2026-12-12 | Santa 2026, Open Frontier, LB 124,509 (`ozertuu/santa-2026-open-frontier-lb-124-509`) | ozertuu | 124,509 | output folder `pub\openfrontier` |
| 2026-12-12 | Santa 2026, Deep Rebuild Annealing, LB 124,509 (`goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-509`) | goodpjw2008 | 124,509 | output folder `pub\annealing` |
| 2026-12-12 | Santa 2026, Live Intel & Frontier, LB 124,509 (`boruikang/santa-2026-live-intel-frontier-lb-124-509`) | boruikang | 124,509 | output folder `pub\liveintel` |
| 2026-12-12 | Santa 2026 Verified Merge (`ghazarosbarseghyan91/santa-2026-verified-merge`) | ghazarosbarseghyan91 | 124,509 | output folder `pub\verified` |
| 2026-12-12 | Santa 2026, LB 124,509, Register Wall Atlas (`jinusun/santa-2026-lb-124-509-register-wall-atlas`) | jinusun | 124,509 | output folder `pub\wallatlas` |
| 2026-12-12 | 100k is probably out of reach. trying to prove it (`viktorbarbarich/100k-is-probably-out-of-reach-trying-to-prove-it`) | viktorbarbarich | 124,509 | output folder `pub\viktor` |
| 2026-12-12 | Engine Race: triwalk vs Value-Set LNS (`leoprovorov/engine-race-triwalk-vs-value-set-lns`) | leoprovorov | 124,510 | output folder `pub\enginerace` |
| 2026-12-12 | Santa 2026, 124,516 with a 48-register schedule (`minoriendou/santa-2026-124-516-with-a-48-register-schedule`) | minoriendou | 124,516 | output folder `pub\minori` |
| 2026-12-12 | 124,518, Find a Shortcut from Scratch on CPU (`kirilltym/124-518-find-a-shortcut-from-scratch-on-cpu`) | kirilltym | 124,518 | output folder `pub\kirill` |
| 2026-12-15 | `alexchilton/rudolph-the-red-nosed-register-allocator` | alexchilton | 124,450 | `pub_alexchilton__rudolph-the-red-nosed-register-allocator.csv` |
| 2026-12-15 | `ozertuu/santa-2026-open-frontier-lb-124-450` | ozertuu | 124,450 | `pub_ozertuu__santa-2026-open-frontier-lb-124-450.csv` |
| 2026-12-15 | `avazaku/elf-calc-live-range-compactor` | avazaku | 124,450 | `pub_avazaku__elf-calc-live-range-compactor.csv` |
| 2026-12-15 | `viktorbarbarich/100k-is-probably-out-of-reach-trying-to-prove-it` | viktorbarbarich | 124,450 | `pub_viktorbarbarich__100k-is-probably-out-of-reach-trying-to-prove-it.csv` |
| 2026-12-15 | `farshidamira/opprime-six-public-programs-in-1-place` | farshidamira | 124,450 | `pub_farshidamira__opprime-six-public-programs-in-1-place.csv` |
| 2026-12-15 | `jinusun/santa-2026-lb-124-450-register-wall-atlas` | jinusun | 124,450 | `pub_jinusun__santa-2026-lb-124-450-register-wall-atlas.csv` |
| 2026-12-15 | `boruikang/santa-2026-live-intel-frontier-lb-124-450` | boruikang | 124,450 | `pub_boruikang__santa-2026-live-intel-frontier-lb-124-450.csv` |
| 2026-12-15 | `goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-450` | goodpjw2008 | 124,450 | `pub_goodpjw2008__santa-2026-deep-rebuild-annealing-lb-124-450.csv` |
| 2026-12-15 | `proamari/the-elf-calculator-drawn-santa-2026` | proamari | 124,450 | `pub_proamari__the-elf-calculator-drawn-santa-2026.csv` |
| 2026-12-15 | `dennis6886/santa-2026-public-program-portfolio` | dennis6886 | 124,450 | `pub_dennis6886__santa-2026-public-program-portfolio.csv` |
| 2026-12-15 | `leoprovorov/engine-race-triwalk-vs-value-set-lns` | leoprovorov | 124,450 | `pub_leoprovorov__engine-race-triwalk-vs-value-set-lns.csv` |
| 2026-12-15 | `eldlabl0/santa-s-not-real` | eldlabl0 | 124,450 | `pub_eldlabl0__santa-s-not-real.csv` |
| 2026-12-15 | `prvsiyan/santa-is-not-happy` | prvsiyan | 124,451 | `pub_prvsiyan__santa-is-not-happy.csv` |
| 2026-12-15 | `evgendvorkin/santa-2026-inside-the-elf-s-calculator` | evgendvorkin | 124,455 | `pub_evgendvorkin__santa-2026-inside-the-elf-s-calculator.csv` |
| 2026-12-15 | `kalidenaiarys/santa-2026-register-rewrites-lb-124-456` | kalidenaiarys | 124,456 | `pub_kalidenaiarys__santa-2026-register-rewrites-lb-124-456.csv` |

Commands (2026-11-22):
```
python main.py merge pub_frontier.csv pub_live_merge.csv
python main.py polish
python main.py validate
```

Commands (2026-12-12), run from the project folder:
```
kaggle kernels output goodpjw2008/santa-2026-source-aware-frontier-lb-130-885 -p pub\frontier
kaggle kernels output asteriospanoras/santa-2026-best-public-score-a-gift-per-run -p pub\gift
kaggle kernels output asteriospanoras/santa-2026-where-your-instructions-go-missing -p pub\missing
dir pub\frontier pub\gift pub\missing
python main.py merge <the CSV files listed by dir>
python main.py validate
```

Commands (2026-12-12, second round): one `kaggle kernels output <author>/<notebook> -p pub\<folder>` per notebook above, then every CSV merged at once (Windows does not expand `*` for Python):
```
python -c "import glob,subprocess,sys; subprocess.run([sys.executable,'main.py','merge',*glob.glob('pub/**/*.csv',recursive=True)])"
python main.py validate
```

Commands (2026-12-15): each notebook's `submission.csv` was downloaded from its Output tab and saved as `pub_<author>__<notebook>.csv`, then moved into `pub\dec15` and merged at once:
```
mkdir pub\dec15
move "%USERPROFILE%\Downloads\pub_*.csv" pub\dec15\
python -c "import glob,subprocess,sys; subprocess.run([sys.executable,'main.py','merge',*glob.glob('pub/dec15/*.csv')])"
python main.py validate
```

Score history from merging:

| Date | Score | Source |
|---|---|---|
| 2026-11-22 | 130,890 | Source-Aware Frontier (first merge) |
| 2026-12-12 | 125,152 | Source-Aware Frontier, Gift per Run, Where Your Instructions Go Missing (newer versions) |
| 2026-12-12 | 124,509 | Ten top public notebooks (public frontier 124,509) |
| 2026-12-15 | **124,450** | Fifteen top public notebooks (public frontier 124,450) |

Rules note (Kaggle Rules C5d, B7, C14): code shared publicly with all participants may be used, so merged programs are fine for leaderboard ranking. A prize claim needs code that generates the winning submission and a warranty that the submission is the participant's own original work. A merged public submission alone would not satisfy that.

## 8. Research notes (December 2026)

Where the score stands and why it does not move. All figures are for the 124,450 store (public frontier on 2026-12-15).

**Search results on the public programs (all 0 improved):**

| Date | Run | Result |
|---|---|---|
| 2026-12-16 | `recombine` over 21 public CSVs, 60 s per puzzle | 999 of 1,000 proved (no shorter program inside the combined value pool), 1 timeout |
| 2026-12-21 | `focus` on the gap report's worst puzzles, 13,521 s | 0 improved |
| 2026-12-22 | `lns --worst 100 --seconds 600 --workers 10`, 6,001 s | 0 improved; about 1 million moves, thousands of sideways moves, hundreds of kicks |
| 2026-12-22 | Exhaustive re-synthesis of every target's private chain (0, 1 or 2 new helpers, rest of the program fixed) on the 62 long puzzles below | No shorter chain for any target |

**Two families behind the same shape.** Puzzles with 28–32 targets of about 14 digits split into two groups with almost nothing in between: 65 puzzles at about 110 instructions and 62 at about 170. The structure tests below place them in two of the practice data's labeled families:

| | Near-twin targets (differ by <= 10,000) | Shared factor >= 10,000 | Ratios close to a fraction (continued-fraction test) | Matches practice family |
|---|---|---|---|---|
| Short group (~110) | 19% | 5% | 310 of 8,571 pairs | shared |
| Long group (~170) | 4% | 3% | 199 of 8,782 pairs | mixed |
| Random 9–15 digit numbers | - | - | 144 of 8,700 pairs | (independent: 0%, 0%) |

The hidden-atom pattern described in the forum (targets m·a·b + e built on a few hidden numbers) is strong in the practice "multiplicative" family (85% of pairs pass the fraction test) but nearly absent from the long group. Its targets are close to random, so there is no hidden base to decode.

**How public programs build the long group.** About 95 shared helper values per puzzle (each serving two or more targets), then 1.4 private helpers per target on average (distribution 0: 752, 1: 367, 2: 261, 3: 236, 4: 188, 5: 55, 6: 1 targets). The short group uses about 54 shared helpers and 0.9 private helpers per target. Every private chain is already the shortest possible given the rest of the program (last row of the first table).

**Conclusion.** The public programs are optimized at every level these tools can test: single targets, windows, neighborhoods with sideways moves, and recombination across 21 independent programs. The remaining path to the leaders (121,898 on 2026-12-12) is a better shared basis designed from scratch, a global optimization over near-random targets that top teams report spending 1,000+ CPU hours on. Our own constructor builds programs about 57% longer than the public ones on these puzzles, so the gap is too large to close with this project. Further gains are expected only from merging newer public notebooks.

## 9. Version history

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
- **2026-12-12 (no code change)** – Merged newer outputs of three public notebooks (see section 7): score 125,152 with V1.7.3.
- **2026-12-12, second merge (no code change)** – Merged the ten top public notebooks (see section 7): score 124,509 with V1.7.3, equal to the public frontier.
- **2026-12-15 (V1.7.4, no code change)** – Merged the fifteen top public notebooks (see section 7): score 124,450, equal to the public frontier.
- **V1.7.5** – Four new commands, from ideas in the competition forum (recombination, per-puzzle bounds, long focused runs):
  - `gap`: ranks puzzles by excess over peer puzzles (same target count, similar mean target digits) and writes `results/gap_report.csv`.
  - `recombine`: union of the values of many programs plus new shared helpers, solved as a mixed-integer program with lazy cycle cuts (optional `scipy`). Records "no shorter program in this pool" proofs.
  - `exact`: exact search over helper counts; proves small programs optimal or gives a proven lower bound.
  - `focus`: long run per puzzle that loops fresh construction, recombination and a growing `reopt` window.
  - Four new PyCharm run configurations (9–12), six new unit tests (24 in total).
  - Measured on the 124,450 store with the banks available here (Nov 22 merge 130,890, own runs 197,530): recombination proved all 1,000 puzzles at their current length; with helper expansion, no gain on the puzzles tested. Exact search proved all 16 programs of 12 instructions or fewer optimal; on programs of about 16 instructions it rules out only 4–5 of about 10 helpers within 20 s (lower bounds, not optima). Gains, if any, need more diverse program banks (`pub/**/*.csv`) and long `focus` runs.
- **2026-12-16 to 2026-12-22 (V1.7.5 runs, no code change)** – `recombine` over 21 public CSVs: 999 of 1,000 puzzles proved (no shorter program in the pool), 1 timeout, 0 improved. `focus` overnight (13,521 s): 0 improved. Score stays 124,450.
- **V1.7.6** – New `lns` command (elfcalc/lns.py): large neighborhood search with sideways moves and kicks, as described in the competition forum for goodpjw2008's LNS notebook. PyCharm run configuration 13, one new unit test (25 in total).
  - Key detail: programs are deep chains, so removing one early helper makes most later values underivable. The destroy step keeps those values and the repair must make them derivable again; dropping them instead left nothing repairable.
  - Measured: on 8 smaller puzzles of the 124,450 store (41–78 instructions, high gap-report excess), 5 minutes each (23,000–80,000 moves, 300–900 sideways moves, 76–250 kicks): 0 improved. On weaker programs from our own solver, LNS improved where polish, rebuild and reopt had stopped (58 -> 55, 89 -> 87, 60 -> 57, 101 -> 100), so the search works, but the public programs are beyond what it finds in minutes. Large puzzles run at about 9 moves/s (160–270 on small ones).
- **V1.7.7** – Long runs can now be stopped on Windows. Ctrl+C did nothing there because the main process waited on the worker pool without a timeout; it now polls every half second, and workers ignore Ctrl+C so the main process saves cleanly. A second way to stop any multi-worker command (solve, polish, reopt, recombine, exact, focus, lns): create the file `results\STOP`, for example with `type nul > results\STOP` in another window. The run saves the store, writes the submission and removes the file. All commands now print "stopped - saving" instead of a traceback.
- **V1.7.8** – Documentation only (no code change): new section 8, Research notes, with the December search results, the long/short family analysis and the conclusion. Version history is now section 9.
- **V1.7.9** – New `swap` command (elfcalc/swap.py): exhaustive two-for-one helper swaps, with a derivation table built once per program and completed sweeps recorded in `results/proofs.json` so reruns skip them. PyCharm run configuration 14, one new unit test (26 in total). Stop messages now say "create the file results\STOP", which works from Command Prompt (`type nul > results\STOP`) and PowerShell (`New-Item results\STOP`).
  - Measured: on weaker programs from our own solver, `swap` found improvements that polish, rebuild and reopt had missed (60 -> 58, 89 -> 88). On the 124,450 store, complete sweeps of scored_0496 (2,775 pairs, 14 s), scored_0692 (11,781 pairs, 96 s), scored_0183 (27,028 pairs, 280 s) and scored_0218 (26,335 pairs, 332 s) found no swap.
- **V1.7.10** – `swap` prints progress while it runs: each worker reports when it starts a puzzle (instructions and pairs) and every `--progress` seconds (default 30) how many pairs it has tried, plus any swap it finds. Before, a line appeared only when a whole puzzle finished, which can take several minutes.
- **V1.7.11** – Braille spinner (⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏) on every long wait (elfcalc/spinner.py): all multi-worker commands (solve, polish, reopt, recombine, exact, focus, lns, swap) show the command, jobs done and elapsed time while they wait; reading program files (recombine, focus), merge, validate and gap show it too. Result and progress lines print cleanly above it. It appears only on an interactive console (not when output goes to a file, or on Kaggle), falls back to | / - \ if the console cannot show braille, and is turned off with the environment variable ELF_NO_SPINNER=1. One new unit test (27 in total).
- **V1.7.12** – `swap --gpu`: the exhaustive two-for-one sweep batched on an NVIDIA GPU (elfcalc/accel.py, CuPy: `pip install cupy-cuda12x`). The program's recipe graph (every way each value is made from the others) is built once; then, for thousands of helper pairs at a time, one matrix product per round marks what stays buildable, and all replacement candidates for all pairs are tested together the same way. Hits are rebuilt and validated by the unchanged CPU code, and a hit that needs more than 48 registers is skipped. Default (no `--gpu`) is unchanged. The same code runs on NumPy with the environment variable ELF_ACCEL=numpy, which is how it was tested here (no GPU available): identical results to the CPU sweep on every test program, and already 7–14× faster on the CPU (scored_0692: 96 s -> 14 s; scored_0183: 280 s -> 20 s). About 80% of the remaining time is array work, which the GPU takes over; the rest is Python candidate generation. One new unit test (28 in total).
- **V1.7.13** – New `swap3` command: three-for-two helper swaps among nearby helpers (window of 12 consecutive helpers by default), batched on NumPy (CPU) or with `--gpu` on CuPy, sharing the recipe-graph engine of `swap --gpu`. Also catches three-for-one and three-for-zero. Measured here (CPU): scored_0496 in 11 s (3,685 triples, 60,448 candidate pairs), scored_0692 in 28 s (8,030 triples); no swaps on either. On a toy case it finds the shorter program where no two-for-one swap exists (unit test). `save_proof` stores extra fields (the window). PyCharm run configuration 15, one new unit test (29 in total).
