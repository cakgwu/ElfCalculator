"""Gap report: where are the stored programs probably too long?

Two measures per puzzle:

  * gap_lb    - program length minus the trivial lower bound (one instruction per
                missing target). gap_lb == 0 proves the program optimal.
  * excess    - program length minus the median length of its peers: the k puzzles
                most similar in number of missing targets and mean target digits.
                A large positive excess means the program is long for its kind,
                so it is the best place to spend search time.

Puzzles proved optimal (gap_lb == 0, or listed in the proofs file written by
`exact` and `recombine`) are marked and sorted last.
"""
import csv
import json
import math
import os
import statistics


def peer_key(puzzle):
    """Shape of a puzzle used to find its peers.

    Args:
        puzzle (Puzzle): The puzzle.

    Returns:
        tuple[int, float]: (number of missing targets, mean number of digits of the
        missing targets). Target size explains program length far better than the
        value limit does.
    """
    miss = puzzle.missing
    if not miss:
        return 0, 0.0
    return len(miss), sum(math.log10(t) + 1 for t in miss) / len(miss)


def peer_medians(puzzles, lengths, k=15):
    """Median program length of each puzzle's k nearest peers.

    Distance between shapes (m, d) is |dm| / 4 + |dd| (one digit of mean target size
    counts like four targets). The puzzle itself is excluded.

    Args:
        puzzles (list[Puzzle]): All puzzles.
        lengths (dict[str, int]): Program length per puzzle id.
        k (int): Number of peers.

    Returns:
        dict[str, float]: Peer median length per puzzle id.
    """
    shapes = [(p.id, peer_key(p)) for p in puzzles if p.id in lengths]
    out = {}
    for pid, (m, d) in shapes:
        near = sorted(((abs(m - m2) / 4 + abs(d - d2), lengths[q])
                       for q, (m2, d2) in shapes if q != pid), key=lambda x: x[0])
        out[pid] = statistics.median(L for _, L in near[:k]) if near else float(lengths[pid])
    return out


def load_proofs(path):
    """Read the proofs file (puzzle id -> proof note).

    Args:
        path (str): JSON path.

    Returns:
        dict[str, dict]: Proof records, empty if the file does not exist.
    """
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_proof(path, pid, length, method, detail="", **extra):
    """Record that a puzzle's program cannot be shortened by a method.

    Args:
        path (str): JSON path (created if missing).
        pid (str): Puzzle id.
        length (int): Program length the proof applies to.
        method (str): "exact" (true optimum), "recombine" (no shorter program in
            the value pool used), "swap" (no two-for-one swap) or "swap3" (no
            three-for-two swap within the window).
        detail (str): Free-text note (pool size, depth searched, ...).
        **extra: Further fields stored with the record (e.g. window=12).

    Returns:
        None
    """
    proofs = load_proofs(path)
    rec = proofs.get(pid, {})
    rec[method] = {"length": length, "detail": detail, **extra}
    proofs[pid] = rec
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(proofs, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def gap_rows(puzzles, programs, proofs=None, k=15):
    """Build the gap report rows, most promising first.

    Args:
        puzzles (list[Puzzle]): All puzzles.
        programs (dict[str, list]): Program per puzzle id.
        proofs (dict[str, dict] | None): Proof records from load_proofs.
        k (int): Number of peers for the peer median.

    Returns:
        list[dict]: One row per puzzle with keys id, length, missing, digits, lb, gap_lb,
        peer_median, excess, excess_pct, optimal, rank.
    """
    proofs = proofs or {}
    lengths = {p.id: len(programs[p.id]) for p in puzzles if p.id in programs}
    med = peer_medians(puzzles, lengths, k=k)
    rows = []
    for p in puzzles:
        if p.id not in lengths:
            continue
        L = lengths[p.id]
        m, d = peer_key(p)
        lb = p.trivial_lower_bound
        ex = proofs.get(p.id, {}).get("exact", {})
        optimal = L == lb or ex.get("length") == L
        rows.append({
            "id": p.id, "length": L, "missing": m, "digits": round(d, 1), "lb": lb,
            "gap_lb": L - lb, "peer_median": med[p.id],
            "excess": round(L - med[p.id], 1),
            "excess_pct": round(100.0 * (L - med[p.id]) / max(med[p.id], 1), 1),
            "optimal": "yes" if optimal else "",
            "recombine_checked": "yes" if "recombine" in proofs.get(p.id, {}) else "",
        })
    rows.sort(key=lambda r: (r["optimal"] == "yes", -r["excess"], -r["gap_lb"]))
    for k_, r in enumerate(rows, 1):
        r["rank"] = k_
    return rows


def write_gap_csv(path, rows):
    """Write the gap report as CSV.

    Args:
        path (str): Output path.
        rows (list[dict]): Rows from gap_rows.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["rank", "id", "length", "lb", "gap_lb", "missing", "digits",
              "peer_median", "excess", "excess_pct", "optimal", "recombine_checked"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def worst_ids(rows, n):
    """Ids of the n most promising puzzles (largest excess, not proved optimal).

    Args:
        rows (list[dict]): Rows from gap_rows.
        n (int): How many ids.

    Returns:
        list[str]: Puzzle ids.
    """
    return [r["id"] for r in rows if r["optimal"] != "yes"][:n]
