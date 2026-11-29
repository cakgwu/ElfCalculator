"""Submission CSV IO, scoring, and the best-program store."""
import csv
import json
import os
import time

from .validator import validate_program


def dumps_program(program):
    """Serialize a program compactly for the submission CSV.

    Args:
        program (list[list]): Instructions [op, i, j, d].

    Returns:
        str: JSON without spaces, e.g. '[["+",0,1,2]]'.
    """
    return json.dumps(program, separators=(",", ":"))


def load_submission(path):
    """Read a submission CSV (columns id, program).

    Args:
        path (str): Path to the CSV.

    Returns:
        dict[str, list]: Program per puzzle id.

    Raises:
        ValueError: If the header is not exactly id,program or an id repeats.
        json.JSONDecodeError: If a program cell is not valid JSON.
    """
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "program"]:
            raise ValueError(f"expected columns id,program - got {reader.fieldnames}")
        for row in reader:
            pid = row["id"].strip()
            if pid in out:
                raise ValueError(f"duplicate id {pid}")
            out[pid] = json.loads(row["program"])
    return out


def write_submission(path, puzzles, programs):
    """Write a submission CSV in puzzle order.

    Args:
        path (str): Output path (folders are created).
        puzzles (list[Puzzle]): Puzzles, defines row order.
        programs (dict[str, list]): Program per puzzle id (must contain every puzzle).

    Returns:
        None

    Raises:
        KeyError: If a puzzle has no program.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for p in puzzles:
            w.writerow([p.id, dumps_program(programs[p.id])])


def score_submission(puzzles, programs):
    """Validate every program and compute the total score.

    Args:
        puzzles (list[Puzzle]): All puzzles of the set.
        programs (dict[str, list]): Program per puzzle id.

    Returns:
        tuple[int, list[tuple[str, str]]]: Total instructions over valid programs, and a
        list of (puzzle id, error) pairs. Any error means Kaggle would reject the file.
    """
    total, errors = 0, []
    ids = {p.id for p in puzzles}
    for extra in sorted(set(programs) - ids):
        errors.append((extra, "unknown id"))
    for p in puzzles:
        prog = programs.get(p.id)
        if prog is None:
            errors.append((p.id, "missing"))
            continue
        res = validate_program(p, prog)
        if not res.ok:
            errors.append((p.id, f"step {res.step}: {res.error}"))
        else:
            total += res.length
    return total, errors


class BestStore:
    """Shortest validated program per puzzle, persisted as JSON.

    A program is only accepted if it is valid and strictly shorter than the stored one,
    so the store can never get worse.

    Attributes:
        path (str): JSON file path.
        programs (dict[str, list]): Program per puzzle id.
    """

    def __init__(self, path):
        """Open a store, loading the JSON file if it exists.

        Args:
            path (str): JSON file path (created on the first save).
        """
        self.path = path
        self.programs = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.programs = json.load(f)

    def backup(self, tag):
        """Copy the store file to results/backups/ with a timestamp.

        Args:
            tag (str): Reason, used in the file name (e.g. "merge").

        Returns:
            str | None: Path of the backup, or None if the store file does not exist yet.
        """
        import shutil
        import datetime
        if not os.path.exists(self.path):
            return None
        folder = os.path.join(os.path.dirname(os.path.abspath(self.path)), "backups")
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.splitext(os.path.basename(self.path))[0]
        dest = os.path.join(folder, f"{base}_{stamp}_before_{tag}.json")
        shutil.copy2(self.path, dest)
        return dest

    def offer(self, puzzle, program):
        """Offer a program; keep it only if it is valid and shorter.

        Args:
            puzzle (Puzzle): The puzzle the program is for.
            program (list[list]): Candidate program.

        Returns:
            bool: True if the store was improved.
        """
        cur = self.programs.get(puzzle.id)
        if cur is not None and len(cur) <= len(program):
            return False
        if not validate_program(puzzle, program).ok:
            return False
        self.programs[puzzle.id] = program
        return True

    def total(self, puzzles):
        """Total instructions of the stored programs for the given puzzles.

        Args:
            puzzles (list[Puzzle]): Puzzles to count (puzzles without a program are skipped).

        Returns:
            int: Sum of program lengths.
        """
        return sum(len(self.programs[p.id]) for p in puzzles if p.id in self.programs)

    def save(self):
        """Write the store to disk safely.

        Writes a temporary file, then swaps it in. On Windows the swap is retried while
        another process (Defender, PyCharm indexer) briefly locks the file, with a direct
        write as the last resort.

        Returns:
            None

        Raises:
            PermissionError: If the store folder itself is not writable.
        """
        folder = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(folder, exist_ok=True)
        data = json.dumps(self.programs, separators=(",", ":"))
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
        except PermissionError as e:
            raise PermissionError(f"cannot write in {folder} - check folder permissions "
                                  f"or move the project out of a protected location ({e})")
        for _ in range(20):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(0.25)
        with open(self.path, "w", encoding="utf-8") as f:  # last resort
            f.write(data)
        try:
            os.remove(tmp)
        except OSError:
            pass
