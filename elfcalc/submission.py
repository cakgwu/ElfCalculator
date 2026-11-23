"""Submission CSV IO, scoring, and the best-program store."""
import csv
import json
import os
import time

from .validator import validate_program


def dumps_program(program):
    return json.dumps(program, separators=(",", ":"))


def load_submission(path):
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
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for p in puzzles:
            w.writerow([p.id, dumps_program(programs[p.id])])


def score_submission(puzzles, programs):
    """Return (total, errors). errors = list of (id, message). Any error = Kaggle rejects."""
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
    """Keeps the shortest *validated* program per puzzle id in a JSON file."""

    def __init__(self, path):
        self.path = path
        self.programs = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.programs = json.load(f)

    def backup(self, tag):
        """Copy the store file to results/backups/<name>_<timestamp>_<tag>.json."""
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
        """Accept program if valid and shorter. Returns True if improved."""
        cur = self.programs.get(puzzle.id)
        if cur is not None and len(cur) <= len(program):
            return False
        if not validate_program(puzzle, program).ok:
            return False
        self.programs[puzzle.id] = program
        return True

    def total(self, puzzles):
        return sum(len(self.programs[p.id]) for p in puzzles if p.id in self.programs)

    def save(self):
        """Write tmp file then swap it in. Windows can refuse the swap (WinError 5/32)
        while Defender or the PyCharm indexer has the file open - so retry, then
        fall back to a direct write."""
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
