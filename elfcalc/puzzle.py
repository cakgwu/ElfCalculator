"""Puzzle model and CSV loading.

puzzles.csv columns: id, starting_values, targets, value_limit, registers
practice_puzzles.csv adds: family, design_tier, lower_bound
"""
import csv
import json
import sys
from dataclasses import dataclass
from decimal import Decimal

# Register count used when a CSV has no "registers" column.
DEFAULT_REGISTERS = 48

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


def _to_int(text):
    """Parse an integer that may be written in plain or scientific notation.

    Args:
        text (str | int): The value as read from the CSV, e.g. "1000000" or "1e18".

    Returns:
        int: The exact integer value.

    Raises:
        decimal.InvalidOperation: If the text is not a number at all.
    """
    text = str(text).strip()
    try:
        return int(text)
    except ValueError:
        return int(Decimal(text))  # tolerates "1e18"


@dataclass
class Puzzle:
    """One Elf Calculator puzzle.

    Attributes:
        id (str): Puzzle id, e.g. "scored_0001".
        starting_values (list[int]): Values loaded into registers 0..k-1 before the program runs.
        targets (list[int]): Values the program must produce (each at least once).
        value_limit (int): Largest value any instruction may produce.
        registers (int): Number of registers (48 in the competition data).
        family (str): Generator family (practice data only), e.g. "shared".
        design_tier (str): Difficulty tier (practice data only).
        lower_bound (int): Official lower bound (practice data only), -1 if unknown.
    """
    id: str
    starting_values: list
    targets: list
    value_limit: int
    registers: int = DEFAULT_REGISTERS
    family: str = ""
    design_tier: str = ""
    lower_bound: int = -1

    @property
    def missing(self):
        """Targets that are not already starting values.

        Each missing target needs at least one instruction.

        Returns:
            list[int]: Sorted missing targets.
        """
        return sorted(set(self.targets) - set(self.starting_values))

    @property
    def trivial_lower_bound(self):
        """Simple lower bound on the program length: one instruction per missing target.

        Returns:
            int: Number of missing targets.
        """
        return len(self.missing)


def puzzle_from_row(row):
    """Build a Puzzle from one CSV row.

    Args:
        row (dict[str, str]): Row from csv.DictReader. Required keys: id, starting_values,
            targets, value_limit. Optional: registers, family, design_tier, lower_bound.

    Returns:
        Puzzle: The parsed puzzle. Missing optional fields get defaults.
    """
    starts = [int(v) for v in json.loads(row["starting_values"])]
    targets = [int(v) for v in json.loads(row["targets"])]
    regs = row.get("registers")
    lb = row.get("lower_bound")
    return Puzzle(
        id=row["id"].strip(),
        starting_values=starts,
        targets=targets,
        value_limit=_to_int(row["value_limit"]),
        registers=_to_int(regs) if regs not in (None, "") else DEFAULT_REGISTERS,
        family=(row.get("family") or "").strip(),
        design_tier=(row.get("design_tier") or "").strip(),
        lower_bound=_to_int(lb) if lb not in (None, "") else -1,
    )


def load_puzzles(path):
    """Load all puzzles from a Kaggle puzzles CSV.

    Args:
        path (str): Path to puzzles.csv or practice_puzzles.csv.

    Returns:
        list[Puzzle]: Puzzles in file order.
    """
    with open(path, newline="", encoding="utf-8") as f:
        return [puzzle_from_row(r) for r in csv.DictReader(f)]


def save_puzzles(path, puzzles):
    """Write puzzles to a CSV in the Kaggle format (plus practice columns).

    Used for synthetic test data. lower_bound is written as the trivial lower bound.

    Args:
        path (str): Output CSV path.
        puzzles (list[Puzzle]): Puzzles to write.

    Returns:
        None
    """
    fields = ["id", "starting_values", "targets", "value_limit", "registers",
              "family", "design_tier", "lower_bound"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for p in puzzles:
            w.writerow([p.id, json.dumps(p.starting_values), json.dumps(p.targets),
                        p.value_limit, p.registers, p.family, p.design_tier,
                        p.trivial_lower_bound])
