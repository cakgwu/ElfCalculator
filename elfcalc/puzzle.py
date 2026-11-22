"""Puzzle model and CSV loading.

puzzles.csv columns: id, starting_values, targets, value_limit, registers
practice_puzzles.csv adds: family, design_tier, lower_bound
"""
import csv
import json
import sys
from dataclasses import dataclass
from decimal import Decimal

DEFAULT_REGISTERS = 48

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


def _to_int(text):
    text = str(text).strip()
    try:
        return int(text)
    except ValueError:
        return int(Decimal(text))  # tolerates "1e18"


@dataclass
class Puzzle:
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
        """Targets not already present in starting_values (each costs >= 1 instruction)."""
        return sorted(set(self.targets) - set(self.starting_values))

    @property
    def trivial_lower_bound(self):
        return len(self.missing)


def puzzle_from_row(row):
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
    with open(path, newline="", encoding="utf-8") as f:
        return [puzzle_from_row(r) for r in csv.DictReader(f)]


def save_puzzles(path, puzzles):
    fields = ["id", "starting_values", "targets", "value_limit", "registers",
              "family", "design_tier", "lower_bound"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for p in puzzles:
            w.writerow([p.id, json.dumps(p.starting_values), json.dumps(p.targets),
                        p.value_limit, p.registers, p.family, p.design_tier,
                        p.trivial_lower_bound])
