"""Exact replay validator - mirrors the official rules.

Instruction: [op, i, j, d] with op in + - * /.
  reg[d] = reg[i] op reg[j]; both sources are read before d is overwritten.
Rules:
  * sources must be defined registers in 0..registers-1
  * every result must be a positive integer <= value_limit
  * subtraction needs reg[i] > reg[j]; division must be exact
  * a target is covered once it appears in any register (starting values count)
  * all targets must be covered; at most 4,096 instructions; cell <= 131,072 bytes
One invalid program rejects the whole submission - so validate everything.
"""
import json

OPS = ("+", "-", "*", "/")
MAX_INSTRUCTIONS = 4096
MAX_CELL_BYTES = 131072


class ValidationResult:
    __slots__ = ("ok", "error", "length", "step")

    def __init__(self, ok, error="", length=0, step=-1):
        self.ok, self.error, self.length, self.step = ok, error, length, step

    def __bool__(self):
        return self.ok

    def __repr__(self):
        return f"ValidationResult(ok={self.ok}, length={self.length}, error={self.error!r})"


def apply_op(op, a, b):
    """Return result or None if the operation is not legal."""
    if op == "+":
        return a + b
    if op == "-":
        return a - b if a > b else None
    if op == "*":
        return a * b
    if op == "/":
        return a // b if a % b == 0 else None
    return None


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate_program(puzzle, program, check_cell=True):
    R = puzzle.registers
    limit = puzzle.value_limit
    if not isinstance(program, list):
        return ValidationResult(False, "program is not a list")
    if len(program) > MAX_INSTRUCTIONS:
        return ValidationResult(False, f"too many instructions ({len(program)})")
    if check_cell:
        size = len(json.dumps(program, separators=(",", ":")).encode("utf-8"))
        if size > MAX_CELL_BYTES:
            return ValidationResult(False, f"cell too large ({size} bytes)")
    if len(puzzle.starting_values) > R:
        return ValidationResult(False, "more starting values than registers")

    regs = [None] * R
    for k, v in enumerate(puzzle.starting_values):
        regs[k] = v
    need = set(puzzle.targets) - set(puzzle.starting_values)

    for step, ins in enumerate(program):
        if not isinstance(ins, list) or len(ins) != 4:
            return ValidationResult(False, "instruction is not a 4-element list", step=step)
        op, i, j, d = ins
        if op not in OPS:
            return ValidationResult(False, f"bad op {op!r}", step=step)
        if not (_is_int(i) and _is_int(j) and _is_int(d)):
            return ValidationResult(False, "register index not an integer", step=step)
        if not (0 <= i < R and 0 <= j < R and 0 <= d < R):
            return ValidationResult(False, "register index out of range", step=step)
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return ValidationResult(False, "source register undefined", step=step)
        r = apply_op(op, a, b)
        if r is None or r <= 0:
            return ValidationResult(False, f"illegal {a} {op} {b}", step=step)
        if r > limit:
            return ValidationResult(False, f"value {r} exceeds limit", step=step)
        regs[d] = r
        need.discard(r)

    if need:
        return ValidationResult(False, f"{len(need)} target(s) not covered", length=len(program))
    return ValidationResult(True, "", length=len(program))


def is_valid(puzzle, program):
    return validate_program(puzzle, program, check_cell=False).ok
