"""Load a customer CSV, infer feature types and drop columns that would mislead the model."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MISSING = {"", "na", "n/a", "null", "none", "nan", "-"}
TRUE = {"1", "yes", "y", "true", "t", "churned", "churn"}
FALSE = {"0", "no", "n", "false", "f", "active", "retained"}
# Columns that usually only exist because the customer already left: training on them leaks the answer.
LEAKY = re.compile(r"(churn|cancel|terminat|end_date|closed_at|exit|reason_left|deactivat)", re.I)


class DataError(ValueError):
    """The input table cannot be used as given."""


@dataclass
class Table:
    columns: list[str]
    rows: list[dict[str, str]]

    def column(self, name: str) -> list[str]:
        return [r.get(name, "") for r in self.rows]


@dataclass
class Schema:
    numeric: list[str]
    categorical: list[str]
    dropped: dict[str, str] = field(default_factory=dict)   # column -> reason

    @property
    def features(self) -> list[str]:
        return self.numeric + self.categorical


def read_csv(path: str | Path) -> Table:
    path = Path(path)
    if not path.is_file():
        raise DataError(f"{path}: file not found")
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise DataError(f"{path.name}: empty file")
        cols = [c.strip() for c in reader.fieldnames]
        rows = [{c.strip(): (v or "").strip() for c, v in r.items() if c is not None} for r in reader]
    if not rows:
        raise DataError(f"{path.name}: no data rows")
    return Table(cols, rows)


def to_float(value: str) -> float | None:
    v = value.strip().lower().replace(",", "").replace("₹", "").replace("$", "")
    if v in MISSING:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def target_vector(table: Table, target: str) -> np.ndarray:
    if target not in table.columns:
        raise DataError(f"target column '{target}' not found; columns are: {', '.join(table.columns)}")
    out = []
    for i, v in enumerate(table.column(target), start=2):
        lv = v.lower()
        if lv in TRUE:
            out.append(1)
        elif lv in FALSE:
            out.append(0)
        else:
            raise DataError(f"line {i}: target '{v}' is not a yes/no or 1/0 value")
    y = np.array(out, dtype=int)
    if y.min() == y.max():
        raise DataError("the target has only one class; a churn model needs both churned and retained customers")
    return y


def infer_schema(table: Table, target: str, id_col: str | None, exclude: list[str],
                 sensitive: list[str], max_levels: int = 30) -> Schema:
    numeric, categorical, dropped = [], [], {}
    n = len(table.rows)
    for col in table.columns:
        if col == target:
            continue
        if col == id_col:
            dropped[col] = "customer identifier"
            continue
        if col in exclude:
            dropped[col] = "excluded by the user"
            continue
        if col in sensitive:
            dropped[col] = "sensitive attribute: kept out of the model, used only in the fairness check"
            continue
        if LEAKY.search(col):
            dropped[col] = "name suggests it is only known after a customer leaves (target leakage)"
            continue
        values = table.column(col)
        present = [v for v in values if v.strip().lower() not in MISSING]
        if not present:
            dropped[col] = "always empty"
            continue
        if len(present) / n < 0.5:
            dropped[col] = f"mostly empty ({len(present) / n:.0%} filled)"
            continue
        nums = [to_float(v) for v in present]
        if all(x is not None for x in nums):
            if len(set(nums)) == 1:
                dropped[col] = "constant value"
            else:
                numeric.append(col)
            continue
        levels = {v.lower() for v in present}
        if len(levels) == 1:
            dropped[col] = "constant value"
        elif len(levels) > max_levels:
            dropped[col] = f"{len(levels)} distinct text values (looks like an ID or free text)"
        else:
            categorical.append(col)
    if not numeric and not categorical:
        raise DataError("no usable feature columns left after the checks")
    return Schema(numeric, categorical, dropped)
