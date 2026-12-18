"""A transparent encoder plus logistic regression, with exact per-customer contributions.

For a logistic model the log-odds are linear in the encoded inputs, so each customer's score
can be split exactly into one contribution per original column, measured against the average
training customer. Those contributions become the reason codes.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import MISSING, Schema, Table, to_float

OTHER = "(other)"
MISSING_LEVEL = "(missing)"


@dataclass
class Encoder:
    schema: Schema
    medians: dict[str, float] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    has_missing: dict[str, bool] = field(default_factory=dict)
    levels: dict[str, list[str]] = field(default_factory=dict)
    names: list[str] = field(default_factory=list)        # encoded column names
    groups: list[str] = field(default_factory=list)       # original feature for each encoded column

    def fit(self, table: Table) -> "Encoder":
        for col in self.schema.numeric:
            vals = [to_float(v) for v in table.column(col)]
            present = np.array([v for v in vals if v is not None], dtype=float)
            self.medians[col] = float(np.median(present))
            filled = np.array([self.medians[col] if v is None else v for v in vals], dtype=float)
            self.means[col] = float(filled.mean())
            self.stds[col] = float(filled.std()) or 1.0
            self.has_missing[col] = len(present) < len(vals)
            self.names.append(col)
            self.groups.append(col)
            if self.has_missing[col]:
                self.names.append(f"{col} is missing")
                self.groups.append(col)
        for col in self.schema.categorical:
            counts: dict[str, int] = {}
            for v in table.column(col):
                key = MISSING_LEVEL if v.strip().lower() in MISSING else v.strip().lower()
                counts[key] = counts.get(key, 0) + 1
            # rare levels (under 1% of rows) are pooled so they cannot get extreme weights
            keep = sorted((k for k, c in counts.items() if c >= max(5, 0.01 * len(table.rows))),
                          key=lambda k: (-counts[k], k))
            self.levels[col] = keep + [OTHER]
            for lvl in self.levels[col]:
                self.names.append(f"{col} = {lvl}")
                self.groups.append(col)
        return self

    def transform(self, table: Table) -> np.ndarray:
        cols = []
        for col in self.schema.numeric:
            vals = [to_float(v) for v in table.column(col)]
            filled = np.array([self.medians[col] if v is None else v for v in vals], dtype=float)
            cols.append((filled - self.means[col]) / self.stds[col])
            if self.has_missing[col]:
                cols.append(np.array([1.0 if v is None else 0.0 for v in vals]))
        for col in self.schema.categorical:
            raw = [v.strip().lower() for v in table.column(col)]
            raw = [MISSING_LEVEL if v in MISSING else v for v in raw]
            known = set(self.levels[col])
            raw = [v if v in known else OTHER for v in raw]
            for lvl in self.levels[col]:
                cols.append(np.array([1.0 if v == lvl else 0.0 for v in raw]))
        return np.column_stack(cols)


@dataclass
class ChurnModel:
    encoder: Encoder
    clf: LogisticRegression
    x_mean: np.ndarray                    # mean encoded training row: the "average customer"
    base_logit: float

    @classmethod
    def fit(cls, table: Table, y: np.ndarray, schema: Schema, c: float = 0.5, seed: int = 0) -> "ChurnModel":
        enc = Encoder(schema).fit(table)
        x = enc.transform(table)
        clf = LogisticRegression(C=c, max_iter=5000, random_state=seed)
        with warnings.catch_warnings():
            # scikit-learn 1.10 deprecates C in favour of alpha; C keeps the same meaning on 1.3+.
            warnings.filterwarnings("ignore", category=FutureWarning)
            clf.fit(x, y)
        x_mean = x.mean(axis=0)
        base = float(clf.intercept_[0] + clf.coef_[0] @ x_mean)
        return cls(enc, clf, x_mean, base)

    def predict(self, table: Table) -> np.ndarray:
        return self.clf.predict_proba(self.encoder.transform(table))[:, 1]

    def contributions(self, table: Table) -> tuple[np.ndarray, list[str]]:
        """Per-row log-odds contribution of each original feature versus the average customer.

        base_logit + contributions.sum(axis=1) equals the model's log-odds exactly.
        """
        x = self.encoder.transform(table)
        per_col = (x - self.x_mean) * self.clf.coef_[0]
        feats = self.encoder.schema.features
        out = np.zeros((x.shape[0], len(feats)))
        for j, g in enumerate(self.encoder.groups):
            out[:, feats.index(g)] += per_col[:, j]
        return out, feats

    def describe(self, table: Table, row: int, feature: str) -> str:
        """Plain-language value of one feature for one customer, e.g. 'tenure_months is 2 (typical 11)'."""
        value = table.rows[row].get(feature, "")
        if feature in self.encoder.schema.numeric:
            num = to_float(value)
            if num is None:
                return f"{feature} is missing"
            typical = self.encoder.medians[feature]
            return f"{feature} is {_fmt(num)} (typical {_fmt(typical)})"
        v = value.strip().lower()
        if v in MISSING:
            return f"{feature} is missing"
        return f"{feature} is {v}" if v in self.encoder.levels[feature] else f"{feature} is {v} (rare value)"

    def global_drivers(self, table: Table) -> list[dict]:
        """Features ranked by mean absolute contribution, with the direction of their effect."""
        contrib, feats = self.contributions(table)
        coef = dict(zip(self.encoder.names, self.clf.coef_[0]))
        out = []
        for j, f in enumerate(feats):
            if f in self.encoder.schema.numeric:
                direction = "higher values raise churn risk" if coef[f] > 0 else "higher values lower churn risk"
            else:
                lv = {n.split(" = ", 1)[1]: w for n, w in coef.items() if n.startswith(f"{f} = ")}
                hi, lo = max(lv, key=lv.get), min(lv, key=lv.get)
                direction = f"riskiest: {hi}; safest: {lo}"
            out.append({"feature": f, "importance": float(np.abs(contrib[:, j]).mean()), "direction": direction})
        return sorted(out, key=lambda d: -d["importance"])


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 or float(x).is_integer() else f"{x:.2f}"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))
