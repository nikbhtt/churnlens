"""Hold-out evaluation, a gradient-boosting comparison and a simple fairness check."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import Table
from .model import ChurnModel


def subset(table: Table, idx) -> Table:
    return Table(table.columns, [table.rows[i] for i in idx])


def lift_at(y: np.ndarray, p: np.ndarray, share: float) -> float:
    """Churn rate among the top `share` of customers by score, divided by the overall churn rate."""
    k = max(1, int(round(len(p) * share)))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].mean() / y.mean())


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 5) -> list[dict]:
    order = np.argsort(p, kind="stable")
    out = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            out.append({"n": int(len(chunk)), "predicted": float(p[chunk].mean()), "actual": float(y[chunk].mean())})
    return out


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)), "churn_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "lift_top_10pct": lift_at(y, p, 0.10), "lift_top_20pct": lift_at(y, p, 0.20),
        "calibration": calibration(y, p),
    }


def fairness(table: Table, y: np.ndarray, p: np.ndarray, columns: list[str], gap: float = 0.05) -> list[dict]:
    """Per group of each sensitive column: size, actual vs predicted churn and AUC.

    A group is flagged when the model's average prediction is off from the actual rate by more than `gap`.
    """
    out = []
    for col in columns:
        if col not in table.columns:
            continue
        vals = np.array([v.strip().lower() or "(missing)" for v in table.column(col)])
        for g in sorted(set(vals)):
            m = vals == g
            if m.sum() < 20:
                continue
            row = {"column": col, "group": g, "n": int(m.sum()), "actual": float(y[m].mean()),
                   "predicted": float(p[m].mean()),
                   "roc_auc": float(roc_auc_score(y[m], p[m])) if 0 < y[m].sum() < m.sum() else None}
            row["flag"] = abs(row["actual"] - row["predicted"]) > gap
            out.append(row)
    return out


def holdout(table: Table, y: np.ndarray, schema, test_size: float = 0.25, seed: int = 0,
            sensitive: list[str] | None = None) -> dict:
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    train, test = subset(table, tr), subset(table, te)
    model = ChurnModel.fit(train, y[tr], schema, seed=seed)
    p = model.predict(test)
    result = {"logistic": metrics(y[te], p), "train_rows": int(len(tr)), "test_rows": int(len(te))}
    gb = HistGradientBoostingClassifier(random_state=seed, max_iter=200, learning_rate=0.05)
    gb.fit(model.encoder.transform(train), y[tr])
    gp = gb.predict_proba(model.encoder.transform(test))[:, 1]
    result["gradient_boosting"] = {"roc_auc": float(roc_auc_score(y[te], gp)),
                                   "pr_auc": float(average_precision_score(y[te], gp))}
    result["fairness"] = fairness(test, y[te], p, sensitive or [])
    return result
