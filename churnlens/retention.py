"""Score customers and turn the scores into a ranked retention list with reason codes."""
from __future__ import annotations

import numpy as np

from .data import Table, to_float
from .model import ChurnModel

# First matching keyword wins. Override or extend with --actions.
DEFAULT_ACTIONS = [
    ("contract", "offer an annual plan with a loyalty discount"),
    ("ticket", "proactive support call to close open issues"),
    ("support", "proactive support call to close open issues"),
    ("login", "usage check-in and a guided product walkthrough"),
    ("usage", "usage check-in and a guided product walkthrough"),
    ("price", "pricing review before renewal"),
    ("charge", "pricing review before renewal"),
    ("tenure", "onboarding health check"),
    ("nps", "account manager follow-up on recent feedback"),
    ("seat", "review team adoption and seat usage"),
    ("plan", "check whether a different plan fits better"),
]


def action_for(feature: str, overrides: dict[str, str] | None = None) -> str:
    if overrides and feature in overrides:
        return overrides[feature]
    for key, action in DEFAULT_ACTIONS:
        if key in feature.lower():
            return action
    return "account review"


def band(p: float) -> str:
    return "high" if p >= 0.5 else "medium" if p >= 0.25 else "low"


def retention_list(model: ChurnModel, table: Table, id_col: str | None, value_col: str | None = None,
                   horizon_months: int = 12, top_reasons: int = 3,
                   actions: dict[str, str] | None = None) -> list[dict]:
    """One row per customer, highest expected loss (or probability) first."""
    p = model.predict(table)
    contrib, feats = model.contributions(table)
    rows = []
    for i, prob in enumerate(p):
        order = np.argsort(-contrib[i], kind="stable")
        reasons = [(feats[j], float(contrib[i, j])) for j in order[:top_reasons] if contrib[i, j] > 0.05]
        value = to_float(table.rows[i].get(value_col, "")) if value_col else None
        rows.append({
            "customer_id": table.rows[i].get(id_col, str(i + 1)) if id_col else str(i + 1),
            "churn_probability": round(float(prob), 4),
            "risk_band": band(float(prob)),
            "value_at_risk": round(float(prob) * value * horizon_months, 2) if value is not None else None,
            "reasons": [model.describe(table, i, f) for f, _ in reasons],
            "reason_weights": [round(w, 3) for _, w in reasons],
            "suggested_action": action_for(reasons[0][0], actions) if reasons else "no action: below-average risk drivers",
        })
    key = (lambda r: -(r["value_at_risk"] or 0.0)) if value_col else (lambda r: -r["churn_probability"])
    rows.sort(key=lambda r: (key(r), r["customer_id"]))
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows
