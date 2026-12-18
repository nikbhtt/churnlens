"""Write the model card: what the model is for, how well it works, and where it should not be trusted."""
from __future__ import annotations

from .data import Schema


def _pct(x: float) -> str:
    return f"{x:.1%}"


def model_card(*, source: str, target: str, rows: int, schema: Schema, evaluation: dict,
               drivers: list[dict], version: str, as_of: str) -> str:
    lg, gb = evaluation["logistic"], evaluation["gradient_boosting"]
    L = [f"# Model card: churn model for {source}", "",
         f"Generated {as_of} by churnlens {version}.", "",
         "## Intended use", "",
         "Rank active customers by their risk of leaving so a retention team can contact the riskiest first, "
         "and give each one the main reasons behind their score. It is a prioritisation aid: it should not "
         "be used to deny service, set prices for individuals, or make any automatic decision about a customer.", "",
         "## Data", "",
         f"- Source: `{source}`, {rows} customers, target column `{target}`.",
         f"- Overall churn rate: {_pct(lg['churn_rate'])} in the hold-out set.",
         f"- Features used ({len(schema.features)}): {', '.join(schema.features)}."]
    if schema.dropped:
        L += ["- Columns left out:"]
        L += [f"  - `{c}`: {why}" for c, why in schema.dropped.items()]
    L += ["", "## Model", "",
          "Logistic regression (L2, C=0.5) on standardised numbers and one-hot categories, with missing-value "
          "flags. It was chosen because every score splits exactly into one contribution per column, which is "
          "what the reason codes show. It is evaluated on a stratified "
          f"{evaluation['test_rows']}-customer hold-out set, then refitted on all {rows} customers for scoring.", "",
          "## Performance on the hold-out set", "",
          "| Metric | Logistic (used) | Gradient boosting (comparison) |", "| --- | ---: | ---: |",
          f"| ROC AUC | {lg['roc_auc']:.3f} | {gb['roc_auc']:.3f} |",
          f"| PR AUC | {lg['pr_auc']:.3f} | {gb['pr_auc']:.3f} |",
          f"| Brier score | {lg['brier']:.3f} | - |",
          f"| Lift in top 10% | {lg['lift_top_10pct']:.2f}x | - |",
          f"| Lift in top 20% | {lg['lift_top_20pct']:.2f}x | - |", ""]
    diff = gb["roc_auc"] - lg["roc_auc"]
    if diff > 0.02:
        L += [f"Gradient boosting scores {diff:.3f} AUC higher. If ranking accuracy matters more than "
              "explanations, that model is worth considering.", ""]
    else:
        L += ["A gradient-boosting model does not do meaningfully better here, so the simpler, explainable model "
              "loses little.", ""]
    L += ["Calibration (customers sorted by score into five equal groups):", "",
          "| Group | Customers | Predicted churn | Actual churn |", "| ---: | ---: | ---: | ---: |"]
    for i, b in enumerate(lg["calibration"], start=1):
        L.append(f"| {i} | {b['n']} | {_pct(b['predicted'])} | {_pct(b['actual'])} |")
    L += ["", "## What drives the score", "", "| Feature | Average effect (log-odds) | Direction |",
          "| --- | ---: | --- |"]
    for d in drivers:
        L.append(f"| {d['feature']} | {d['importance']:.3f} | {d['direction']} |")
    L += ["", "These are associations in historical data, not proof that changing a value would keep a customer.", ""]
    if evaluation["fairness"]:
        L += ["## Fairness check", "",
              "Sensitive columns are left out of the model. The table compares predicted and actual churn for each "
              "group in the hold-out set; a gap above 5 points is flagged.", "",
              "| Column | Group | Customers | Actual | Predicted | AUC | Flag |",
              "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
        for f in evaluation["fairness"]:
            auc = "-" if f["roc_auc"] is None else f"{f['roc_auc']:.3f}"
            L.append(f"| {f['column']} | {f['group']} | {f['n']} | {_pct(f['actual'])} | {_pct(f['predicted'])} | "
                     f"{auc} | {'check' if f['flag'] else 'ok'} |")
        L.append("")
    L += ["## Limitations", "",
          "- Trained on past customers; behaviour changes after pricing, product or market changes, so retrain regularly.",
          "- Reason codes explain the model, not the customer. Confirm with account data before acting.",
          "- Columns that proxy for a sensitive attribute (for example region) can still carry its effect.",
          "- Scores for customers unlike the training data (new plans, new regions) are less reliable.", ""]
    return "\n".join(L)
