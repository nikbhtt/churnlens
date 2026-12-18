"""churnlens: train an explainable churn model and produce a retention list and model card.

    churnlens train history.csv --target churned --id customer_id --value monthly_charges \
        --score current.csv --sensitive gender --out out/
    churnlens score out/model.joblib current.csv --out out/rescored
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import joblib

from . import __version__
from .card import model_card
from .data import DataError, infer_schema, read_csv, target_vector
from .evaluate import holdout
from .model import ChurnModel
from .retention import retention_list

CSV_FIELDS = ["rank", "customer_id", "churn_probability", "risk_band", "value_at_risk",
              "reason_1", "reason_2", "reason_3", "suggested_action"]


def _write_list(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            reasons = r["reasons"] + ["", "", ""]
            w.writerow({"rank": r["rank"], "customer_id": r["customer_id"],
                        "churn_probability": r["churn_probability"], "risk_band": r["risk_band"],
                        "value_at_risk": "" if r["value_at_risk"] is None else r["value_at_risk"],
                        "reason_1": reasons[0], "reason_2": reasons[1], "reason_3": reasons[2],
                        "suggested_action": r["suggested_action"]})


def _actions(path: str | None) -> dict[str, str] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise DataError("--actions must be a JSON object of feature -> action")
    return {str(k): str(v) for k, v in data.items()}


def cmd_train(a) -> int:
    table = read_csv(a.data)
    y = target_vector(table, a.target)
    for col in [a.id, a.value, *a.sensitive, *a.exclude]:
        if col and col not in table.columns:
            raise DataError(f"column '{col}' not found; columns are: {', '.join(table.columns)}")
    schema = infer_schema(table, a.target, a.id, a.exclude, a.sensitive)
    evaluation = holdout(table, y, schema, seed=a.seed, sensitive=a.sensitive)
    model = ChurnModel.fit(table, y, schema, seed=a.seed)
    drivers = model.global_drivers(table)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "id": a.id, "value": a.value, "horizon": a.horizon,
                 "version": __version__}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps({**evaluation, "drivers": drivers}, indent=2) + "\n", encoding="utf-8")
    (out / "model_card.md").write_text(model_card(
        source=Path(a.data).name, target=a.target, rows=len(y), schema=schema, evaluation=evaluation,
        drivers=drivers, version=__version__, as_of=a.as_of), encoding="utf-8")
    scored = read_csv(a.score) if a.score else table
    rows = retention_list(model, scored, a.id, a.value, a.horizon, actions=_actions(a.actions))
    _write_list(rows, out / "retention_list.csv")
    lg = evaluation["logistic"]
    high = sum(r["risk_band"] == "high" for r in rows)
    print(f"trained on {len(y)} customers | hold-out AUC {lg['roc_auc']:.3f}, top-10% lift "
          f"{lg['lift_top_10pct']:.2f}x | scored {len(rows)} customers, {high} high risk | reports in {out}/")
    flagged = [f for f in evaluation["fairness"] if f["flag"]]
    if flagged:
        print("fairness check: " + "; ".join(f"{f['column']}={f['group']} gap" for f in flagged), file=sys.stderr)
    return 0


def cmd_score(a) -> int:
    bundle = joblib.load(a.model)   # only load model files you created yourself: joblib runs code on load
    table = read_csv(a.data)
    rows = retention_list(bundle["model"], table, bundle["id"], bundle["value"], bundle["horizon"],
                          actions=_actions(a.actions))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_list(rows, out / "retention_list.csv")
    print(f"scored {len(rows)} customers | {sum(r['risk_band'] == 'high' for r in rows)} high risk | {out}/retention_list.csv")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="churnlens", description="Explainable churn scoring and retention lists")
    p.add_argument("--version", action="version", version=f"churnlens {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train, evaluate, write the model card and a retention list")
    t.add_argument("data", help="historical customers CSV with a churn column")
    t.add_argument("--target", default="churned")
    t.add_argument("--id", help="customer id column (never used as a feature)")
    t.add_argument("--value", help="monthly revenue column, used to rank by value at risk")
    t.add_argument("--horizon", type=int, default=12, help="months of revenue counted as at risk (default 12)")
    t.add_argument("--score", help="CSV of current customers to score (default: the training file)")
    t.add_argument("--sensitive", action="append", default=[], help="column kept out of the model, checked for fairness")
    t.add_argument("--exclude", action="append", default=[], help="column to leave out")
    t.add_argument("--actions", help="JSON mapping feature -> suggested retention action")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--as-of", default=date.today().isoformat())
    t.add_argument("--out", default="out")
    s = sub.add_parser("score", help="score new customers with a saved model")
    s.add_argument("model")
    s.add_argument("data")
    s.add_argument("--actions")
    s.add_argument("--out", default="out")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return cmd_train(args) if args.cmd == "train" else cmd_score(args)
    except (DataError, OSError, json.JSONDecodeError) as exc:
        print(f"churnlens: {exc}", file=sys.stderr)
        return 2
