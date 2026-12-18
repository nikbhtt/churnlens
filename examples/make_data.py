"""Generate a synthetic subscription-business customer table with known churn drivers.

The churn probability is built from a logistic formula, so the drivers a model should find
are known in advance: month-to-month contracts, short tenure, many recent support tickets,
few logins and a recent price increase raise churn; annual contracts and more seats lower it.
Gender is generated with NO effect on churn, so it can be used to check the fairness report.

    python examples/make_data.py --out examples/data
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

PLANS = ["starter", "growth", "business"]
CONTRACTS = ["monthly", "annual", "two-year"]
PAYMENTS = ["card", "upi", "bank-transfer", "invoice"]
REGIONS = ["north", "south", "east", "west"]
FIELDS = ["customer_id", "signup_channel", "region", "plan", "contract", "payment_method", "gender",
          "tenure_months", "seats", "monthly_charges", "support_tickets_90d", "logins_30d",
          "price_increase_6m", "last_nps", "churned"]


def customer(i: int, rng: random.Random, with_target: bool = True) -> dict:
    contract = rng.choices(CONTRACTS, weights=[55, 33, 12])[0]
    plan = rng.choices(PLANS, weights=[50, 35, 15])[0]
    tenure = max(1, int(rng.expovariate(1 / (10 if contract == "monthly" else 26))))
    seats = max(1, int(rng.lognormvariate(1.0 + PLANS.index(plan) * 0.6, 0.6)))
    price = {"starter": 999, "growth": 2499, "business": 5999}[plan] + seats * 150
    tickets = min(15, int(rng.expovariate(1 / 1.6)))
    logins = max(0, int(rng.gauss(22 - tickets * 0.8, 9)))
    increase = rng.random() < 0.25
    nps = "" if rng.random() < 0.18 else str(max(0, min(10, int(rng.gauss(7.5 - tickets * 0.35, 2)))))
    z = (-1.3 + {"monthly": 1.1, "annual": -0.6, "two-year": -1.4}[contract]
         - 0.045 * min(tenure, 48) + 0.32 * tickets - 0.045 * logins
         + (0.9 if increase else 0.0) - 0.18 * math.log(seats)
         + (0.35 if plan == "starter" else 0.0))
    row = {
        "customer_id": f"C{100000 + i}",
        "signup_channel": rng.choice(["web", "sales", "partner"]),
        "region": rng.choice(REGIONS), "plan": plan, "contract": contract,
        "payment_method": rng.choice(PAYMENTS), "gender": rng.choice(["female", "male"]),
        "tenure_months": tenure, "seats": seats, "monthly_charges": f"{price:.2f}",
        "support_tickets_90d": tickets, "logins_30d": logins,
        "price_increase_6m": "yes" if increase else "no", "last_nps": nps,
    }
    if with_target:
        row["churned"] = 1 if rng.random() < 1 / (1 + math.exp(-z)) else 0
    return row


def write(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="examples/data")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--current", type=int, default=400, help="active customers to score")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    history = [customer(i, rng) for i in range(args.rows)]
    current = [customer(args.rows + i, rng, with_target=False) for i in range(args.current)]
    out = Path(args.out)
    write(out / "customers_history.csv", history, FIELDS)
    write(out / "customers_current.csv", current, FIELDS[:-1])
    rate = sum(r["churned"] for r in history) / len(history)
    print(f"wrote {len(history)} historical customers (churn rate {rate:.1%}) and {len(current)} current customers to {out}/")


if __name__ == "__main__":
    main()
