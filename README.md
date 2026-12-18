# churnlens

[![CI](https://github.com/nikbhtt/churnlens/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/churnlens/actions/workflows/ci.yml)

Explainable customer churn scoring for subscription businesses. Point it at a CSV of past customers with a churn column and it:

1. checks the table and drops columns that would make the model wrong or unfair: the customer id, columns whose names suggest they are only known after a customer leaves (`cancel_date`, `churn_reason`, ...), empty, constant and free-text columns, and any column you mark as sensitive;
2. trains a logistic regression on a stratified hold-out split, compares it against gradient boosting and reports ROC AUC, PR AUC, Brier score, lift and calibration;
3. checks the sensitive columns (for example gender) for gaps between predicted and actual churn per group;
4. scores your current customers and writes a **retention list** ranked by revenue at risk, with the top three reasons for each customer in plain language and a suggested action;
5. writes a **model card** a manager can read: intended use, data, dropped columns, metrics, drivers, fairness and limitations.

Each reason is exact, not an approximation: a logistic model's log-odds are linear, so every score splits into one contribution per column measured against the average customer, and those contributions add up to the score.

## Quick start

```bash
pip install -e .
python examples/make_data.py --out examples/data      # synthetic customers with known churn drivers
churnlens train examples/data/customers_history.csv --id customer_id --value monthly_charges \
    --score examples/data/customers_current.csv --sensitive gender --out out
```

```text
trained on 3000 customers | hold-out AUC 0.819, top-10% lift 3.38x | scored 400 customers, 21 high risk | reports in out/
```

`out/retention_list.csv`:

| rank | customer_id | churn_probability | risk_band | value_at_risk | reason_1 | reason_2 | reason_3 | suggested_action |
| ---: | --- | ---: | --- | ---: | --- | --- | --- | --- |
| 1 | C103047 | 0.6539 | high | 57668.01 | logins_30d is 0 (typical 21) | contract is monthly | price_increase_6m is yes | usage check-in and a guided product walkthrough |
| 2 | C103049 | 0.471 | medium | 50012.73 | support_tickets_90d is 5 (typical 1) | contract is monthly | tenure_months is 3 (typical 10) | proactive support call to close open issues |
| 3 | C103094 | 0.8901 | high | 47521.27 | support_tickets_90d is 9 (typical 1) | contract is monthly | logins_30d is 4 (typical 21) | proactive support call to close open issues |

The other outputs are `model_card.md`, `metrics.json` and `model.joblib`.

Score next month's customers with the saved model:

```bash
churnlens score out/model.joblib new_customers.csv --out out/next
```

Only load model files you created yourself: joblib can run code when it loads a file.

## Results on the example data

The example generator builds churn from a known formula (monthly contracts, short tenure, many support tickets, few logins and a recent price increase raise churn; gender has no effect), so you can check the model finds the right things.

| Check | Result |
| --- | --- |
| Hold-out ROC AUC (logistic / gradient boosting) | 0.819 / 0.789 |
| PR AUC, Brier score | 0.502, 0.116 |
| Lift in the top 10% / 20% of scores | 3.38x / 2.83x |
| Top drivers found | contract, tenure, support tickets, logins, price increase |
| Fairness by gender (actual / predicted churn) | female 18.8% / 18.3%, male 17.5% / 18.9%: no gap flagged |

These numbers come from synthetic data and show the tool works as designed; real customer data will give different numbers.

## Options

| Option | Meaning |
| --- | --- |
| `--target` | churn column (default `churned`); accepts yes/no, true/false, 1/0 |
| `--id` | customer id column, never used as a feature |
| `--value` | monthly revenue column; ranks the list by probability x value x horizon |
| `--horizon` | months of revenue counted as at risk (default 12) |
| `--score` | CSV of current customers to score (default: the training file) |
| `--sensitive` | column kept out of the model and used only in the fairness check (repeatable) |
| `--exclude` | column to leave out (repeatable) |
| `--actions` | JSON file mapping a feature name to your own retention action |
| `--seed`, `--as-of`, `--out` | split seed, date shown in the model card, output folder |

Bad input (missing file, unknown column, a target with only one class or values that are not yes/no) stops with a clear message and exit code 2.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests cover the data checks and leakage rules, that contributions add up exactly to the model's log-odds, that the planted drivers are recovered and gender is excluded, hold-out AUC above 0.75, lift, retention-list ranking and reasons, custom actions, and a full train-then-score run through the CLI.

## Limitations

- A churn score is a prioritisation aid for a retention team, not a decision about a customer.
- The model shows association, not cause: a reason such as "few logins" says where to look, not what will fix it.
- It needs both churned and retained customers, ideally a few hundred churners, and the features must be known before the churn date.

## License

MIT
