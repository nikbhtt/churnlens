import numpy as np

from churnlens.data import infer_schema, read_csv, target_vector
from churnlens.evaluate import holdout, lift_at
from churnlens.model import ChurnModel, logit
from churnlens.retention import action_for, band, retention_list

SENS = ["gender"]


def _fit(data_dir):
    t = read_csv(data_dir / "customers_history.csv")
    y = target_vector(t, "churned")
    s = infer_schema(t, "churned", "customer_id", [], SENS)
    return t, y, s, ChurnModel.fit(t, y, s)


def test_contributions_add_up_exactly_to_the_log_odds(data_dir):
    t, _, _, m = _fit(data_dir)
    contrib, feats = m.contributions(t)
    assert contrib.shape == (len(t.rows), len(feats))
    np.testing.assert_allclose(m.base_logit + contrib.sum(axis=1), logit(m.predict(t)), atol=1e-6)


def test_planted_drivers_are_recovered_and_gender_is_not_a_feature(data_dir):
    t, _, s, m = _fit(data_dir)
    assert "gender" not in s.features and "customer_id" not in s.features
    top = [d["feature"] for d in m.global_drivers(t)[:5]]
    for planted in ["contract", "tenure_months", "support_tickets_90d"]:
        assert planted in top
    drivers = {d["feature"]: d["direction"] for d in m.global_drivers(t)}
    assert drivers["contract"].startswith("riskiest: monthly")
    assert drivers["support_tickets_90d"] == "higher values raise churn risk"


def test_holdout_beats_chance_and_reports_fairness(data_dir):
    t, y, s, _ = _fit(data_dir)
    ev = holdout(t, y, s, sensitive=SENS)
    assert ev["logistic"]["roc_auc"] > 0.75
    assert ev["logistic"]["lift_top_10pct"] > 2
    groups = {f["group"] for f in ev["fairness"] if f["column"] == "gender"}
    assert groups == {"female", "male"}


def test_lift_of_a_perfect_ranking_is_one_over_the_base_rate():
    y = np.array([1] * 20 + [0] * 80)
    perfect = y.astype(float)
    assert abs(lift_at(y, perfect, 0.1) - 5.0) < 1e-9      # top 10% all churners, base rate 20%
    assert abs(lift_at(y, np.zeros(100) + 0.5, 1.0) - 1.0) < 1e-9


def test_retention_list_is_ranked_by_value_at_risk_with_reasons(data_dir):
    _, _, _, m = _fit(data_dir)
    cur = read_csv(data_dir / "customers_current.csv")
    rows = retention_list(m, cur, "customer_id", "monthly_charges", 12)
    assert len(rows) == len(cur.rows)
    var = [r["value_at_risk"] for r in rows]
    assert var == sorted(var, reverse=True)
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    top = rows[0]
    assert top["reasons"] and all(w > 0.05 for w in top["reason_weights"])
    assert top["risk_band"] == band(top["churn_probability"])


def test_action_mapping_and_override():
    assert "annual plan" in action_for("contract")
    assert action_for("support_tickets_90d").startswith("proactive support")
    assert action_for("contract", {"contract": "call the customer"}) == "call the customer"
    assert action_for("region") == "account review"
