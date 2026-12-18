import csv
import json

from churnlens.cli import main


def test_train_then_score(data_dir, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["train", str(data_dir / "customers_history.csv"), "--id", "customer_id",
                 "--value", "monthly_charges", "--score", str(data_dir / "customers_current.csv"),
                 "--sensitive", "gender", "--as-of", "2026-12-18", "--out", str(out)])
    assert code == 0
    assert "hold-out AUC" in capsys.readouterr().out
    for name in ["model.joblib", "metrics.json", "model_card.md", "retention_list.csv"]:
        assert (out / name).is_file()
    card = (out / "model_card.md").read_text(encoding="utf-8")
    assert "gender" in card and "2026-12-18" in card
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["drivers"][0]["importance"] > 0

    code = main(["score", str(out / "model.joblib"), str(data_dir / "customers_current.csv"),
                 "--out", str(tmp_path / "rescored")])
    assert code == 0
    with (tmp_path / "rescored" / "retention_list.csv").open() as fh:
        rescored = list(csv.DictReader(fh))
    with (out / "retention_list.csv").open() as fh:
        first = list(csv.DictReader(fh))
    assert rescored == first


def test_bad_input_exits_2_with_message(tmp_path, capsys, write_csv):
    p = write_csv("a,churned\n1,no\n2,no\n")
    assert main(["train", str(p), "--out", str(tmp_path / "o")]) == 2
    assert "only one class" in capsys.readouterr().err
    assert main(["train", str(p), "--id", "missing_col", "--out", str(tmp_path / "o")]) == 2
