import numpy as np
import pytest

from churnlens.data import DataError, infer_schema, read_csv, target_vector

CSV = """id,plan,tenure,empty,const,notes,cancel_date,gender,churned
1,starter,3,,x,a1,,f,yes
2,growth,20,,x,a2,2026-01-02,m,no
3,starter,1,,x,a3,,f,Yes
4,business,40,,x,a4,,m,0
"""


def test_target_accepts_yes_no_and_numbers(write_csv):
    t = read_csv(write_csv(CSV))
    assert target_vector(t, "churned").tolist() == [1, 0, 1, 0]


def test_target_rejects_unknown_values_with_line_number(write_csv):
    t = read_csv(write_csv("a,churned\n1,yes\n2,maybe\n"))
    with pytest.raises(DataError, match="line 3"):
        target_vector(t, "churned")


def test_single_class_target_is_an_error(write_csv):
    t = read_csv(write_csv("a,churned\n1,no\n2,no\n"))
    with pytest.raises(DataError, match="only one class"):
        target_vector(t, "churned")


def test_schema_drops_id_leaky_sensitive_empty_constant_and_free_text(write_csv):
    t = read_csv(write_csv(CSV))
    s = infer_schema(t, "churned", "id", [], ["gender"], max_levels=3)
    assert s.numeric == ["tenure"]
    assert s.categorical == ["plan"]
    assert "identifier" in s.dropped["id"]
    assert "leakage" in s.dropped["cancel_date"]
    assert "sensitive" in s.dropped["gender"]
    assert s.dropped["empty"] == "always empty"
    assert s.dropped["const"] == "constant value"
    assert "distinct text values" in s.dropped["notes"]


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(DataError, match="file not found"):
        read_csv(tmp_path / "nope.csv")
