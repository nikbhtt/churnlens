import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _make_data():
    spec = importlib.util.spec_from_file_location("make_data", ROOT / "examples" / "make_data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_data"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    _make_data().main(["--out", str(out), "--rows", "2000", "--current", "200"])
    return out


@pytest.fixture
def write_csv(tmp_path):
    def _write(text: str, name: str = "t.csv") -> Path:
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        return p
    return _write
