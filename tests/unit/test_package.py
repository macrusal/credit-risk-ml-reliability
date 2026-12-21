import tomllib
from pathlib import Path

import credit_risk

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_package_exposes_version() -> None:
    assert credit_risk.__version__ == "0.1.0"


def test_package_version_matches_pyproject() -> None:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as fh:
        pyproject = tomllib.load(fh)
    assert pyproject["project"]["version"] == credit_risk.__version__
