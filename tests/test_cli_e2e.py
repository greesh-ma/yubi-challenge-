"""End-to-end tests for CLI subcommands and sample data pipeline."""

import csv
from pathlib import Path

from src.cli.main import main


def test_cli_price_yield_risk_round_trip(tmp_path: Path) -> None:
    price_out = tmp_path / "prices.csv"
    yield_out = tmp_path / "yields.csv"
    risk_out = tmp_path / "risk.csv"

    assert main(["price", "--input", "data/sample_bonds.csv", "--output", str(price_out)]) == 0
    assert main(["yield", "--input", "data/sample_bonds.csv", "--output", str(yield_out)]) == 0
    assert main(["risk", "--input", "data/sample_bonds.csv", "--output", str(risk_out)]) == 0

    with price_out.open() as f:
        p_rows = list(csv.DictReader(f))
    with yield_out.open() as f:
        y_rows = list(csv.DictReader(f))
    with risk_out.open() as f:
        r_rows = list(csv.DictReader(f))

    assert len(p_rows) == 10
    assert len(y_rows) == 10
    assert len(r_rows) == 10

    for row in y_rows:
        assert float(row["abs_diff"]) < 1e-10


def test_cli_elasticity_and_pipeline(capsys: object) -> None:
    assert main(["elasticity"]) == 0
    assert main(["pipeline"]) == 0


def test_cli_rejects_malformed_csv_cleanly_without_nan_leakage(
    tmp_path: Path, capsys: object
) -> None:
    bad_csvs = [
        # Invalid settlement date
        (
            "bond_id,face_value,coupon_rate,frequency,issue_date,first_coupon_date,maturity_date,day_count,settlement_date,ytm\n"
            "BAD-DATE,100,0.05,Semi-Annual,2024-01-15,,2029-01-15,ACT/ACT ICMA,2025-99-99,0.05\n"
        ),
        # NaN yield
        (
            "bond_id,face_value,coupon_rate,frequency,issue_date,first_coupon_date,maturity_date,day_count,settlement_date,ytm\n"
            "BAD-NAN,100,0.05,Semi-Annual,2024-01-15,,2029-01-15,ACT/ACT ICMA,2025-02-18,nan\n"
        ),
        # Inverted dates
        (
            "bond_id,face_value,coupon_rate,frequency,issue_date,first_coupon_date,maturity_date,day_count,settlement_date,ytm\n"
            "BAD-MAT,100,0.05,Semi-Annual,2029-01-15,,2024-01-15,ACT/ACT ICMA,2025-02-18,0.05\n"
        ),
    ]
    for idx, content in enumerate(bad_csvs):
        in_file = tmp_path / f"bad_{idx}.csv"
        out_file = tmp_path / f"out_{idx}.csv"
        in_file.write_text(content, encoding="utf-8")
        rc = main(["price", "--input", str(in_file), "--output", str(out_file)])
        assert rc == 2
        assert not out_file.exists()
