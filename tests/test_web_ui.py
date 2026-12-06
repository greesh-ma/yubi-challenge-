"""Unit tests calling BondWebHandler directly without real network sockets."""

from __future__ import annotations

import io
import json
import math
from datetime import date
from typing import Any

import pytest

from src.pricing.risk import compute_risk
from src.pricing.scalar_pricer import price_bond
from src.termsheet.models import TermSheet
from src.web.server import BondWebHandler


class _MockSocket:
    """In-memory socket-like wrapper for BaseHTTPRequestHandler."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args: object, **kwargs: object) -> io.BytesIO:
        if "r" in mode:
            return self._rfile
        return self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass

    @property
    def raw_response(self) -> bytes:
        return self._wfile.getvalue()


def _invoke_handler(
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    header_lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
    if headers:
        for k, v in headers.items():
            header_lines.append(f"{k}: {v}")
    elif body is not None:
        header_lines.append("Content-Type: application/json")
        header_lines.append(f"Content-Length: {len(body)}")

    raw_req = ("\r\n".join(header_lines) + "\r\n\r\n").encode("utf-8")
    if body is not None:
        raw_req += body

    sock = _MockSocket(raw_req)
    BondWebHandler(sock, ("127.0.0.1", 0), None)  # type: ignore[arg-type]
    raw_resp = sock.raw_response

    head, resp_body = raw_resp.split(b"\r\n\r\n", 1)
    head_lines = head.decode("utf-8").split("\r\n")
    status_code = int(head_lines[0].split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, resp_body


def _post_json(path: str, payload: Any) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(payload).encode("utf-8")
    status, _, body = _invoke_handler("POST", path, body=raw)
    return status, json.loads(body.decode("utf-8"))


def _sample_bond_payload() -> dict[str, Any]:
    return {
        "face_value": 100,
        "coupon_rate": 0.05,
        "frequency": "Semi-Annual",
        "issue_date": "2024-01-15",
        "maturity_date": "2029-01-15",
        "settlement_date": "2025-02-18",
        "day_count": "ACT/ACT ICMA",
        "business_day_convention": "Modified Following",
    }


def _assert_all_finite(obj: Any) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj)
    elif isinstance(obj, dict):
        for val in obj.values():
            _assert_all_finite(val)
    elif isinstance(obj, list):
        for item in obj:
            _assert_all_finite(item)


def test_get_index_serves_self_contained_html() -> None:
    status, headers, body = _invoke_handler("GET", "/")
    assert status == 200
    assert "text/html" in headers["content-type"]
    html = body.decode("utf-8")
    assert "Price a Bond" in html
    assert "Yield from Price" in html
    assert "Demand &amp; Issuance" in html
    assert "prefers-color-scheme: dark" in html
    assert "tabular-nums" in html
    assert "https://" not in html
    assert "<link" not in html.lower()
    assert 'src="' not in html.lower()
    assert html.replace("http://www.w3.org/2000/svg", "").count("http://") == 0


def test_get_api_and_unknown_routes() -> None:
    status, _, body = _invoke_handler("GET", "/api/price")
    assert status == 405
    assert "error" in json.loads(body.decode("utf-8"))

    status_404, _, body_404 = _invoke_handler("GET", "/does-not-exist")
    assert status_404 == 404
    assert "error" in json.loads(body_404.decode("utf-8"))

    status_post_404, data_post_404 = _post_json("/api/nope", {})
    assert status_post_404 == 404
    assert "error" in data_post_404


def test_post_price_matches_engine_and_schedule() -> None:
    payload = _sample_bond_payload()
    payload["ytm"] = 0.05

    status, data = _post_json("/api/price", payload)
    assert status == 200
    _assert_all_finite(data)

    ts = TermSheet.from_dict(payload)
    settle = date(2025, 2, 18)
    expected_price = price_bond(ts, ytm=0.05, settlement_date=settle)
    expected_risk = compute_risk(ts, ytm=0.05, settlement_date=settle)

    assert data["clean_price"] == pytest.approx(expected_price.clean_price, rel=1e-12)
    assert data["dirty_price"] == pytest.approx(expected_price.dirty_price, rel=1e-12)
    assert data["accrued_interest"] == pytest.approx(expected_price.accrued_interest, rel=1e-12)
    assert data["modified_duration"] == pytest.approx(expected_risk.modified_duration, rel=1e-12)
    assert data["convexity"] == pytest.approx(expected_risk.convexity, rel=1e-12)
    assert data["dv01"] == pytest.approx(expected_risk.dv01, rel=1e-12)

    cashflows = data["cashflows"]
    assert len(cashflows) == 8
    assert sum(cf["pv"] for cf in cashflows) == pytest.approx(data["dirty_price"], rel=1e-12)
    assert cashflows[-1]["principal"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    "day_count",
    [
        "30/360 US",
        "30E/360",
        "30E/360 ISDA",
        "ACT/360",
        "ACT/365 Fixed",
        "ACT/ACT ISDA",
        "ACT/ACT ICMA",
    ],
)
def test_post_price_supports_all_seven_daycounts(day_count: str) -> None:
    payload = _sample_bond_payload()
    payload["day_count"] = day_count
    payload["ytm"] = 0.048
    status, data = _post_json("/api/price", payload)
    assert status == 200
    _assert_all_finite(data)
    assert data["dirty_price"] > 0.0


def test_post_yield_clean_and_dirty_round_trip() -> None:
    base = _sample_bond_payload()
    ts = TermSheet.from_dict(base)
    settle = date(2025, 2, 18)
    priced = price_bond(ts, ytm=0.054, settlement_date=settle)

    for price_type, target in (("clean", priced.clean_price), ("dirty", priced.dirty_price)):
        req = dict(base)
        req["target_price"] = target
        req["price_type"] = price_type
        status, data = _post_json("/api/yield", req)
        assert status == 200
        _assert_all_finite(data)
        assert data["ytm"] == pytest.approx(0.054, abs=1e-10)
        assert data["round_trip_error"] < 1e-10


def test_post_elasticity_both_binding_regimes() -> None:
    status_clear, data_clear = _post_json("/api/elasticity", {"q_issue": 50_000_000})
    assert status_clear == 200
    _assert_all_finite(data_clear)
    assert data_clear["optimization"]["binding_regime"] == "clearing_kink"
    assert data_clear["isoelastic"]["elasticity"] < 0.0
    assert 0.0 <= data_clear["isoelastic"]["r_squared"] <= 1.0
    assert len(data_clear["orders"]) == 12
    assert len(data_clear["curve"]) >= 10

    status_int, data_int = _post_json("/api/elasticity", {"q_issue": 99_500_000})
    assert status_int == 200
    _assert_all_finite(data_int)
    assert data_int["optimization"]["binding_regime"] == "interior_e_minus_1"


def test_malformed_and_invalid_inputs_return_400_without_stack_trace() -> None:
    # 1. Malformed JSON syntax
    status, _, body = _invoke_handler("POST", "/api/price", body=b"{bad json")
    assert status == 400
    parsed = json.loads(body.decode("utf-8"))
    assert "error" in parsed
    assert "Traceback" not in body.decode("utf-8")

    # 2. Non-finite JSON constant (NaN / Infinity)
    nan_body = (
        b'{"face_value": 100, "coupon_rate": 0.05, "frequency": "Annual", '
        b'"issue_date": "2024-01-15", "maturity_date": "2029-01-15", '
        b'"day_count": "ACT/ACT ICMA", "ytm": NaN}'
    )
    status_nan, _, body_nan = _invoke_handler("POST", "/api/price", body=nan_body)
    assert status_nan == 400
    assert "error" in json.loads(body_nan.decode("utf-8"))

    # 3. Non-object JSON
    status_arr, data_arr = _post_json("/api/price", [1, 2, 3])
    assert status_arr == 400
    assert "error" in data_arr

    # 4. Missing Content-Length header
    status_len, _, body_len = _invoke_handler(
        "POST", "/api/price", body=None, headers={"Content-Type": "application/json"}
    )
    assert status_len == 400
    assert "error" in json.loads(body_len.decode("utf-8"))

    # 5. Domain ValidationError: Zero frequency with positive coupon
    bad_zero = _sample_bond_payload()
    bad_zero["frequency"] = "Zero"
    bad_zero["ytm"] = 0.05
    status_z, data_z = _post_json("/api/price", bad_zero)
    assert status_z == 400
    assert "Zero-coupon frequency requires coupon_rate == 0" in data_z["error"]

    # 6. Domain ValidationError: settlement before issue date
    bad_settle = _sample_bond_payload()
    bad_settle["settlement_date"] = "2023-01-01"
    bad_settle["ytm"] = 0.05
    status_s, data_s = _post_json("/api/price", bad_settle)
    assert status_s == 400
    assert "settlement_date" in data_s["error"]

    # 7. Missing ytm
    no_ytm = _sample_bond_payload()
    status_ny, data_ny = _post_json("/api/price", no_ytm)
    assert status_ny == 400
    assert "ytm" in data_ny["error"]

    # 8. Invalid yield input: non-positive target_price & invalid price_type
    bad_yield = _sample_bond_payload()
    bad_yield["target_price"] = -10.0
    status_y1, data_y1 = _post_json("/api/yield", bad_yield)
    assert status_y1 == 400
    assert "error" in data_y1

    bad_yield["target_price"] = 100.0
    bad_yield["price_type"] = "mid"
    status_y2, data_y2 = _post_json("/api/yield", bad_yield)
    assert status_y2 == 400
    assert "price_type" in data_y2["error"]

    # 9. Invalid elasticity input: boolean and non-positive q_issue
    status_e1, data_e1 = _post_json("/api/elasticity", {"q_issue": True})
    assert status_e1 == 400
    assert "error" in data_e1

    status_e2, data_e2 = _post_json("/api/elasticity", {"q_issue": -500})
    assert status_e2 == 400
    assert "q_issue" in data_e2["error"]
