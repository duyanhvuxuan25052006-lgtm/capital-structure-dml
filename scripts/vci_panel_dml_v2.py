"""VCI historical-universe panel DML pipeline (research specification v2).

The legacy expanded pipeline is intentionally left unchanged. This module builds
an auditable historical exchange universe, downloads compact VCI financial
components, estimates dynamic panel DML models with firm-clustered inference,
and writes robustness and diagnostic artifacts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import html
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "vci_panel_dml_v2"
REPORTS_DIR = ROOT / "reports"
CACHE_DIR = RAW_DIR / "vci_v2_cache"

LEGACY_RATIOS_FILE = RAW_DIR / "hose_hnx_financial_ratios.csv"
LEGACY_PROFILES_FILE = RAW_DIR / "hose_hnx_company_profiles_all.csv"
LEGACY_RESULTS_FILE = ROOT / "results" / "expanded_hose_hnx" / "dml_hose_hnx_final_report.csv"

SECURITY_MASTER_FILE = RAW_DIR / "vci_v2_historical_security_master.csv"
LISTING_WINDOWS_FILE = RAW_DIR / "vci_v2_listing_windows.csv"
RATIO_FILE = RAW_DIR / "vci_v2_financial_ratios.csv"
BALANCE_FILE = RAW_DIR / "vci_v2_balance_components.csv"
REQUEST_MANIFEST_FILE = RAW_DIR / "vci_v2_request_manifest.csv"
MASTER_FILE = PROCESSED_DIR / "master_panel_vci_historical_hose_hnx.csv"
ANALYSIS_FILE = PROCESSED_DIR / "analysis_panel_vci_dynamic.csv"

QUALITY_FILE = RESULTS_DIR / "data_quality_summary.csv"
COVERAGE_FILE = RESULTS_DIR / "period_coverage.csv"
MAIN_RESULTS_FILE = RESULTS_DIR / "main_models.csv"
ROBUSTNESS_FILE = RESULTS_DIR / "robustness_checks.csv"
NUISANCE_FILE = RESULTS_DIR / "nuisance_oof_metrics.csv"
SENSITIVITY_FILE = RESULTS_DIR / "sensitivity_analysis.csv"
EXCHANGE_TEST_FILE = RESULTS_DIR / "exchange_coefficient_test.csv"
WINSOR_FILE = RESULTS_DIR / "winsorization_thresholds.csv"
REPORT_FILE = REPORTS_DIR / "vci_panel_dml_v2_report.md"
INCLUDED_EXCHANGES = ("HOSE", "HNX")
UNIVERSE_NAME = "hose-hnx"

DEFAULT_START = "2018-Q1"
DEFAULT_END = "2025-Q4"
DOWNLOAD_START = "2017-Q1"
DEFAULT_MIN_QUARTERS = 12
DEFAULT_MIN_COVERAGE = 0.50

BASE_CONTROLS = [
    "current_ratio",
    "quick_ratio",
    "asset_turnover",
    "gross_margin",
    "log_market_cap",
]
LAG_CONTROLS = [f"{col}_l1" for col in BASE_CONTROLS]

FINANCIAL_SECTOR_PATTERNS = [
    "bank",
    "financial services",
    "finance",
    "insurance",
    "securities",
    "real estate investment trust",
    "ngan hang",
    "tai chinh",
    "bao hiem",
    "chung khoan",
    "quan ly quy",
]

VCI_BASE = "https://iq.vietcap.com.vn/api/iq-insight-service"
ENDPOINTS = {
    "details": (f"{VCI_BASE}/v1/company/details", None),
    "events": (f"{VCI_BASE}/v1/events", None),
    "ratio": (f"{VCI_BASE}/v1/company/{{ticker}}/statistics-financial", None),
    "balance": (f"{VCI_BASE}/v1/company/{{ticker}}/financial-statement", None),
}


@dataclass
class FitOutput:
    row: dict[str, Any]
    model: Any
    clean: pd.DataFrame
    nuisance_rows: list[dict[str, Any]]
    winsor_rows: list[dict[str, Any]]


def configure_universe(universe: str) -> None:
    """Select exchange scope and isolate all generated artifacts."""
    global INCLUDED_EXCHANGES, UNIVERSE_NAME
    global RESULTS_DIR, SECURITY_MASTER_FILE, LISTING_WINDOWS_FILE
    global RATIO_FILE, BALANCE_FILE, REQUEST_MANIFEST_FILE
    global MASTER_FILE, ANALYSIS_FILE, QUALITY_FILE, COVERAGE_FILE
    global MAIN_RESULTS_FILE, ROBUSTNESS_FILE, NUISANCE_FILE
    global SENSITIVITY_FILE, EXCHANGE_TEST_FILE, WINSOR_FILE, REPORT_FILE

    UNIVERSE_NAME = universe
    if universe == "hose-hnx":
        INCLUDED_EXCHANGES = ("HOSE", "HNX")
        RESULTS_DIR = ROOT / "results" / "vci_panel_dml_v2"
        SECURITY_MASTER_FILE = RAW_DIR / "vci_v2_historical_security_master.csv"
        LISTING_WINDOWS_FILE = RAW_DIR / "vci_v2_listing_windows.csv"
        RATIO_FILE = RAW_DIR / "vci_v2_financial_ratios.csv"
        BALANCE_FILE = RAW_DIR / "vci_v2_balance_components.csv"
        REQUEST_MANIFEST_FILE = RAW_DIR / "vci_v2_request_manifest.csv"
        MASTER_FILE = PROCESSED_DIR / "master_panel_vci_historical_hose_hnx.csv"
        ANALYSIS_FILE = PROCESSED_DIR / "analysis_panel_vci_dynamic.csv"
        REPORT_FILE = REPORTS_DIR / "vci_panel_dml_v2_report.md"
    elif universe == "three-exchanges":
        INCLUDED_EXCHANGES = ("HOSE", "HNX", "UPCOM")
        RESULTS_DIR = ROOT / "results" / "vci_panel_dml_v2_three_exchanges"
        SECURITY_MASTER_FILE = RAW_DIR / "vci_v2_three_exchanges_historical_security_master.csv"
        LISTING_WINDOWS_FILE = RAW_DIR / "vci_v2_three_exchanges_listing_windows.csv"
        RATIO_FILE = RAW_DIR / "vci_v2_three_exchanges_financial_ratios.csv"
        BALANCE_FILE = RAW_DIR / "vci_v2_three_exchanges_balance_components.csv"
        REQUEST_MANIFEST_FILE = RAW_DIR / "vci_v2_three_exchanges_request_manifest.csv"
        MASTER_FILE = PROCESSED_DIR / "master_panel_vci_historical_three_exchanges.csv"
        ANALYSIS_FILE = PROCESSED_DIR / "analysis_panel_vci_dynamic_three_exchanges.csv"
        REPORT_FILE = REPORTS_DIR / "vci_panel_dml_v2_three_exchanges_report.md"
    else:
        raise ValueError(f"Unsupported universe: {universe}")

    QUALITY_FILE = RESULTS_DIR / "data_quality_summary.csv"
    COVERAGE_FILE = RESULTS_DIR / "period_coverage.csv"
    MAIN_RESULTS_FILE = RESULTS_DIR / "main_models.csv"
    ROBUSTNESS_FILE = RESULTS_DIR / "robustness_checks.csv"
    NUISANCE_FILE = RESULTS_DIR / "nuisance_oof_metrics.csv"
    SENSITIVITY_FILE = RESULTS_DIR / "sensitivity_analysis.csv"
    EXCHANGE_TEST_FILE = RESULTS_DIR / "exchange_coefficient_test.csv"
    WINSOR_FILE = RESULTS_DIR / "winsorization_thresholds.csv"


def ensure_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, RESULTS_DIR, REPORTS_DIR, CACHE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def ascii_fold(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    raw = html.unescape(re.sub(r"<[^>]+>", " ", str(value))).lower()
    folded = unicodedata.normalize("NFKD", raw)
    return " ".join("".join(ch for ch in folded if not unicodedata.combining(ch)).split())


def normalize_exchange(value: object) -> str:
    exchange = str(value or "").upper().strip()
    return {"HSX": "HOSE", "STO": "HOSE", "STX": "HNX"}.get(exchange, exchange)


def period_parts(period: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d{4})-Q([1-4])", str(period))
    if not match:
        raise ValueError(f"Invalid period: {period!r}")
    return int(match.group(1)), int(match.group(2))


def period_index(period: str) -> int:
    year, quarter = period_parts(period)
    return year * 4 + quarter - 1


def quarter_end(period: str) -> pd.Timestamp:
    year, quarter = period_parts(period)
    return pd.Timestamp(year=year, month=quarter * 3, day=1) + pd.offsets.MonthEnd(0)


def date_from_event(event: dict[str, Any]) -> pd.Timestamp | pd.NaT:
    for key in ["issueDate", "displayDate1", "listingDate", "publicDate"]:
        value = event.get(key)
        if value:
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.notna(parsed):
                return parsed.normalize()
    return pd.NaT


def exchange_from_text(value: object) -> str:
    text = ascii_fold(value)
    if re.search(r"\b(hose|hsx)\b|ho chi minh stock exchange|sgdck\s*(tp\s*)?hcm", text):
        return "HOSE"
    if re.search(r"\b(hnx|hastc)\b|ha noi stock exchange|hanoi stock exchange", text):
        return "HNX"
    if re.search(r"\bupcom\b|unlisted public company market", text):
        return "UPCOM"
    return ""


def exchange_from_event(event_code: str, value: object) -> str:
    """Resolve source exchange for SUSP and destination exchange for MOVE/NLIS."""
    text = ascii_fold(value)
    aliases = {"hsx": "HOSE", "hose": "HOSE", "hnx": "HNX", "upcom": "UPCOM"}
    if event_code == "SUSP":
        source_patterns = [
            r"last trading date on\s+(hnx|hose|hsx|upcom)",
            r"delists?.*?(?:from|on)\s+(hnx|hose|hsx|upcom)",
            r"cancels?.*?(?:registration|shares registration).*?\b(?:on\s+)?(hnx|hose|hsx|upcom)",
            r"ngay gdcc tren\s+(hnx|hose|hsx|upcom)",
            r"huy (?:niem yet|dang ky giao dich).*?(?:san\s+)?(hnx|hose|hsx|upcom)",
        ]
        for pattern in source_patterns:
            match = re.search(pattern, text)
            if match:
                return aliases[match.group(1)]
        mentions = re.findall(r"\b(hnx|hose|hsx|upcom)\b", text)
        return aliases[mentions[0]] if mentions else ""

    destination_patterns = [
        r"(?:shift|move).*?\bto\s+(hnx|hose|hsx|upcom)",
        r"(?:lists?|registers?|trading).*?\bon\s+(hnx|hose|hsx|upcom)",
        r"chuyen.*?\bsang\s+(?:san\s+)?(hnx|hose|hsx|upcom)",
        r"(?:niem yet|dang ky giao dich|giao dich).*?(?:san\s+)?(hnx|hose|hsx|upcom)",
    ]
    for pattern in destination_patterns:
        match = re.search(pattern, text)
        if match:
            return aliases[match.group(1)]
    mentions = re.findall(r"\b(hnx|hose|hsx|upcom)\b", text)
    return aliases[mentions[-1]] if mentions else ""


def exclusion_reason(row: pd.Series) -> str:
    if bool(row.get("is_bank", False)) or bool(row.get("bank", False)):
        return "bank_flag"
    text = " ".join(
        [
            ascii_fold(row.get("sector", "")),
            ascii_fold(row.get("organ_name", "")),
            ascii_fold(row.get("en_organ_name", "")),
        ]
    )
    for pattern in FINANCIAL_SECTOR_PATTERNS:
        if pattern in text:
            return f"financial:{pattern}"
    return ""


def vci_headers() -> dict[str, str]:
    try:
        from vnstock.explorer.vci.financial import Finance

        return dict(Finance(symbol="VNM", period="quarter").headers)
    except Exception:
        return {
            "Accept": "application/json, text/plain, */*",
            "Content-Type": "application/json",
            "Origin": "https://trading.vietcap.com.vn",
            "Referer": "https://trading.vietcap.com.vn/",
            "User-Agent": "Mozilla/5.0",
        }


def cache_path(ticker: str, endpoint: str) -> Path:
    return CACHE_DIR / f"{ticker.upper()}_{endpoint}.json"


def request_params(ticker: str, endpoint: str) -> dict[str, Any]:
    if endpoint == "details":
        return {"ticker": ticker}
    if endpoint == "events":
        return {
            "ticker": ticker,
            "fromDate": "20000101",
            "toDate": "20261231",
            "eventCode": "MOVE,NLIS,SUSP",
            "page": 0,
            "size": 100,
        }
    if endpoint == "balance":
        return {"section": "BALANCE_SHEET"}
    return {}


def fetch_endpoint(
    ticker: str,
    endpoint: str,
    headers: dict[str, str],
    refresh: bool,
    timeout: float,
) -> tuple[dict[str, Any] | list[Any] | None, dict[str, Any]]:
    path = cache_path(ticker, endpoint)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    if path.exists() and not refresh:
        raw = path.read_bytes()
        try:
            payload = json.loads(raw.decode("utf-8"))
            return payload, {
                "ticker": ticker,
                "endpoint": endpoint,
                "status": "cache",
                "http_status": 200,
                "retrieved_at": retrieved_at,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "error": "",
            }
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass

    template = ENDPOINTS[endpoint][0]
    url = template.format(ticker=ticker)
    error = ""
    for attempt in range(3):
        try:
            response = requests.get(
                url,
                params=request_params(ticker, endpoint),
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            envelope = response.json()
            raw = json.dumps(envelope, ensure_ascii=False, sort_keys=True).encode("utf-8")
            path.write_bytes(raw)
            return envelope, {
                "ticker": ticker,
                "endpoint": endpoint,
                "status": "downloaded",
                "http_status": response.status_code,
                "retrieved_at": retrieved_at,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001 - persist failures and continue.
            error = repr(exc)
            time.sleep(0.5 * (attempt + 1))
    return None, {
        "ticker": ticker,
        "endpoint": endpoint,
        "status": "error",
        "http_status": np.nan,
        "retrieved_at": retrieved_at,
        "sha256": "",
        "bytes": 0,
        "error": error,
    }


def live_symbol_snapshot() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    try:
        from vnstock import Listing

        live = Listing(source="vci", show_log=False).symbols_by_exchange()
        live.columns = [str(col).lower() for col in live.columns]
        if "productgrpid" in live.columns and "product_grp_id" not in live.columns:
            live = live.rename(columns={"productgrpid": "product_grp_id"})
        live["_snapshot_priority"] = 0
        frames.append(live)
    except Exception as exc:  # noqa: BLE001
        print(f"Live listing snapshot failed: {exc!r}; using local snapshots.", flush=True)

    if LEGACY_PROFILES_FILE.exists():
        legacy = pd.read_csv(LEGACY_PROFILES_FILE)
        legacy = legacy.rename(columns={"symbol": "symbol"})
        legacy["_snapshot_priority"] = 1
        frames.append(legacy)
    if SECURITY_MASTER_FILE.exists():
        previous = pd.read_csv(SECURITY_MASTER_FILE)
        previous = previous.rename(columns={"current_exchange": "exchange"})
        previous["_snapshot_priority"] = 2
        frames.append(previous)
    if not frames:
        raise FileNotFoundError("No live or local symbol snapshot is available.")

    normalized: list[pd.DataFrame] = []
    for frame in frames:
        item = frame.copy()
        if "symbol" not in item.columns:
            continue
        item["symbol"] = item["symbol"].astype(str).str.upper().str.strip()
        item["exchange"] = item.get("exchange", "").map(normalize_exchange)
        item["type"] = item.get("type", "stock").astype(str).str.upper()
        if "product_grp_id" not in item.columns:
            item["product_grp_id"] = ""
        normalized.append(item)

    combined = pd.concat(normalized, ignore_index=True, sort=False)
    combined = combined[
        combined["symbol"].str.fullmatch(r"[A-Z0-9]{3}", na=False)
        & combined["type"].eq("STOCK")
        & combined["exchange"].isin([*INCLUDED_EXCHANGES, "DELISTED"])
    ].copy()
    combined = combined.sort_values(["symbol", "_snapshot_priority"])
    return combined.drop_duplicates("symbol", keep="first").drop(columns="_snapshot_priority")


def payload_data(payload: Any) -> Any:
    return payload.get("data") if isinstance(payload, dict) else None


def parse_profile(ticker: str, listing_row: pd.Series, payload: Any) -> dict[str, Any]:
    data = payload_data(payload) or {}
    return {
        "ticker": ticker,
        "organ_name": data.get("viOrganName") or listing_row.get("organ_name", ""),
        "en_organ_name": data.get("enOrganName") or listing_row.get("en_organ_name", ""),
        "current_exchange": normalize_exchange(listing_row.get("exchange", "")),
        "product_grp_id": listing_row.get("product_grp_id", ""),
        "sector": data.get("sector") or listing_row.get("sector", listing_row.get("industry_name", "")),
        "sector_vi": data.get("sectorVn", ""),
        "icb_code_lv2": data.get("icbCodeLv2") or listing_row.get("icb_code2", ""),
        "icb_code_lv4": data.get("icbCodeLv4", ""),
        "listing_date_profile": data.get("listingDate"),
        "is_currently_listed": bool(
            data.get("listing", listing_row.get("exchange") in INCLUDED_EXCHANGES)
        ),
        "is_bank": bool(data.get("isBank", False)),
        "bank": bool(data.get("bank", False)),
        "company_profile": data.get("enProfile") or data.get("profile") or "",
        "details_available": bool(data),
    }


def event_records(payload: Any) -> list[dict[str, Any]]:
    data = payload_data(payload) or {}
    if isinstance(data, dict):
        content = data.get("content", [])
        return content if isinstance(content, list) else []
    return []


def build_ticker_windows(
    profile: dict[str, Any],
    events: list[dict[str, Any]],
    study_start: str,
    study_end: str,
) -> list[dict[str, Any]]:
    ticker = str(profile["ticker"])
    start_year, start_quarter = period_parts(study_start)
    start_bound = pd.Timestamp(year=start_year, month=(start_quarter - 1) * 3 + 1, day=1)
    end_bound = quarter_end(study_end)
    profile_start = pd.to_datetime(profile.get("listing_date_profile"), errors="coerce")
    if pd.notna(profile_start):
        profile_start = profile_start.normalize()

    event_rows: list[dict[str, Any]] = []
    for event in events:
        title = " ".join([str(event.get("eventTitleEn", "")), str(event.get("eventTitleVi", ""))])
        event_code = str(event.get("eventCode", "")).upper()
        exchange = exchange_from_event(event_code, title)
        event_date = date_from_event(event)
        if exchange and event_code in {"MOVE", "NLIS", "SUSP"} and pd.notna(event_date):
            event_rows.append(
                {"code": event_code, "exchange": exchange, "date": event_date, "title": title.strip()}
            )
    event_rows.sort(key=lambda row: row["date"])

    windows: list[dict[str, Any]] = []
    for exchange in INCLUDED_EXCHANGES:
        starts = [row for row in event_rows if row["exchange"] == exchange and row["code"] in {"MOVE", "NLIS"}]
        ends = [row for row in event_rows if row["exchange"] == exchange and row["code"] == "SUSP"]
        used_ends: set[int] = set()
        for start_event in starts:
            end_event = next(
                (
                    (idx, row)
                    for idx, row in enumerate(ends)
                    if idx not in used_ends and row["date"] >= start_event["date"]
                ),
                None,
            )
            if end_event:
                idx, end_row = end_event
                used_ends.add(idx)
                end_date = end_row["date"]
                end_source = end_row["title"]
            else:
                end_date = end_bound if profile.get("current_exchange") == exchange else pd.NaT
                end_source = "current_listing_snapshot" if pd.notna(end_date) else ""
            if pd.notna(end_date):
                windows.append(
                    {
                        "ticker": ticker,
                        "exchange": exchange,
                        "listing_start": start_event["date"],
                        "listing_end": end_date,
                        "start_source": start_event["title"],
                        "end_source": end_source,
                        "left_censored": False,
                    }
                )

        for idx, end_event in enumerate(ends):
            if idx in used_ends:
                continue
            uses_profile_start = bool(pd.notna(profile_start) and profile_start <= end_event["date"])
            candidate_start = profile_start if uses_profile_start else start_bound
            windows.append(
                {
                    "ticker": ticker,
                    "exchange": exchange,
                    "listing_start": candidate_start,
                    "listing_end": end_event["date"],
                    "start_source": "vci_profile" if uses_profile_start else "study_start_left_censored",
                    "end_source": end_event["title"],
                    "left_censored": candidate_start == start_bound,
                }
            )

    current_exchange = normalize_exchange(profile.get("current_exchange", ""))
    if current_exchange in INCLUDED_EXCHANGES:
        covered = any(
            row["exchange"] == current_exchange and row["listing_end"] >= end_bound for row in windows
        )
        if not covered:
            candidate_start = profile_start if pd.notna(profile_start) else start_bound
            windows.append(
                {
                    "ticker": ticker,
                    "exchange": current_exchange,
                    "listing_start": candidate_start,
                    "listing_end": end_bound,
                    "start_source": "vci_profile" if pd.notna(profile_start) else "study_start_left_censored",
                    "end_source": "current_listing_snapshot",
                    "left_censored": pd.isna(profile_start),
                }
            )

    output: list[dict[str, Any]] = []
    for row in windows:
        start = max(pd.Timestamp(row["listing_start"]), start_bound)
        end = min(pd.Timestamp(row["listing_end"]), end_bound)
        if start <= end:
            item = dict(row)
            item["listing_start"] = start.date().isoformat()
            item["listing_end"] = end.date().isoformat()
            item["window_source"] = "VCI details/events/listing snapshot"
            output.append(item)
    unique = pd.DataFrame(output)
    if unique.empty:
        return []
    unique = unique.sort_values(["exchange", "listing_start", "listing_end"]).drop_duplicates(
        ["ticker", "exchange", "listing_start", "listing_end"]
    )
    return unique.to_dict("records")


def parse_ratio_rows(ticker: str, payload: Any, start: str, end: str) -> list[dict[str, Any]]:
    data = payload_data(payload) or []
    rows: list[dict[str, Any]] = []
    for record in data if isinstance(data, list) else []:
        try:
            period = f"{int(record.get('year'))}-Q{int(record.get('quarter'))}"
            if not (period_index(start) <= period_index(period) <= period_index(end)):
                continue
        except (TypeError, ValueError):
            continue
        ratio_type = str(record.get("ratioType", ""))
        if ratio_type and "TTM" not in ratio_type.upper():
            continue
        rows.append(
            {
                "ticker": ticker,
                "period": period,
                "market_cap": record.get("marketCap"),
                "current_ratio": record.get("currentRatio"),
                "quick_ratio": record.get("quickRatio"),
                "asset_turnover": record.get("assetTurnover"),
                "gross_margin": record.get("grossMargin"),
                "roa": record.get("roa"),
                "debt_to_equity": record.get("debtToEquity"),
                "ebit": record.get("ebit"),
                "ebit_margin": record.get("ebitMargin"),
                "ratio_type": ratio_type,
            }
        )
    return rows


def parse_balance_rows(ticker: str, payload: Any, start: str, end: str) -> list[dict[str, Any]]:
    data = payload_data(payload) or {}
    quarters = data.get("quarters", []) if isinstance(data, dict) else []
    rows: list[dict[str, Any]] = []
    for record in quarters:
        try:
            period = f"{int(record.get('yearReport'))}-Q{int(record.get('lengthReport'))}"
            if not (period_index(start) <= period_index(period) <= period_index(end)):
                continue
        except (TypeError, ValueError):
            continue
        rows.append(
            {
                "ticker": ticker,
                "period": period,
                "public_date": record.get("publicDate"),
                "total_assets": record.get("bsa53"),
                "total_liabilities": record.get("bsa54"),
                "current_liabilities": record.get("bsa55"),
                "short_term_borrowings": record.get("bsa56"),
                "long_term_borrowings": record.get("bsa71"),
                "owners_equity_bs": record.get("bsa78"),
                "total_resource": record.get("bsa96"),
                "current_assets": record.get("bsa1"),
            }
        )
    return rows


def download_sources(
    study_start: str,
    study_end: str,
    workers: int,
    refresh: bool,
    timeout: float,
) -> None:
    ensure_dirs()
    listing = live_symbol_snapshot()
    records = listing.set_index("symbol").to_dict("index")
    tickers = sorted(records)
    headers = vci_headers()
    payloads: dict[str, dict[str, Any]] = {}
    manifest: list[dict[str, Any]] = []

    def worker(ticker: str) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        ticker_payloads: dict[str, Any] = {}
        ticker_logs: list[dict[str, Any]] = []
        for endpoint in ENDPOINTS:
            payload, log = fetch_endpoint(ticker, endpoint, headers, refresh, timeout)
            ticker_payloads[endpoint] = payload
            ticker_logs.append(log)
        return ticker, ticker_payloads, ticker_logs

    print(f"Downloading/caching four VCI endpoints for {len(tickers)} securities...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(worker, ticker): ticker for ticker in tickers}
        for idx, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            ticker, ticker_payloads, ticker_logs = future.result()
            payloads[ticker] = ticker_payloads
            manifest.extend(ticker_logs)
            if idx % 50 == 0 or idx == len(tickers):
                print(f"  completed {idx}/{len(tickers)}", flush=True)

    profiles: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    ratio_rows: list[dict[str, Any]] = []
    balance_rows: list[dict[str, Any]] = []
    for ticker in tickers:
        profile = parse_profile(ticker, pd.Series(records[ticker]), payloads[ticker]["details"])
        profile_series = pd.Series(profile)
        profile["exclude_reason"] = exclusion_reason(profile_series)
        profile["included_nonfinancial"] = profile["exclude_reason"] == ""
        events = event_records(payloads[ticker]["events"])
        ticker_windows = build_ticker_windows(profile, events, study_start, study_end)
        profile["verified_exchange_window"] = bool(ticker_windows)
        profile["verified_hose_hnx_window"] = bool(
            any(row["exchange"] in {"HOSE", "HNX"} for row in ticker_windows)
        )
        profile["historical_window_count"] = len(ticker_windows)
        profiles.append(profile)
        windows.extend(ticker_windows)
        ratio_rows.extend(parse_ratio_rows(ticker, payloads[ticker]["ratio"], DOWNLOAD_START, study_end))
        balance_rows.extend(parse_balance_rows(ticker, payloads[ticker]["balance"], DOWNLOAD_START, study_end))

    security_master = pd.DataFrame(profiles).sort_values("ticker")
    listing_windows = pd.DataFrame(windows).sort_values(["ticker", "listing_start", "exchange"])
    ratios = pd.DataFrame(ratio_rows).drop_duplicates(["ticker", "period"], keep="last")
    balances = pd.DataFrame(balance_rows).drop_duplicates(["ticker", "period"], keep="last")

    security_master.to_csv(SECURITY_MASTER_FILE, index=False, encoding="utf-8-sig")
    listing_windows.to_csv(LISTING_WINDOWS_FILE, index=False, encoding="utf-8-sig")
    ratios.sort_values(["ticker", "period"]).to_csv(RATIO_FILE, index=False, encoding="utf-8-sig")
    balances.sort_values(["ticker", "period"]).to_csv(BALANCE_FILE, index=False, encoding="utf-8-sig")
    pd.DataFrame(manifest).sort_values(["ticker", "endpoint"]).to_csv(
        REQUEST_MANIFEST_FILE, index=False, encoding="utf-8-sig"
    )
    print(
        f"Historical universe: {security_master['verified_exchange_window'].sum()} verified securities, "
        f"{len(listing_windows)} listing windows.",
        flush=True,
    )


def exact_shift(df: pd.DataFrame, column: str, periods: int) -> pd.Series:
    grouped = df.groupby("ticker", sort=False)
    shifted = grouped[column].shift(periods)
    shifted_index = grouped["period_index"].shift(periods)
    expected = periods
    return shifted.where((df["period_index"] - shifted_index).eq(expected))


def build_panel(study_start: str, study_end: str, min_coverage: float) -> pd.DataFrame:
    ensure_dirs()
    required = [SECURITY_MASTER_FILE, LISTING_WINDOWS_FILE, RATIO_FILE, BALANCE_FILE]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing VCI v2 source artifacts: {missing}")

    profiles = pd.read_csv(SECURITY_MASTER_FILE)
    windows = pd.read_csv(LISTING_WINDOWS_FILE)
    ratios = pd.read_csv(RATIO_FILE)
    balances = pd.read_csv(BALANCE_FILE)
    windows["listing_start"] = pd.to_datetime(windows["listing_start"], errors="coerce")
    windows["listing_end"] = pd.to_datetime(windows["listing_end"], errors="coerce")

    panel = ratios.merge(balances, on=["ticker", "period"], how="left")
    panel["quarter_end"] = panel["period"].map(quarter_end)
    panel = panel.merge(windows, on="ticker", how="inner")
    panel = panel[
        panel["quarter_end"].between(panel["listing_start"], panel["listing_end"], inclusive="both")
    ].copy()
    panel = panel.sort_values(["ticker", "period", "listing_start"]).drop_duplicates(
        ["ticker", "period"], keep="last"
    )
    panel = panel.merge(profiles, on="ticker", how="left")
    panel = panel[panel["included_nonfinancial"].astype(str).str.lower().isin(["true", "1"])].copy()
    panel = panel[
        panel["period"].map(lambda value: period_index(study_start) <= period_index(value) <= period_index(study_end))
    ].copy()

    numeric_cols = [
        "market_cap",
        "current_ratio",
        "quick_ratio",
        "asset_turnover",
        "gross_margin",
        "roa",
        "debt_to_equity",
        "ebit",
        "total_assets",
        "total_liabilities",
        "current_liabilities",
        "short_term_borrowings",
        "long_term_borrowings",
        "owners_equity_bs",
        "total_resource",
        "current_assets",
    ]
    for col in numeric_cols:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")

    panel["accounting_identity_error"] = (
        (panel["total_assets"] - panel["total_liabilities"] - panel["owners_equity_bs"]).abs()
        / panel["total_assets"].abs()
    )
    panel["valid_accounting_row"] = (
        panel["total_assets"].gt(0)
        & panel["total_liabilities"].ge(0)
        & panel["short_term_borrowings"].ge(0)
        & panel["long_term_borrowings"].ge(0)
        & panel["accounting_identity_error"].le(0.05)
    )
    panel["liabilities_to_assets"] = panel["total_liabilities"] / panel["total_assets"]
    panel["interest_bearing_debt_to_assets"] = (
        panel["short_term_borrowings"].fillna(0) + panel["long_term_borrowings"].fillna(0)
    ) / panel["total_assets"]
    panel["legacy_debt_to_assets"] = panel["debt_to_equity"] / (1 + panel["debt_to_equity"])
    panel["log_market_cap"] = np.log(panel["market_cap"].where(panel["market_cap"].gt(0)))
    panel["period_index"] = panel["period"].map(period_index)
    panel = panel.sort_values(["ticker", "period_index"]).reset_index(drop=True)

    panel.loc[
        ~panel["valid_accounting_row"],
        ["liabilities_to_assets", "interest_bearing_debt_to_assets"],
    ] = np.nan

    panel["total_assets_l4"] = exact_shift(panel, "total_assets", 4)
    panel["valid_accounting_row_l4"] = exact_shift(panel, "valid_accounting_row", 4).eq(True)  # noqa: E712
    average_assets = (panel["total_assets"] + panel["total_assets_l4"]) / 2
    panel["operating_roa"] = panel["ebit"] / average_assets.where(average_assets.gt(0))
    panel.loc[~panel["valid_accounting_row_l4"].astype(bool), "operating_roa"] = np.nan
    panel["roa_f4"] = exact_shift(panel, "roa", -4)

    for col in ["liabilities_to_assets", "interest_bearing_debt_to_assets", *BASE_CONTROLS]:
        panel[f"{col}_l1"] = exact_shift(panel, col, 1)
    panel["liabilities_to_assets_lead1"] = exact_shift(panel, "liabilities_to_assets", -1)

    all_periods = [
        f"{year}-Q{quarter}"
        for year in range(period_parts(study_start)[0], period_parts(study_end)[0] + 1)
        for quarter in range(1, 5)
        if period_index(study_start) <= period_index(f"{year}-Q{quarter}") <= period_index(study_end)
    ]
    eligible_counts: dict[str, int] = {}
    for period in all_periods:
        date = quarter_end(period)
        active = windows[
            windows["listing_start"].le(date) & windows["listing_end"].ge(date)
        ]["ticker"].unique()
        eligible_counts[period] = int(
            profiles[
                profiles["ticker"].isin(active)
                & profiles["included_nonfinancial"].astype(str).str.lower().isin(["true", "1"])
            ]["ticker"].nunique()
        )

    source_cols = ["roa", "liabilities_to_assets", *BASE_CONTROLS]
    source_complete = panel.dropna(subset=source_cols)
    source_complete_counts = source_complete.groupby("period")["ticker"].nunique()
    primary_cols = ["roa", "liabilities_to_assets_l1", *LAG_CONTROLS]
    complete = panel.dropna(subset=primary_cols)
    complete_counts = complete.groupby("period")["ticker"].nunique()
    coverage = pd.DataFrame({"period": all_periods})
    coverage["eligible_firms"] = coverage["period"].map(eligible_counts).fillna(0).astype(int)
    coverage["source_complete_firms"] = coverage["period"].map(source_complete_counts).fillna(0).astype(int)
    coverage["complete_firms"] = coverage["period"].map(complete_counts).fillna(0).astype(int)
    coverage["source_coverage_share"] = (
        coverage["source_complete_firms"] / coverage["eligible_firms"].replace(0, np.nan)
    )
    coverage["coverage_share"] = coverage["complete_firms"] / coverage["eligible_firms"].replace(0, np.nan)
    coverage["excluded_low_coverage"] = coverage["coverage_share"].lt(min_coverage)
    coverage["exclusion_reason"] = ""
    coverage.loc[
        coverage["period"].eq(study_start) & coverage["excluded_low_coverage"],
        "exclusion_reason",
    ] = "lag_burn_in"
    coverage.loc[
        coverage["excluded_low_coverage"]
        & coverage["exclusion_reason"].eq("")
        & coverage["source_coverage_share"].lt(min_coverage),
        "exclusion_reason",
    ] = "source_outage"
    coverage.loc[
        coverage["excluded_low_coverage"] & coverage["exclusion_reason"].eq(""),
        "exclusion_reason",
    ] = "lag_cascade"
    coverage.to_csv(COVERAGE_FILE, index=False, encoding="utf-8-sig")
    excluded_periods = set(coverage.loc[coverage["excluded_low_coverage"], "period"])
    panel["excluded_low_coverage"] = panel["period"].isin(excluded_periods)

    continuous_tickers: set[str] = set()
    for ticker, ticker_windows in windows.groupby("ticker"):
        covered_all = all(
            (
                ticker_windows["listing_start"].le(quarter_end(period))
                & ticker_windows["listing_end"].ge(quarter_end(period))
            ).any()
            for period in all_periods
        )
        if covered_all:
            continuous_tickers.add(str(ticker))
    panel["continuously_listed"] = panel["ticker"].astype(str).isin(continuous_tickers)
    panel.to_csv(MASTER_FILE, index=False, encoding="utf-8-sig")

    analysis = panel[
        panel["valid_accounting_row"] & ~panel["excluded_low_coverage"]
    ].copy()
    analysis.to_csv(ANALYSIS_FILE, index=False, encoding="utf-8-sig")

    quality_rows = [
        {"metric": "historical_security_master", "value": profiles["ticker"].nunique()},
        {"metric": "verified_exchange_securities", "value": profiles["verified_exchange_window"].sum()},
        {"metric": "verified_hose_hnx_securities", "value": profiles["verified_hose_hnx_window"].sum()},
        {"metric": "listing_windows", "value": len(windows)},
        {"metric": "delisted_or_transferred_windows", "value": (windows["end_source"] != "current_listing_snapshot").sum()},
        {"metric": "master_rows", "value": len(panel)},
        {"metric": "master_firms", "value": panel["ticker"].nunique()},
        {"metric": "analysis_rows", "value": len(analysis)},
        {"metric": "analysis_firms", "value": analysis["ticker"].nunique()},
        {"metric": "accounting_rows_invalid", "value": (~panel["valid_accounting_row"]).sum()},
        {"metric": "accounting_identity_error_gt_5pct", "value": panel["accounting_identity_error"].gt(0.05).sum()},
        {"metric": "low_coverage_periods", "value": ",".join(sorted(excluded_periods))},
        {"metric": "continuously_listed_firms", "value": panel.loc[panel["continuously_listed"], "ticker"].nunique()},
    ]
    pd.DataFrame(quality_rows).to_csv(QUALITY_FILE, index=False, encoding="utf-8-sig")
    print(f"Panel saved: {MASTER_FILE} ({len(panel)} rows, {panel['ticker'].nunique()} firms)", flush=True)
    return analysis


def winsorize_frame(
    frame: pd.DataFrame,
    columns: list[str],
    winsor: tuple[float, float] | None,
    specification: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    output = frame.copy()
    rows: list[dict[str, Any]] = []
    if winsor is None:
        return output, rows
    lower_q, upper_q = winsor
    for col in columns:
        lower = float(output[col].quantile(lower_q))
        upper = float(output[col].quantile(upper_q))
        rows.append(
            {
                "specification": specification,
                "variable": col,
                "lower_quantile": lower_q,
                "upper_quantile": upper_q,
                "lower_value": lower,
                "upper_value": upper,
            }
        )
        output[col] = output[col].clip(lower=lower, upper=upper)
    return output, rows


def oof_metrics(model: Any, specification: str) -> list[dict[str, Any]]:
    from sklearn.metrics import mean_squared_error, r2_score

    rows: list[dict[str, Any]] = []
    targets = {"ml_l": np.asarray(model.data_transform.y), "ml_m": np.asarray(model.data_transform.d).reshape(-1)}
    for learner, target in targets.items():
        prediction = np.asarray(model.predictions[learner])
        if prediction.ndim == 3:
            prediction = prediction[:, :, 0]
        if prediction.ndim == 1:
            prediction = prediction[:, None]
        for repetition in range(prediction.shape[1]):
            pred = prediction[:, repetition]
            valid = np.isfinite(target) & np.isfinite(pred)
            rows.append(
                {
                    "specification": specification,
                    "learner": learner,
                    "repetition": repetition + 1,
                    "n": int(valid.sum()),
                    "oof_r2": float(r2_score(target[valid], pred[valid])),
                    "oof_rmse": float(math.sqrt(mean_squared_error(target[valid], pred[valid]))),
                }
            )
    return rows


def fit_panel_dml(
    panel: pd.DataFrame,
    specification: str,
    y_col: str,
    d_col: str,
    x_cols: list[str],
    *,
    winsor: tuple[float, float] | None = (0.01, 0.99),
    min_quarters: int = DEFAULT_MIN_QUARTERS,
    n_folds: int = 5,
    n_rep: int = 2,
    random_state: int = 2026,
    approach: str = "wg_approx",
    n_estimators: int = 120,
) -> FitOutput:
    import doubleml as dml
    from sklearn.ensemble import RandomForestRegressor

    model_cols = [y_col, d_col, *x_cols]
    clean = panel.dropna(subset=["ticker", "period", *model_cols]).copy()
    for col in model_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna(subset=model_cols)
    counts = clean.groupby("ticker").size()
    clean = clean[clean["ticker"].isin(counts[counts >= min_quarters].index)].copy()
    if clean["ticker"].nunique() < max(n_folds * 2, 20):
        raise ValueError(f"{specification}: too few firms ({clean['ticker'].nunique()})")
    clean, winsor_rows = winsorize_frame(clean, model_cols, winsor, specification)
    clean = clean.sort_values(["ticker", "period_index"]).reset_index(drop=True)

    time_dummies = pd.get_dummies(clean["period"], prefix="quarter", drop_first=True, dtype=float)
    for col in time_dummies.columns:
        clean[col] = time_dummies[col].to_numpy(dtype=float)
    panel_x = x_cols + list(time_dummies.columns)
    for col in [y_col, d_col, *panel_x]:
        clean[col] = clean[col].astype(float)

    dml_data = dml.DoubleMLPanelData(
        clean[["ticker", "period_index", y_col, d_col, *panel_x]],
        y_col=y_col,
        d_cols=d_col,
        t_col="period_index",
        id_col="ticker",
        x_cols=panel_x,
        static_panel=True,
    )
    learner = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=7,
        min_samples_leaf=6,
        max_features=0.8,
        random_state=random_state,
        n_jobs=-1,
    )
    np.random.seed(random_state)
    model = dml.DoubleMLPLPR(
        dml_data,
        ml_l=learner,
        ml_m=learner,
        n_folds=n_folds,
        n_rep=n_rep,
        approach=approach,
    )
    model.fit(store_predictions=True)
    ci = model.confint().iloc[0]
    row = {
        "specification": specification,
        "outcome": y_col,
        "treatment": d_col,
        "controls": ",".join(x_cols),
        "approach": approach,
        "coef": float(model.coef[0]),
        "se_cluster_firm": float(model.se[0]),
        "p_value": float(model.pval[0]),
        "ci_lower": float(ci.iloc[0]),
        "ci_upper": float(ci.iloc[1]),
        "n_input": len(clean),
        "n_transformed": int(model.data_transform.n_obs),
        "firms": clean["ticker"].nunique(),
        "periods": clean["period"].nunique(),
        "min_quarters": min_quarters,
        "winsor": "none" if winsor is None else f"{winsor[0]:.3f}-{winsor[1]:.3f}",
        "n_folds": n_folds,
        "n_rep": n_rep,
        "cluster": "ticker (automatic via DoubleMLPanelData)",
    }
    return FitOutput(row, model, clean, oof_metrics(model, specification), winsor_rows)


def run_sensitivity(main_fit: FitOutput, random_state: int, n_folds: int, n_rep: int) -> pd.DataFrame:
    import doubleml as dml
    from sklearn.ensemble import RandomForestRegressor

    learner = RandomForestRegressor(
        n_estimators=120,
        max_depth=7,
        min_samples_leaf=6,
        max_features=0.8,
        random_state=random_state,
        n_jobs=-1,
    )
    np.random.seed(random_state)
    model = dml.DoubleMLPLR(
        main_fit.model.data_transform,
        ml_l=learner,
        ml_m=learner,
        n_folds=n_folds,
        n_rep=n_rep,
    )
    model.fit(store_predictions=True)
    rows: list[dict[str, Any]] = []
    for strength in [0.01, 0.03, 0.05, 0.10]:
        model.sensitivity_analysis(cf_y=strength, cf_d=strength, rho=1.0, level=0.95, null_hypothesis=0.0)
        params = model.sensitivity_params
        theta = params.get("theta", {})
        se = params.get("se", {})
        ci = params.get("ci", {})
        rows.append(
            {
                "cf_y": strength,
                "cf_d": strength,
                "rho": 1.0,
                "reference_coef": float(model.coef[0]),
                "theta_lower": float(np.asarray(theta.get("lower", np.nan)).reshape(-1)[0]),
                "theta_upper": float(np.asarray(theta.get("upper", np.nan)).reshape(-1)[0]),
                "se_lower": float(np.asarray(se.get("lower", np.nan)).reshape(-1)[0]),
                "se_upper": float(np.asarray(se.get("upper", np.nan)).reshape(-1)[0]),
                "ci_lower": float(np.asarray(ci.get("lower", np.nan)).reshape(-1)[0]),
                "ci_upper": float(np.asarray(ci.get("upper", np.nan)).reshape(-1)[0]),
                "note": "Sensitivity companion fitted on the DoubleMLPLPR within-group transformed panel.",
            }
        )
    return pd.DataFrame(rows)


def legacy_group_splits(groups: Iterable[object], n_folds: int, n_rep: int, seed: int):
    groups = np.asarray(list(groups))
    unique = np.asarray(pd.unique(groups))
    indices = np.arange(len(groups))
    row_splits = []
    cluster_splits = []
    for rep in range(n_rep):
        rng = np.random.default_rng(seed + rep)
        shuffled = unique.copy()
        rng.shuffle(shuffled)
        rep_row_splits = []
        rep_cluster_splits = []
        for fold_groups in np.array_split(shuffled, n_folds):
            test = indices[np.isin(groups, fold_groups)]
            train = indices[~np.isin(groups, fold_groups)]
            train_groups = unique[~np.isin(unique, fold_groups)]
            rep_row_splits.append((train, test))
            rep_cluster_splits.append(([train_groups], [fold_groups]))
        row_splits.append(rep_row_splits)
        cluster_splits.append(rep_cluster_splits)
    return row_splits, cluster_splits


def fit_legacy_clustered(panel: pd.DataFrame, random_state: int, n_folds: int, n_rep: int) -> dict[str, Any]:
    import doubleml as dml
    from sklearn.ensemble import RandomForestRegressor

    cols = ["roa", "legacy_debt_to_assets", *BASE_CONTROLS]
    clean = panel.dropna(subset=["ticker", "period", *cols]).copy()
    counts = clean.groupby("ticker").size()
    clean = clean[clean["ticker"].isin(counts[counts >= DEFAULT_MIN_QUARTERS].index)].copy()
    clean, _ = winsorize_frame(clean, cols, (0.01, 0.99), "legacy_contemporaneous_clustered")
    demeaned = clean[cols] - clean.groupby("ticker")[cols].transform("mean")
    time_dummies = pd.get_dummies(clean["period"], drop_first=True, dtype=float)
    x = np.hstack([demeaned[BASE_CONTROLS].to_numpy(float), time_dummies.to_numpy(float)])
    y = demeaned["roa"].to_numpy(float)
    d = demeaned["legacy_debt_to_assets"].to_numpy(float)
    groups = clean["ticker"].astype("category").cat.codes.to_numpy()
    data = dml.DoubleMLData.from_arrays(x=x, y=y, d=d, cluster_vars=groups)
    splits, cluster_splits = legacy_group_splits(groups, n_folds, n_rep, random_state)
    learner = RandomForestRegressor(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )
    model = dml.DoubleMLPLR(
        data,
        ml_l=learner,
        ml_m=learner,
        n_folds=n_folds,
        n_rep=n_rep,
        draw_sample_splitting=False,
    )
    model.set_sample_splitting(splits, cluster_splits)
    model.fit()
    ci = model.confint().iloc[0]
    return {
        "specification": "legacy_contemporaneous_dml_clustered",
        "outcome": "roa",
        "treatment": "legacy_debt_to_assets",
        "controls": ",".join(BASE_CONTROLS),
        "approach": "legacy entity demeaning + time dummies",
        "coef": float(model.coef[0]),
        "se_cluster_firm": float(model.se[0]),
        "p_value": float(model.pval[0]),
        "ci_lower": float(ci.iloc[0]),
        "ci_upper": float(ci.iloc[1]),
        "n_input": len(clean),
        "n_transformed": len(clean),
        "firms": clean["ticker"].nunique(),
        "periods": clean["period"].nunique(),
        "min_quarters": DEFAULT_MIN_QUARTERS,
        "winsor": "0.010-0.990",
        "n_folds": n_folds,
        "n_rep": n_rep,
        "cluster": "ticker",
    }


def run_models(
    min_quarters: int,
    n_folds: int,
    n_rep: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not ANALYSIS_FILE.exists():
        raise FileNotFoundError(f"Missing analysis panel: {ANALYSIS_FILE}")
    panel = pd.read_csv(ANALYSIS_FILE)
    panel["period_index"] = panel["period"].map(period_index)
    main_rows: list[dict[str, Any]] = []
    robustness_rows: list[dict[str, Any]] = []
    nuisance_rows: list[dict[str, Any]] = []
    winsor_rows: list[dict[str, Any]] = []

    print("Running primary dynamic panel DML...", flush=True)
    primary = fit_panel_dml(
        panel,
        "primary_lagged_liabilities_roa",
        "roa",
        "liabilities_to_assets_l1",
        LAG_CONTROLS,
        min_quarters=min_quarters,
        n_folds=n_folds,
        n_rep=n_rep,
        random_state=random_state,
    )
    main_rows.append(primary.row)
    nuisance_rows.extend(primary.nuisance_rows)
    winsor_rows.extend(primary.winsor_rows)

    alternatives = [
        (
            "interest_bearing_debt_lagged_roa",
            "roa",
            "interest_bearing_debt_to_assets_l1",
            LAG_CONTROLS,
        ),
        (
            "liabilities_lagged_operating_roa",
            "operating_roa",
            "liabilities_to_assets_l1",
            LAG_CONTROLS,
        ),
        (
            "interest_bearing_debt_lagged_operating_roa",
            "operating_roa",
            "interest_bearing_debt_to_assets_l1",
            LAG_CONTROLS,
        ),
        (
            "liabilities_current_roa_next_year",
            "roa_f4",
            "liabilities_to_assets",
            BASE_CONTROLS,
        ),
    ]
    for name, y_col, d_col, x_cols in alternatives:
        print(f"Running {name}...", flush=True)
        fit = fit_panel_dml(
            panel,
            name,
            y_col,
            d_col,
            x_cols,
            min_quarters=min_quarters,
            n_folds=n_folds,
            n_rep=n_rep,
            random_state=random_state,
        )
        main_rows.append(fit.row)
        nuisance_rows.extend(fit.nuisance_rows)
        winsor_rows.extend(fit.winsor_rows)

    main_rows.append(fit_legacy_clustered(panel, random_state, n_folds, n_rep))

    placebo = fit_panel_dml(
        panel,
        "placebo_future_leverage_on_current_roa",
        "roa",
        "liabilities_to_assets_lead1",
        LAG_CONTROLS,
        min_quarters=min_quarters,
        n_folds=n_folds,
        n_rep=n_rep,
        random_state=random_state,
    )
    robustness_rows.append(placebo.row)
    nuisance_rows.extend(placebo.nuisance_rows)
    winsor_rows.extend(placebo.winsor_rows)

    if "UPCOM" in INCLUDED_EXCHANGES:
        harmonized_hose_hnx = panel[panel["exchange"].isin(["HOSE", "HNX"])].copy()
        fit = fit_panel_dml(
            harmonized_hose_hnx,
            "harmonized_hose_hnx_from_three_exchange_universe",
            "roa",
            "liabilities_to_assets_l1",
            LAG_CONTROLS,
            min_quarters=min_quarters,
            n_folds=n_folds,
            n_rep=n_rep,
            random_state=random_state,
            n_estimators=120,
        )
        fit.row["sample_note"] = (
            "HOSE/HNX observations selected from the same three-exchange historical master"
        )
        robustness_rows.append(fit.row)

    exchange_rows: list[dict[str, Any]] = []
    exchange_count_by_firm = panel.groupby("ticker")["exchange"].nunique()
    exclusive_exchange_firms = set(exchange_count_by_firm[exchange_count_by_firm.eq(1)].index)
    for exchange in INCLUDED_EXCHANGES:
        subset = panel[
            panel["exchange"].eq(exchange) & panel["ticker"].isin(exclusive_exchange_firms)
        ].copy()
        fit = fit_panel_dml(
            subset,
            f"exchange_{exchange}",
            "roa",
            "liabilities_to_assets_l1",
            LAG_CONTROLS,
            min_quarters=min_quarters,
            n_folds=n_folds,
            n_rep=n_rep,
            random_state=random_state,
            n_estimators=100,
        )
        fit.row["sample_note"] = "Firms observed on exactly one exchange during the study window"
        robustness_rows.append(fit.row)
        exchange_rows.append(fit.row)

    from scipy.stats import norm

    exchange_test_rows: list[dict[str, Any]] = []
    for idx, left in enumerate(exchange_rows):
        for right in exchange_rows[idx + 1 :]:
            diff = left["coef"] - right["coef"]
            diff_se = math.sqrt(
                left["se_cluster_firm"] ** 2 + right["se_cluster_firm"] ** 2
            )
            z_stat = diff / diff_se
            left_exchange = left["specification"].removeprefix("exchange_")
            right_exchange = right["specification"].removeprefix("exchange_")
            exchange_test_rows.append(
                {
                    "comparison": f"{left_exchange}-{right_exchange}",
                    "exchange_a": left_exchange,
                    "coef_a": left["coef"],
                    "se_a": left["se_cluster_firm"],
                    "exchange_b": right_exchange,
                    "coef_b": right["coef"],
                    "se_b": right["se_cluster_firm"],
                    "difference_a_minus_b": diff,
                    "difference_se": diff_se,
                    "z_stat": z_stat,
                    "p_value_two_sided": 2 * norm.sf(abs(z_stat)),
                    "assumption": (
                        "Disjoint firm clusters; transfer firms excluded from exchange comparison"
                    ),
                }
            )
    exchange_test = pd.DataFrame(exchange_test_rows)
    exchange_test.to_csv(EXCHANGE_TEST_FILE, index=False, encoding="utf-8-sig")

    covid = panel[~panel["period"].str[:4].astype(int).isin([2020, 2021])].copy()
    continuous = panel[panel["continuously_listed"].astype(str).str.lower().isin(["true", "1"])].copy()
    subset_specs = [("exclude_covid_2020_2021", covid), ("continuously_listed", continuous)]
    for name, subset in subset_specs:
        fit = fit_panel_dml(
            subset,
            name,
            "roa",
            "liabilities_to_assets_l1",
            LAG_CONTROLS,
            min_quarters=min_quarters,
            n_folds=n_folds,
            n_rep=n_rep,
            random_state=random_state,
            n_estimators=100,
        )
        robustness_rows.append(fit.row)

    for threshold in [16, 20]:
        fit = fit_panel_dml(
            panel,
            f"minimum_{threshold}_quarters",
            "roa",
            "liabilities_to_assets_l1",
            LAG_CONTROLS,
            min_quarters=threshold,
            n_folds=n_folds,
            n_rep=n_rep,
            random_state=random_state,
            n_estimators=100,
        )
        robustness_rows.append(fit.row)

    winsor_specs: list[tuple[str, tuple[float, float] | None]] = [
        ("winsor_none", None),
        ("winsor_0_5_99_5", (0.005, 0.995)),
        ("winsor_2_5_97_5", (0.025, 0.975)),
        ("winsor_5_95", (0.05, 0.95)),
    ]
    for name, winsor in winsor_specs:
        fit = fit_panel_dml(
            panel,
            name,
            "roa",
            "liabilities_to_assets_l1",
            LAG_CONTROLS,
            winsor=winsor,
            min_quarters=min_quarters,
            n_folds=n_folds,
            n_rep=n_rep,
            random_state=random_state,
            n_estimators=100,
        )
        robustness_rows.append(fit.row)
        winsor_rows.extend(fit.winsor_rows)

    post_2022 = panel[panel["period_index"].ge(period_index("2022-Q1"))].copy()
    fd = fit_panel_dml(
        post_2022,
        "panel_first_difference_exact_2022_2025",
        "roa",
        "liabilities_to_assets_l1",
        LAG_CONTROLS,
        min_quarters=8,
        n_folds=n_folds,
        n_rep=n_rep,
        random_state=random_state,
        approach="fd_exact",
        n_estimators=100,
    )
    robustness_rows.append(fd.row)

    industry_counts = panel.dropna(subset=["sector"]).groupby("sector")["ticker"].nunique().sort_values(ascending=False)
    for sector, firms in industry_counts.items():
        if firms < 35:
            continue
        subset = panel[panel["sector"].eq(sector)].copy()
        safe_sector = re.sub(r"[^a-z0-9]+", "_", ascii_fold(sector)).strip("_")
        try:
            fit = fit_panel_dml(
                subset,
                f"industry_{safe_sector}",
                "roa",
                "liabilities_to_assets_l1",
                LAG_CONTROLS,
                min_quarters=min_quarters,
                n_folds=min(5, n_folds),
                n_rep=n_rep,
                random_state=random_state,
                n_estimators=80,
            )
            fit.row["sector_label"] = sector
            robustness_rows.append(fit.row)
        except ValueError as exc:
            print(f"Skipping sector {sector}: {exc}", flush=True)

    sensitivity = run_sensitivity(primary, random_state, n_folds, n_rep)
    sensitivity.to_csv(SENSITIVITY_FILE, index=False, encoding="utf-8-sig")

    main = pd.DataFrame(main_rows)
    robustness = pd.DataFrame(robustness_rows)
    main.to_csv(MAIN_RESULTS_FILE, index=False, encoding="utf-8-sig")
    robustness.to_csv(ROBUSTNESS_FILE, index=False, encoding="utf-8-sig")
    pd.DataFrame(nuisance_rows).to_csv(NUISANCE_FILE, index=False, encoding="utf-8-sig")
    pd.DataFrame(winsor_rows).to_csv(WINSOR_FILE, index=False, encoding="utf-8-sig")
    return main, robustness


def fmt(value: object, digits: int = 4) -> str:
    try:
        number = float(value)
        return "NA" if not np.isfinite(number) else f"{number:.{digits}f}"
    except (TypeError, ValueError):
        return "NA"


def markdown_table(df: pd.DataFrame, columns: list[str], labels: list[str]) -> str:
    lines = ["| " + " | ".join(labels) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, (float, np.floating)):
                values.append(fmt(value, 5))
            else:
                values.append(str(value).replace("|", "/"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report() -> None:
    required = [MAIN_RESULTS_FILE, ROBUSTNESS_FILE, QUALITY_FILE, COVERAGE_FILE, NUISANCE_FILE, SENSITIVITY_FILE]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot write report; missing artifacts: {missing}")
    main = pd.read_csv(MAIN_RESULTS_FILE)
    robustness = pd.read_csv(ROBUSTNESS_FILE)
    quality = pd.read_csv(QUALITY_FILE).set_index("metric")["value"]
    coverage = pd.read_csv(COVERAGE_FILE)
    nuisance = pd.read_csv(NUISANCE_FILE)
    sensitivity = pd.read_csv(SENSITIVITY_FILE)
    exchange_test = pd.read_csv(EXCHANGE_TEST_FILE)
    security = pd.read_csv(SECURITY_MASTER_FILE)
    windows = pd.read_csv(LISTING_WINDOWS_FILE)

    primary = main[main["specification"].eq("primary_lagged_liabilities_roa")].iloc[0]
    placebo = robustness[robustness["specification"].eq("placebo_future_leverage_on_current_roa")].iloc[0]
    old_text = "Không tìm thấy artifact kết quả cũ."
    if LEGACY_RESULTS_FILE.exists():
        old = pd.read_csv(LEGACY_RESULTS_FILE)
        rf = old[old["Model"].str.contains("RandomForest", na=False)].iloc[0]
        old_text = (
            f"Mô hình cũ cùng kỳ: theta = {float(rf['Coef']):.5f}, SE i.i.d. = {float(rf['SE']):.5f}, "
            f"N = {int(rf['N'])}, firms = {int(rf['Firms'])}."
        )

    main_table = markdown_table(
        main,
        ["specification", "coef", "se_cluster_firm", "p_value", "ci_lower", "ci_upper", "n_input", "firms"],
        ["Đặc tả", "Theta", "Cluster SE", "p", "CI thấp", "CI cao", "N", "DN"],
    )
    robust_core = robustness[
        ~robustness["specification"].str.startswith("industry_", na=False)
    ]
    robust_table = markdown_table(
        robust_core,
        ["specification", "coef", "se_cluster_firm", "p_value", "n_input", "firms"],
        ["Kiểm định", "Theta", "Cluster SE", "p", "N", "DN"],
    )
    industry = robustness[robustness["specification"].str.startswith("industry_", na=False)]
    industry_table = (
        markdown_table(
            industry,
            ["sector_label", "coef", "se_cluster_firm", "p_value", "firms"],
            ["Ngành", "Theta", "Cluster SE", "p", "DN"],
        )
        if not industry.empty
        else "Không ngành nào đạt ngưỡng tối thiểu 35 doanh nghiệp."
    )
    nuisance_summary = (
        nuisance[nuisance["specification"].eq("primary_lagged_liabilities_roa")]
        .groupby("learner")["oof_r2"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    nuisance_table = markdown_table(
        nuisance_summary, ["learner", "mean", "min", "max"], ["Nuisance", "R2 TB", "R2 min", "R2 max"]
    )
    sensitivity_table = markdown_table(
        sensitivity,
        ["cf_y", "cf_d", "theta_lower", "theta_upper", "ci_lower", "ci_upper"],
        ["cf_y", "cf_d", "Theta thấp", "Theta cao", "CI thấp", "CI cao"],
    )
    excluded = coverage[coverage["excluded_low_coverage"]]
    excluded_text = ", ".join(
        f"{row.period} ({row.coverage_share:.1%})" for row in excluded.itertuples()
    ) or "không có"
    delisted_windows = int((windows["end_source"] != "current_listing_snapshot").sum())
    unknown_delisted = int(
        (
            security["current_exchange"].eq("DELISTED")
            & ~security["verified_hose_hnx_window"].astype(str).str.lower().isin(["true", "1"])
        ).sum()
    )
    if "comparison" in exchange_test.columns:
        hose_hnx_rows = exchange_test[exchange_test["comparison"].eq("HOSE-HNX")]
        ex = hose_hnx_rows.iloc[0] if not hose_hnx_rows.empty else exchange_test.iloc[0]
        exchange_difference = ex["difference_a_minus_b"]
    else:
        ex = exchange_test.iloc[0]
        exchange_difference = ex["difference_hose_minus_hnx"]
    legacy_clustered = main[main["specification"].eq("legacy_contemporaneous_dml_clustered")].iloc[0]
    interest_debt = main[main["specification"].eq("interest_bearing_debt_lagged_roa")].iloc[0]
    liabilities_operating = main[main["specification"].eq("liabilities_lagged_operating_roa")].iloc[0]
    interest_operating = main[
        main["specification"].eq("interest_bearing_debt_lagged_operating_roa")
    ].iloc[0]
    next_year = main[main["specification"].eq("liabilities_current_roa_next_year")].iloc[0]
    fd_post_2022 = robustness[
        robustness["specification"].eq("panel_first_difference_exact_2022_2025")
    ].iloc[0]

    report = f"""# Báo cáo VCI HOSE-HNX Panel DML v2

Ngày tạo: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## 1. Mục tiêu và thay đổi so với phiên bản cũ

Phiên bản này giữ kết quả VCI cũ làm mốc đối chiếu nhưng thay đổi mô hình chính từ quan hệ cùng kỳ sang mô hình động: `leverage_(t-1) -> ROA_t`, dùng controls trễ, historical listing universe và `DoubleMLPLPR` dành cho panel. Sai số chuẩn được cluster theo doanh nghiệp tự động qua `DoubleMLPanelData(static_panel=True)`.

{old_text}

Kết quả chính mới: **theta = {fmt(primary['coef'], 5)}**, cluster SE = **{fmt(primary['se_cluster_firm'], 5)}**, p = **{fmt(primary['p_value'], 5)}**, CI 95% = **[{fmt(primary['ci_lower'], 5)}, {fmt(primary['ci_upper'], 5)}]**. Đây là hệ số của biến tổng nợ phải trả/tổng tài sản trễ một quý trong đặc tả within-group panel DML. Tăng leverage 10 điểm phần trăm tương ứng với ROA thấp hơn khoảng **{fmt(primary['coef'] * 10, 3)} điểm phần trăm**, giữ các điều kiện của mô hình không đổi.

## 2. Historical listing universe

- Security master VCI: **{quality.get('historical_security_master', 'NA')}** mã cổ phiếu hiện tại hoặc đã hủy niêm yết.
- Có cửa sổ HOSE/HNX kiểm chứng được: **{quality.get('verified_hose_hnx_securities', 'NA')}** mã, **{quality.get('listing_windows', 'NA')}** cửa sổ.
- Cửa sổ kết thúc bởi sự kiện chuyển/hủy niêm yết: **{delisted_windows}**.
- Mã `DELISTED` chưa xác định được cửa sổ HOSE/HNX từ event feed: **{unknown_delisted}**; các mã này được lưu trong security master nhưng không tự động đưa vào mẫu chính.
- Nguồn cửa sổ: VCI `details`, `MOVE`, `NLIS`, `SUSP` và snapshot listing. Một mã chuyển HNX sang HOSE có nhiều cửa sổ; mỗi quý chỉ được gắn với sàn mà mã đang giao dịch tại cuối quý.
- Quý trước ngày niêm yết và sau ngày giao dịch cuối cùng trên HOSE/HNX bị loại. Cách này giảm survivorship bias và loại pre-IPO observations.

## 3. Thu thập và kiểm định dữ liệu

Mỗi mã được tải bốn endpoint: company details, listing events, TTM financial ratios và balance sheet. Cache JSON có thể chạy tiếp; manifest lưu HTTP status, thời điểm tải và SHA-256. Aggregate source artifacts được lưu tại `data/raw/vci_v2_*.csv`.

Các dòng BCTC phải thỏa: tài sản dương; nợ, vay ngắn hạn và vay dài hạn không âm; sai lệch `Assets - Liabilities - Equity` không quá 5% tài sản. Có **{quality.get('accounting_rows_invalid', 'NA')}** dòng không đạt và bị loại trước winsorization.

Coverage dùng số doanh nghiệp đủ biến chia cho số doanh nghiệp phi tài chính thực sự đủ điều kiện niêm yết trong từng quý. Quý bị loại dưới ngưỡng 50%: **{excluded_text}**. `2018-Q1` là burn-in bắt buộc để tạo biến trễ; `2021-Q2` là thiếu dữ liệu nguồn; `2021-Q3` bị lan truyền thiếu do treatment và controls lấy trễ từ quý trước. Các quý này bị loại theo quy tắc định trước cho toàn mẫu, không chọn theo dấu hay p-value của kết quả.

## 4. Định nghĩa biến

- Kết quả chính: `roa_t` do VCI công bố theo TTM.
- Treatment chính: `liabilities_to_assets_(t-1) = total liabilities / total assets` trễ một quý.
- Treatment thay thế: `(short-term borrowings + long-term borrowings) / total assets` trễ một quý.
- Operating ROA: `VCI TTM EBIT / average(total assets_t, total assets_(t-4))`.
- ROA năm tiếp theo: `ROA_(t+4)`, với leverage và controls tại t.
- Controls: current ratio, quick ratio, asset turnover, gross margin và log market cap, đều trễ một quý trong mô hình chính.
- Primary winsorization: 1%-99%; dòng sai kế toán bị loại trước, không dùng winsor để che lỗi dữ liệu.

## 5. Phương pháp ước lượng

Mô hình chính dùng `DoubleMLPLPR` với `approach='wg_approx'`, tức biến đổi within-group xấp xỉ để xử lý dị biệt bất biến theo doanh nghiệp. Lựa chọn này tránh coi hai quý nằm hai phía của khoảng trống 2021-Q2/Q3 là hai thời điểm liền nhau. Random Forest học hai nuisance functions, 5 folds theo cụm doanh nghiệp và 2 lần repeated cross-fitting. `DoubleMLPanelData(static_panel=True)` đặt `ticker` vừa là đơn vị panel, vừa là cluster cho suy luận; toàn bộ quan sát của một doanh nghiệp nằm cùng phía train/test trong từng fold.

Hệ số vì vậy phản ánh quan hệ **within-firm đã được centered** giữa leverage trễ và ROA, sau khi partial-out controls trễ và quarter effects. DML không tự loại bỏ confounding không quan sát thay đổi theo thời gian; báo cáo không diễn giải theta như nhân quả vô điều kiện.

## 6. Kết quả chính và biến thay thế

{main_table}

Mô hình `legacy_contemporaneous_dml_clustered` giữ logic phiên bản cũ nhưng sửa cluster SE, giúp tách ảnh hưởng của việc sửa inference khỏi ảnh hưởng của lag và panel-specific DML.

Benchmark cùng kỳ sau khi sửa cluster cho theta = **{fmt(legacy_clustered['coef'], 5)}**, SE = **{fmt(legacy_clustered['se_cluster_firm'], 5)}**. Treatment gần cấu trúc vốn hơn là interest-bearing debt cho theta = **{fmt(interest_debt['coef'], 5)}**; tăng 10 điểm phần trăm nợ vay/tài sản tương ứng ROA thấp hơn khoảng **{fmt(interest_debt['coef'] * 10, 3)} điểm phần trăm**. Tuy nhiên, hai outcome operating ROA có p lần lượt là {fmt(liabilities_operating['p_value'], 4)} và {fmt(interest_operating['p_value'], 4)}, còn ROA năm tiếp theo có p = {fmt(next_year['p_value'], 4)}; các biến outcome thay thế này chưa xác nhận một hiệu ứng vận hành hoặc dài hạn rõ ràng.

## 7. Robustness và placebo

{robust_table}

Placebo dùng leverage tương lai để giải thích ROA hiện tại: theta = **{fmt(placebo['coef'], 5)}**, p = **{fmt(placebo['p_value'], 5)}**. Placebo không vượt qua kiểm định: độ lớn còn âm mạnh hơn hệ số chính và có ý nghĩa thống kê rất cao. Kết quả này phù hợp với reverse causality, anticipation hoặc động lực chuỗi thời gian chưa được kiểm soát hết. Vì vậy, bằng chứng hiện tại chỉ nên gọi là **mối liên hệ có điều kiện**, chưa đủ để khẳng định tác động nhân quả.

Robustness theo ngưỡng winsor, loại COVID, continuously listed và tối thiểu 16/20 quý đều giữ dấu âm. Ngược lại, first-difference exact chỉ trên 2022-2025 cho theta = **{fmt(fd_post_2022['coef'], 5)}**, p = **{fmt(fd_post_2022['p_value'], 5)}**, cho thấy kết quả không bền với mọi phép biến đổi và cửa sổ thời gian.

Kiểm định khác biệt hai sàn: `theta_HOSE - theta_HNX = {fmt(exchange_difference, 5)}`, z = {fmt(ex['z_stat'], 3)}, p = {fmt(ex['p_value_two_sided'], 5)}. Riêng phép so sánh này loại các doanh nghiệp từng chuyển sàn trong giai đoạn nghiên cứu, nhờ đó hai tập firm clusters HOSE/HNX rời nhau; các doanh nghiệp chuyển sàn vẫn được giữ trong mô hình chính.

## 8. Kết quả theo ngành

{industry_table}

Phân tích ngành là heterogeneity analysis. Không kết luận hai ngành khác nhau chỉ vì một p-value nhỏ và một p-value lớn; cần kiểm định chênh lệch trực tiếp nếu dùng làm kết luận trọng tâm.

## 9. Nuisance OOF R2

{nuisance_table}

Bảng trên chỉ tóm tắt mô hình chính. OOF R2 trung bình khoảng {fmt(nuisance_summary.loc[nuisance_summary['learner'].eq('ml_l'), 'mean'].iloc[0], 3)} cho outcome nuisance và {fmt(nuisance_summary.loc[nuisance_summary['learner'].eq('ml_m'), 'mean'].iloc[0], 3)} cho treatment nuisance. OOF R2 đo khả năng dự báo ngoài fold; mức dương cho thấy learner có tín hiệu dự báo, nhưng không tự chứng minh điều kiện nhận dạng nhân quả.

## 10. Sensitivity analysis

Vì `DoubleMLPLPR` hiện chưa triển khai sensitivity API trực tiếp, companion `DoubleMLPLR` được fit trên chính panel đã biến đổi within-group bởi PLPR, giữ cluster theo ticker. `cf_y` và `cf_d` lần lượt giả định tỷ lệ residual variation của outcome và treatment mà confounder ẩn giải thích; rho=1 là hướng bất lợi nhất.

{sensitivity_table}

Với confounder ẩn cùng giải thích 1% residual variation của outcome và treatment, CI bất lợi vẫn âm. Từ mức 3%, CI đã chứa 0. Đây là dấu hiệu kết luận thống kê khá nhạy với omitted confounding dù hệ số chính có p-value nhỏ.

## 11. Diễn giải khoa học và giới hạn

1. Dùng HOSE và HNX là phạm vi kinh tế rõ ràng hơn chọn tùy ý 50 doanh nghiệp; kết luận chỉ áp dụng cho doanh nghiệp phi tài chính niêm yết trên hai sàn.
2. Lag và next-year outcome cải thiện thứ tự thời gian nhưng không chứng minh hoàn toàn nhân quả. Leverage vẫn có thể phản ứng với kỳ vọng lợi nhuận tương lai.
3. ROA TTM và leverage trễ một quý còn chồng lấn cửa sổ kế toán; mô hình `ROA_(t+4)` là kiểm định quan trọng hơn về thời gian.
4. Total liabilities gồm cả công nợ hoạt động; interest-bearing debt là treatment gần khái niệm cấu trúc vốn hơn.
5. Operating ROA giúp phân biệt suy giảm vận hành với kênh chi phí lãi vay.
6. Mã delisted không có event HOSE/HNX xác định được được giữ trong audit master nhưng loại khỏi main sample, tránh gán nhầm UPCOM. Đây vẫn là giới hạn coverage lịch sử cần nêu.
7. Continuously-listed sample chỉ là robustness vì bản thân nó có thể tạo survivorship selection.
8. Kết quả theo nhiều ngành/winsor thresholds là kiểm định độ bền, không dùng để chọn đặc tả có p-value thuận lợi.
9. Placebo lead thất bại và sensitivity từ 3% đã chứa 0 là hai giới hạn nhận dạng trung tâm; cần nêu ngay trong kết luận và abstract, không chỉ để ở phụ lục.
10. Listing windows được dựng từ VCI details/event feed chứ chưa phải bộ lịch sử niêm yết chính thức hoàn chỉnh của HOSE/HNX. Security master và {unknown_delisted} mã delisted chưa xác minh phải được giữ như audit trail; nghiên cứu tiếp theo nên đối chiếu các mã này với quyết định niêm yết/hủy niêm yết chính thức.

## 12. Artifact tái lập

Môi trường cần `doubleml>=0.11.3`. Lệnh chạy toàn bộ từ dữ liệu nguồn đến báo cáo, với cấu hình chính, là:

```bash
python scripts/vci_panel_dml_v2.py --stage all --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
```

Có thể chạy riêng các stage `download`, `panel`, `models`, `report`. Cache request nằm trong `data/raw/vci_v2_cache/` và không commit; các CSV aggregate cùng request manifest là artifact kiểm toán có thể lưu phiên bản.

- Pipeline: `scripts/vci_panel_dml_v2.py`
- Historical security master: `data/raw/vci_v2_historical_security_master.csv`
- Listing windows: `data/raw/vci_v2_listing_windows.csv`
- Master/analysis panels: `data/processed/master_panel_vci_historical_hose_hnx.csv`, `data/processed/analysis_panel_vci_dynamic.csv`
- Main results: `results/vci_panel_dml_v2/main_models.csv`
- Robustness: `results/vci_panel_dml_v2/robustness_checks.csv`
- OOF diagnostics: `results/vci_panel_dml_v2/nuisance_oof_metrics.csv`
- Sensitivity: `results/vci_panel_dml_v2/sensitivity_analysis.csv`
- Exchange test: `results/vci_panel_dml_v2/exchange_coefficient_test.csv`
"""
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"Report saved: {REPORT_FILE}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["download", "panel", "models", "report", "all"], default="all")
    parser.add_argument(
        "--universe",
        choices=["hose-hnx", "three-exchanges"],
        default="hose-hnx",
        help="Exchange scope. Three-exchanges adds UPCOM and writes isolated artifacts.",
    )
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--min-quarters", type=int, default=DEFAULT_MIN_QUARTERS)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-rep", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_universe(args.universe)
    ensure_dirs()
    if args.stage in {"download", "all"}:
        download_sources(args.start, args.end, args.workers, args.refresh, args.timeout)
    if args.stage in {"panel", "all"}:
        build_panel(args.start, args.end, args.min_coverage)
    if args.stage in {"models", "all"}:
        run_models(args.min_quarters, args.n_folds, args.n_rep, args.seed)
    if args.stage in {"report", "all"}:
        if args.universe == "three-exchanges":
            from build_vci_v2_three_exchange_comparison import main as build_comparison

            build_comparison()
        else:
            write_report()


if __name__ == "__main__":
    main()
