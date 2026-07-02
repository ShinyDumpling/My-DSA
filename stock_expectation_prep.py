import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from data_provider.base import normalize_stock_code
from src.core.pipeline import StockAnalysisPipeline
from src.stock_analyzer import StockTrendAnalyzer


logger = logging.getLogger("stock_expectation_prep")

BOARD_NAME_RE = re.compile(r"^(?P<name>.*?)(?:\((?P<code>\d{6})\))?$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build stock expectation preparation context from market report JSON."
    )
    parser.add_argument(
        "--stock-codes",
        required=True,
        help="Comma separated stock codes, e.g. 600519,300308,688981",
    )
    parser.add_argument(
        "--market-report",
        default=str(Path(__file__).resolve().parents[1] / "Sentinel" / "market_report_json.md"),
        help="Path to market report JSON/MD file.",
    )
    parser.add_argument(
        "--output",
        help="Optional output file path. Defaults to stdout only.",
    )
    return parser.parse_args()


def load_market_report(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    marker = '"market_overview"'
    marker_index = text.find(marker)
    if marker_index < 0:
        raise ValueError(f"Could not locate JSON payload in market report: {path}")

    start = text.rfind("{", 0, marker_index)
    if start < 0:
        raise ValueError(f"Could not locate JSON object start in market report: {path}")

    decoder = json.JSONDecoder()
    payload, _ = decoder.raw_decode(text[start:])
    return payload


def clean_text(value: Any) -> str:
    return str(value or "").strip()


def parse_board_name_code(raw: Any) -> Tuple[str, str]:
    text = clean_text(raw)
    if not text:
        return "", ""
    match = BOARD_NAME_RE.match(text)
    if not match:
        return text, ""
    return clean_text(match.group("name")), clean_text(match.group("code"))


def board_key(name: str, code: str) -> str:
    return f"code:{code}" if code else f"name:{name}"


def store_board_aliases(board_index: Dict[str, Dict[str, Any]], payload: Dict[str, Any]) -> None:
    name = clean_text(payload.get("name"))
    code = clean_text(payload.get("code"))
    if code:
        board_index[f"code:{code}"] = payload
    if name:
        board_index[f"name:{name}"] = payload


def pct_change(values: List[float], days: int) -> Optional[float]:
    if len(values) <= days:
        return None
    base = values[-days - 1]
    current = values[-1]
    if base in (None, 0):
        return None
    return round((current - base) / base * 100, 2)


def summarize_board_kline(rows: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    clean_rows: List[Dict[str, Any]] = []
    for row in rows or []:
        close_value = row.get("close")
        if close_value is None:
            continue
        if isinstance(close_value, float) and math.isnan(close_value):
            continue
        clean_rows.append(row)
    closes = [float(row["close"]) for row in clean_rows if row.get("close") is not None]
    amounts: List[float] = []
    for row in clean_rows:
        amount_value = row.get("amount")
        if amount_value is None:
            amount_value = row.get("amount_yi")
        if amount_value is None:
            continue
        if isinstance(amount_value, float) and math.isnan(amount_value):
            continue
        amounts.append(float(amount_value))
    summary = {
        "bars": len(clean_rows),
        "latest_close": round(closes[-1], 3) if closes else None,
        "change_20d_pct": pct_change(closes, 20),
        "change_60d_pct": pct_change(closes, 60),
        "change_120d_pct": pct_change(closes, 120),
        "latest_amount": round(amounts[-1], 2) if amounts else None,
    }
    return summary


def build_board_index(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    board_index: Dict[str, Dict[str, Any]] = {}

    def upsert(raw_name: Any, payload: Dict[str, Any]) -> None:
        name, code = parse_board_name_code(raw_name)
        if not name and not code:
            return
        key = board_key(name, code)
        existing = board_index.get(key, {})
        merged = {**existing, **payload}
        merged["name"] = name
        merged["code"] = code or clean_text(merged.get("code"))
        store_board_aliases(board_index, merged)

    for item in report.get("mid_term_leaders", []):
        upsert(
            item.get("name"),
            {
                "focus_source": "mid_term_leaders",
                "status": clean_text(item.get("status")),
                "bias": "",
                "type": "mid_term_leader",
                "reason": clean_text(item.get("reason")),
                "evidence": item.get("evidence") or [],
                "priority": 90,
            },
        )

    for item in report.get("short_term_hotspots", []):
        upsert(
            item.get("name"),
            {
                "focus_source": "short_term_hotspots",
                "status": "",
                "bias": "",
                "type": clean_text(item.get("type")),
                "reason": clean_text(item.get("reason")),
                "evidence": item.get("evidence") or [],
                "priority": 70,
            },
        )

    for item in report.get("next_day_focus", []):
        name, code = parse_board_name_code(item.get("name"))
        key = board_key(name, code)
        existing = board_index.get(key, {})
        merged = {
            **existing,
            "name": name,
            "code": code or clean_text(existing.get("code")),
            "focus_source": existing.get("focus_source") or "next_day_focus",
            "status": clean_text(item.get("status")) or clean_text(existing.get("status")),
            "bias": clean_text(item.get("bias")),
            "type": clean_text(existing.get("type")) or "next_day_focus",
            "reason": clean_text(item.get("reason")) or clean_text(existing.get("reason")),
            "confirm_signals": item.get("confirm_signals") or [],
            "risk_signals": item.get("risk_signals") or [],
            "priority": max(int(existing.get("priority", 0)), 80),
        }
        store_board_aliases(board_index, merged)

    for item in report.get("watchlist", []):
        upsert(
            item.get("item"),
            {
                "focus_source": "watchlist",
                "watch_reason": clean_text(item.get("why")),
                "priority": 60,
            },
        )

    for item in report.get("avoid_directions", []):
        upsert(
            item.get("name"),
            {
                "focus_source": "avoid_directions",
                "status": "avoid",
                "bias": "avoid",
                "type": "avoid_direction",
                "reason": clean_text(item.get("reason")),
                "risk_signals": item.get("risk_signals") or [],
                "priority": -10,
            },
        )

    for block_type, items in (report.get("top_block_kline_120d") or {}).items():
        for item in items or []:
            name, code = parse_board_name_code(item.get("name"))
            key = board_key(name, clean_text(item.get("code")) or code)
            existing = board_index.get(key, {})
            merged = {
                **existing,
                "name": name or clean_text(existing.get("name")),
                "code": clean_text(item.get("code")) or code or clean_text(existing.get("code")),
                "board_type": clean_text(item.get("type")) or clean_text(existing.get("board_type")) or clean_text(block_type),
                "kline_120d": item.get("kline_120d") or [],
            }
            merged["trend_summary"] = summarize_board_kline(merged["kline_120d"])
            store_board_aliases(board_index, merged)

    return board_index


def unique_focus_boards(board_index: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    boards: List[Dict[str, Any]] = []
    for item in board_index.values():
        name = clean_text(item.get("name"))
        code = clean_text(item.get("code"))
        key = (name, code)
        if key in seen or (not name and not code):
            continue
        seen.add(key)
        boards.append(item)
    boards.sort(
        key=lambda item: (
            -int(item.get("priority", 0)),
            clean_text(item.get("name")),
            clean_text(item.get("code")),
        )
    )
    return boards


def log_focus_boards(boards: List[Dict[str, Any]]) -> None:
    if not boards:
        logger.info("[focus-boards] none")
        return
    logger.info("[focus-boards] total=%s", len(boards))
    for item in boards:
        name = clean_text(item.get("name"))
        code = clean_text(item.get("code"))
        focus_source = clean_text(item.get("focus_source"))
        status = clean_text(item.get("status"))
        bias = clean_text(item.get("bias"))
        board_type = clean_text(item.get("type") or item.get("board_type"))
        logger.info(
            "[focus-boards] %s(%s) source=%s status=%s bias=%s type=%s",
            name,
            code or "-",
            focus_source or "-",
            status or "-",
            bias or "-",
            board_type or "-",
        )


def normalize_board_record(raw: Dict[str, Any]) -> Dict[str, str]:
    name = clean_text(raw.get("name") or raw.get("板块名称") or raw.get("board_name"))
    code = clean_text(
        raw.get("code")
        or raw.get("板块代码")
        or raw.get("board_code")
        or raw.get("cn_code")
    )
    board_type = clean_text(raw.get("type") or raw.get("板块类型") or raw.get("board_type"))
    return {"name": name, "code": code, "type": board_type}


def normalize_daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
        "Amount": "amount",
        "date": "date",
        "Date": "date",
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "amount",
    }
    frame = frame.rename(columns=rename_map)
    if "date" not in frame.columns:
        frame = frame.reset_index()
        frame = frame.rename(columns={frame.columns[0]: "date"})
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ["open", "high", "low", "close", "volume", "amount"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    return frame


def get_tdx_client():
    return StockAnalysisPipeline._get_tdx_connection()


def get_stock_daily_data(code: str) -> Tuple[Optional[pd.DataFrame], str]:
    try:
        df = StockAnalysisPipeline._fetch_tdx_daily_data(code, count=140)
        if df is not None and not df.empty:
            return normalize_daily_frame(df), "tdx_local"
    except Exception as exc:
        logger.warning("%s local tdx daily data failed: %s", code, exc)

    return None, ""


def summarize_stock_daily(df: pd.DataFrame) -> Dict[str, Optional[float]]:
    closes = df["close"].astype(float).tolist()
    latest = df.iloc[-1]
    volume_ratio_5d = None
    if len(df) >= 6:
        base = df["volume"].tail(6).iloc[:-1].mean()
        if pd.notna(base) and base not in (None, 0):
            volume_ratio_5d = round(float(latest["volume"]) / float(base), 2)
    return {
        "latest_close": round(float(latest["close"]), 3),
        "change_5d_pct": pct_change(closes, 5),
        "change_20d_pct": pct_change(closes, 20),
        "change_60d_pct": pct_change(closes, 60),
        "change_120d_pct": pct_change(closes, 120),
        "volume_ratio_5d": volume_ratio_5d,
    }


def classify_stock_role(
    trend_dict: Dict[str, Any],
    stock_summary: Dict[str, Optional[float]],
    board_summary: Dict[str, Optional[float]],
) -> str:
    stock_20 = stock_summary.get("change_20d_pct")
    board_20 = board_summary.get("change_20d_pct")
    trend_strength = float(trend_dict.get("trend_strength") or 0)

    if stock_20 is None:
        return "data_insufficient"
    if board_20 is not None and stock_20 - board_20 >= 8 and trend_strength >= 75:
        return "leader_candidate"
    if trend_strength >= 70 and stock_20 >= 10:
        return "core_trend"
    if board_20 is not None and stock_20 >= board_20 - 3:
        return "sector_follower"
    if board_20 is not None and stock_20 < board_20 - 3:
        return "lagging_member"
    return "neutral_member"


def relation_to_board(
    stock_summary: Dict[str, Optional[float]],
    board_summary: Dict[str, Optional[float]],
) -> str:
    stock_20 = stock_summary.get("change_20d_pct")
    board_20 = board_summary.get("change_20d_pct")
    if stock_20 is None or board_20 is None:
        return "unknown"
    diff = stock_20 - board_20
    if diff >= 8:
        return "stronger_than_board"
    if diff <= -5:
        return "weaker_than_board"
    return "moving_with_board"


def get_stock_name(code: str) -> str:
    tdx_code = StockAnalysisPipeline._tdx_code(code)
    try:
        info = get_tdx_client().get_stock_info(tdx_code, field_list=["Name"]) or {}
        return clean_text(info.get("Name")) or code
    except Exception as exc:
        logger.warning("%s local tdx stock name failed: %s", code, exc)
        return code


def get_belong_boards(code: str) -> List[Dict[str, str]]:
    tdx_code = StockAnalysisPipeline._tdx_code(code)
    try:
        boards = get_tdx_client().get_relation(stock_code=tdx_code) or []
    except Exception as exc:
        logger.warning("%s local tdx belong boards failed: %s", code, exc)
        boards = []
    normalized = []
    for item in boards:
        if not isinstance(item, dict):
            continue
        normalized.append(
            normalize_board_record(
                {
                    "name": item.get("BlockName"),
                    "code": item.get("BlockCode"),
                    "type": item.get("BlockType"),
                }
            )
        )
    return [item for item in normalized if item.get("name") or item.get("code")]


def match_focus_boards(
    belong_boards: List[Dict[str, str]],
    board_index: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    seen = set()
    for board in belong_boards:
        candidates = []
        if board.get("code"):
            candidates.append(f"code:{board['code']}")
        if board.get("name"):
            candidates.append(f"name:{board['name']}")
        for candidate in candidates:
            detail = board_index.get(candidate)
            if not detail:
                continue
            unique_key = board_key(detail.get("name", ""), detail.get("code", ""))
            if unique_key in seen:
                continue
            seen.add(unique_key)
            matches.append(detail)
    matches.sort(key=lambda item: int(item.get("priority", 0)), reverse=True)
    return matches


def process_stock(
    analyzer: StockTrendAnalyzer,
    board_index: Dict[str, Dict[str, Any]],
    raw_code: str,
) -> Dict[str, Any]:
    code = normalize_stock_code(raw_code)
    stock_name = get_stock_name(code)
    belong_boards = get_belong_boards(code)
    matched_boards = match_focus_boards(belong_boards, board_index)

    result: Dict[str, Any] = {
        "stock_code": code,
        "stock_name": stock_name,
        "belong_boards": belong_boards,
        "matched_focus_boards": [
            {
                "name": item.get("name"),
                "code": item.get("code"),
                "focus_source": item.get("focus_source"),
                "status": item.get("status"),
                "bias": item.get("bias"),
                "type": item.get("type"),
            }
            for item in matched_boards
        ],
    }

    if not matched_boards:
        result["focus_hit"] = False
        result["focus_conclusion"] = "non_focus_direction"
        result["skip_reason"] = "所属板块不在当前重点预期范围内"
        return result

    primary_board = matched_boards[0]
    result["focus_hit"] = True
    result["focus_conclusion"] = "focus_direction"
    result["primary_focus_board"] = {
        "name": primary_board.get("name"),
        "code": primary_board.get("code"),
        "focus_source": primary_board.get("focus_source"),
        "status": primary_board.get("status"),
        "bias": primary_board.get("bias"),
        "type": primary_board.get("type"),
        "reason": primary_board.get("reason"),
        "trend_summary": primary_board.get("trend_summary"),
    }

    daily_df, daily_source = get_stock_daily_data(code)
    if daily_df is None or daily_df.empty or len(daily_df) < 20:
        result["daily_source"] = daily_source
        result["daily_ready"] = False
        result["skip_reason"] = "个股日K不足，无法完成趋势和角色准备"
        return result

    trend_result = analyzer.analyze(daily_df, code).to_dict()
    stock_summary = summarize_stock_daily(daily_df)
    board_summary = primary_board.get("trend_summary") or {}
    result["daily_ready"] = True
    result["daily_source"] = daily_source
    result["stock_trend"] = trend_result
    result["stock_daily_summary"] = stock_summary
    result["board_trend_summary"] = board_summary
    result["stock_role_hint"] = classify_stock_role(trend_result, stock_summary, board_summary)
    result["board_relation"] = relation_to_board(stock_summary, board_summary)
    return result


def run(stock_codes: List[str], market_report_path: Path) -> Dict[str, Any]:
    report = load_market_report(market_report_path)
    board_index = build_board_index(report)
    focus_boards = unique_focus_boards(board_index)
    log_focus_boards(focus_boards)
    analyzer = StockTrendAnalyzer()
    logger.info("[data-source] stock_name=tdx_local stock_boards=tdx_local daily_k=tdx_local")

    stocks = [clean_text(code) for code in stock_codes if clean_text(code)]
    results = [process_stock(analyzer, board_index, code) for code in stocks]
    return {
        "market_report_path": str(market_report_path),
        "market_structure": clean_text((report.get("market_overview") or {}).get("structure")),
        "market_summary": clean_text((report.get("market_overview") or {}).get("summary")),
        "focus_board_count": len(focus_boards),
        "stocks": results,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    stock_codes = [item.strip() for item in str(args.stock_codes).split(",")]
    result = run(stock_codes, Path(args.market_report))
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
