"""字段级校验函数。

这些函数只做“判断/计数”，不修改传入的 Series/DataFrame，方便单独写
单元测试，也方便 cleaning_rules 在清洗前后复用。
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Transaction ID",
    "Item",
    "Quantity",
    "Price Per Unit",
    "Total Spent",
    "Payment Method",
    "Location",
    "Transaction Date",
)

MISSING_TOKENS = {"", "NONE", "NULL", "NAN", "NA", "N/A", "-"}
UNKNOWN_TOKENS = {"ERROR", "UNKNOWN"}

DEFAULT_MENU_PRICES: dict[str, float] = {
    "Coffee": 2.0,
    "Tea": 1.5,
    "Sandwich": 4.0,
    "Salad": 5.0,
    "Cake": 3.0,
    "Cookie": 1.0,
    "Smoothie": 4.0,
    "Juice": 3.0,
}


def normalize_text(series: pd.Series) -> pd.Series:
    """转为去首尾空格的 pandas string Series，保留缺失值。"""

    return series.astype("string").str.strip()


def missing_mask(series: pd.Series) -> pd.Series:
    """空值/空串/None 等缺失标记 → True。"""

    text = normalize_text(series)
    upper = text.str.upper()
    mask = text.isna() | upper.fillna("").isin(MISSING_TOKENS)
    return mask.fillna(False).astype(bool)


def unknown_mask(series: pd.Series) -> pd.Series:
    """ERROR / UNKNOWN 等无效标记 → True（大小写不敏感）。"""

    text = normalize_text(series)
    upper = text.str.upper()
    mask = upper.fillna("").isin(UNKNOWN_TOKENS)
    return mask.fillna(False).astype(bool)


def parse_dates(series: pd.Series) -> pd.Series:
    """把日期列解析成 datetime64；缺失/UNKNOWN/ERROR 都变成 NaT。"""

    text = normalize_text(series)
    upper = text.str.upper()
    bad_token = upper.fillna("").isin(MISSING_TOKENS | UNKNOWN_TOKENS)
    text = text.mask(text.isna() | bad_token, pd.NA)
    try:
        return pd.to_datetime(text, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        # 兼容较老 pandas：没有 format="mixed"
        return pd.to_datetime(text, errors="coerce")


def validate_quantity(series: pd.Series, allow_zero: bool = False) -> pd.Series:
    """数量必须是正整数（默认不允许 0）。"""

    q = pd.to_numeric(normalize_text(series), errors="coerce")
    valid = q.notna()
    valid &= q >= 0 if allow_zero else q > 0
    valid &= q % 1 == 0
    return valid.fillna(False).astype(bool)


def _menu_map(menu_prices: Mapping[str, float] | None) -> dict[str, float]:
    source = menu_prices or DEFAULT_MENU_PRICES
    return {str(k).casefold(): float(v) for k, v in source.items()}


def validate_price(
    series: pd.Series,
    items: pd.Series | None = None,
    menu_prices: Mapping[str, float] | None = None,
    tolerance: float = 0.01,
) -> pd.Series:
    """单价必须 > 0；能识别 Item 时还必须与菜单价一致。

    Item 缺失/不认识的记录只检查单价是否为正，不因无法对照菜单价而误判。
    """

    price = pd.to_numeric(normalize_text(series), errors="coerce")
    valid = price > 0
    valid = valid.fillna(False)

    if items is not None:
        menu = _menu_map(menu_prices)
        item_text = normalize_text(items).str.casefold()
        expected = item_text.map(menu)
        has_menu = expected.notna()
        close_to_menu = (price - expected).abs() <= tolerance
        valid &= (~has_menu) | close_to_menu

    return valid.fillna(False).astype(bool)


def total_mismatch_mask(
    quantity: pd.Series,
    price: pd.Series,
    total: pd.Series,
    tolerance: float = 0.01,
) -> pd.Series:
    """只统计“总价和数量×单价都存在但不一致”的记录。"""

    q = pd.to_numeric(normalize_text(quantity), errors="coerce")
    p = pd.to_numeric(normalize_text(price), errors="coerce")
    t = pd.to_numeric(normalize_text(total), errors="coerce")
    expected = q * p
    mismatch = t.notna() & expected.notna() & ((t - expected).abs() > tolerance)
    return mismatch.fillna(False).astype(bool)


def validate_total(
    quantity: pd.Series,
    price: pd.Series,
    total: pd.Series,
    tolerance: float = 0.01,
) -> pd.Series:
    """总价必须存在，并且约等于 Quantity × Price Per Unit。"""

    q = pd.to_numeric(normalize_text(quantity), errors="coerce")
    p = pd.to_numeric(normalize_text(price), errors="coerce")
    t = pd.to_numeric(normalize_text(total), errors="coerce")
    expected = q * p
    valid = t.notna() & expected.notna() & ((t - expected).abs() <= tolerance)
    return valid.fillna(False).astype(bool)


def validate_date(series: pd.Series, today: Any = None) -> pd.Series:
    """日期必须可解析，且不晚于 today（默认今天）。"""

    parsed = parse_dates(series)
    today_ts = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    valid = parsed.notna() & (parsed <= today_ts)
    return valid.fillna(False).astype(bool)


def future_date_mask(series: pd.Series, today: Any = None) -> pd.Series:
    """只标记“能解析但晚于今天”的记录。"""

    parsed = parse_dates(series)
    today_ts = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    mask = parsed.notna() & (parsed > today_ts)
    return mask.fillna(False).astype(bool)


def validate_dataframe(
    df: pd.DataFrame | None,
    menu_prices: Mapping[str, float] | None = None,
    price_tolerance: float = 0.01,
    total_tolerance: float = 0.01,
    today: Any = None,
) -> dict[str, Any]:
    """对整张 DataFrame 做校验汇总，返回适合放进 report 的普通 dict。

    返回里既有顶层计数，也有 ``details`` 保存每列的缺失/无效明细。所有
    统计都基于传入的数据，不做任何修改，空 DataFrame / 全 UNKNOWN 列也
    不会抛异常。
    """

    result: dict[str, Any] = {
        "rows": 0,
        "missing_columns": [],
        "duplicate_rows": 0,
        "duplicate_transaction_ids": 0,
        "quantity_non_positive": 0,
        "quantity_non_integer": 0,
        "price_not_menu": 0,
        "total_mismatch": 0,
        "future_dates": 0,
        "details": {},
    }
    if not isinstance(df, pd.DataFrame):
        result["missing_columns"] = list(REQUIRED_COLUMNS)
        return result

    result["rows"] = int(len(df))
    result["missing_columns"] = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if df.empty:
        return result

    today_ts = (pd.Timestamp.today() if today is None else pd.Timestamp(today)).normalize()
    menu = _menu_map(menu_prices)
    details: dict[str, dict[str, int]] = {}

    result["duplicate_rows"] = int(df.duplicated().sum())
    if "Transaction ID" in df.columns:
        result["duplicate_transaction_ids"] = int(df["Transaction ID"].duplicated().sum())
        details["Transaction ID"] = {
            "missing": int(missing_mask(df["Transaction ID"]).sum()),
        }

    if "Item" in df.columns:
        mm = missing_mask(df["Item"])
        um = unknown_mask(df["Item"])
        item_text = normalize_text(df["Item"])
        recognized = item_text.str.casefold().isin(menu.keys())
        unrecognized = (~mm) & (~um) & (~recognized)
        details["Item"] = {
            "missing": int(mm.sum()),
            "unknown": int(um.sum()),
            "unrecognized": int(unrecognized.fillna(False).sum()),
        }

    if "Quantity" in df.columns:
        mm = missing_mask(df["Quantity"])
        um = unknown_mask(df["Quantity"])
        q = pd.to_numeric(normalize_text(df["Quantity"]), errors="coerce")
        non_numeric = (~mm) & (~um) & q.isna()
        non_positive = q.notna() & (q <= 0)
        non_integer = q.notna() & (q > 0) & (q % 1 != 0)
        details["Quantity"] = {
            "missing": int(mm.sum()),
            "unknown": int(um.sum()),
            "non_numeric": int(non_numeric.fillna(False).sum()),
            "non_positive": int(non_positive.fillna(False).sum()),
            "non_integer": int(non_integer.fillna(False).sum()),
        }
        result["quantity_non_positive"] = details["Quantity"]["non_positive"]
        result["quantity_non_integer"] = details["Quantity"]["non_integer"]

    if "Price Per Unit" in df.columns:
        mm = missing_mask(df["Price Per Unit"])
        um = unknown_mask(df["Price Per Unit"])
        p = pd.to_numeric(normalize_text(df["Price Per Unit"]), errors="coerce")
        non_numeric = (~mm) & (~um) & p.isna()
        non_positive = p.notna() & (p <= 0)
        expected = pd.Series(np.nan, index=df.index, dtype="float64")
        if "Item" in df.columns:
            expected = normalize_text(df["Item"]).str.casefold().map(menu)
        has_menu = expected.notna()
        not_menu = p.notna() & has_menu & ((p - expected).abs() > price_tolerance)
        details["Price Per Unit"] = {
            "missing": int(mm.sum()),
            "unknown": int(um.sum()),
            "non_numeric": int(non_numeric.fillna(False).sum()),
            "non_positive": int(non_positive.fillna(False).sum()),
            "not_menu": int(not_menu.fillna(False).sum()),
        }
        result["price_not_menu"] = details["Price Per Unit"]["not_menu"]

    if "Total Spent" in df.columns:
        mm = missing_mask(df["Total Spent"])
        um = unknown_mask(df["Total Spent"])
        t = pd.to_numeric(normalize_text(df["Total Spent"]), errors="coerce")
        non_numeric = (~mm) & (~um) & t.isna()
        mismatch = pd.Series(False, index=df.index, dtype=bool)
        if {"Quantity", "Price Per Unit"}.issubset(df.columns):
            mismatch = total_mismatch_mask(
                df["Quantity"], df["Price Per Unit"], df["Total Spent"], total_tolerance
            )
        details["Total Spent"] = {
            "missing": int(mm.sum()),
            "unknown": int(um.sum()),
            "non_numeric": int(non_numeric.fillna(False).sum()),
            "mismatch": int(mismatch.sum()),
        }
        result["total_mismatch"] = details["Total Spent"]["mismatch"]

    if "Payment Method" in df.columns:
        details["Payment Method"] = {
            "missing": int(missing_mask(df["Payment Method"]).sum()),
            "unknown": int(unknown_mask(df["Payment Method"]).sum()),
        }
    if "Location" in df.columns:
        details["Location"] = {
            "missing": int(missing_mask(df["Location"]).sum()),
            "unknown": int(unknown_mask(df["Location"]).sum()),
        }

    if "Transaction Date" in df.columns:
        mm = missing_mask(df["Transaction Date"])
        um = unknown_mask(df["Transaction Date"])
        parsed = parse_dates(df["Transaction Date"])
        unparseable = (~mm) & (~um) & parsed.isna()
        future = parsed.notna() & (parsed > today_ts)
        details["Transaction Date"] = {
            "missing": int(mm.sum()),
            "unknown": int(um.sum()),
            "unparseable": int(unparseable.fillna(False).sum()),
            "future": int(future.fillna(False).sum()),
        }
        result["future_dates"] = details["Transaction Date"]["future"]

    result["details"] = details
    return result
