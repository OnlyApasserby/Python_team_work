"""Dirty Cafe Sales 的可配置清洗规则。

设计原则：
- 清洗策略集中在 CleaningConfig，不写死在 clean() 里；
- 每个字段一个规则函数，返回（清洗后的 Series, 该列统计）；
- 原始数据不修改，返回清洗后的副本和 report。
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # 作为包导入
    from .validators import (
        DEFAULT_MENU_PRICES,
        REQUIRED_COLUMNS,
        missing_mask,
        normalize_text,
        parse_dates,
        total_mismatch_mask,
        unknown_mask,
        validate_dataframe,
    )
except ImportError:  # 直接执行本文件时
    from validators import (  # type: ignore
        DEFAULT_MENU_PRICES,
        REQUIRED_COLUMNS,
        missing_mask,
        normalize_text,
        parse_dates,
        total_mismatch_mask,
        unknown_mask,
        validate_dataframe,
    )


ITEM_CANONICAL_NAMES: dict[str, str] = {
    name.casefold(): name for name in DEFAULT_MENU_PRICES
}

PAYMENT_METHOD_CANONICAL_NAMES: dict[str, str] = {
    "cash": "Cash",
    "credit card": "Credit Card",
    "creditcard": "Credit Card",
    "digital wallet": "Digital Wallet",
    "digitalwallet": "Digital Wallet",
}

LOCATION_CANONICAL_NAMES: dict[str, str] = {
    "in-store": "In-store",
    "in store": "In-store",
    "instore": "In-store",
    "takeaway": "Takeaway",
    "take away": "Takeaway",
}


@dataclass
class CleaningConfig:
    """清洗策略配置。D 的测试可以通过修改它比较不同策略。"""

    # 数值/分类填充策略
    numeric_fill: str = "median"            # median | mean | zero
    category_fill: str = "mode"             # mode | unknown
    category_unknown_value: str = "Unknown"

    # 行级处理
    drop_missing_item: bool = True
    drop_missing_date: bool = True
    drop_future_dates: bool = True
    drop_duplicates: bool = True
    duplicate_keep: str = "first"           # first | last
    date_fill_value: str | None = None      # 不删日期缺失行时使用；None=今天

    # 数值业务规则
    sanitize_quantity: bool = True          # 非正数/非整数数量 -> NaN 再填充
    enforce_menu_prices: bool = True        # 用 Item 菜单价填充/校正单价
    recompute_total_mismatches: bool = False
    derive_missing_total: bool = True
    mark_total_mismatch: bool = True
    price_tolerance: float = 0.01
    total_tolerance: float = 0.01

    # 领域配置
    menu_prices: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_MENU_PRICES)
    )
    item_aliases: dict[str, str] = field(default_factory=dict)

    # 脏标记与编码回退顺序
    missing_tokens: tuple[str, ...] = tuple(sorted({*("", "NONE", "NULL", "NAN", "NA", "N/A", "-")}))
    unknown_tokens: tuple[str, ...] = ("ERROR", "UNKNOWN")
    encoding_candidates: tuple[str, ...] = ("utf-8-sig", "utf-8", "gb18030", "latin-1")

    def __post_init__(self) -> None:
        if self.numeric_fill not in {"median", "mean", "zero"}:
            raise ValueError("numeric_fill 只能是 median / mean / zero")
        if self.category_fill not in {"mode", "unknown"}:
            raise ValueError("category_fill 只能是 mode / unknown")
        if self.duplicate_keep not in {"first", "last"}:
            raise ValueError("duplicate_keep 只能是 first / last")
        if self.price_tolerance < 0 or self.total_tolerance < 0:
            raise ValueError("tolerance 不能为负数")

        self.menu_prices = {str(k): float(v) for k, v in self.menu_prices.items()}
        self.item_aliases = {str(k): str(v) for k, v in self.item_aliases.items()}
        self.missing_tokens = tuple(str(t).upper() for t in self.missing_tokens)
        self.unknown_tokens = tuple(str(t).upper() for t in self.unknown_tokens)


def _mode_value(values: pd.Series, fallback: str) -> str:
    """取众数；没有有效值时返回 fallback。"""

    candidates = values.dropna()
    if candidates.empty:
        return fallback
    modes = candidates.mode()
    if modes.empty:
        return fallback
    return str(modes.iloc[0])


def _numeric_fill_value(values: pd.Series, config: CleaningConfig, fallback: float) -> float:
    """按配置计算并返回数值填充值；全部无效时用 fallback。"""

    numeric = pd.to_numeric(values, errors="coerce")
    if config.numeric_fill == "zero":
        return 0.0
    if config.numeric_fill == "mean":
        value = numeric.mean()
    else:
        value = numeric.median()
    if pd.isna(value):
        return float(fallback)
    return float(value)


def _category_stats(
    missing: pd.Series,
    unknown: pd.Series,
    unrecognized: pd.Series,
    cleaned: pd.Series,
    fill_method: str,
    fill_value: str,
) -> dict[str, Any]:
    return {
        "missing_before": int(missing.sum()),
        "unknown_before": int(unknown.sum()),
        "invalid_before": int(unknown.sum() + unrecognized.sum()),
        "missing_after": int(cleaned.isna().sum()),
        "fill_method": fill_method,
        "fill_value": fill_value,
        "detail": {"unrecognized": int(unrecognized.sum())},
    }


def clean_category_series(
    series: pd.Series,
    column: str,
    config: CleaningConfig,
    canonical_map: Mapping[str, str],
    *,
    drop_missing: bool,
) -> tuple[pd.Series, dict[str, Any]]:
    """清洗 Item / Payment Method / Location 这类分类列。

    - 大小写/空格归一化并映射到标准名称；
    - UNKNOWN/ERROR 用众数或 Unknown 替换；
    - missing 根据 drop_missing 删除或填充。
    """

    text = normalize_text(series)
    upper = text.str.upper()
    missing = text.isna() | upper.fillna("").isin(config.missing_tokens)
    unknown = upper.fillna("").isin(config.unknown_tokens)
    missing = missing.fillna(False).astype(bool)
    unknown = unknown.fillna(False).astype(bool)

    canonical = text.str.casefold().map(canonical_map)
    known = canonical.notna()
    unrecognized = (~missing) & (~unknown) & (~known)
    unrecognized = unrecognized.fillna(False).astype(bool)

    mode_found = canonical.dropna().size > 0
    mode_value = _mode_value(canonical, config.category_unknown_value)
    if config.category_fill == "mode" and mode_found:
        fill_value = mode_value
        fill_label = "众数"
    else:
        fill_value = config.category_unknown_value
        fill_label = config.category_unknown_value

    cleaned = canonical.fillna(text)
    cleaned = cleaned.mask(unknown, fill_value)
    if drop_missing:
        cleaned = cleaned.mask(missing, pd.NA)
        fill_method = f"缺失行删除；UNKNOWN/ERROR 用{fill_label}填充"
    else:
        cleaned = cleaned.mask(missing, fill_value)
        fill_method = f"缺失与 UNKNOWN/ERROR 用{fill_label}填充"

    if config.category_fill == "mode" and not mode_found:
        fill_method += f"（无众数，回退 {config.category_unknown_value}）"

    cleaned = cleaned.astype("string")
    stats = _category_stats(
        missing, unknown, unrecognized, cleaned, fill_method, fill_value
    )
    return cleaned, stats


def clean_quantity_series(series: pd.Series, config: CleaningConfig) -> tuple[pd.Series, dict[str, Any]]:
    """清洗 Quantity：非法值识别、中位数/均值填充、正整数化。"""

    text = normalize_text(series)
    upper = text.str.upper()
    missing = (text.isna() | upper.fillna("").isin(config.missing_tokens)).fillna(False).astype(bool)
    unknown = upper.fillna("").isin(config.unknown_tokens).fillna(False).astype(bool)

    numeric = pd.to_numeric(text, errors="coerce")
    non_numeric = (~missing) & (~unknown) & numeric.isna()
    non_positive = numeric.notna() & (numeric <= 0)
    non_integer = numeric.notna() & (numeric > 0) & (numeric % 1 != 0)
    non_numeric = non_numeric.fillna(False).astype(bool)
    non_positive = non_positive.fillna(False).astype(bool)
    non_integer = non_integer.fillna(False).astype(bool)

    if config.sanitize_quantity:
        numeric = numeric.mask(non_positive | non_integer)
        fill_raw = _numeric_fill_value(numeric, config, fallback=1.0)
        fill_value = int(round(fill_raw))
        if fill_value <= 0 and config.numeric_fill != "zero":
            fill_value = 1
        cleaned = numeric.fillna(fill_value).round().astype("int64")
        fill_method = {
            "median": "中位数填充",
            "mean": "均值填充",
            "zero": "0 填充",
        }[config.numeric_fill]
        if pd.isna(_numeric_fill_value(numeric, config, fallback=np.nan)):
            fill_method += "（无有效值，回退 1）"
    else:
        fill_raw = _numeric_fill_value(numeric, config, fallback=1.0)
        fill_value = fill_raw
        cleaned = numeric.fillna(fill_value)
        fill_method = {
            "median": "中位数填充（保留非法数量）",
            "mean": "均值填充（保留非法数量）",
            "zero": "0 填充（保留非法数量）",
        }[config.numeric_fill]

    stats = {
        "missing_before": int(missing.sum()),
        "unknown_before": int(unknown.sum()),
        "invalid_before": int(unknown.sum() + non_numeric.sum() + non_positive.sum() + non_integer.sum()),
        "missing_after": int(cleaned.isna().sum()),
        "fill_method": fill_method,
        "fill_value": fill_value,
        "detail": {
            "non_numeric": int(non_numeric.sum()),
            "non_positive": int(non_positive.sum()),
            "non_integer": int(non_integer.sum()),
        },
    }
    return cleaned, stats


def clean_price_series(
    series: pd.Series,
    items: pd.Series,
    config: CleaningConfig,
) -> tuple[pd.Series, dict[str, Any]]:
    """清洗 Price Per Unit：菜单价填充/校正，无法匹配时用数值策略兜底。"""

    text = normalize_text(series)
    upper = text.str.upper()
    missing = (text.isna() | upper.fillna("").isin(config.missing_tokens)).fillna(False).astype(bool)
    unknown = upper.fillna("").isin(config.unknown_tokens).fillna(False).astype(bool)
    price = pd.to_numeric(text, errors="coerce")
    non_numeric = ((~missing) & (~unknown) & price.isna()).fillna(False).astype(bool)
    non_positive = (price.notna() & (price <= 0)).fillna(False).astype(bool)

    menu = {str(k).casefold(): float(v) for k, v in config.menu_prices.items()}
    expected = normalize_text(items).str.casefold().map(menu)
    has_menu = expected.notna()
    not_menu = (price.notna() & has_menu & ((price - expected).abs() > config.price_tolerance)).fillna(False).astype(bool)

    cleaned = price.copy()
    menu_filled = 0
    menu_corrected = 0
    menu_non_positive_fixed = 0
    if config.enforce_menu_prices:
        missing_price_with_menu = price.isna() & has_menu
        menu_filled = int(missing_price_with_menu.sum())
        menu_corrected = int(not_menu.sum())
        menu_non_positive_fixed = int((non_positive & has_menu).sum())
        replaced = has_menu & (price.isna() | non_positive | not_menu)
        cleaned = cleaned.mask(replaced, expected)

    numeric_fill_raw = _numeric_fill_value(cleaned, config, fallback=float(np.median(list(menu.values()))))
    remaining_missing = cleaned.isna()
    numeric_filled = int(remaining_missing.sum())
    if config.enforce_menu_prices:
        fill_value: Any = "按 Item 菜单价填充/校正"
        fill_method = "按 Item 菜单价填充/校正；无法匹配时用数值策略兜底"
    else:
        fill_value = numeric_fill_raw
        fill_method = {
            "median": "中位数填充",
            "mean": "均值填充",
            "zero": "0 填充",
        }[config.numeric_fill]
    cleaned = cleaned.fillna(numeric_fill_raw)

    stats = {
        "missing_before": int(missing.sum()),
        "unknown_before": int(unknown.sum()),
        "invalid_before": int(unknown.sum() + non_numeric.sum() + non_positive.sum() + not_menu.sum()),
        "missing_after": int(cleaned.isna().sum()),
        "fill_method": fill_method,
        "fill_value": fill_value,
        "detail": {
            "non_numeric": int(non_numeric.sum()),
            "non_positive": int(non_positive.sum()),
            "not_menu": int(not_menu.sum()),
            "menu_filled": menu_filled,
            "menu_corrected": menu_corrected,
            "menu_non_positive_fixed": menu_non_positive_fixed,
            "numeric_filled": numeric_filled,
        },
    }
    return cleaned, stats


def clean_total_series(
    series: pd.Series,
    quantity: pd.Series,
    price: pd.Series,
    config: CleaningConfig,
    raw_mismatch: pd.Series | None = None,
) -> tuple[pd.Series, dict[str, Any], pd.Series]:
    """清洗 Total Spent：缺失用 Quantity×Price 补，不一致可保留并标记或校正。"""

    text = normalize_text(series)
    upper = text.str.upper()
    missing = (text.isna() | upper.fillna("").isin(config.missing_tokens)).fillna(False).astype(bool)
    unknown = upper.fillna("").isin(config.unknown_tokens).fillna(False).astype(bool)
    total = pd.to_numeric(text, errors="coerce")
    non_numeric = ((~missing) & (~unknown) & total.isna()).fillna(False).astype(bool)

    expected_total = pd.to_numeric(quantity, errors="coerce") * pd.to_numeric(price, errors="coerce")
    mismatch = (total.notna() & expected_total.notna() & ((total - expected_total).abs() > config.total_tolerance))
    mismatch = mismatch.fillna(False).astype(bool)
    mismatch_before = (
        mismatch
        if raw_mismatch is None
        else raw_mismatch.fillna(False).astype(bool)
    )

    cleaned = total.copy()
    derived_filled = 0
    numeric_filled = 0
    recomputed = 0

    if config.derive_missing_total:
        missing_with_expected = cleaned.isna() & expected_total.notna()
        derived_filled = int(missing_with_expected.sum())
        cleaned = cleaned.mask(missing_with_expected, expected_total)

    if config.recompute_total_mismatches:
        recomputed = int(mismatch.sum())
        cleaned = cleaned.mask(mismatch, expected_total)
        final_mismatch = pd.Series(False, index=series.index, dtype=bool)
    else:
        final_mismatch = mismatch.copy()

    numeric_fill_raw = _numeric_fill_value(cleaned, config, fallback=0.0)
    numeric_filled = int(cleaned.isna().sum())
    cleaned = cleaned.fillna(numeric_fill_raw)

    fill_method = "Quantity × Price 填充" if config.derive_missing_total else {
        "median": "中位数填充",
        "mean": "均值填充",
        "zero": "0 填充",
    }[config.numeric_fill]
    if config.recompute_total_mismatches:
        fill_method += "；不一致按 Quantity × Price 校正"
    elif config.mark_total_mismatch:
        fill_method += "；不一致保留并标记"

    stats = {
        "missing_before": int(missing.sum()),
        "unknown_before": int(unknown.sum()),
        "invalid_before": int(unknown.sum() + non_numeric.sum() + mismatch_before.sum()),
        "missing_after": int(cleaned.isna().sum()),
        "fill_method": fill_method,
        "fill_value": "Quantity × Price" if config.derive_missing_total else numeric_fill_raw,
        "detail": {
            "non_numeric": int(non_numeric.sum()),
            "mismatch_before": int(mismatch_before.sum()),
            "mismatch_after_cleaning": int(mismatch.sum()),
            "derived_filled": derived_filled,
            "numeric_filled": numeric_filled,
            "recomputed_mismatches": recomputed,
        },
    }
    return cleaned, stats, final_mismatch


def clean_date_series(series: pd.Series, config: CleaningConfig) -> tuple[pd.Series, dict[str, Any]]:
    """清洗 Transaction Date：解析非法日期，按配置删除或填充。"""

    text = normalize_text(series)
    upper = text.str.upper()
    missing = (text.isna() | upper.fillna("").isin(config.missing_tokens)).fillna(False).astype(bool)
    unknown = upper.fillna("").isin(config.unknown_tokens).fillna(False).astype(bool)
    parsed = parse_dates(series)
    unparseable = ((~missing) & (~unknown) & parsed.isna()).fillna(False).astype(bool)
    today = pd.Timestamp.today().normalize()
    future = (parsed.notna() & (parsed > today)).fillna(False).astype(bool)

    cleaned = parsed.copy()
    if not config.drop_missing_date:
        fill_date = pd.Timestamp(config.date_fill_value).normalize() if config.date_fill_value else today
        cleaned = cleaned.fillna(fill_date)
        fill_method = "缺失/非法日期用指定日期填充"
        fill_value: Any = str(fill_date.date())
    else:
        fill_method = "缺失/非法日期行删除"
        fill_value = "删除"

    if config.drop_future_dates:
        fill_method += "；未来日期行删除"
    else:
        fill_method += "；未来日期保留并标记"

    stats = {
        "missing_before": int(missing.sum()),
        "unknown_before": int(unknown.sum()),
        "invalid_before": int(unknown.sum() + unparseable.sum() + future.sum()),
        "missing_after": int(cleaned.isna().sum()),
        "fill_method": fill_method,
        "fill_value": fill_value,
        "detail": {
            "unparseable": int(unparseable.sum()),
            "future": int(future.sum()),
        },
    }
    return cleaned, stats


def _empty_report(config: CleaningConfig) -> dict[str, Any]:
    """空 DataFrame 的报告，所有计数为 0。"""

    columns: dict[str, Any] = {}
    for col in REQUIRED_COLUMNS:
        columns[col] = {
            "missing_before": 0,
            "unknown_before": 0,
            "invalid_before": 0,
            "missing_after": 0,
            "fill_method": "无数据",
            "fill_value": None,
            "detail": {},
        }
    return {
        "raw_rows": 0,
        "clean_rows": 0,
        "deleted_rows": 0,
        "duplicates_removed": 0,
        "missing_counts": {col: 0 for col in REQUIRED_COLUMNS},
        "invalid_counts": {col: 0 for col in REQUIRED_COLUMNS},
        "fill_methods": {col: "无数据" for col in REQUIRED_COLUMNS},
        "filled_values": {col: None for col in REQUIRED_COLUMNS},
        "columns": columns,
        "validations": {
            "rows": 0,
            "missing_columns": [],
            "duplicate_rows": 0,
            "duplicate_transaction_ids": 0,
            "quantity_non_positive": 0,
            "quantity_non_integer": 0,
            "price_not_menu": 0,
            "total_mismatch": 0,
            "future_dates": 0,
        },
        "missing_columns": [],
        "drop_reasons": {
            "missing_item": 0,
            "missing_or_invalid_date": 0,
            "future_date": 0,
            "duplicate_rows": 0,
        },
        "derived": {
            "Total_Mismatch": {
                "created": config.mark_total_mismatch,
                "count": 0,
            }
        },
        "config": _config_summary(config),
    }


def _config_summary(config: CleaningConfig) -> dict[str, Any]:
    keys = (
        "numeric_fill",
        "category_fill",
        "category_unknown_value",
        "drop_missing_item",
        "drop_missing_date",
        "drop_future_dates",
        "drop_duplicates",
        "duplicate_keep",
        "sanitize_quantity",
        "enforce_menu_prices",
        "recompute_total_mismatches",
        "derive_missing_total",
        "mark_total_mismatch",
        "price_tolerance",
        "total_tolerance",
    )
    return {k: getattr(config, k) for k in keys}


def clean_dataframe(
    df: pd.DataFrame | None,
    config: CleaningConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """按 CleaningConfig 清洗整张表，返回清洗后 DataFrame 与报告。"""

    config = config or CleaningConfig()
    if df is None:
        raw = pd.DataFrame()
    elif isinstance(df, pd.DataFrame):
        raw = df.copy(deep=True)
    else:
        raise TypeError("df 必须是 pandas.DataFrame 或 None")

    if raw.empty:
        cleaned = raw.copy()
        for col in REQUIRED_COLUMNS:
            if col not in cleaned.columns:
                cleaned[col] = pd.Series(dtype="object")
        ordered = [c for c in REQUIRED_COLUMNS if c in cleaned.columns] + [
            c for c in cleaned.columns if c not in REQUIRED_COLUMNS
        ]
        cleaned = cleaned[ordered]
        return cleaned, _empty_report(config)

    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"缺少必要列: {', '.join(missing)}")

    raw_validation = validate_dataframe(
        raw,
        menu_prices=config.menu_prices,
        price_tolerance=config.price_tolerance,
        total_tolerance=config.total_tolerance,
    )

    item_map = {name.casefold(): name for name in config.menu_prices}
    item_map.update({str(k).casefold(): str(v) for k, v in config.item_aliases.items()})

    items, item_stats = clean_category_series(
        raw["Item"], "Item", config, item_map, drop_missing=config.drop_missing_item
    )
    # 价格校验只使用“原始 Item 能识别”的记录；Item 是 UNKNOWN/ERROR 时
    # 不应该拿众数替换后的 Item 去反推菜单价，否则会误改原本正常的单价。
    item_for_menu = normalize_text(raw["Item"]).str.casefold().map(item_map)
    payment, payment_stats = clean_category_series(
        raw["Payment Method"],
        "Payment Method",
        config,
        PAYMENT_METHOD_CANONICAL_NAMES,
        drop_missing=False,
    )
    location, location_stats = clean_category_series(
        raw["Location"],
        "Location",
        config,
        LOCATION_CANONICAL_NAMES,
        drop_missing=False,
    )
    quantity, quantity_stats = clean_quantity_series(raw["Quantity"], config)
    price, price_stats = clean_price_series(raw["Price Per Unit"], item_for_menu, config)
    raw_total_mismatch = total_mismatch_mask(
        raw["Quantity"],
        raw["Price Per Unit"],
        raw["Total Spent"],
        tolerance=config.total_tolerance,
    )
    total, total_stats, final_mismatch = clean_total_series(
        raw["Total Spent"], quantity, price, config, raw_mismatch=raw_total_mismatch
    )
    dates, date_stats = clean_date_series(raw["Transaction Date"], config)

    tid_missing = int(missing_mask(raw["Transaction ID"]).sum())
    tid_stats = {
        "missing_before": tid_missing,
        "unknown_before": 0,
        "invalid_before": 0,
        "missing_after": tid_missing,
        "fill_method": "无需处理",
        "fill_value": None,
        "detail": {},
    }

    cleaned = raw.copy(deep=True)
    cleaned["Item"] = items
    cleaned["Payment Method"] = payment
    cleaned["Location"] = location
    cleaned["Quantity"] = quantity
    cleaned["Price Per Unit"] = price
    cleaned["Total Spent"] = total
    cleaned["Transaction Date"] = dates
    if config.mark_total_mismatch:
        cleaned["Total_Mismatch"] = final_mismatch.astype(bool)

    drop_reasons: dict[str, int] = {
        "missing_item": 0,
        "missing_or_invalid_date": 0,
        "future_date": 0,
        "duplicate_rows": 0,
    }
    today = pd.Timestamp.today().normalize()

    if config.drop_missing_item:
        mask = cleaned["Item"].isna()
        drop_reasons["missing_item"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]

    if config.drop_missing_date:
        mask = cleaned["Transaction Date"].isna()
        drop_reasons["missing_or_invalid_date"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]

    if config.drop_future_dates:
        mask = cleaned["Transaction Date"].notna() & (cleaned["Transaction Date"] > today)
        drop_reasons["future_date"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]

    if config.drop_duplicates:
        mask = cleaned.duplicated(keep=config.duplicate_keep)
        drop_reasons["duplicate_rows"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]

    derived_mismatch_count = int(final_mismatch.reindex(cleaned.index, fill_value=False).sum())
    cleaned = cleaned.reset_index(drop=True)

    final_missing = {
        col: int(cleaned[col].isna().sum()) for col in REQUIRED_COLUMNS
    }

    columns: dict[str, Any] = {}
    for col, stats in (
        ("Transaction ID", tid_stats),
        ("Item", item_stats),
        ("Quantity", quantity_stats),
        ("Price Per Unit", price_stats),
        ("Total Spent", total_stats),
        ("Payment Method", payment_stats),
        ("Location", location_stats),
        ("Transaction Date", date_stats),
    ):
        stats = dict(stats)
        stats["missing_after"] = final_missing[col]
        columns[col] = stats

    validations = {
        k: v for k, v in raw_validation.items() if k not in {"details", "missing_columns"}
    }
    report: dict[str, Any] = {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(cleaned)),
        "deleted_rows": int(len(raw) - len(cleaned)),
        "duplicates_removed": drop_reasons["duplicate_rows"],
        "missing_counts": {col: int(columns[col]["missing_before"]) for col in REQUIRED_COLUMNS},
        "invalid_counts": {col: int(columns[col]["invalid_before"]) for col in REQUIRED_COLUMNS},
        "fill_methods": {col: columns[col]["fill_method"] for col in REQUIRED_COLUMNS},
        "filled_values": {col: columns[col]["fill_value"] for col in REQUIRED_COLUMNS},
        "columns": columns,
        "validations": validations,
        "missing_columns": list(raw_validation.get("missing_columns", [])),
        "drop_reasons": drop_reasons,
        "derived": {
            "Total_Mismatch": {
                "created": bool(config.mark_total_mismatch),
                "count": derived_mismatch_count,
            }
        },
        "config": _config_summary(config),
    }
    return cleaned, report


def _add_row(rows: list[list[Any]], section: str, item: Any, metric: str, value: Any) -> None:
    rows.append([section, "" if item is None else item, metric, "" if value is None else value, ""])


def write_cleaning_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """把 report dict 写成 CSV（utf-8-sig，Excel 可直接打开）。"""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[list[Any]] = []

    for key in ("source", "encoding"):
        if key in report:
            _add_row(rows, "summary", "dataset", key, report[key])
    for key in ("raw_rows", "clean_rows", "deleted_rows", "duplicates_removed"):
        _add_row(rows, "summary", "dataset", key, report.get(key))

    columns = report.get("columns", {}) or {}
    for col, stats in columns.items():
        if not isinstance(stats, Mapping):
            continue
        for metric in (
            "missing_before",
            "unknown_before",
            "invalid_before",
            "missing_after",
            "fill_method",
            "fill_value",
        ):
            if metric in stats:
                _add_row(rows, "column", col, metric, stats.get(metric))
        detail = stats.get("detail")
        if isinstance(detail, Mapping):
            for metric, value in detail.items():
                _add_row(rows, "column", col, f"detail.{metric}", value)

    validations = report.get("validations", {}) or {}
    for key, value in validations.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            _add_row(rows, "validation", key, "count", value)

    missing_columns = report.get("missing_columns") or []
    if missing_columns:
        _add_row(rows, "validation", "missing_columns", "list", ", ".join(missing_columns))

    drop_reasons = report.get("drop_reasons", {}) or {}
    for key, value in drop_reasons.items():
        _add_row(rows, "drop_reason", key, "rows", value)

    derived = report.get("derived", {}) or {}
    for name, stats in derived.items():
        if isinstance(stats, Mapping):
            for key, value in stats.items():
                _add_row(rows, "derived", name, key, value)

    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["section", "item", "metric", "value", "note"])
        writer.writerows(rows)
    return out_path


__all__ = [
    "CleaningConfig",
    "clean_category_series",
    "clean_dataframe",
    "clean_date_series",
    "clean_price_series",
    "clean_quantity_series",
    "clean_total_series",
    "write_cleaning_report",
]
