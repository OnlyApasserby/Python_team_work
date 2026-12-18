# -*- coding: utf-8 -*-
"""衍生特征生成（analysis 层 / 成员 C）。

职责：从"已清洗"的 DataFrame 生成统计与图表需要的衍生列。

    Day of Week   星期几（Monday ... Sunday）
    Month         月份（1-12）
    Is Weekend    是否周末（True / False，日期缺失时为 NA）
    Item Revenue  理论行价 = Quantity x Price Per Unit，与 Total Spent 交叉验证

约定：
    * 只接收 DataFrame，不做 IO，不依赖 PyQt6，不 import pyplot。
    * 列名集中在本模块顶部常量；B 改了清洗后的列名，只改这里。
    * 任何输入都不抛异常：缺列 -> 建空列；脏值（ERROR / UNKNOWN）-> NaN。
"""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------- 列名常量
# B 若调整了清洗结果里的列名，只改这一段。
DATE_COL = "Transaction Date"
QTY_COL = "Quantity"
PRICE_COL = "Price Per Unit"
TOTAL_COL = "Total Spent"
ITEM_COL = "Item"
PAYMENT_COL = "Payment Method"
LOCATION_COL = "Location"

# ---------------------------------------------------------------- 衍生列名
DAY_COL = "Day of Week"
MONTH_COL = "Month"
WEEKEND_COL = "Is Weekend"
REVENUE_COL = "Item Revenue"

WEEKDAY_ORDER = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]


def to_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    """把某列转成数值列并返回**新 Series**，不修改 df。

    ERROR / UNKNOWN 等脏值一律变 NaN；列不存在时返回一列 NaN，
    保证下游 groupby / sum 不会 KeyError。

    重要：这是纯函数，绝不碰传入的 DataFrame。
    要写回原表必须显式赋值，例如：
        df[col] = to_numeric(df, col)
    """
    if col not in df.columns:
        return pd.Series(float("nan"), index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def to_datetime(df: pd.DataFrame, col: str) -> pd.Series:
    """把某列安全转成日期列；格式错误 / 非法日期一律变 NaT。"""
    if col not in df.columns:
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    return pd.to_datetime(df[col], errors="coerce")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """补齐 4 个衍生列，返回新的 DataFrame（不修改入参）。

    对空 DataFrame / None 安全：返回带空衍生列的空表。
    """
    if df is None:
        cols = [DAY_COL, MONTH_COL, WEEKEND_COL, REVENUE_COL]
        return pd.DataFrame(columns=cols)

    out = df.copy()                  # 副本：入参 df 绝不会被改
    qty = to_numeric(out, QTY_COL)
    price = to_numeric(out, PRICE_COL)
    out[TOTAL_COL] = to_numeric(out, TOTAL_COL)   # 写回的是副本
    dates = to_datetime(out, DATE_COL)

    out[DAY_COL] = dates.dt.day_name()
    out[MONTH_COL] = dates.dt.month

    dow = dates.dt.dayofweek
    # 日期缺失时是 NA，而不是被误判成 False
    out[WEEKEND_COL] = dow.ge(5).astype("boolean").where(dow.notna())

    out[REVENUE_COL] = qty * price
    return out


def cross_check_revenue(df: pd.DataFrame, tol: float = 0.01) -> dict:
    """交叉验证 Total Spent 与 Quantity x Price Per Unit 是否对得上。

    返回 {"rows", "comparable", "mismatched", "mismatch_rate", "abs_diff_sum"}，
    用于汇报时量化"脏数据里有多少条金额是错的"。空输入返回全 0。
    """
    empty = {
        "rows": 0, "comparable": 0, "mismatched": 0,
        "mismatch_rate": 0.0, "abs_diff_sum": 0.0,
    }
    if df is None or len(df) == 0:
        return empty

    qty = to_numeric(df, QTY_COL)
    price = to_numeric(df, PRICE_COL)
    total = to_numeric(df, TOTAL_COL)

    diff = (total - qty * price).abs()
    comparable_mask = diff.notna()
    comparable = int(comparable_mask.sum())
    mismatched = int((diff > tol).sum())

    return {
        "rows": int(len(df)),
        "comparable": comparable,
        "mismatched": mismatched,
        "mismatch_rate": (round(mismatched / comparable, 4)
                          if comparable else 0.0),
        "abs_diff_sum": round(float(diff[comparable_mask].sum()), 2),
    }