# -*- coding: utf-8 -*-
"""衍生特征生成（analysis 层 / 成员 C）。

职责：从 B 清洗后的 DataFrame 生成统计与图表需要的衍生列：

    Day of Week   星期几（Monday ... Sunday）
    Month         月份（1-12）
    Is Weekend    是否周末（True / False，日期缺失时为 NA）
    Item Revenue  理论行价 = Quantity x Price Per Unit，与 Total Spent 交叉验证

约定：
    * 输入为 B（core/clean_rules.py）清洗后的 DataFrame：数值列为数值 dtype、
      Transaction Date 为 datetime64、分类列已按 B 的规则归一化。
    * 本模块不实现任何数据清洗/脏值替换逻辑；字段校验复用
      core.validators（total_mismatch_mask）。
    * 不做 IO，不依赖 PyQt6，不 import pyplot。
    * 列名集中在本模块顶部常量；B 改了清洗后的列名，只改这里。
    * 任何输入都不抛异常：空 DataFrame / None / 缺列 -> 空衍生列。
"""

from __future__ import annotations

import os
import sys

import pandas as pd

# 让本模块既能通过包导入，也能从别的目录直接导入（工程根目录加入 sys.path）。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.validators import total_mismatch_mask  # noqa: E402

# ---------------------------------------------------------------- 列名常量
# 与 core.validators.REQUIRED_COLUMNS 保持一致；B 若调整列名，只改这一段。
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


def _numeric_column(df: pd.DataFrame, col: str) -> bool:
    """判断列是否存在且为数值 dtype（不接受未清洗的字符串列）。"""
    return col in df.columns and pd.api.types.is_numeric_dtype(df[col])


def add_features(df: pd.DataFrame | None) -> pd.DataFrame:
    """补齐 4 个衍生列，返回新的 DataFrame（不修改入参）。

    只读取 B 清洗后的列：日期列已是 datetime64、数值列已是数值 dtype。
    未清洗的列不会被本层转换，对应衍生列置为缺失值。
    对空 DataFrame / None 安全：返回带空衍生列的空表。
    """
    cols = [DAY_COL, MONTH_COL, WEEKEND_COL, REVENUE_COL]
    if df is None:
        return pd.DataFrame(columns=cols)

    out = df.copy()                  # 副本：入参 df 绝不会被改

    # 日期衍生列：依赖 B 清洗后的 datetime64 列，本层不再解析字符串日期
    if (DATE_COL in out.columns
            and pd.api.types.is_datetime64_any_dtype(out[DATE_COL])):
        dates = out[DATE_COL]
        out[DAY_COL] = dates.dt.day_name()
        out[MONTH_COL] = dates.dt.month

        dow = dates.dt.dayofweek
        # 日期缺失时是 NA，而不是被误判成 False
        out[WEEKEND_COL] = dow.ge(5).astype("boolean").where(dow.notna())
    else:
        out[DAY_COL] = pd.Series(pd.NA, index=out.index, dtype="string")
        out[MONTH_COL] = pd.Series(
            float("nan"), index=out.index, dtype="float64")
        out[WEEKEND_COL] = pd.Series(pd.NA, index=out.index, dtype="boolean")

    # Item Revenue：直接使用 B 清洗后的数值列
    if _numeric_column(out, QTY_COL) and _numeric_column(out, PRICE_COL):
        out[REVENUE_COL] = out[QTY_COL] * out[PRICE_COL]
    else:
        out[REVENUE_COL] = pd.Series(
            float("nan"), index=out.index, dtype="float64")

    return out


def cross_check_revenue(df: pd.DataFrame, tol: float = 0.01) -> dict:
    """交叉验证 Total Spent 与 Quantity x Price Per Unit 是否对得上。

    对齐 B 的校验方式：
      * 优先使用 B 清洗时生成的 Total_Mismatch 列，口径与 B 的 report 一致；
      * 没有该列时调用 core.validators.total_mismatch_mask。
    只读取 B 清洗后的数值列，本模块不做任何清洗/转换。

    返回 {"rows", "comparable", "mismatched", "mismatch_rate", "abs_diff_sum"}；
    空输入 / 缺列 / 未清洗数据返回全 0（rows 除外）。
    """
    empty = {
        "rows": 0, "comparable": 0, "mismatched": 0,
        "mismatch_rate": 0.0, "abs_diff_sum": 0.0,
    }
    if df is None or len(df) == 0:
        return empty

    required = (QTY_COL, PRICE_COL, TOTAL_COL)
    if any(col not in df.columns for col in required):
        return {**empty, "rows": int(len(df))}
    if not all(pd.api.types.is_numeric_dtype(df[col]) for col in required):
        # 未经过 B 清洗的数据不在 analysis 层处理
        return {**empty, "rows": int(len(df))}

    qty = df[QTY_COL]
    price = df[PRICE_COL]
    total = df[TOTAL_COL]

    diff = (total - qty * price).abs()
    comparable_mask = diff.notna()
    comparable = int(comparable_mask.sum())

    if "Total_Mismatch" in df.columns:
        mismatch_mask = df["Total_Mismatch"].fillna(False).astype(bool)
    else:
        mismatch_mask = total_mismatch_mask(
            qty, price, total, tolerance=tol)
    mismatched = int(mismatch_mask.sum())

    return {
        "rows": int(len(df)),
        "comparable": comparable,
        "mismatched": mismatched,
        "mismatch_rate": (round(mismatched / comparable, 4)
                          if comparable else 0.0),
        "abs_diff_sum": round(float(diff[comparable_mask].sum()), 2),
    }
