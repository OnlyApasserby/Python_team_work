# -*- coding: utf-8 -*-
"""统计指标（analysis 层 / 成员 C）。

所有函数只接收"已清洗"的 DataFrame，返回 dict 或 DataFrame，
不依赖 PyQt6、不 import pyplot、不做 IO。

对外暴露的函数：
    summary(df)                -> dict      总销售额 / 总订单数 / 平均客单价
    sales_by_item(df)          -> DataFrame 品类销售额汇总（降序）
    sales_by_dayofweek(df)     -> DataFrame 按星期汇总（Mon..Sun 固定顺序）
    payment_method_ratio(df)   -> DataFrame 支付方式占比
    top_items(df, n=5)         -> DataFrame 销售额 Top N 品类
    compare_sales(raw, clean)  -> dict      清洗前后对比（汇报用）

统一约定：空 DataFrame / None 一律返回空结果，不抛异常。
"""

from __future__ import annotations

import os
import sys

import pandas as pd

# 让本文件既能被 `from analysis.stats import ...` 导入，
# 也能被直接运行或从别的目录导入（把工程根目录加进 sys.path）。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from analysis.features import (  # noqa: E402
    DAY_COL, ITEM_COL, PAYMENT_COL, TOTAL_COL, QTY_COL, WEEKDAY_ORDER,
    add_features, to_numeric,
)


def summary(df: pd.DataFrame) -> dict:
    """总销售额 / 总订单数 / 平均客单价。

    total_sales      有效 Total Spent 之和（脏值自动跳过）
    total_orders     订单数 = 行数
    avg_order_value  平均客单价 = total_sales / total_orders（空数据为 None）
    valid_rows       Total Spent 非空的行数
    """
    empty = {
        "total_sales": 0.0, "total_orders": 0,
        "avg_order_value": None, "valid_rows": 0,
    }
    if df is None or len(df) == 0:
        return empty

    work = df.copy()
    total = to_numeric(work, TOTAL_COL)
    valid = total.notna()
    total_sales = float(total[valid].sum())
    total_orders = int(len(work))

    return {
        "total_sales": round(total_sales, 2),
        "total_orders": total_orders,
        "avg_order_value": (round(total_sales / total_orders, 2)
                            if total_orders else None),
        "valid_rows": int(valid.sum()),
    }


def sales_by_item(df: pd.DataFrame) -> pd.DataFrame:
    """按品类汇总销售额。

    返回列：Item / Revenue / Orders / Quantity，按 Revenue 降序。
    """
    cols = ["Item", "Revenue", "Orders", "Quantity"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)

    work = df.copy()
    to_numeric(work, TOTAL_COL)
    to_numeric(work, QTY_COL)
    if ITEM_COL not in work.columns:
        return pd.DataFrame(columns=cols)

    grp = work.groupby(ITEM_COL, dropna=True)
    out = pd.DataFrame({
        "Revenue": grp[TOTAL_COL].sum(),
        "Orders": grp.size(),
        "Quantity": grp[QTY_COL].sum(),
    })
    out.index.name = "_item"          # 临时名，避免与已有列冲突
    out = out.reset_index().rename(columns={"_item": "Item"})
    return (out[cols]
            .sort_values("Revenue", ascending=False, ignore_index=True))


def sales_by_dayofweek(df: pd.DataFrame) -> pd.DataFrame:
    """按星期汇总销售额，顺序固定 Monday -> Sunday（画折线图用）。

    返回列：Day of Week / Revenue / Orders。
    """
    cols = ["Day of Week", "Revenue", "Orders"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)

    work = add_features(df)
    to_numeric(work, TOTAL_COL)
    if work[DAY_COL].isna().all():
        return pd.DataFrame(columns=cols)

    grp = work.groupby(DAY_COL, dropna=True)
    out = pd.DataFrame({
        "Revenue": grp[TOTAL_COL].sum(),
        "Orders": grp.size(),
    })
    out.index.name = "_day"           # 临时名，避免与已有列冲突
    out = out.reset_index().rename(columns={"_day": "Day of Week"})

    known = [d for d in WEEKDAY_ORDER if d in set(out["Day of Week"])]
    out["Day of Week"] = pd.Categorical(
        out["Day of Week"], categories=known, ordered=True)
    out = out.sort_values("Day of Week")
    out["Day of Week"] = out["Day of Week"].astype(str)
    return out[cols].reset_index(drop=True)


def payment_method_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """支付方式占比。

    返回列：Payment Method / Orders / Ratio（Ratio 为占比，0-1）。
    """
    cols = ["Payment Method", "Orders", "Ratio"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)

    work = df.copy()
    if PAYMENT_COL not in work.columns:
        return pd.DataFrame(columns=cols)

    s = work[PAYMENT_COL].astype("string").str.strip()
    # 空串 / 字符串 None / NaN 统一成 Unknown，避免饼图出现空切片
    s = s.replace({"": "Unknown", "None": "Unknown",
                   "none": "Unknown", "nan": "Unknown"})
    s = s.fillna("Unknown")

    counts = s.value_counts(dropna=False)
    out = pd.DataFrame({
        "Payment Method": counts.index.astype(str),
        "Orders": counts.values,
    })
    total_orders = int(out["Orders"].sum())
    out["Ratio"] = ((out["Orders"] / total_orders).round(4)
                     if total_orders else 0.0)
    return out.sort_values("Orders", ascending=False, ignore_index=True)


def top_items(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """销售额 Top N 品类。"""
    if n is None or n <= 0:
        return pd.DataFrame(columns=["Item", "Revenue", "Orders", "Quantity"])
    return sales_by_item(df).head(n)


def compare_sales(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> dict:
    """清洗前后对比：销售额、订单数各自变化了多少。

    汇报时用来说明"清洗到底值多少钱"。
    df_raw 可以是未清洗的原始表（ERROR / UNKNOWN 会自动跳过）。
    """
    before = summary(df_raw)
    after = summary(df_clean)
    return {
        "before": before,
        "after": after,
        "removed_orders": before["total_orders"] - after["total_orders"],
        "removed_sales": round(
            before["total_sales"] - after["total_sales"], 2),
        "sales_changed_pct": (
            round((after["total_sales"] - before["total_sales"])
                  / before["total_sales"] * 100, 2)
            if before["total_sales"] else 0.0
        ),
    }