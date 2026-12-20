# -*- coding: utf-8 -*-
"""统计指标（analysis 层 / 成员 C）。

输入约定：只接收 B（core/coffee_dataset.py -> clean()）清洗后的 DataFrame：
    * Quantity / Price Per Unit / Total Spent 为数值 dtype；
    * Transaction Date 为 datetime64；
    * Item / Payment Method / Location 已按 B 的规则归一化。

本模块不实现任何数据清洗规则（不替换脏值、不补价、不填充分类列）：
    * 唯一例外是 summary() 兼容 B 清洗前的原始 Total Spent 列时，复用
      B 的 core.validators.normalize_text 进行只读解析（不定义 C 自己的规则）；
    * 字段口径校验统一复用 B 的 core.validators / Total_Mismatch 列。

返回 dict 或 DataFrame，不依赖 PyQt6、不 import pyplot、不做 IO。
对外暴露的函数：
    summary(df)                -> dict      总销售额 / 总订单数 / 平均客单价
    sales_by_item(df)          -> DataFrame 品类销售额汇总（降序）
    sales_by_dayofweek(df)     -> DataFrame 按星期汇总（Mon..Sun 固定顺序）
    payment_method_ratio(df)   -> DataFrame 支付方式占比
    top_items(df, n=5)         -> DataFrame 销售额 Top N 品类
    aggregate_stats(df, n=5)   -> DataFrame 上述四个统计结果合并表（含标题行）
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
    DAY_COL, ITEM_COL, PAYMENT_COL, QTY_COL, TOTAL_COL, WEEKDAY_ORDER,
    add_features,
)
from core.validators import normalize_text  # noqa: E402


def _numeric_or_empty(df: pd.DataFrame | None, cols: list[str]) -> bool:
    """检查输入是否为空或缺少必需的数值列（B 清洗后的列必须为数值 dtype）。"""
    if df is None or len(df) == 0:
        return False
    return all(c in df.columns and pd.api.types.is_numeric_dtype(df[c])
               for c in cols)


def summary(df: pd.DataFrame) -> dict:
    """总销售额 / 总订单数 / 平均客单价。

    total_sales      有效 Total Spent 之和
    total_orders     订单数 = 行数
    avg_order_value  平均客单价 = total_sales / total_orders（空数据为 None）
    valid_rows       Total Spent 非空的行数

    已清洗的数值列直接统计；若传入 B 清洗前的原始表，Total Spent 的解析
    复用 core.validators.normalize_text（与 B 口径一致），不自定义脏值规则。
    """
    empty = {
        "total_sales": 0.0, "total_orders": 0,
        "avg_order_value": None, "valid_rows": 0,
    }
    if df is None or len(df) == 0 or TOTAL_COL not in df.columns:
        return empty

    total = df[TOTAL_COL]
    if not pd.api.types.is_numeric_dtype(total):
        total = pd.to_numeric(normalize_text(total), errors="coerce")

    valid = total.notna()
    total_sales = float(total[valid].sum())
    total_orders = int(len(df))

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
    仅接受 B 清洗后的数值列；未清洗数据返回空表。
    """
    cols = ["Item", "Revenue", "Orders", "Quantity"]
    if (not _numeric_or_empty(df, [TOTAL_COL, QTY_COL])
            or ITEM_COL not in df.columns):
        return pd.DataFrame(columns=cols)

    grp = df.groupby(ITEM_COL, dropna=True)
    out = pd.DataFrame({
        "Revenue": grp[TOTAL_COL].sum(),
        "Orders": grp.size(),
        "Quantity": grp[QTY_COL].sum(),
    }).reset_index()
    return out[cols].sort_values(
        "Revenue", ascending=False, ignore_index=True)


def sales_by_dayofweek(df: pd.DataFrame) -> pd.DataFrame:
    """按星期汇总销售额，顺序固定 Monday -> Sunday（画折线图用）。

    返回列：Day of Week / Revenue / Orders。
    日期衍生列由 features.add_features 基于 B 清洗后的 datetime64 列生成。
    """
    cols = ["Day of Week", "Revenue", "Orders"]
    if not _numeric_or_empty(df, [TOTAL_COL]):
        return pd.DataFrame(columns=cols)

    work = add_features(df)
    if work[DAY_COL].isna().all():
        return pd.DataFrame(columns=cols)

    grp = work.groupby(DAY_COL, dropna=True)
    out = pd.DataFrame({
        "Revenue": grp[TOTAL_COL].sum(),
        "Orders": grp.size(),
    }).reset_index()

    known = [d for d in WEEKDAY_ORDER if d in set(out[DAY_COL])]
    out[DAY_COL] = pd.Categorical(
        out[DAY_COL], categories=known, ordered=True)
    out = out.sort_values(DAY_COL)
    out[DAY_COL] = out[DAY_COL].astype(str)
    return out[cols].reset_index(drop=True)


def payment_method_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """支付方式占比。

    返回列：Payment Method / Orders / Ratio（Ratio 为占比，0-1）。
    Payment Method 的归一化由 B 负责（Cash / Credit Card / Digital Wallet 等），
    本函数不再做任何替换/填充。
    """
    cols = ["Payment Method", "Orders", "Ratio"]
    if df is None or len(df) == 0 or PAYMENT_COL not in df.columns:
        return pd.DataFrame(columns=cols)

    counts = df[PAYMENT_COL].value_counts(dropna=False)
    out = pd.DataFrame({
        "Payment Method": counts.index.astype(str),
        "Orders": counts.values,
    })
    total_orders = int(out["Orders"].sum())
    out["Ratio"] = ((out["Orders"] / total_orders).round(4)
                    if total_orders else 0.0)
    return out[cols]


def top_items(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """销售额 Top N 品类。"""
    if n is None or n <= 0:
        return pd.DataFrame(columns=["Item", "Revenue", "Orders", "Quantity"])
    return sales_by_item(df).head(n)


# aggregate_stats 的输出列：不同子表的分类列统一映射到“项目”列，
# 不适用当前子表的数值列留空字符串，便于 QTableView 直接展示。
AGGREGATED_COLUMNS = ["统计方法", "项目", "Revenue", "Orders", "Quantity", "Ratio"]


def _section_rows(
    label: str,
    table: pd.DataFrame,
    key_col: str,
) -> list[dict]:
    """把单个子表转成“标题行 + 数据行”的字典列表。"""
    header = {col: "" for col in AGGREGATED_COLUMNS}
    header["统计方法"] = label
    rows = [header]
    if table is None or table.empty:
        return rows

    for record in table.to_dict("records"):
        row = {col: "" for col in AGGREGATED_COLUMNS}
        row["项目"] = record.get(key_col, "")
        for col in ("Revenue", "Orders", "Quantity", "Ratio"):
            if col in record:
                row[col] = record[col]
        rows.append(row)
    return rows


def aggregate_stats(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """把四个统计结果聚合为一张带分组标题行的明细表。

    聚合顺序：sales_by_item -> sales_by_dayofweek ->
    payment_method_ratio -> top_items。
    每个子表之前插入一行，第一列“统计方法”写明该子表使用的统计函数
    与含义，其余列为空；子表数据行的“统计方法”为空，
    Item / Day of Week / Payment Method 统一放入“项目”列。

    返回列：统计方法 / 项目 / Revenue / Orders / Quantity / Ratio。
    空表 / None 返回空结果。
    """
    cols = AGGREGATED_COLUMNS
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)

    rows: list[dict] = []
    rows.extend(_section_rows(
        "按品类汇总销售额（按 Revenue 降序）",
        sales_by_item(df), "Item"))
    rows.extend(_section_rows(
        "按星期汇总销售额（Monday -> Sunday）",
        sales_by_dayofweek(df), "Day of Week"))
    rows.extend(_section_rows(
        "支付方式订单占比",
        payment_method_ratio(df), "Payment Method"))
    rows.extend(_section_rows(
        f"top_items(n={n})：销售额 Top {n} 品类",
        top_items(df, n), "Item"))
    return pd.DataFrame(rows, columns=cols)


def compare_sales(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> dict:
    """清洗前后对比：销售额、订单数各自变化了多少。

    汇报时用来说明"清洗到底值多少钱"。
    df_raw 为 B 清洗前的原始表（summary 中 Total Spent 按 B 的 normalize_text
    口径解析，脏值自动跳过）；df_clean 为 B clean() 的输出。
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
