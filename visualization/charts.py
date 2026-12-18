# -*- coding: utf-8 -*-
"""图表工厂（visualization 层 / 成员 C）。

原则：
    * 只用 matplotlib.figure.Figure，禁止 import matplotlib.pyplot as plt
      （pyplot 是全局状态，会和 PyQt6 抢事件循环导致 GUI 崩溃）。
    * 每个工厂函数收一个 DataFrame，吐一个 Figure；不创建 QApplication、
      不创建 QMainWindow、不碰任何 Qt 窗口对象，交给 A 注入 ChartPanel。
    * 标签统一用英文，避免中文字体缺失导致的方块乱码。
    * 空 DataFrame / None 一律返回带 "No data" 提示的空图，不抛异常。
"""

from __future__ import annotations

import os
import sys

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from analysis.features import DAY_COL  # noqa: E402
from analysis.stats import (  # noqa: E402
    payment_method_ratio, sales_by_dayofweek, sales_by_item,
)

FIGSIZE = (6, 4)
DPI = 150
MAX_BARS = 12          # 柱状图最多显示前 12 个品类，其余合并成 Other

BLUE = "#5B8FF9"
GREEN = "#5AD8A6"
ORANGE = "#F6BD16"
GRAY = "#888888"


def _empty_figure(message: str = "No data") -> Figure:
    """空数据时返回的提示图。"""
    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, message, ha="center", va="center",
            fontsize=14, color=GRAY)
    ax.set_axis_off()
    return fig


def build_item_bar(df) -> Figure:
    """品类销售额柱状图。

    最多显示销售额前 12 个品类，其余合并成一个 "Other" 柱子，
    避免品类被清洗前的脏值（大小写变体、ERROR、UNKNOWN）撑爆横轴。
    """
    data = sales_by_item(df)
    if data is None or data.empty:
        return _empty_figure()

    if len(data) > MAX_BARS:
        head = data.head(MAX_BARS).copy()
        tail = data.iloc[MAX_BARS:]
        other = pd.DataFrame([{
            "Item": "Other",
            "Revenue": float(tail["Revenue"].sum()),
            "Orders": int(tail["Orders"].sum()),
            "Quantity": float(tail["Quantity"].sum()),
        }])
        data = pd.concat([head, other], ignore_index=True)

    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    ax.bar(data["Item"].astype(str).tolist(),
           data["Revenue"].tolist(), color=BLUE)
    ax.set_title("Revenue by Item")
    ax.set_xlabel("Item")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=45)
    if len(data) > 8:
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return fig


def build_trend_by_day(df) -> Figure:
    """星期销售额趋势折线图（Mon -> Sun）。"""
    data = sales_by_dayofweek(df)
    if data is None or data.empty:
        return _empty_figure()

    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    ax.plot(data["Day of Week"].tolist(), data["Revenue"].tolist(),
            marker="o", color=GREEN, linewidth=2)
    ax.set_title("Revenue by Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Revenue")
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    return fig


def build_payment_pie(df) -> Figure:
    """支付方式占比饼图。"""
    data = payment_method_ratio(df)
    if data is None or data.empty:
        return _empty_figure()

    fig = Figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)
    ax.pie(data["Orders"].tolist(),
           labels=data["Payment Method"].astype(str).tolist(),
           autopct="%1.1f%%", startangle=90)
    ax.set_title("Payment Method Share")
    fig.tight_layout()
    return fig


# 图表工厂注册表：给 A 一个"名字 -> 工厂"的入口，A 按下拉框/按钮取。
CHART_BUILDERS = {
    "item_bar": build_item_bar,
    "trend_by_day": build_trend_by_day,
    "payment_pie": build_payment_pie,
}


def build_chart(name: str, df) -> Figure:
    """按名字取图表工厂。未知名字返回提示图，不抛异常。"""
    builder = CHART_BUILDERS.get(name)
    if builder is None:
        return _empty_figure(f"Unknown chart: {name}")
    return builder(df)


def save_figure(fig: Figure, path: str) -> str:
    """把 Figure 存成静态 png（现场 GUI 出问题时的备用图）。

    显式使用 Agg 画布，不改全局 backend，也不 import pyplot，
    因此在 GUI 进程里调用也不会影响 PyQt6 的事件循环。
    """
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    canvas = FigureCanvasAgg(fig)
    canvas.print_figure(path, dpi=DPI, facecolor="white")
    return path
