# -*- coding: utf-8 -*-
"""图表工厂（visualization 层 / 成员 C）。

原则：
    * 只用 matplotlib.figure.Figure，禁止 import matplotlib.pyplot as plt
      （pyplot 是全局状态，会和 PyQt6 抢事件循环导致 GUI 崩溃）。
    * ChartBuilder 收一个 B 清洗后的 DataFrame，吐一个 Figure；可用
      to_qtagg()/build_qtagg() 包装成 QTAgg 画布 + 导航工具栏，但不创建
      QApplication、不创建 QMainWindow，由 A 注入 ChartPanel。
    * 单页面切换视图（方案二）：ChartBuilder 提供 draw_*() 向已有 Axes 绘制，
      render() / switch_chart() 在同一个 Figure / Canvas 上 figure.clear()
      后重绘，再由 canvas.draw_idle() 刷新，不重建 Qt 控件。
    * 图表层不做数据清洗，输入数据由 B 的 clean() 清洗后提供。
    * 标签统一用英文，避免中文字体缺失导致的方块乱码。
    * 空 DataFrame / None 一律返回带 "No data" 提示的空图，不抛异常。
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

if TYPE_CHECKING:
    from matplotlib.backends.backend_qtagg import (
        FigureCanvasQTAgg,
        NavigationToolbar2QT,
    )
    from PyQt6.QtWidgets import QWidget

from analysis.stats import (  # noqa: E402
    payment_method_ratio, sales_by_dayofweek, sales_by_item,
)


class ChartBuilder:
    """图表构建器：ChartBuilder -> Figure / QTAgg 画布（不依赖 pyplot）。

    支持三种用法：

    1. 返回独立 Figure（原有接口）::

        builder = ChartBuilder(cleaned_df)
        fig1 = builder.build("item_bar")
        fig2 = builder.build("trend_by_day")

    2. 向指定 Axes 绘制（便于多子图或单画布重绘）::

        builder.draw("item_bar", ax, cleaned_df)

    3. 单 Figure / 单 Canvas 清空重绘切换视图::

        fig = builder.render(figure, "trend_by_day", cleaned_df)
        fig = builder.switch_chart(canvas, toolbar, "payment_pie")
    """

    FIGSIZE = (6, 4)
    DPI = 150
    MAX_BARS = 12          # 柱状图最多显示前 12 个品类，其余合并成 Other

    BLUE = "#5B8FF9"
    GREEN = "#5AD8A6"
    ORANGE = "#F6BD16"
    GRAY = "#888888"

    # 图表名 -> 实例方法名
    CHART_METHODS = {
        "item_bar": "build_item_bar",
        "trend_by_day": "build_trend_by_day",
        "payment_pie": "build_payment_pie",
    }
    DRAW_METHODS = {
        "item_bar": "draw_item_bar",
        "trend_by_day": "draw_trend_by_day",
        "payment_pie": "draw_payment_pie",
    }

    def __init__(self, df: pd.DataFrame | None = None) -> None:
        self.df = df

    # ------------------------------------------------------------ 内部辅助
    def _resolve_df(self, df: pd.DataFrame | None) -> pd.DataFrame | None:
        return self.df if df is None else df

    def _draw_message(self, ax: Axes, message: str = "No data") -> None:
        """在指定 Axes 上显示提示文字（无数据/未知图表时使用）。"""
        ax.text(0.5, 0.5, message, ha="center", va="center",
                fontsize=14, color=self.GRAY,
                transform=ax.transAxes)
        ax.set_axis_off()

    def _empty_figure(self, message: str = "No data") -> Figure:
        """空数据时返回的提示图。"""
        fig = Figure(figsize=self.FIGSIZE)
        ax = fig.add_subplot(111)
        self._draw_message(ax, message)
        return fig

    # ------------------------------------------------------------ 向 Axes 绘制
    def draw_item_bar(
        self,
        ax: Axes,
        df: pd.DataFrame | None = None,
    ) -> None:
        """在指定 Axes 上绘制品类销售额柱状图。

        最多显示销售额前 12 个品类，其余合并成一个 "Other" 柱子，
        避免品类过多撑爆横轴。
        """
        data = sales_by_item(self._resolve_df(df))
        if data is None or data.empty:
            self._draw_message(ax)
            return

        if len(data) > self.MAX_BARS:
            head = data.head(self.MAX_BARS).copy()
            tail = data.iloc[self.MAX_BARS:]
            other = pd.DataFrame([{
                "Item": "Other",
                "Revenue": float(tail["Revenue"].sum()),
                "Orders": int(tail["Orders"].sum()),
                "Quantity": float(tail["Quantity"].sum()),
            }])
            data = pd.concat([head, other], ignore_index=True)

        ax.bar(data["Item"].astype(str).tolist(),
               data["Revenue"].tolist(), color=self.BLUE)
        ax.set_title("Revenue by Item")
        ax.set_xlabel("Item")
        ax.set_ylabel("Revenue")
        ax.tick_params(axis="x", rotation=45)
        if len(data) > 8:
            ax.tick_params(axis="x", labelsize=8)

    def draw_trend_by_day(
        self,
        ax: Axes,
        df: pd.DataFrame | None = None,
    ) -> None:
        """在指定 Axes 上绘制星期销售额趋势折线图（Mon -> Sun）。"""
        data = sales_by_dayofweek(self._resolve_df(df))
        if data is None or data.empty:
            self._draw_message(ax)
            return

        ax.plot(data["Day of Week"].tolist(), data["Revenue"].tolist(),
                marker="o", color=self.GREEN, linewidth=2)
        ax.set_title("Revenue by Day of Week")
        ax.set_xlabel("Day of Week")
        ax.set_ylabel("Revenue")
        ax.grid(alpha=0.3, linestyle="--")

    def draw_payment_pie(
        self,
        ax: Axes,
        df: pd.DataFrame | None = None,
    ) -> None:
        """在指定 Axes 上绘制支付方式占比饼图。"""
        data = payment_method_ratio(self._resolve_df(df))
        if data is None or data.empty:
            self._draw_message(ax)
            return

        ax.pie(data["Orders"].tolist(),
               labels=data["Payment Method"].astype(str).tolist(),
               autopct="%1.1f%%", startangle=90)
        ax.set_title("Payment Method Share")

    def draw(
        self,
        name: str,
        ax: Axes,
        df: pd.DataFrame | None = None,
    ) -> None:
        """在指定 Axes 上绘制指定名称的图表；未知名字显示提示文字。"""
        method_name = self.DRAW_METHODS.get(name)
        if method_name is None:
            self._draw_message(ax, f"Unknown chart: {name}")
            return
        getattr(self, method_name)(ax, df)

    # ------------------------------------------------------------ 构建新 Figure
    def build_item_bar(self, df: pd.DataFrame | None = None) -> Figure:
        """品类销售额柱状图（返回新 Figure）。"""
        fig = Figure(figsize=self.FIGSIZE)
        ax = fig.add_subplot(111)
        self.draw_item_bar(ax, df)
        fig.tight_layout()
        return fig

    def build_trend_by_day(self, df: pd.DataFrame | None = None) -> Figure:
        """星期销售额趋势折线图（Mon -> Sun，返回新 Figure）。"""
        fig = Figure(figsize=self.FIGSIZE)
        ax = fig.add_subplot(111)
        self.draw_trend_by_day(ax, df)
        fig.tight_layout()
        return fig

    def build_payment_pie(self, df: pd.DataFrame | None = None) -> Figure:
        """支付方式占比饼图（返回新 Figure）。"""
        fig = Figure(figsize=self.FIGSIZE)
        ax = fig.add_subplot(111)
        self.draw_payment_pie(ax, df)
        fig.tight_layout()
        return fig

    def build(self, name: str, df: pd.DataFrame | None = None) -> Figure:
        """按名字取图表工厂。未知名字返回提示图，不抛异常。"""
        method_name = self.CHART_METHODS.get(name)
        if method_name is None:
            return self._empty_figure(f"Unknown chart: {name}")
        return getattr(self, method_name)(df)

    @classmethod
    def chart_names(cls) -> list[str]:
        """返回支持的图表名列表。"""
        return list(cls.CHART_METHODS)

    # ------------------------------------------------------------ 单 Figure 重绘
    def render(
        self,
        figure: Figure,
        name: str,
        df: pd.DataFrame | None = None,
    ) -> Figure:
        """在同一个 Figure 上清空并重绘指定图表（方案二）。

        使用 matplotlib 方法 figure.clear() + add_subplot() 切换视图，
        不清空画布对象本身；返回传入的 Figure，便于链式调用。
        """
        figure.clear()
        ax = figure.add_subplot(111)
        self.draw(name, ax, df)
        figure.tight_layout()
        return figure

    # ------------------------------------------------------------ Qt 嵌入
    def to_qtagg(
        self,
        fig: Figure,
        parent: QWidget | None = None,
    ) -> tuple[FigureCanvasQTAgg, NavigationToolbar2QT]:
        """把 Figure 包装成 QTAgg 画布和导航工具栏。

        返回 ``(canvas, toolbar)``，可直接交给 A 的
        ``ChartPanel.set_canvas(canvas, toolbar)`` 注入显示。
        本方法不创建 QApplication / QMainWindow；调用前应由 A 保证
        QApplication 已创建。QTAgg 后端在此处才延迟导入，避免 CLI
        只生成静态图时强制加载 Qt。
        """
        from matplotlib.backends.backend_qtagg import (
            FigureCanvasQTAgg, NavigationToolbar2QT,
        )

        canvas = FigureCanvasQTAgg(fig)
        toolbar = NavigationToolbar2QT(canvas, parent)
        return canvas, toolbar

    def build_qtagg(
        self,
        name: str,
        df: pd.DataFrame | None = None,
        parent: QWidget | None = None,
    ) -> tuple[FigureCanvasQTAgg, NavigationToolbar2QT]:
        """构建指定名称的图表，并包装成 QTAgg 画布 + 导航工具栏。"""
        fig = self.build(name, df)
        return self.to_qtagg(fig, parent)

    @staticmethod
    def _reset_toolbar(toolbar: NavigationToolbar2QT | None) -> None:
        """切换图表后清空导航历史并刷新工具栏按钮状态。"""
        if toolbar is None:
            return
        nav_stack = getattr(toolbar, "_nav_stack", None)
        clear = getattr(nav_stack, "clear", None)
        if callable(clear):
            clear()
        set_history = getattr(toolbar, "set_history_buttons", None)
        if callable(set_history):
            set_history()
        update = getattr(toolbar, "update", None)
        if callable(update):
            update()

    def render_qtagg(
        self,
        canvas: FigureCanvasQTAgg,
        toolbar: NavigationToolbar2QT | None,
        name: str,
        df: pd.DataFrame | None = None,
    ) -> Figure:
        """在已有 QTAgg 画布上切换图表视图（方案二：单 canvas 复用）。

        清空 canvas.figure 后重绘目标图表，重置工具栏历史并调用
        canvas.draw_idle()，不创建新的 canvas / toolbar。
        """
        figure = self.render(canvas.figure, name, df)
        self._reset_toolbar(toolbar)
        canvas.draw_idle()
        return figure

    def switch_chart(
        self,
        canvas: FigureCanvasQTAgg,
        toolbar: NavigationToolbar2QT | None,
        name: str,
        df: pd.DataFrame | None = None,
    ) -> Figure:
        """``render_qtagg`` 的语义化别名，用于切换单画布中的图表视图。"""
        return self.render_qtagg(canvas, toolbar, name, df)

    @staticmethod
    def _unique_path(path: str) -> str:
        """目标文件已存在时，生成带递增序号的路径，避免覆盖旧图。"""
        if not os.path.exists(path):
            return path
        base, ext = os.path.splitext(path)
        index = 1
        candidate = f"{base}_{index}{ext}"
        while os.path.exists(candidate):
            index += 1
            candidate = f"{base}_{index}{ext}"
        return candidate

    def save(self, fig: Figure, path: str) -> str:
        """把 Figure 存成静态 png（现场 GUI 出问题时的备用图）。

        若同名文件已存在，自动改用 ``<name>_1.png``、``<name>_2.png`` 等
        不重复文件名，返回实际写入的路径。

        显式使用 Agg 画布，不改全局 backend，也不 import pyplot，
        因此在 GUI 进程里调用也不会影响 PyQt6 的事件循环。
        """
        target = self._unique_path(path)
        folder = os.path.dirname(os.path.abspath(target))
        os.makedirs(folder, exist_ok=True)
        canvas = FigureCanvasAgg(fig)
        canvas.print_figure(target, dpi=self.DPI, facecolor="white")
        return target


# ------------------------------------------------------------ 兼容旧接口
# 规划书 2.3 冻结的 charts.build_item_bar(df) -> Figure 等函数式接口保留为
# 薄包装，内部全部委托给 ChartBuilder，避免已有调用方（A / main.py / 测试）失效。
def build_item_bar(df) -> Figure:
    return ChartBuilder(df).build_item_bar()


def build_trend_by_day(df) -> Figure:
    return ChartBuilder(df).build_trend_by_day()


def build_payment_pie(df) -> Figure:
    return ChartBuilder(df).build_payment_pie()


def build_chart(name: str, df) -> Figure:
    return ChartBuilder(df).build(name)


def draw_chart(name: str, ax: Axes, df) -> None:
    """在已有 Axes 上绘制指定图表。"""
    ChartBuilder(df).draw(name, ax)


def render_chart(figure: Figure, name: str, df=None) -> Figure:
    """在同一个 Figure 上清空后重绘指定图表。"""
    return ChartBuilder(df).render(figure, name)


def save_figure(fig: Figure, path: str) -> str:
    return ChartBuilder().save(fig, path)


def to_qtagg(
    fig: Figure,
    parent: QWidget | None = None,
) -> tuple[FigureCanvasQTAgg, NavigationToolbar2QT]:
    """兼容函数式调用：把 Figure 包装成 QTAgg 画布 + 导航工具栏。"""
    return ChartBuilder().to_qtagg(fig, parent)


def build_qtagg(
    name: str,
    df,
    parent: QWidget | None = None,
) -> tuple[FigureCanvasQTAgg, NavigationToolbar2QT]:
    """兼容函数式调用：构建图表并包装成 QTAgg 画布 + 导航工具栏。"""
    return ChartBuilder().build_qtagg(name, df, parent)


def switch_chart(
    canvas: FigureCanvasQTAgg,
    toolbar: NavigationToolbar2QT | None,
    name: str,
    df=None,
) -> Figure:
    """在已有 QTAgg 画布上切换图表视图（单 canvas 清空重绘）。"""
    return ChartBuilder(df).switch_chart(canvas, toolbar, name)


# 图表工厂注册表：名字 -> 工厂函数（兼容旧的字典用法）。
CHART_BUILDERS = {
    "item_bar": build_item_bar,
    "trend_by_day": build_trend_by_day,
    "payment_pie": build_payment_pie,
}
