from __future__ import annotations

import pandas as pd

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from core import CoffeeSalesDataset, DatasetLoadError
from MainWindow import MainWindow
from table_model import PandasTableModel
from analysis import summary,aggregate_stats
from visualization import ChartBuilder
__all__ = ["AppController"]


class AppController:
    """GUI 接线层：只负责弹窗、读文件、刷新面板，不写业务规则。"""

    def __init__(self, win: MainWindow) -> None:
        self.win = win
        self.ds: CoffeeSalesDataset | None = None
        self.df: pd.DataFrame | None = None
        self.cleaned_df: pd.DataFrame | None = None
        self.report: dict | None = None
        self.builder: ChartBuilder | None = None
        self.canvas = None
        self.toolbar = None
        win.importRequested.connect(self.on_import)
        win.cleanRequested.connect(self.on_clean)
        win.analyzeRequested.connect(self.on_analyze)
        win.plotRequested.connect(self.on_plot)
        win.chart_panel.chartChanged.connect(self.on_chart_changed)

    def on_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self.win,
            "选择数据文件",
            "",
            "CSV 文件 (*.csv)",
        )
        if not path:
            return
        try:
            ds = CoffeeSalesDataset.load(path)
            df = ds.data
            self.ds = ds
            self.df = df
            self.cleaned_df = None
            self.report = None
            self.builder = None
            self.canvas = None
            self.toolbar = None
            self.win.stats_panel.clear()
            self.win.chart_panel.clear_canvas()
            self.win.data_panel.set_preview_model(PandasTableModel(df))
            self.win.data_panel.set_shape(*df.shape)
            profile = self._build_profile(df).reset_index()
            self.win.data_panel.set_data_profile(PandasTableModel(profile))
            self.win.statusBar().showMessage(
                f"已导入 {path}（{df.shape[0]} 行 × {df.shape[1]} 列）"
            )
        except DatasetLoadError as exc:
            QMessageBox.critical(self.win, "导入失败", f"无法读取文件：\n{exc}")
        except Exception as exc:
            QMessageBox.critical(self.win, "导入失败", f"未知错误：\n{exc}")

    def on_clean(self) -> None:
        if self.df is None:
            QMessageBox.information(self.win, "提示", "请先导入数据。")
            return
        cleaned, report = self.ds.clean()
        self.cleaned_df = cleaned
        self.win.data_panel.set_preview_model(PandasTableModel(cleaned))
        self.win.data_panel.set_shape(*cleaned.shape)
        profile = self._build_profile(cleaned).reset_index()
        self.win.data_panel.set_data_profile(PandasTableModel(profile))
        self.report = report
        # 若图表已经创建，清洗后按当前下拉框选择刷新同一画布
        if self.canvas is not None and self.builder is not None:
            try:
                self.builder = ChartBuilder(cleaned)
                self.builder.switch_chart(
                    self.canvas,
                    self.toolbar,
                    self.win.chart_panel.current_chart(),
                )
            except Exception as exc:
                QMessageBox.critical(
                    self.win, "绘图失败", f"刷新图表失败：\n{exc}"
                )
        QMessageBox.information(self.win, "提示", "已完成清洗。")

    def on_analyze(self) -> None:
        if self.df is None:
            QMessageBox.information(self.win, "提示", "请先导入数据。")
            return
        if self.cleaned_df is None:
            QMessageBox.information(self.win, "提示", "请先清洗数据。")
            return
        self.win.show_stats()
        ds = summary(self.cleaned_df)
        ds_topd= pd.DataFrame(ds,index=[0])
        self.win.stats_panel.set_summary_model(PandasTableModel(ds_topd))
        ds1 = aggregate_stats(self.cleaned_df)
        self.win.stats_panel.set_detail_model(PandasTableModel(ds1))
        QMessageBox.information(self.win, "提示", "已完成统计分析")

    def on_plot(self) -> None:
        if self.df is None:
            QMessageBox.information(self.win, "提示", "请先导入数据。")
            return
        if self.cleaned_df is None:
            QMessageBox.information(self.win, "提示", "请先清洗数据。")
            return
        try:
            self.builder = ChartBuilder(self.cleaned_df)
            chart_name = self.win.chart_panel.current_chart()
            if self.canvas is None or self.toolbar is None:
                self.canvas, self.toolbar = self.builder.build_qtagg(
                    chart_name,
                    parent=self.win.chart_panel,
                )
                self.win.chart_panel.set_canvas(self.canvas, self.toolbar)
            else:
                self.builder.switch_chart(
                    self.canvas, self.toolbar, chart_name)
            self.win.show_chart()
            self.win.statusBar().showMessage(
                f"当前图表：{self.win.chart_panel.current_label()}"
            )
        except Exception as exc:
            QMessageBox.critical(
                self.win, "绘图失败", f"无法绘制图表：\n{exc}"
            )

    def on_chart_changed(self, chart_name: str) -> None:
        """下拉框切换图表：在同一画布上重绘，不重建 QTAgg 控件。"""
        if self.cleaned_df is None:
            return
        if self.builder is None or self.canvas is None or self.toolbar is None:
            return
        try:
            self.builder.switch_chart(
                self.canvas, self.toolbar, chart_name)
            self.win.show_chart()
            self.win.statusBar().showMessage(
                f"当前图表：{self.win.chart_panel.current_label()}"
            )
        except Exception as exc:
            QMessageBox.critical(
                self.win, "绘图失败", f"切换图表失败：\n{exc}"
            )
    @staticmethod
    def _build_profile(df: pd.DataFrame, max_unique: int = 10) -> pd.DataFrame:
        records = []
        for col in df.columns:
            s = df[col]
            uniques = pd.unique(s.dropna())
            shown = ", ".join(map(str, uniques[:max_unique]))
            if len(uniques) > max_unique:
                shown += f" ... (共{len(uniques)}个)"

            records.append({
                "列名": col,
                "dtype": str(s.dtype),
                "非空数": int(s.notna().sum()),
                "缺失数": int(s.isna().sum()),
                "唯一值数": int(s.nunique(dropna=True)),
                "唯一值示例": shown,
            })
        return pd.DataFrame(records).set_index("列名")