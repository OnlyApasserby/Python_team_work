from __future__ import annotations

import pandas as pd

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from MainWindow import MainWindow
from table_model import PandasTableModel

__all__ = ["AppController"]


class AppController:
    """GUI 接线层：只负责弹窗、读文件、刷新面板，不写业务规则。"""

    def __init__(self, win: MainWindow) -> None:
        self.win = win
        self.df: pd.DataFrame | None = None
        win.importRequested.connect(self.on_import)
        win.cleanRequested.connect(self.on_clean)
        win.analyzeRequested.connect(self.on_analyze)
        win.plotRequested.connect(self.on_plot)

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
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
            except UnicodeDecodeError as e:
                QMessageBox.information(self.win,f"{e}非UTF-8编码格式")
                df = pd.read_csv(path, encoding="latin-1")
            self.df = df
            self.win.data_panel.set_preview_model(PandasTableModel(df))
            self.win.data_panel.set_shape(*df.shape)
            self.win.data_panel.set_columns(df.columns)
            self.win.data_panel.set_summary(f"已导入：{path}")
            self.win.statusBar().showMessage(
                f"已导入 {path}（{df.shape[0]} 行 × {df.shape[1]} 列）"
            )
        except Exception as exc:
            QMessageBox.critical(self.win, "导入失败", f"无法读取文件：\n{exc}")

    def on_clean(self) -> None:
        if self.df is None:
            QMessageBox.information(self.win, "提示", "请先导入数据。")
            return
        QMessageBox.information(self.win, "提示", "数据清洗模块尚未接入。")

    def on_analyze(self) -> None:
        if self.df is None:
            QMessageBox.information(self.win, "提示", "请先导入数据。")
            return
        QMessageBox.information(self.win, "提示", "统计分析模块尚未接入。")

    def on_plot(self) -> None:
        if self.df is None:
            QMessageBox.information(self.win, "提示", "请先导入数据。")
            return
        QMessageBox.information(self.win, "提示", "绘图模块尚未接入。")
