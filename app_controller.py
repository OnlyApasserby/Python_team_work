from __future__ import annotations

import pandas as pd

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from core import CoffeeSalesDataset, DatasetLoadError
from MainWindow import MainWindow
from table_model import PandasTableModel

__all__ = ["AppController"]


class AppController:
    """GUI 接线层：只负责弹窗、读文件、刷新面板，不写业务规则。"""

    def __init__(self, win: MainWindow) -> None:
        self.win = win
        self.ds: CoffeeSalesDataset | None = None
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
            ds = CoffeeSalesDataset.load(path)
            df = ds.data
            self.ds = ds
            self.df = df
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
        cleaned,report=self.ds.clean()
        self.cleaned_df = cleaned
        self.win.data_panel.set_preview_model(PandasTableModel(cleaned))
        self.win.data_panel.set_shape(*cleaned.shape)
        profile = self._build_profile(cleaned).reset_index()
        self.win.data_panel.set_data_profile(PandasTableModel(profile))

        QMessageBox.information(self.win, "提示", "已完成清洗。")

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