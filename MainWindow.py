from __future__ import annotations

import sys
from collections.abc import Iterable

from PyQt6.QtCore import QAbstractItemModel, Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QSplitter,
    QTableView,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

__all__ = ["MainWindow", "DataOverviewPanel", "ChartPanel"]


class DataOverviewPanel(QWidget):
    """数据情况面板：由 AppController 注入模型与文本，自身不含业务处理。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._shape_label = QLabel("行数：-    列数：-")
        self._column_list = QListWidget()
        self._preview = QTableView()
        self._preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._preview.setAlternatingRowColors(True)
        self._summary_label = QLabel("数据摘要：未加载")
        self._summary_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self._shape_label)
        layout.addWidget(QLabel("列信息"))
        layout.addWidget(self._column_list)
        layout.addWidget(QLabel("数据预览"))
        layout.addWidget(self._preview)
        layout.addWidget(self._summary_label)

    def set_preview_model(self, model: QAbstractItemModel | None) -> None:
        """注入 PandasTableModel 等 QAbstractTableModel 实现。"""
        self._preview.setModel(model)

    def set_shape(self, rows: int, columns: int) -> None:
        self._shape_label.setText(f"行数：{rows}    列数：{columns}")

    def set_columns(self, names: Iterable[str]) -> None:
        self._column_list.clear()
        self._column_list.addItems([str(name) for name in names])

    def set_summary(self, text: str) -> None:
        self._summary_label.setText(str(text))

    def clear(self) -> None:
        self._preview.setModel(None)
        self._column_list.clear()
        self._shape_label.setText("行数：-    列数：-")
        self._summary_label.setText("数据摘要：未加载")


class ChartPanel(QWidget):
    """图表显示区：只提供容器，FigureCanvasQTAgg 由 AppController 注入。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._placeholder = QLabel("图表显示区：等待外部 Figure 注入")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toolbar_layout = QHBoxLayout()
        self._canvas_layout = QVBoxLayout()
        self._canvas_layout.addWidget(self._placeholder)

        layout = QVBoxLayout(self)
        layout.addLayout(self._toolbar_layout)
        layout.addLayout(self._canvas_layout)

        self._canvas: QWidget | None = None
        self._toolbar: QWidget | None = None

    def set_canvas(self, canvas: QWidget, toolbar: QWidget | None = None) -> None:
        """注入画布；重复调用会先移除旧画布，保证切换图表不崩溃。"""
        self.clear_canvas()
        self._canvas = canvas
        self._toolbar = toolbar
        if toolbar is not None:
            self._toolbar_layout.addWidget(toolbar)
        self._canvas_layout.addWidget(canvas)
        self._placeholder.hide()

    def clear_canvas(self) -> None:
        """仅从布局移除，不销毁外部传入的控件。"""
        if self._toolbar is not None:
            self._toolbar_layout.removeWidget(self._toolbar)
            self._toolbar.setParent(None)
            self._toolbar.hide()
        if self._canvas is not None:
            self._canvas_layout.removeWidget(self._canvas)
            self._canvas.setParent(None)
            self._canvas.hide()
        self._toolbar = None
        self._canvas = None
        self._placeholder.show()


class MainWindow(QMainWindow):
    """纯 UI 骨架：仅暴露信号、面板与动作，业务逻辑由 AppController 实现。"""

    importRequested = pyqtSignal()
    cleanRequested = pyqtSignal()
    analyzeRequested = pyqtSignal()
    plotRequested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Dirty Cafe Sales 数据分析系统")
        self.resize(1100, 700)

        self.data_panel = DataOverviewPanel()
        self.chart_panel = ChartPanel()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.data_panel)
        splitter.addWidget(self.chart_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        self.setCentralWidget(splitter)

        self._build_actions()
        self.statusBar().showMessage("就绪")

    def _build_actions(self) -> None:
        self.import_action = QAction("导入数据", self)
        self.clean_action = QAction("数据清洗", self)
        self.analyze_action = QAction("统计分析", self)
        self.plot_action = QAction("绘制图表", self)

        self.import_action.triggered.connect(self.importRequested.emit)
        self.clean_action.triggered.connect(self.cleanRequested.emit)
        self.analyze_action.triggered.connect(self.analyzeRequested.emit)
        self.plot_action.triggered.connect(self.plotRequested.emit)

        file_menu = self.menuBar().addMenu("文件")
        file_menu.addAction(self.import_action)
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        toolbar = QToolBar("操作", self)
        toolbar.addAction(self.import_action)
        toolbar.addAction(self.clean_action)
        toolbar.addAction(self.analyze_action)
        toolbar.addAction(self.plot_action)
        self.addToolBar(toolbar)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
