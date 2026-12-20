from __future__ import annotations

import sys

from PyQt6.QtCore import QAbstractItemModel, Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSplitter,
    QTableView,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

__all__ = ["MainWindow", "DataOverviewPanel", "StatsPanel", "ChartPanel"]


class DataOverviewPanel(QWidget):
    """数据情况面板：由 AppController 注入模型与文本，自身不含业务处理。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        
        self._column_list = QTableView()
        self._column_list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._column_list.setAlternatingRowColors(True)
        self._shape_label = QLabel("行数：-    列数：-")
        self._preview = QTableView()
        self._preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._preview.setAlternatingRowColors(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self._shape_label)
        layout.addWidget(QLabel("数据概况"))
        layout.addWidget(self._column_list)
        layout.addWidget(QLabel("数据预览"))
        layout.addWidget(self._preview)


    def set_preview_model(self, model: QAbstractItemModel | None) -> None:
        """注入 PandasTableModel 等 QAbstractTableModel 实现。"""
        self._preview.setModel(model)

    def set_shape(self, rows: int, columns: int) -> None:
        self._shape_label.setText(f"行数：{rows}    列数：{columns}")

    def set_data_profile(self, model: QAbstractItemModel | None) -> None:
        """注入数据概况模型（由 AppController._build_profile 生成）。"""
        self._column_list.setModel(model)


    def clear(self) -> None:
        self._column_list.setModel(None)
        self._shape_label.setText("行数：-    列数：-")



class StatsPanel(QWidget):
    """统计分析展示区：只接收 AppController 注入的表格模型与文本。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._summary_view = QTableView()
        self._summary_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._summary_view.setAlternatingRowColors(True)
        self._detail_view = QTableView()
        self._detail_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._detail_view.setAlternatingRowColors(True)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("汇总指标"))
        layout.addWidget(self._summary_view)
        layout.addWidget(QLabel("统计明细"))
        layout.addWidget(self._detail_view)

    def set_summary_model(self, model: QAbstractItemModel | None) -> None:
        """注入汇总指标表模型（如 指标 / 数值）。"""
        self._summary_view.setModel(model)

    def set_detail_model(self, model: QAbstractItemModel | None) -> None:
        """注入明细统计表模型（如按品类、星期、支付方式分组）。"""
        self._detail_view.setModel(model)

    def clear(self) -> None:
        self._summary_view.setModel(None)
        self._detail_view.setModel(None)


class ChartPanel(QWidget):
    """图表显示区：只提供容器与图表选择下拉框，FigureCanvasQTAgg 由 AppController 注入。"""

    chartChanged = pyqtSignal(str)

    CHART_OPTIONS = (
        ("item_bar", "品类销售额（柱状图）"),
        ("trend_by_day", "星期销售额（折线图）"),
        ("payment_pie", "支付方式占比（饼图）"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.chart_combo = QComboBox()
        for chart_name, label in self.CHART_OPTIONS:
            self.chart_combo.addItem(label, chart_name)
        self.chart_combo.currentIndexChanged.connect(
            self._on_chart_selected
        )

        selector_layout = QHBoxLayout()
        selector_layout.addWidget(QLabel("图表类型："))
        selector_layout.addWidget(self.chart_combo)
        selector_layout.addStretch(1)

        self._placeholder = QLabel("图表显示区：等待外部 Figure 注入")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toolbar_layout = QHBoxLayout()
        self._canvas_layout = QVBoxLayout()
        self._canvas_layout.addWidget(self._placeholder)

        layout = QVBoxLayout(self)
        layout.addLayout(selector_layout)
        layout.addLayout(self._toolbar_layout)
        layout.addLayout(self._canvas_layout)

        self._canvas: QWidget | None = None
        self._toolbar: QWidget | None = None

    def _on_chart_selected(self, index: int) -> None:
        chart_name = self.chart_combo.itemData(index)
        if chart_name:
            self.chartChanged.emit(str(chart_name))

    def current_chart(self) -> str:
        """返回当前下拉框选中的图表名（对应 ChartBuilder 的图表名）。"""
        chart_name = self.chart_combo.currentData()
        return str(chart_name) if chart_name else ""

    def current_label(self) -> str:
        """返回当前下拉框显示文本。"""
        return self.chart_combo.currentText()

    def select_chart(self, chart_name: str) -> bool:
        """按图表名选中下拉项；找不到返回 False。"""
        index = self.chart_combo.findData(chart_name)
        if index < 0:
            return False
        self.chart_combo.setCurrentIndex(index)
        return True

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
        self.stats_panel = StatsPanel()
        self.chart_panel = ChartPanel()

        self.result_tabs = QTabWidget()
        self.result_tabs.addTab(self.stats_panel, "统计分析")
        self.result_tabs.addTab(self.chart_panel, "图表")

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.data_panel)
        splitter.addWidget(self.result_tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        self.setCentralWidget(splitter)

        self._build_actions()
        self.statusBar().showMessage("就绪")

    def show_stats(self) -> None:
        """切换到统计分析结果页。"""
        self.result_tabs.setCurrentWidget(self.stats_panel)

    def show_chart(self) -> None:
        """切换到图表结果页。"""
        self.result_tabs.setCurrentWidget(self.chart_panel)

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
