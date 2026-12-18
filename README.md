# New_Project114514

## MainWindow.py UI 骨架（无样式表）

`MainWindow.py` 按 `docs/小组作业规划书.md` 定位为纯 PyQt6 界面壳：不调用 `setStyle` / `setStyleSheet`，不依赖任何 QSS 文件，也不编写清洗、统计或绘图业务代码。正式入口由 `gui_main.py` 组装 `QApplication` + `MainWindow` + `AppController`。

### 直接预览

```bash
python MainWindow.py
```

### 对外接口

- 信号：`importRequested`、`cleanRequested`、`analyzeRequested`、`plotRequested`
- 面板：`MainWindow.data_panel`、`MainWindow.chart_panel`
- 动作：`import_action`、`clean_action`、`analyze_action`、`plot_action`（可 `setEnabled`）
- 数据面板：`set_preview_model(model)`、`set_shape(rows, columns)`、`set_data_profile(model)`、`set_summary(text)`、`clear()`
- 图表面板：`set_canvas(canvas, toolbar=None)`、`clear_canvas()`

### AppController 接线示例

```python
win.importRequested.connect(controller.on_import)
win.cleanRequested.connect(controller.on_clean)
win.analyzeRequested.connect(controller.on_analyze)
win.plotRequested.connect(controller.on_plot)

# 数据概览：model 为 table_model.PandasTableModel
win.data_panel.set_preview_model(model)
win.data_panel.set_shape(len(df), len(df.columns))
win.data_panel.set_data_profile(PandasTableModel(AppController._build_profile(df).reset_index()))
win.data_panel.set_summary(summary_text)

# matplotlib：Figure 由 visualization/charts.py 产生，UI 只负责注入
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

canvas = FigureCanvasQTAgg(figure)
toolbar = NavigationToolbar2QT(canvas, win.chart_panel)
win.chart_panel.set_canvas(canvas, toolbar)
```

切换图表时再次调用 `set_canvas()` 即可，旧画布会被移出布局但不会被销毁。
