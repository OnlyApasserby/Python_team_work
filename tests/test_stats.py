"""衍生特征、统计口径、图表及命令行端到端测试。"""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

import main as cli
from analysis import (
    add_features,
    aggregate_stats,
    compare_sales,
    cross_check_revenue,
    payment_method_ratio,
    sales_by_dayofweek,
    sales_by_item,
    summary,
    top_items,
)
from core import CoffeeSalesDataset
from visualization import ChartBuilder, save_figure


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "dirty_cafe_sales.csv"


def sales():
    """跨年、非日期顺序的五笔交易。最后一笔实收 4 元，理论金额 2 元。"""
    return pd.DataFrame({
        "Item": ["Tea", "Coffee", "Tea", "Cake", "Coffee"],
        "Quantity": [2, 3, 1, 1, 1],
        "Price Per Unit": [1.5, 2.0, 1.5, 3.0, 2.0],
        "Total Spent": [3.0, 6.0, 1.5, 3.0, 4.0],
        "Payment Method": ["Cash", "Cash", "Credit Card", "Digital Wallet", "Cash"],
        "Transaction Date": pd.to_datetime([
            "2023-12-31", "2024-01-01", "2024-01-06", "2024-01-08", "2024-01-06",
        ]),
    }, index=[10, 20, 30, 40, 50])


class FeatureTests(unittest.TestCase):
    def test_calendar_and_theoretical_revenue_preserve_input(self):
        data = sales()
        original = data.copy()
        features = add_features(data)
        assert_frame_equal(data, original)
        self.assertTrue(features.index.equals(data.index))
        self.assertEqual(features["Day of Week"].tolist(), [
            "Sunday", "Monday", "Saturday", "Monday", "Saturday",
        ])
        self.assertEqual(features["Month"].tolist(), [12, 1, 1, 1, 1])
        self.assertEqual(features["Is Weekend"].tolist(), [True, False, True, False, True])
        self.assertEqual(features["Item Revenue"].tolist(), [3, 6, 1.5, 3, 2])

    def test_missing_date_is_not_a_weekday(self):
        data = sales()
        data.loc[10, "Transaction Date"] = pd.NaT
        result = add_features(data)
        self.assertTrue(result.loc[10, ["Day of Week", "Month", "Is Weekend"]].isna().all())
        self.assertEqual(sales_by_dayofweek(data)["Orders"].sum(), 4)

    def test_cross_check_only_counts_comparable_rows(self):
        data = sales()
        data.loc[10, "Total Spent"] = None
        self.assertEqual(cross_check_revenue(data), {
            "rows": 5, "comparable": 4, "mismatched": 1,
            "mismatch_rate": 0.25, "abs_diff_sum": 2.0,
        })
        self.assertEqual(cross_check_revenue(data, tol=2)["mismatched"], 0)
        # 已清洗的数据优先采用清洗时生成的标记。
        data["Total_Mismatch"] = [False, False, False, False, True]
        self.assertEqual(cross_check_revenue(data, tol=2)["mismatched"], 1)

    def test_unclean_strings_are_only_parsed_by_summary(self):
        raw = sales().astype(str)
        raw["Total Spent"] = [" 3.5 ", "ERROR", None, "UNKNOWN", "1.5"]
        self.assertEqual(summary(raw), {
            "total_sales": 5.0, "total_orders": 5, "avg_order_value": 1.0, "valid_rows": 2,
        })
        features = add_features(raw)
        for column in ("Day of Week", "Month", "Is Weekend", "Item Revenue"):
            self.assertTrue(features[column].isna().all())
        self.assertTrue(sales_by_item(raw).empty)
        self.assertTrue(sales_by_dayofweek(raw).empty)
        self.assertEqual(cross_check_revenue(raw)["comparable"], 0)


class StatsTests(unittest.TestCase):
    def test_sales_use_actual_spend_and_count_orders_not_units(self):
        data = sales()
        self.assertEqual(summary(data), {
            "total_sales": 17.5, "total_orders": 5, "avg_order_value": 3.5, "valid_rows": 5,
        })
        expected = pd.DataFrame({
            "Item": ["Coffee", "Tea", "Cake"],
            "Revenue": [10.0, 4.5, 3.0],
            "Orders": [2, 2, 1],
            "Quantity": [4, 3, 1],
        })
        assert_frame_equal(sales_by_item(data), expected)
        assert_frame_equal(top_items(data, 2), expected.iloc[:2])
        assert_frame_equal(top_items(data), expected)
        for n in (0, -1, None):
            with self.subTest(n=n):
                self.assertTrue(top_items(data, n).empty)

    def test_weekdays_in_calendar_order_skip_absent_days(self):
        expected = pd.DataFrame({
            "Day of Week": ["Monday", "Saturday", "Sunday"],
            "Revenue": [9.0, 5.5, 3.0],
            "Orders": [2, 2, 1],
        })
        assert_frame_equal(sales_by_dayofweek(sales()), expected)

    def test_payment_ratios_use_orders_and_round_to_four_places(self):
        data = sales().iloc[:3]
        ratios = payment_method_ratio(data).set_index("Payment Method")
        self.assertEqual(ratios["Orders"].to_dict(), {"Cash": 2, "Credit Card": 1})
        self.assertEqual(ratios["Ratio"].to_dict(), {"Cash": 0.6667, "Credit Card": 0.3333})

    def test_aggregate_sections_and_top_limit(self):
        data = sales()
        original = data.copy()
        table = aggregate_stats(data, n=1)
        assert_frame_equal(data, original)
        self.assertEqual(list(table), ["统计方法", "项目", "Revenue", "Orders", "Quantity", "Ratio"])
        headers = table[table["统计方法"] != ""]
        self.assertEqual(headers.index.tolist(), [0, 4, 8, 12])
        self.assertTrue(headers.drop(columns="统计方法").eq("").all().all())
        self.assertEqual(table.iloc[1].tolist(), ["", "Coffee", 10, 2, 4, ""])
        self.assertEqual(table.iloc[5].tolist(), ["", "Monday", 9, 2, "", ""])
        self.assertEqual(table.iloc[9].tolist(), ["", "Cash", "", 3, "", 0.6])
        self.assertEqual(table.iloc[13:].values.tolist(), [["", "Coffee", 10, 2, 4, ""]])

    def test_compare_sales_with_increase_decrease_and_zero_baseline(self):
        raw = pd.DataFrame({"Total Spent": ["10", "ERROR", "5"]})
        result = compare_sales(raw, sales())
        self.assertEqual(result["before"]["total_sales"], 15)
        self.assertEqual(result["after"]["total_sales"], 17.5)
        self.assertEqual(result["removed_sales"], -2.5)
        self.assertEqual(result["sales_changed_pct"], 16.67)
        self.assertEqual(compare_sales(sales(), raw)["sales_changed_pct"], -14.29)
        self.assertEqual(compare_sales(None, sales())["sales_changed_pct"], 0)

    def test_empty_inputs_and_missing_columns(self):
        for data in (None, pd.DataFrame()):
            self.assertEqual(summary(data), {
                "total_sales": 0.0, "total_orders": 0, "avg_order_value": None, "valid_rows": 0,
            })
            self.assertEqual(cross_check_revenue(data)["mismatch_rate"], 0)
            self.assertEqual(list(add_features(data)), [
                "Day of Week", "Month", "Is Weekend", "Item Revenue",
            ])
            for func in (sales_by_item, sales_by_dayofweek, payment_method_ratio,
                         top_items, aggregate_stats):
                with self.subTest(func=func.__name__, input_type=type(data).__name__):
                    self.assertTrue(func(data).empty)
        partial = pd.DataFrame({"Total Spent": [4.0]})
        self.assertTrue(sales_by_item(partial).empty)
        self.assertTrue(sales_by_dayofweek(partial).empty)
        self.assertTrue(payment_method_ratio(partial).empty)
        self.assertEqual(cross_check_revenue(partial)["comparable"], 0)


class ChartTests(unittest.TestCase):
    def test_redraw_replaces_previous_chart_with_expected_data(self):
        builder = ChartBuilder(sales())
        figure = builder.build("item_bar")
        ax = figure.axes[0]
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["Coffee", "Tea", "Cake"])
        self.assertEqual([bar.get_height() for bar in ax.patches], [10, 4.5, 3])

        self.assertIs(builder.render(figure, "trend_by_day"), figure)
        self.assertEqual(len(figure.axes), 1)
        ax = figure.axes[0]
        self.assertEqual(len(ax.patches), 0)
        self.assertEqual(list(ax.lines[0].get_xdata()), ["Monday", "Saturday", "Sunday"])
        self.assertEqual(list(ax.lines[0].get_ydata()), [9, 5.5, 3])

        builder.render(figure, "payment_pie")
        ax = figure.axes[0]
        self.assertEqual(len(ax.lines), 0)
        self.assertCountEqual([t.get_text() for t in ax.texts], [
            "Cash", "Credit Card", "Digital Wallet", "60.0%", "20.0%", "20.0%",
        ])

    def test_empty_and_unknown_charts_show_messages(self):
        for name in ("item_bar", "trend_by_day", "payment_pie"):
            for data in (None, pd.DataFrame()):
                with self.subTest(name=name, input_type=type(data).__name__):
                    ax = ChartBuilder(data).build(name).axes[0]
                    self.assertFalse(ax.has_data())
                    self.assertEqual(ax.texts[0].get_text(), "No data")
        ax = ChartBuilder(sales()).build("other").axes[0]
        self.assertIn("Unknown chart", ax.texts[0].get_text())

    def test_bar_chart_combines_tail_without_losing_revenue(self):
        data = pd.DataFrame({
            "Item": [f"item{i}" for i in range(14)],
            "Quantity": 1, "Total Spent": range(1, 15),
        })
        ax = ChartBuilder(data).build_item_bar().axes[0]
        self.assertEqual(ax.get_xticklabels()[-1].get_text(), "Other")
        self.assertEqual([p.get_height() for p in ax.patches], list(range(14, 2, -1)) + [3])

    def test_export_does_not_overwrite_existing_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "chart.png"
            path.write_bytes(b"original")
            saved = save_figure(ChartBuilder(sales()).build_item_bar(), str(path))
            self.assertEqual(Path(saved), path.with_name("chart_1.png"))
            self.assertEqual(path.read_bytes(), b"original")
            self.assertTrue(Path(saved).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


class WorkflowTests(unittest.TestCase):
    def test_repository_sample_reconciles_across_modules(self):
        ds = CoffeeSalesDataset.load(SAMPLE)
        cleaned, report = ds.clean()
        result = compare_sales(ds.data, cleaned)
        self.assertEqual(result["before"]["total_orders"], 10000)
        self.assertEqual(result["after"], {
            "total_sales": 82314.0, "total_orders": 9225,
            "avg_order_value": 8.92, "valid_rows": 9225,
        })
        self.assertEqual(result["removed_orders"], 775)
        self.assertEqual(report["deleted_rows"], result["removed_orders"])
        self.assertEqual(result["removed_sales"], 2449.5)
        self.assertEqual(result["sales_changed_pct"], -2.89)
        check = cross_check_revenue(cleaned.drop(columns="Total_Mismatch"))
        self.assertEqual(check["mismatched"], 345)
        self.assertEqual(report["derived"]["Total_Mismatch"]["count"], check["mismatched"])
        for table in (sales_by_item(cleaned), sales_by_dayofweek(cleaned)):
            self.assertEqual(table["Revenue"].sum(), result["after"]["total_sales"])
            self.assertEqual(table["Orders"].sum(), len(cleaned))
        self.assertEqual(payment_method_ratio(cleaned)["Orders"].sum(), len(cleaned))

    def test_cli_import_clean_analysis_and_chart_export(self):
        output = StringIO()
        commands = ["import", str(SAMPLE), "clean", "analysis", "chart"]
        with TemporaryDirectory() as folder:
            target = Path(folder) / "figures" / "chart.png"
            # 菜单没有退出命令，读完命令后由 mock input 结束循环。
            with (
                patch.object(cli, "PATH_OUTPUT_CHARTS", target),
                patch("builtins.input", side_effect=commands),
                redirect_stdout(output),
                self.assertRaises(StopIteration),
            ):
                cli.main()
            log = output.getvalue()
            self.assertNotIn("未知错误", log)
            self.assertIn("已完成清洗", log)
            self.assertIn("82314", log)
            self.assertIn("Salad", log)
            self.assertIn("已输出图表", log)
            for name in ("chart.png", "chart_1.png", "chart_2.png"):
                self.assertTrue((target.parent / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
