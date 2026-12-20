"""数据导入、字段校验、清洗策略与报告的回归测试。"""

import codecs
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pandas.testing import assert_frame_equal

from core import (
    CleaningConfig,
    CoffeeSalesDataset,
    Dataset,
    DatasetLoadError,
    clean_dataframe,
)
from core.validators import (
    REQUIRED_COLUMNS,
    future_date_mask,
    missing_mask,
    total_mismatch_mask,
    unknown_mask,
    validate_dataframe,
    validate_date,
    validate_price,
    validate_quantity,
    validate_total,
)


def orders(count=1):
    """每行有唯一交易号，测试只需修改要考察的字段。"""
    return pd.DataFrame({
        "Transaction ID": [f"T{i}" for i in range(count)],
        "Item": "Coffee",
        "Quantity": 2,
        "Price Per Unit": 2.0,
        "Total Spent": 4.0,
        "Payment Method": "Cash",
        "Location": "In-store",
        "Transaction Date": "2024-01-01",
    })


class DatasetTests(unittest.TestCase):
    def test_base_dataset_copies_input_and_clean_result(self):
        raw = orders()
        ds = Dataset(raw)
        raw.loc[0, "Quantity"] = 99
        cleaned, report = ds.clean()
        self.assertEqual(cleaned.loc[0, "Quantity"], 2)
        cleaned.loc[0, "Quantity"] = 10
        self.assertEqual(ds.data.loc[0, "Quantity"], 2)
        self.assertEqual(report["deleted_rows"], 0)

    def test_mean_ignores_invalid_values(self):
        ds = Dataset(pd.DataFrame({"A": [1, 3, None], "B": ["5", "bad", "7"]}))
        self.assertEqual(ds.calc_mean(), 2)
        self.assertEqual(ds.calc_mean("B"), 6)
        self.assertIsNone(ds.calc_mean("missing"))
        self.assertIsNone(Dataset().calc_mean())
        self.assertIsNone(Dataset(orders()).calc_mean("Item"))

    def test_encoding_fallback_and_header_whitespace(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            raw = orders().rename(columns={"Item": " Item "})
            raw["备注"] = "咖啡"
            raw.to_csv(path, encoding="gb18030", index=False)
            ds = CoffeeSalesDataset.load(path)
            self.assertEqual(ds.encoding, "gb18030")
            self.assertEqual(ds.data.loc[0, "Item"], "Coffee")
            self.assertEqual(ds.data.loc[0, "备注"], "咖啡")
            with self.assertRaisesRegex(DatasetLoadError, "编码"):
                CoffeeSalesDataset.load(path, CleaningConfig(encoding_candidates=("utf-8",)))

    def test_invalid_files_raise_readable_load_error(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "sales.csv"
            with self.assertRaisesRegex(DatasetLoadError, "不存在"):
                CoffeeSalesDataset.load(path)
            with self.assertRaisesRegex(DatasetLoadError, "不是文件"):
                CoffeeSalesDataset.load(root)
            for content, message in [
                ("", "为空"),
                ('Item,Quantity\n"Coffee,1', "解析失败"),
                ("Item,Quantity\nCoffee,1", "Transaction ID"),
            ]:
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(DatasetLoadError, message):
                        CoffeeSalesDataset.load(path)

    def test_clean_preserves_source_and_exports_latest_report(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            raw = orders(3)
            raw["Item"] = ["Coffee", "Tea", None]
            raw["Total Spent"] = [None, 9.0, 4.0]
            raw.to_csv(path, index=False, encoding="utf-8-sig")
            ds = CoffeeSalesDataset.load(path)
            original = ds.data.copy()
            cleaned, report = ds.clean()
            assert_frame_equal(ds.data, original)
            self.assertEqual(report["source"], str(path))
            self.assertEqual(report["encoding"], "utf-8-sig")
            self.assertEqual(cleaned["Total Spent"].tolist(), [4.0, 9.0])

            target = Path(folder) / "reports" / "clean.csv"
            self.assertEqual(ds.write_cleaning_report(target), target)
            self.assertTrue(target.read_bytes().startswith(codecs.BOM_UTF8))
            csv = pd.read_csv(target, dtype=str, keep_default_na=False)
            values = csv.set_index(["section", "item", "metric"])["value"]
            self.assertEqual(values["summary", "dataset", "clean_rows"], "2")
            self.assertEqual(values["column", "Total Spent", "detail.derived_filled"], "1")
            self.assertEqual(values["drop_reason", "missing_item", "rows"], "1")
            self.assertEqual(values["validation", "price_not_menu", "count"], "1")
            self.assertEqual(values["derived", "Total_Mismatch", "count"], "1")


class ValidatorTests(unittest.TestCase):
    def test_missing_and_unknown_are_distinct(self):
        values = pd.Series([None, " ", " n/a ", "-", " Error ", "unknown", "Tea"])
        self.assertEqual(missing_mask(values).tolist(), [True] * 4 + [False] * 3)
        self.assertEqual(unknown_mask(values).tolist(), [False] * 4 + [True, True, False])

    def test_quantity_and_menu_price_boundaries(self):
        q = pd.Series([" 2 ", 0, -1, 1.5, "ERROR", None])
        self.assertEqual(validate_quantity(q).tolist(), [True] + [False] * 5)
        self.assertEqual(validate_quantity(q, allow_zero=True).tolist(), [True] * 2 + [False] * 4)
        prices = pd.Series([2.005, 2.02, 0, 4, None])
        items = pd.Series([" COFFEE ", "Coffee", "Other", "Other", "Tea"])
        self.assertEqual(validate_price(prices, items).tolist(), [True, False, False, True, False])

    def test_missing_amount_is_invalid_but_not_a_mismatch(self):
        q = pd.Series([2, 2, 2, None])
        p = pd.Series([2.0] * 4)
        t = pd.Series([4.005, 4.02, None, 4])
        self.assertEqual(validate_total(q, p, t).tolist(), [True, False, False, False])
        self.assertEqual(total_mismatch_mask(q, p, t).tolist(), [False, True, False, False])

    def test_dates_include_today_and_exclude_impossible_dates(self):
        dates = pd.Series(["2024-02-29", "2024-03-01", "2023-02-29", "UNKNOWN", None])
        today = "2024-02-29"
        self.assertEqual(validate_date(dates, today).tolist(), [True] + [False] * 4)
        self.assertEqual(future_date_mask(dates, today).tolist(), [False, True] + [False] * 3)

    def test_validation_counts_duplicate_ids_separately_from_rows(self):
        raw = orders(3)
        raw["Transaction ID"] = "T1"
        raw["Quantity"] = [2, 2, -1]
        report = validate_dataframe(raw.drop(columns="Location"))
        self.assertEqual(report["missing_columns"], ["Location"])
        self.assertEqual(report["duplicate_transaction_ids"], 2)
        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(report["quantity_non_positive"], 1)
        self.assertEqual(report["total_mismatch"], 1)


class CleaningTests(unittest.TestCase):
    def test_empty_input_and_incomplete_schema(self):
        for raw in (None, pd.DataFrame(), orders(0)):
            cleaned, report = clean_dataframe(raw)
            self.assertTrue(cleaned.empty)
            self.assertEqual(list(cleaned), list(REQUIRED_COLUMNS))
            for key in ("raw_rows", "clean_rows", "deleted_rows", "duplicates_removed"):
                self.assertEqual(report[key], 0)
        with self.assertRaisesRegex(ValueError, "Quantity"):
            clean_dataframe(orders().drop(columns="Quantity"))
        with self.assertRaises(TypeError):
            clean_dataframe([])

    def test_invalid_configuration(self):
        for option in [
            {"numeric_fill": "mode"}, {"category_fill": "mean"},
            {"duplicate_keep": "both"}, {"price_tolerance": -1}, {"total_tolerance": -1},
        ]:
            with self.subTest(option=option), self.assertRaises(ValueError):
                CleaningConfig(**option)

    def test_aliases_mode_and_original_item_for_menu_lookup(self):
        raw = orders(4)
        raw["Item"] = [" coffee ", "JAVA", "eRrOr", "UNKNOWN"]
        raw["Price Per Unit"] = [2.0, 9.0, 1.5, 5.0]
        raw["Payment Method"] = ["creditcard", "Credit Card", None, "unknown"]
        raw["Location"] = ["take away", "Takeaway", "ERROR", "in store"]
        cleaned, report = clean_dataframe(raw, CleaningConfig(item_aliases={"Java": "Coffee"}))
        self.assertEqual(cleaned["Item"].tolist(), ["Coffee"] * 4)
        # 用众数补商品名不应误改这两笔未知商品的原始单价。
        self.assertEqual(cleaned["Price Per Unit"].tolist(), [2, 2, 1.5, 5])
        self.assertEqual(cleaned["Payment Method"].tolist(), ["Credit Card"] * 4)
        self.assertEqual(cleaned["Location"].tolist(), ["Takeaway"] * 3 + ["In-store"])
        self.assertEqual(report["columns"]["Item"]["unknown_before"], 2)
        self.assertEqual(report["missing_counts"]["Payment Method"], 1)

    def test_whole_columns_missing_or_unknown(self):
        raw = orders(2)
        raw["Payment Method"] = None
        raw["Location"] = "UNKNOWN"
        raw["Quantity"] = ["ERROR", None]
        raw["Total Spent"] = None
        cleaned, report = clean_dataframe(raw, CleaningConfig(numeric_fill="mean"))
        self.assertEqual(cleaned["Payment Method"].tolist(), ["Unknown"] * 2)
        self.assertEqual(cleaned["Location"].tolist(), ["Unknown"] * 2)
        self.assertEqual(cleaned["Quantity"].tolist(), [1, 1])
        self.assertEqual(cleaned["Total Spent"].tolist(), [2, 2])
        self.assertEqual(report["columns"]["Quantity"]["missing_after"], 0)

    def test_numeric_strategies_exclude_illegal_quantities(self):
        raw = orders(9)
        raw["Quantity"] = [1, 2, 9, 0, -3, 1.5, "bad", None, "UNKNOWN"]
        for method, fill in [("median", 2), ("mean", 4), ("zero", 0)]:
            with self.subTest(method=method):
                cleaned, report = clean_dataframe(raw, CleaningConfig(numeric_fill=method))
                self.assertEqual(cleaned["Quantity"].tolist(), [1, 2, 9] + [fill] * 6)
                self.assertTrue(pd.api.types.is_integer_dtype(cleaned["Quantity"]))
                self.assertEqual(report["filled_values"]["Quantity"], fill)
                self.assertEqual(report["columns"]["Quantity"]["detail"], {
                    "non_numeric": 1, "non_positive": 2, "non_integer": 1,
                })

    def test_menu_corrections_precede_total_derivation(self):
        raw = orders(4)
        raw["Item"] = ["Coffee", "Tea", "Cake", "Cookie"]
        raw["Price Per Unit"] = [None, -1.0, 7.0, 1.005]
        raw["Total Spent"] = [None, "ERROR", "UNKNOWN", 2.0]
        cleaned, report = clean_dataframe(raw)
        self.assertEqual(cleaned["Price Per Unit"].tolist(), [2, 1.5, 3, 1.005])
        self.assertEqual(cleaned["Total Spent"].tolist(), [4, 3, 6, 2])
        self.assertFalse(cleaned["Total_Mismatch"].any())
        self.assertEqual(report["columns"]["Price Per Unit"]["detail"]["menu_filled"], 1)
        self.assertEqual(report["columns"]["Total Spent"]["detail"]["derived_filled"], 3)

    @unittest.expectedFailure
    def test_fractional_menu_price_in_integer_column(self):
        """已知缺陷：clean_price_series 将 1.5 写入 Int64 时抛出 TypeError。"""
        raw = orders()
        raw["Item"] = "Tea"
        raw["Price Per Unit"] = 3
        cleaned, _ = clean_dataframe(raw)
        self.assertEqual(cleaned.loc[0, "Price Per Unit"], 1.5)

    def test_mismatches_before_and_after_price_correction(self):
        raw = orders(2)
        raw["Price Per Unit"] = [3.0, 2.0]
        raw["Total Spent"] = [6.0, 9.0]
        cleaned, report = clean_dataframe(raw)
        self.assertEqual(report["validations"]["total_mismatch"], 1)
        self.assertEqual(report["derived"]["Total_Mismatch"]["count"], 2)
        self.assertEqual(cleaned["Total Spent"].tolist(), [6, 9])
        self.assertEqual(cleaned["Total_Mismatch"].tolist(), [True, True])

        config = CleaningConfig(recompute_total_mismatches=True, mark_total_mismatch=False)
        fixed, report = clean_dataframe(raw, config)
        self.assertEqual(fixed["Total Spent"].tolist(), [4, 4])
        self.assertNotIn("Total_Mismatch", fixed)
        self.assertEqual(report["columns"]["Total Spent"]["detail"]["recomputed_mismatches"], 2)

    def test_drop_reasons_do_not_double_count_a_row(self):
        raw = orders(5)
        raw["Item"] = [None, "Coffee", "Coffee", "Coffee", "Coffee"]
        tomorrow = (pd.Timestamp.today() + pd.Timedelta(days=1)).date().isoformat()
        raw["Transaction Date"] = [None, "2023-02-29", "ERROR", tomorrow, "2024-02-29"]
        cleaned, report = clean_dataframe(raw)
        self.assertEqual(cleaned["Transaction ID"].tolist(), ["T4"])
        self.assertEqual(cleaned.loc[0, "Transaction Date"], pd.Timestamp("2024-02-29"))
        self.assertEqual(report["deleted_rows"], 4)
        self.assertEqual(report["drop_reasons"], {
            "missing_item": 1, "missing_or_invalid_date": 2, "future_date": 1, "duplicate_rows": 0,
        })

    def test_configurable_category_and_date_replacement(self):
        raw = orders(2)
        raw.loc[0, ["Item", "Payment Method", "Transaction Date"]] = [None, "ERROR", None]
        config = CleaningConfig(
            drop_missing_item=False, category_fill="unknown", category_unknown_value="未分类",
            drop_missing_date=False, date_fill_value="2023-12-31",
        )
        cleaned, report = clean_dataframe(raw, config)
        self.assertEqual(report["deleted_rows"], 0)
        self.assertEqual(cleaned.loc[0, "Item"], "未分类")
        self.assertEqual(cleaned.loc[0, "Payment Method"], "未分类")
        self.assertEqual(cleaned.loc[0, "Transaction Date"], pd.Timestamp("2023-12-31"))

    def test_duplicate_policy_after_normalization(self):
        raw = orders(3)
        raw.loc[2, ["Transaction ID", "Item"]] = ["T0", " coffee "]
        for config, ids in [
            (CleaningConfig(), ["T0", "T1"]),
            (CleaningConfig(duplicate_keep="last"), ["T1", "T0"]),
            (CleaningConfig(drop_duplicates=False), ["T0", "T1", "T0"]),
        ]:
            with self.subTest(ids=ids):
                cleaned, report = clean_dataframe(raw, config)
                self.assertEqual(cleaned["Transaction ID"].tolist(), ids)
                self.assertEqual(report["duplicates_removed"], len(raw) - len(ids))
                self.assertEqual(report["validations"]["duplicate_rows"], 0)
