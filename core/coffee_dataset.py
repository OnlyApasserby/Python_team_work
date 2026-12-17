"""CoffeeSalesDataset：Dirty Cafe Sales 的加载与清洗入口。

典型用法::

    from core.coffee_dataset import CoffeeSalesDataset
    ds = CoffeeSalesDataset.load("data/dirty_cafe_sales.csv")
    cleaned, report = ds.clean()

命令行生成清洗报告::

    python -m core.coffee_dataset
    python -m core.coffee_dataset data/dirty_cafe_sales.csv --report output/cleaning_report.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

try:  # 作为包导入
    from .cleaning_rules import CleaningConfig, clean_dataframe, write_cleaning_report
    from .dataset import Dataset, DatasetLoadError
    from .validators import REQUIRED_COLUMNS
except ImportError:  # 直接执行本文件时
    from cleaning_rules import CleaningConfig, clean_dataframe, write_cleaning_report  # type: ignore
    from dataset import Dataset, DatasetLoadError  # type: ignore
    from validators import REQUIRED_COLUMNS  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "dirty_cafe_sales.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "output" / "cleaning_report.csv"


class CoffeeSalesDataset(Dataset):
    """Dirty Cafe Sales 数据集。

    ``load()`` 负责读取 CSV（带编码回退），``clean()`` 调用基类 clean()
    取得 DataFrame 副本后，再套用 cleaning_rules 的字段级规则。
    """

    def __init__(
        self,
        data: pd.DataFrame | None = None,
        config: CleaningConfig | None = None,
        report: dict[str, Any] | None = None,
        source: str | None = None,
        encoding: str | None = None,
    ) -> None:
        super().__init__(data=data, report=report)
        self.config = config or CleaningConfig()
        self.source = source
        self.encoding = encoding

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: CleaningConfig | None = None,
        **read_csv_kwargs: Any,
    ) -> "CoffeeSalesDataset":
        """读取 CSV；utf-8 失败时依次尝试 gb18030 / latin-1 等编码。"""

        csv_path = Path(path).expanduser()
        if not csv_path.exists():
            raise DatasetLoadError(f"文件不存在：{csv_path}")
        if not csv_path.is_file():
            raise DatasetLoadError(f"不是文件：{csv_path}")

        config = config or CleaningConfig()
        frame: pd.DataFrame | None = None
        used_encoding: str | None = None
        last_error: UnicodeError | None = None

        for encoding in config.encoding_candidates:
            try:
                frame = pd.read_csv(csv_path, encoding=encoding, **read_csv_kwargs)
                used_encoding = encoding
                break
            except UnicodeError as exc:
                last_error = exc
                continue
            except pd.errors.EmptyDataError as exc:
                raise DatasetLoadError("CSV 文件为空，无法导入。") from exc
            except pd.errors.ParserError as exc:
                raise DatasetLoadError(f"CSV 解析失败：{exc}") from exc
            except OSError as exc:
                raise DatasetLoadError(f"文件读取失败：{exc}") from exc

        if frame is None:
            raise DatasetLoadError(f"无法识别文件编码：{last_error}") from last_error

        frame.columns = [str(col).strip() for col in frame.columns]
        missing_columns = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing_columns:
            raise DatasetLoadError(f"CSV 缺少必要列：{', '.join(missing_columns)}")

        dataset = cls(
            data=frame,
            config=config,
            source=str(csv_path),
            encoding=used_encoding,
        )
        dataset.report = {
            "raw_rows": int(len(frame)),
            "clean_rows": None,
            "deleted_rows": None,
            "source": str(csv_path),
            "encoding": used_encoding,
            "columns": {},
            "validations": {},
        }
        return dataset

    def clean(
        self,
        config: CleaningConfig | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """返回 (cleaned_df, report_dict)，不修改 self.data。"""

        config = config or self.config or CleaningConfig()
        self.config = config

        # 先调用基类的 clean() 骨架拿到副本，再做字段级清洗。
        prepared, base_report = super().clean()
        cleaned, report = clean_dataframe(prepared, config)

        if self.source is not None:
            report.setdefault("source", self.source)
        if self.encoding is not None:
            report.setdefault("encoding", self.encoding)
        if "raw_rows" not in report:
            report["raw_rows"] = base_report.get("raw_rows", 0)

        self.report = report
        return cleaned, report

    def write_cleaning_report(self, path: str | Path | None = None) -> Path:
        """把最近一次清洗报告写成 CSV。"""

        return write_cleaning_report(self.report, path or DEFAULT_REPORT_PATH)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="清洗 Dirty Cafe Sales 并生成 cleaning_report.csv")
    parser.add_argument("csv", nargs="?", default=str(DEFAULT_CSV_PATH), help="CSV 文件路径")
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="报告输出路径")
    parser.add_argument(
        "--numeric-fill",
        choices=("median", "mean", "zero"),
        default="median",
        help="数值列填充策略",
    )
    parser.add_argument(
        "--category-fill",
        choices=("mode", "unknown"),
        default="mode",
        help="分类列填充策略",
    )
    args = parser.parse_args(argv)

    config = CleaningConfig(
        numeric_fill=args.numeric_fill,
        category_fill=args.category_fill,
    )
    dataset = CoffeeSalesDataset.load(args.csv, config=config)
    cleaned, report = dataset.clean()
    report_path = write_cleaning_report(report, args.report)

    print(
        "raw_rows={raw_rows} clean_rows={clean_rows} deleted_rows={deleted_rows} "
        "duplicates_removed={duplicates_removed}".format(**report)
    )
    print(f"report={report_path}")
    print(f"cleaned_columns={list(cleaned.columns)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
