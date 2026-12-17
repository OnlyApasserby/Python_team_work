"""数据层基类。

本模块只依赖 pandas。Dataset 提供数据保存、clean() 骨架和 calc_mean()
通用方法；具体数据集（如 CoffeeSalesDataset）在子类里重写 clean()。
"""

from __future__ import annotations

from typing import Any

import pandas as pd


class DatasetLoadError(ValueError):
    """数据集文件读取失败时抛出的用户可读异常。"""


class Dataset:
    """所有数据集的基类。

    Attributes:
        data: 原始 pandas.DataFrame。clean() 不应修改它。
        report: 数据概况/清洗报告字典。load() 后可先放基础信息，
            clean() 后由子类更新为完整报告。
    """

    def __init__(
        self,
        data: pd.DataFrame | None = None,
        report: dict[str, Any] | None = None,
    ) -> None:
        if data is None:
            self.data = pd.DataFrame()
        elif isinstance(data, pd.DataFrame):
            self.data = data.copy(deep=True)
        else:
            raise TypeError("data 必须是 pandas.DataFrame 或 None")

        self.report: dict[str, Any] = dict(report) if report is not None else {}

    def clean(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """通用清洗骨架：返回原始数据的副本和最小报告。

        子类重写 clean() 时先调用 ``super().clean()``，再在其返回的
        DataFrame 副本上做字段级清洗，这样不会修改 ``self.data``。
        """

        frame = self.data.copy(deep=True)
        report: dict[str, Any] = {
            "raw_rows": int(len(frame)),
            "clean_rows": int(len(frame)),
            "deleted_rows": 0,
            "duplicates_removed": 0,
            "columns": {},
            "validations": {},
        }
        self.report = report
        return frame, report

    def calc_mean(self, column: str | None = None) -> float | None:
        """计算数值均值。

        Args:
            column: 指定列名时只计算该列（会尝试转成数值，非法值忽略）；
                不指定时计算所有数值型列的总体均值。

        Returns:
            均值；空数据、列不存在或没有可用数值时返回 None，而不是除零。
        """

        if self.data is None or self.data.empty:
            return None

        if column is not None:
            if column not in self.data.columns:
                return None
            values = pd.to_numeric(self.data[column], errors="coerce").dropna()
            if values.empty:
                return None
            return float(values.mean())

        numeric = self.data.select_dtypes(include="number")
        if numeric.empty:
            return None

        values = numeric.to_numpy(dtype=float, copy=False).ravel()
        values = values[~pd.isna(values)]
        if values.size == 0:
            return None
        return float(values.mean())
