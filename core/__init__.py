"""B 负责的数据加载与清洗核心包。"""

from .cleaning_rules import CleaningConfig, clean_dataframe, write_cleaning_report
from .dataset import Dataset, DatasetLoadError

__all__ = [
    "CleaningConfig",
    "CoffeeSalesDataset",
    "Dataset",
    "DatasetLoadError",
    "clean_dataframe",
    "write_cleaning_report",
]


def __getattr__(name: str):
    # CoffeeSalesDataset 采用延迟导入，避免 `python -m core.coffee_dataset`
    # 时 runpy 发现模块已被 core/__init__.py 提前导入而产生 RuntimeWarning。
    if name == "CoffeeSalesDataset":
        from .coffee_dataset import CoffeeSalesDataset

        return CoffeeSalesDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
