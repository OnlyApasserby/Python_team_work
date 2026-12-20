"""C 负责的分析层：衍生特征与统计指标。"""

from .features import add_features, cross_check_revenue
from .stats import (
    aggregate_stats,
    compare_sales,
    payment_method_ratio,
    sales_by_dayofweek,
    sales_by_item,
    summary,
    top_items,
)

__all__ = [
    "add_features",
    "aggregate_stats",
    "compare_sales",
    "cross_check_revenue",
    "payment_method_ratio",
    "sales_by_dayofweek",
    "sales_by_item",
    "summary",
    "top_items",
]
