import numpy as np
import pandas as pd
import os
from __future__ import annotations
from pathlib import Path
from clean_rules import CleanRule
__all__=["Dataset"]

WORK_DIR = Path(os.getcwd()).resolve()
PATH = WORK_DIR/"data"/"dirty_cafe_sales.csv"
class Dataset:
    def __init__(self,path:str = PATH):
            self.df: pd.DataFrame | None = None
            self.path=path
    def data(self,path:str = PATH) -> pd.DataFrame | None:
        if path is None:
             raise ValueError("没有提供数据路径")
        if not Path(path).exists():
            print("路径不存在")
            return None
        try:
            df =pd.read_csv(path,encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(path,encoding="latin-1")
        self.df = df
        return df
    def clean(self):
        if self.df is None:
            raise RuntimeError("请先使用load命令")
        self.df =  

