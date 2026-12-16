import numpy as np
import pandas as pd


class CleanRule:
    def __init__(self,data:pd.DataFrame | None = None):
        self.df = data
    def _dropna(self):
        self.df.dropna()