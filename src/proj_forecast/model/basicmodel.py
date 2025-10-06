from abc import ABC, abstractmethod
from typing import List
import pandas as pd
from dataclasses import dataclass


@dataclass
class ModelData:
    name: str=None,
    fit:object =None,
    forecast_data: pd.DataFrame = None
    

class BasicModel(ABC):
    def __init__(self, data_train:pd.DataFrame,
                 data_test: pd.DataFrame,
                 periods:int, freq:str):
        self.data_train = data_train
        self.data_test = data_test
        self.periods = periods
        self.freq = freq
        self.models: List[ModelData] = []

    @abstractmethod
    def forecast_data(self):
        pass
