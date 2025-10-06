from src.proj_forecast.model.modprophet import ProphetModel
from src.proj_forecast.model.basicmodel import ModelData
import pandas as pd
import pytest

@pytest.fixture()
def model_prophet():
    ...


@pytest.fixture()
def run_prophet():
    path_train = 'src/proj_forecast/data/passengers.csv'
    
    data = pd.read_csv(path_train, sep=';')
    
    train = data[data["Month"] < "2023-01"]
    test = data[data["Month"] >= "2023-01"]
    model_p = ProphetModel(data_train=train, 
                           data_test=test, 
                           periods=12, 
                           freq='MS').forecast_data()

    
    values = {
        'name': model_p.name,
        'fit': model_p.fit,
        'forecast': model_p.forecast_data
    }
    
    return values
 
def test_prophet(run_prophet):
    
    val = run_prophet.copy()
    assert isinstance(val, dict)
    assert isinstance(val['name'], str)
    assert isinstance(val['forecast'], pd.DataFrame)
