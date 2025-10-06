from src.proj_forecast.model.basicmodel import BasicModel, ModelData
import pandas as pd
from prophet import Prophet

class ProphetModel(BasicModel):
    def __init__(self, data_train:pd.DataFrame,
                 data_test: pd.DataFrame,
                 periods:int, freq:str):  
        super().__init__(data_train=data_train, data_test=data_test,periods=periods,freq=freq)
        
        self.namemodel = Prophet()
        
    def forecast_data(self):
        
        if len(self.data_train.columns )> 2:
            raise ValueError('The dataframe needs to have also two columns: [Datetime,  y]')
        
        data_train = self.data_train.copy()
        data_train.columns = ['ds', 'y']    
           
        fit = self.namemodel.fit(data_train)
    
        df_future = self.namemodel.make_future_dataframe(
                                                    periods=self.periods, 
                                                    freq=self.freq
                                                    )
        
                                        
        forecast = self.namemodel.predict(df_future)
        values = ModelData('Prophet', fit, forecast)
        self.models.append(values)  
        return values
        
         

