import pandas as pd
from campos import Campos
import os

cam = Campos()
class ModeloIngresos():    

    #constructor
    def __init__(self):
        self.df = None
        self.df_pred = None
        

    def cargar_datos(self, archivo):
        df = pd.read_csv(archivo)
        self.df = df
        return df
    
    def cargar_predicciones(self, ruta="data/predicciones_linreg.pkl", modelo="Regresión Lineal"):        
        if os.path.exists(ruta):
            df_pred = pd.read_pickle(ruta)
            df_pred = df_pred.rename(columns=cam.renombrar)
            self.df_pred = df_pred
            return df_pred
        return None
    
    def obtener_top_por_año(self, año, top=10):
        if self.df_pred is None:
            return pd.DataFrame()
        
        df_año = (
            self.df_pred[self.df_pred["Año"] == año]
            .sort_values("Ingreso Proyectado", ascending=False)
            .head(top)
        )
        df_año["Ranking"] = range(1, len(df_año) + 1)
        df_año["Ingreso Proyectado"] = df_año["Ingreso Proyectado"].apply(
            lambda x: f"${x:,.0f}"
        )
        df_año_unique = self.df.groupby('nit').first().reset_index()
        df_año_unique = df_año_unique.rename(columns=cam.renombrar)
        df_año = df_año.merge(df_año_unique[["NIT", "Razón Social"]].drop_duplicates(), left_on='NIT', right_on='NIT', how='left')
        
        return df_año[["Ranking", "NIT", "Razón Social" ,"Ingreso Proyectado"]]
    
    
    

    
    