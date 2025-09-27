import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from utils import ModeloIngresos
from campos import Campos
import os

mod = ModeloIngresos()
cam = Campos()

if st.session_state.modelo == "Regresión Lineal":
        st.write("Has seleccionado **Regresión Lineal**.")
        if os.path.exists("data/predicciones_linreg.pkl"):
            df_año = modelo_linreg()           

            #creamos un slider para seleccionar el año
            col1 , col2 = st.columns(2, gap="large")
            with col1:
                año_seleccionado = st.slider("Selecciona el año para ver las predicciones:", 2025, 2026, 2026)
            
            with col2:
                st.subheader(f"Mostrando predicciones para el año **{año_seleccionado}**")
            
            #si selecciono el año 2025 muestra 1 tab, si selecciono 2026 muestra 2 tabs con ciclo for
            tabs = st.tabs([f"Año {año}" for año in range(2025, año_seleccionado + 1)])
            for i, año in enumerate(range(2025, año_seleccionado + 1)):
                with tabs[i]:
                    st.subheader(f"Predicciones para el año {año}")
                    
                    st.dataframe(df_año, hide_index=True) 
        else:
            st.warning("⚠️ No se encontraron predicciones guardadas para Regresión Lineal. Por favor, ejecuta el script `model_linreg.py` primero.")
    
#separa el código anterior en una función de streamlit y otra de lógica
def modelo_linreg():
    df_pred = pd.read_pickle("data/predicciones_linreg.pkl")
    df_pred_ = df_pred.rename(columns=cam.renombrar)

    df_año = df_pred_[df_pred_["Año"] == año].sort_values("Ingreso Proyectado", ascending=False).head(10)
    df_año['Ranking'] = range(1, len(df_año) + 1)
    #poner formato moneda a la columna Ingreso Proyectado
    df_año['Ingreso Proyectado'] = df_año['Ingreso Proyectado'].apply(lambda x: f"${x:,.0f}")
    df_año = df_año[['Ranking', 'Razón Social', 'Ingreso Proyectado']]
    return df_año

    
