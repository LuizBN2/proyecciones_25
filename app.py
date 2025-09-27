import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from utils import ModeloIngresos
from campos import Campos
import os

st.set_page_config(page_title="Predicción de Ingresos", page_icon="🏭" ,layout="wide")

st.title("📊 Predicción de Ingresos Empresariales")

mod = ModeloIngresos()
cam = Campos()

#cargar archivos
def datos():

    with st.sidebar:
        default_path = "data/datav2.csv"
        archivo = st.file_uploader("Sube tu dataset (CSV)", type=["csv"])

        if archivo is not None:
            df = mod.cargar_datos(archivo)
            return df
        else:
            if os.path.exists(default_path):
                st.info(f"⚡ Usando archivo por defecto: '{default_path}'")
                df = mod.cargar_datos(default_path)
                return df
            else:
                st.error("❌ No se ha subido un archivo y no existe el archivo por defecto en `data/`.")
                st.stop()
                return pd.DataFrame()

#área principal
def principal():
    col1 , col2 = st.columns([5,1], gap="large") 
    with col2:
        st.subheader("Datos")
    df = datos()

    with st.expander("📑 **Vista previa**", expanded=False):
        #cambiar los nombres de las columnas con el diccionarion de cam.renombrar como copia
        df_ = df.copy().rename(columns=cam.renombrar)
        st.subheader("Dataset")
        st.dataframe(df_.head())
        st.subheader("Estadísticas Generales")
        st.write(df_.describe().T)        
    
            
    #Selección de modelo
    with st.sidebar:
        st.subheader("Modelo de Predicción")
        st.radio("Seleccione el modelo a usar:",
                ("Regresión Lineal", "Random Forest Regression"), 
                key="modelo")
        año_seleccionado = st.sidebar.slider("**Selecciona el año para ver las predicciones:**", 2025, 2026, 2026)
        

    if st.session_state.modelo == "Regresión Lineal":
        modelo = "rl"
        ruta = "data/predicciones_linreg.pkl"
    elif st.session_state.modelo == "Random Forest Regression":
        modelo = "rfr"
        ruta = "data/predicciones_rfr.pkl"


   
    if st.session_state.modelo == "Regresión Lineal":
        df_pred = mod.cargar_predicciones(ruta=ruta, modelo=modelo)
        st.write("Has seleccionado **Regresión Lineal**.")
    elif st.session_state.modelo == "Random Forest Regression":
        df_pred = mod.cargar_predicciones(ruta=ruta, modelo=modelo)
        st.write("Has seleccionado **Random Forest Regression**.")
    
    
    if df_pred is not None:
        #creamos un slider para seleccionar el año
        col1 , col2 = st.columns([4,2], gap="large")        
            
        with col2:
            st.subheader(f"Mostrando predicciones")
        
        #si selecciono el año 2025 muestra 1 tab, si selecciono 2026 muestra 2 tabs con ciclo for
        tabs = st.tabs([f"Año {año}" for año in range(2025, año_seleccionado + 1)])
        
        for i, año in enumerate(range(2025, año_seleccionado + 1)):
            with tabs[i]:
                st.subheader(f"Predicciones para el año {año}")
                df_año = mod.obtener_top_por_año(año)
                st.dataframe(df_año, hide_index=True) 
    else:
        st.warning("⚠️ No se encontraron predicciones guardadas para Regresión Lineal. Por favor, ejecuta el script `model_linreg.py` primero.")




#Lanzador
if __name__ == "__main__":
    principal()