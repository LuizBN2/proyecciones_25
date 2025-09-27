import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from tqdm import tqdm
import joblib

# 1. Cargar dataset
df = pd.read_csv("data/datav2.csv")

# Asegurar que ingresos no tenga nulos
df = df.dropna(subset=["ingresos"])

# 2. Modelo de regresión lineal por empresa
predicciones = []

for empresa, datos in tqdm(df.groupby("nit"), desc="Generando predicciones"):
    datos = datos.sort_values("año")

    if len(datos) >= 3:  # mínimo 3 años para ajustar modelo
        X = datos[["año"]]
        y = datos["ingresos"]

        modelo = LinearRegression()
        modelo.fit(X, y)        

        # Proyectar para 2025 y 2026
        for futuro in [2025, 2026]:
            df_años = pd.DataFrame({'año':[futuro]})
            ingreso_pred = modelo.predict(df_años)[0]
            predicciones.append({
                "nit": empresa,
                "año": futuro,
                "ingreso_predicho": max(0, ingreso_pred)  # evitar negativos
            })
#Guardamos el modelo
joblib.dump(modelo, "data/modelo_linreg.pkl")
print("✅ Modelo guardado en modelo_linreg.pkl")


# 3. Convertir predicciones a DataFrame
df_pred = pd.DataFrame(predicciones)
#Guardamos las predicciones / lo que más tarda
df_pred.to_pickle("data/predicciones_linreg.pkl")
print("✅ Predicciones guardadas en predicciones_linreg.pkl")
# 4. Ranking de empresas para 2026
ranking_2026 = df_pred[df_pred["año"] == 2026].sort_values("ingreso_predicho", ascending=False).head(10)

print("Top 10 empresas con mayores ingresos proyectados en 2026:")
print(ranking_2026)
