import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import joblib
#para evitar inifinitos
from sklearn.impute import SimpleImputer


#Función para cargar y prepocesar datos
def cargar_y_preprocesar_datos(ruta="data/datav2.csv"):
    # 1. Cargar dataset
    df = pd.read_csv(ruta)
    df = df.dropna(subset=["nit"]) #eliminar nit vacías
    df = df.dropna(subset=["ingresos"])  # eliminar ingresos vacíos

    # 2. Crear variables adicionales
    df = df.sort_values(["nit", "año"])

    # Ingresos año anterior
    df["ingreso_anterior"] = df.groupby("nit")["ingresos"].shift(1)

    # Crecimiento interanual
    df["crecimiento"] = (df["ingresos"] - df["ingreso_anterior"]) / df["ingreso_anterior"]

    # Llenar NaN con 0
    df = df.fillna(0)

    # 3. Codificar sector (ciiu) y empresa: el LabelEncoder lo que hace es convertir texto a números
    le_ciiu = LabelEncoder()
    df["ciiu_enc"] = le_ciiu.fit_transform(df["ciiu"])

    le_empresa = LabelEncoder()
    df["nit_enc"] = le_empresa.fit_transform(df["nit"])

    # 4. Variables de entrada y salida
    X = df[["año", "ciiu_enc", "nit_enc", "ingreso_anterior", "crecimiento"]]
    y = df["ingresos"]

    # Separamos en datos de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    variables = {
        'X_train' : X_train, 
        'X_test' : X_test, 
        'y_train' : y_train, 
        'y_test' : y_test,
        'df' : df
    }
    return X_train, X_test, y_train, y_test, df

# Función principal para entrenar el modelo y hacer predicciones
def entrenar_modelo(df, X_train, y_train):
    if not np.isnan(X_train.to_numpy()).any() and not np.isinf(X_train.to_numpy()).any():
        # Creamos el modelo
        modelo = RandomForestRegressor(n_estimators=200, 
                                    random_state=42,
                                    n_jobs=-1,
                                    verbose=0)
        
        print("\nEntrenando modelo...\n")
        # Entrenamos el modelo    
        modelo.fit(X_train, y_train)

        #Guardamos el modelo
        joblib.dump(modelo, "data/modelo_rfr.pkl")
        print("✅ Modelo guardado en modelo_rfr.pkl")

        # 6. Predicción de futuros años (2025 y 2026)
        predicciones = []

        for nit in tqdm(df["nit"].unique(), desc="Generando predicciones"):
            datos_nit = df[df["nit"] == nit].sort_values("año")
            if datos_nit.empty:
                continue
            
            ultimo = datos_nit.iloc[-1]
            ingreso_anterior = ultimo["ingresos"]

            for futuro in [2025, 2026]:
                X_fut = pd.DataFrame({
                    "año": [futuro],
                    "ciiu_enc": [ultimo["ciiu_enc"]],
                    "nit_enc": [ultimo["nit_enc"]],
                    "ingreso_anterior": [ingreso_anterior],
                    "crecimiento": [0]  # asumimos crecimiento inicial 0
                })
                ingreso_pred = modelo.predict(X_fut)[0]
                
                predicciones.append({
                    "nit": nit,
                    "año": futuro,
                    "ingreso_predicho": max(0, ingreso_pred)
                })
                
                ingreso_anterior = ingreso_pred  # para encadenar predicciones
        
        return predicciones
    else:
        print("No se pudo entrenar el modelo ni guardar las predicciones.")

# Función para manejar NaN e infinitos en los datos de entrenamiento
def manejar_nan_inf(X_train):
    #Pruebas para error de NaN o Infinitos o floats muy grandes en X_train
    print("¿Hay NaN en X_train?:\n", np.isnan(X_train).any())
    print("\n¿Hay Infinito en X_train?:\n", np.isinf(X_train).any())
    print("\nMáximo valor en X_train:\n", np.max(X_train))
    print("\nMínimo valor en X_train:\n", np.min(X_train))

# Función para reemplaza e imputar NaN e infinitos
def reemplazar_e_imputar(X_train, X_test):
    # Reemplazamos inf y -inf por NaN
    X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Imputar NaN con la media de la columna
    imputer = SimpleImputer(strategy='mean')
    X_train[:] = imputer.fit_transform(X_train)  # mantiene DataFrame
    X_test[:] = imputer.transform(X_test)

    return X_train, X_test

# Función de guardado
def guardado(predicciones):
    df_pred = pd.DataFrame(predicciones)
    #Guardamos las predicciones / lo que más tarda
    df_pred.to_pickle("data/predicciones_rfr.pkl")
    print("✅ Predicciones guardadas en predicciones_rfr.pkl")

    ranking_2026 = df_pred[df_pred["año"] == 2026].sort_values("ingreso_predicho", ascending=False).head(10)

    print("Top 10 empresas con mayores ingresos proyectados en 2026:")
    print(ranking_2026)


# Función principal de la aplicación
def principal():
    ruta="data/datav2.csv"
    """variables = cargar_y_preprocesar_datos(ruta=ruta)
    X_train = variables['X_train']
    X_test = variables['X_test']
    y_train = variables['y_train']
    y_test = variables['y_test']
    df = variables['df']"""

    X_train, X_test, y_train, y_test, df = cargar_y_preprocesar_datos(ruta=ruta)

    if not np.isnan(X_train.to_numpy()).any() and not np.isinf(X_train.to_numpy()).any():
        # 7. Ranking de empresas para 2026
        predicciones = entrenar_modelo(df=df, X_train=X_train, y_train=y_train)
        guardado(predicciones=predicciones)        
    else:
        print("\nInforme de datos originales:\n")
        manejar_nan_inf(X_train=X_train)
        X_train, X_test = reemplazar_e_imputar(X_train=X_train, X_test=X_test)
        print("\nInforme de datos modificados:\n")
        manejar_nan_inf(X_train=X_train)
        predicciones = entrenar_modelo(df=df, X_train=X_train, y_train=y_train)
        guardado(predicciones=predicciones)
 

# Llamada principal
if __name__ == "__main__":
    principal()

 

#python model_linreg.py
#python model_ranfor_reg.py
#python -m streamlit run app.py"""
