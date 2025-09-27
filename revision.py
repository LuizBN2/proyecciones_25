import pandas as pd

# Cargar el dataset
df = pd.read_csv("data/modificada.csv")

# Vista general
info = df.info()
head = df.head()

# Revisar valores faltantes
missing = df.isnull().sum()

# Estadísticas generales de ingresos
stats_ingresos = df["ingresos"].describe()

# Agrupación por empresa y conteo de años disponibles
years_per_company = df.groupby("razon_social")["año"].nunique().sort_values(ascending=False)

# Rango de años en el dataset
years_range = (df["año"].min(), df["año"].max())

print(info)
print(head)
print(missing)
print(stats_ingresos)
print(years_per_company.head(10))
print(years_range)

"""
📂 Estructura del dataset

Filas: 173,111

Columnas: 6 (razon_social, ciiu, año, ingresos, mis_razon_social, mis_ingresos)

Rango de años: 2019 – 2024

📉 Valores faltantes

ingresos: faltan 12,233 registros

mis_razon_social: casi vacía (solo 158 registros)

El resto está completo.

💰 Estadísticas de ingresos

Media: 405 millones

Mediana: 58 millones

Mínimo: 10

Máximo: 481 billones (!!, outlier clarísimo)

Los ingresos están muy desbalanceados (algunas empresas gigantes, la mayoría pequeñas).

🏢 Empresas y años disponibles

La mayoría de empresas tienen muy pocos años registrados.

Solo unas cuantas tienen 6 años completos (2019–2024).
Ejemplos:

PUBLICIDAD MOVIL DE COLOMBIA SAS

BUCEFALO SAS

HARINERA PARDO S.A.

PROVECAMPO SAS, etc.

Esto confirma por qué ARIMA falla → muchas series son demasiado cortas o incompletas.
"""