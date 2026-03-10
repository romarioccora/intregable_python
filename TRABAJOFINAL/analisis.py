import pandas as pd
import numpy as np
df = pd.read_csv("dataset_bancos.csv")

promedio_precios = df.groupby("empresa")[["precio_apertura","precio_cierre"]].mean()
print(promedio_precios)



df["variacion_precio"] = df["precio_cierre"] - df["precio_apertura"]

print("\nVariación de precios:")
print(df[["empresa","precio_apertura","precio_cierre","variacion_precio"]].head())

print("\nConteo de tendencias del mercado:")
print(df["tendencia"].value_counts())


