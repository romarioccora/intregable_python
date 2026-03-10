import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


df = pd.read_csv("dataset_bancos.csv")
X = pd.get_dummies(df.drop(columns=["fecha","tendencia"]))
y = df["tendencia"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier()
model.fit(X_train, y_train)


pred = model.predict(X_test)
pred_proba = model.predict_proba(X_test)


resultados = pd.DataFrame({
    "Predicción": pred,
    "Probabilidad_0": pred_proba[:,0],
    "Probabilidad_1": pred_proba[:,1]
})
print(resultados)