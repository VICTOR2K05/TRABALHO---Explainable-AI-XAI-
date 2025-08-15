import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

# Carregar dataset
df = pd.read_csv("credito_sintetico_com_nomes.csv")

# Guardar nomes para referência
nomes_clientes = df["nome_cliente"]

# Remover coluna de nome do cliente
df_model = df.drop(columns=["nome_cliente"])

# Codificar variáveis categóricas
label_encoders = {}
for col in df_model.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    label_encoders[col] = le

# Separar features e alvo
X = df_model.drop("risco", axis=1)
y = df_model["risco"]

# Dividir treino e teste
X_train, X_test, y_train, y_test, nomes_train, nomes_test = train_test_split(
    X, y, nomes_clientes, test_size=0.2, random_state=42
)

# Criar e treinar modelo
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Avaliar modelo
y_pred = model.predict(X_test)
print("Relatório de classificação:")
print(classification_report(y_test, y_pred, target_names=["Bom", "Mau"]))

# Salvar modelo e objetos auxiliares
joblib.dump(model, "modelo_credito.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump((X_train, X_test, y_train, y_test, nomes_train, nomes_test), "dados_treinamento.pkl")

print("\nModelo salvo com sucesso!")