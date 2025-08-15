import joblib
import numpy as np
import matplotlib.pyplot as plt
import lime
import lime.lime_tabular
import random

# Carregar objetos salvos
model = joblib.load("modelo_credito.pkl")
label_encoders = joblib.load("label_encoders.pkl")
X_train, X_test, y_train, y_test, nomes_train, nomes_test = joblib.load("dados_treinamento.pkl")

# Criar explicador LIME
explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns,
    class_names=label_encoders['risco'].classes_,  # ['Bom', 'Mau']
    mode='classification'
)

# Escolher cliente aleatório
cliente_index = random.randint(0, len(X_test) - 1)
cliente_nome = nomes_test.iloc[cliente_index]
cliente_dados = X_test.iloc[cliente_index]

# Previsão e probabilidades
predicao = model.predict([cliente_dados])[0]
probs = model.predict_proba([cliente_dados])[0]

classe_prevista = label_encoders['risco'].inverse_transform([predicao])[0]

print(f"\n📌 Cliente selecionado: {cliente_nome}")
print(f"📊 Classe prevista: {classe_prevista} ({'Crédito Aprovado' if classe_prevista == 'Bom' else 'Crédito Negado'})")
print(f"🔍 Probabilidade - Bom: {probs[0]:.2%} | Mau: {probs[1]:.2%}")

# Gerar explicação
explicacao = explainer.explain_instance(
    data_row=cliente_dados,
    predict_fn=model.predict_proba
)

# Mostrar resumo textual
print("\n📈 Principais fatores que influenciaram a decisão:")
for feature, peso in explicacao.as_list():
    direcao = "↑ Aprovar" if peso > 0 else "↓ Negar"
    print(f" - {feature} ({peso:.3f}) → {direcao}")

# Mostrar e salvar gráfico
fig = explicacao.as_pyplot_figure()
plt.title(f"Explicação LIME - Cliente: {cliente_nome} (Previsto: {classe_prevista})")
plt.tight_layout()
plt.savefig("explicacao_lime_cliente.png")
plt.show()