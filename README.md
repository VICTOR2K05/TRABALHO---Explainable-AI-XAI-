# Decifrando a Caixa Preta: Tornando Modelos de Crédito Explicáveis com LIME

## 📌 Contexto do Problema
Modelos de inteligência artificial podem prever com alta precisão se um cliente terá ou não crédito aprovado.  
O problema é que, muitas vezes, **ninguém entende o motivo** da decisão — nem clientes, nem gestores, nem órgãos reguladores.

No contexto de crédito bancário, isso pode gerar **desconfiança** e até problemas legais.  
A solução é usar técnicas de **IA Explicável** para mostrar, de forma clara, quais fatores mais influenciaram a decisão.

## 🎯 Objetivo
O objetivo deste projeto foi:
1. Treinar um modelo de Machine Learning usando um **dataset sintético** com nomes de clientes.
2. Utilizar a biblioteca **LIME** para explicar **caso a caso** as decisões do modelo.
3. Gerar gráficos que mostrem quais variáveis mais pesaram na aprovação ou reprovação do crédito.

## 📊 Dataset Utilizado
- **Nome:** Crédito Sintético com Nomes
- **Registros:** 1.000 clientes
- **Atributos:** Nome, valor do empréstimo, duração, histórico de crédito, propósito, idade, tempo de emprego, tipo de moradia e risco (Bom ou Mau).
- **Tarefa:** Classificação binária (Bom pagador / Mau pagador)

## 🛠️ Tecnologias Utilizadas
- Python 3
- Pandas / NumPy
- Scikit-learn
- Random Forest Classifier
- LIME (Local Interpretable Model-Agnostic Explanations)
- Matplotlib
- Joblib

## 🔍 Modelo Preditivo
O algoritmo **Random Forest Classifier** foi usado por ser rápido, robusto e preciso.  
O modelo foi treinado com **80% dos dados** e testado com **20% restantes**.

### Métricas de Avaliação:
- Acurácia geral: **93%**
- Classe Bom: Precisão 94%, Recall 97%
- Classe Mau: Precisão 84%, Recall 73%

## 🧠 Aplicação do LIME
O **LIME** foi usado para explicar a decisão para **um cliente específico**, escolhido aleatoriamente.

Exemplo:
- **Cliente:** Ana Souza
- **Previsão do modelo:** Mau pagador
- **Principais fatores negativos:** Histórico de crédito "Ruim" (+0.45 para "Mau"), idade baixa (+0.20 para "Mau")
- **Fatores positivos:** Renda alta (+0.30 para "Bom")

O gráfico gerado pelo LIME mostra barras **verdes** (fatores que puxaram para aprovação) e **vermelhas** (fatores que puxaram para reprovação).

## 📂 Estrutura do Projeto

📁 projeto-lime-credito
│── credito_sintetico_com_nomes.csv
│── modelo_credito.py
│── explicacao_lime.py
│── requirements.txt
│── README.md
│── explicacao_lime_cliente.png


## 📜 Como Executar

## 1. Clone este repositório:
```bash
git clone https://github.com/seuusuario/projeto-lime-credito.git
```

## 2. Instale as dependências:
```bash
 pip install -r requirements.txt
```

## 3. Treine o modelo:
```bash
python modelo_credito.py
```

## 4. Gere a explicação:
```bash
python explicacao_lime.py
```

## 📝 Reflexões
- A interpretabilidade ajuda a criar confiança no modelo.
- Clientes e gestores conseguem entender o porquê da decisão.
- Possibilita detectar e corrigir viéses do modelo
- Limitação: o LIME explica um caso por vez.