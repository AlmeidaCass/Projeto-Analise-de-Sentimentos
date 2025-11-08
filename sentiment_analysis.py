# sentiment_analysis.py

# --- Passo 1: Importar as Bibliotecas ---
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

print("Bibliotecas importadas.")

# --- Passo 2: Carregar os Dados ---
# Carregamos o CSV. 
# Usamos .head(10000) para pegar só as 10.000 primeiras linhas.
# Treinar com 50.000 pode ser lento na primeira vez. 10.000 é ótimo para começar.
try:
    df = pd.read_csv("IMDB Dataset.csv").head(50000)
    print(f"Dataset carregado. {len(df)} resenhas.")
except FileNotFoundError:
    print("Erro: Arquivo 'IMDB Dataset.csv' não encontrado.")
    print("Por favor, baixe-o do Kaggle e salve na mesma pasta do script.")
    exit()

# --- Passo 3: Preparar os Dados (X e y) ---
# Em ML, 'X' é o dado de entrada (as resenhas) e 'y' é o rótulo (o que queremos prever).
X = df['review']
y = df['sentiment']

# --- Passo 4: Dividir em Treino e Teste ---
# Esta é uma regra de ouro em ML. Nós separamos os dados:
# 1. Dados de TREINO (80%): O modelo usa para aprender.
# 2. Dados de TESTE (20%): O modelo usa para provar que aprendeu.
# random_state=42 garante que a divisão seja sempre a mesma.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Dados divididos em treino e teste.")

# --- Passo 5: Vetorização (A "Tradução" Mágica) ---
# O modelo não entende palavras, só números.
# O CountVectorizer transforma texto em uma matriz de contagem de palavras.
# Ex: "o filme foi bom" -> [o:1, filme:1, foi:1, bom:1]
# stop_words='english' remove palavras comuns (como 'the', 'is', 'a')

print("Iniciando vetorização...")
vectorizer = CountVectorizer(stop_words='english')

# 1. 'fit_transform' aprende o vocabulário dos dados de TREINO e os transforma em números.
X_train_vec = vectorizer.fit_transform(X_train)

# 2. 'transform' APENAS transforma os dados de TESTE, usando o vocabulário que já aprendeu.
# (Não usamos 'fit' aqui para não "contaminar" o teste com palavras novas)
X_test_vec = vectorizer.transform(X_test)

print("Textos vetorizados.")

# --- Passo 6: Treinar o Modelo ---
# Vamos usar o 'Multinomial Naive Bayes'. 
# É um modelo clássico, super rápido e ótimo para classificação de texto.
model = MultinomialNB()

print("Iniciando treinamento do modelo...")
# O .fit() é o comando de "aprender".
model.fit(X_train_vec, y_train)
print("Modelo treinado!")

# --- Passo 7: Avaliar o Modelo ---
# Vamos fazer as previsões nos dados de teste que o modelo NUNCA VIU.
y_pred = model.predict(X_test_vec)

# Comparamos as previsões (y_pred) com as respostas reais (y_test)
acc = accuracy_score(y_test, y_pred)

# Acurácia é a porcentagem de acertos.
print(f"Acurácia do modelo: {acc * 100:.2f}%")

# --- Passo 8: Testar na Prática! ---
print("\n--- Testando o modelo com novas frases ---")

# Vamos escrever nossas próprias resenhas
novas_resenhas = [
    "I've never seen anything so bad in my life.",  # Deve ser 'negative'
    "The actors were brilliant, truly amazing.",    # Deve ser 'positive'
    "The plot was a little bit boring, but the ending was a nice surprise.", # Ambíguo, vamos ver
    "My cat could have written a better script.",   # Deve ser 'negative'
    "A masterpiece."                               # Deve ser 'positive'
]

# 1. Transformamos nossas frases usando o MESMO vetorizador
novas_resenhas_vec = vectorizer.transform(novas_resenhas)

# 2. Fazemos a previsão
previsoes = model.predict(novas_resenhas_vec)

# 3. Mostramos os resultados
for resenha, sentimento in zip(novas_resenhas, previsoes):
    print(f"Resenha: '{resenha}' -> Sentimento: {sentimento}")