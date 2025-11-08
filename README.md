# Projeto 2: Análise de Sentimento de Resenhas de Filmes (NLP)

Este projeto é uma introdução clássica ao Processamento de Linguagem Natural (PLN) e ao fluxo de trabalho de Machine Learning. O objetivo é construir e treinar um modelo capaz de ler uma resenha de filme (em inglês) e classificá-la como "Positiva" ou "Negativa".

## O Que Ele Faz

O script utiliza um conjunto de dados de 50.000 resenhas de filmes do IMDb. Ele processa esses textos, treina um modelo de classificação `Naive Bayes` e, ao final, é capaz de prever o sentimento de novas frases que ele nunca viu antes, alcançando uma acurácia de **85.65%**.

## Fluxo de Trabalho e Tecnologias

Este projeto demonstra o pipeline fundamental de um projeto de ML para classificação de texto:

1.  **Carregamento de Dados:** Uso da biblioteca `pandas` para carregar o arquivo `IMDB Dataset.csv`.
2.  **Divisão de Dados:** Separação dos dados em features (X = texto da resenha) e rótulos (y = sentimento).
3.  **Treino e Teste:** Divisão do conjunto de dados em 80% para treino e 20% para teste usando `train_test_split` da `scikit-learn`, garantindo que o modelo seja avaliado em dados desconhecidos.
4.  **Vetorização (O Passo Chave de NLP):** Textos não podem ser lidos por modelos de ML. Usamos o `CountVectorizer` da `scikit-learn` para converter as frases em um vetor numérico que conta a frequência de cada palavra.
    * `stop_words='english'` foi usado para remover palavras comuns (como 'the', 'is', 'a') que não agregam valor ao sentimento.
5.  **Treinamento do Modelo:** Foi usado o modelo `MultinomialNB` (Multinomial Naive Bayes), um algoritmo clássico e muito eficaz para classificação de texto.
6.  **Avaliação:** O modelo treinado foi testado no conjunto de 20% de teste, e sua performance foi medida com `accuracy_score`.

## Tecnologias Utilizadas

* **Python 3**
* **Pandas**: Para carregamento e manipulação dos dados.
* **Scikit-learn (sklearn)**: Para:
    * `train_test_split` (divisão dos dados)
    * `CountVectorizer` (pré-processamento e vetorização do texto)
    * `MultinomialNB` (o modelo de Machine Learning)
    * `accuracy_score` (avaliação de performance)

## Como Executar

### 1. Pré-requisitos

Certifique-se de ter as bibliotecas instaladas:

```bash
pip install pandas scikit-learn
```

### 2. Dataset

Este script assume que o arquivo `IMDB Dataset.csv` (obtido do Kaggle) está na **mesma pasta** do script.

### 3. Execução

Abra um terminal na pasta do projeto e execute:

```bash
python sentiment_analysis.py
```

### Resultado da Execução

O script irá carregar os 50.000 exemplos, treinar o modelo e, ao final, imprimir a acurácia e testar algumas frases personalizadas:

```
Bibliotecas importadas.
Dataset carregado. 50000 resenhas.
Dados divididos em treino e teste.
Iniciando vetorização...
Textos vetorizados.
Iniciando treinamento do modelo...
Modelo treinado!
Acurácia do modelo: 85.65%

--- Testando o modelo com novas frases ---
Resenha: 'I've never seen anything so bad in my life.' -> Sentimento: negative
Resenha: 'The actors were brilliant, truly amazing.' -> Sentimento: positive
Resenha: 'The plot was a little bit boring, but the ending was a nice surprise.' -> Sentimento: negative
Resenha: 'A masterpiece.' -> Sentimento: positive
```

