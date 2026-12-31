# Detecção de Fraudes em Cartões de Crédito

Projeto de Machine Learning para classificação de transações fraudulentas em uma base altamente desbalanceada.

## Problema

O objetivo é identificar transações fraudulentas (`Class = 1`). Como fraudes representam aproximadamente 0,17% da base, a acurácia isolada é enganosa: um classificador que prevê sempre “normal” pode acertar quase tudo e ainda assim não detectar nenhuma fraude.

Por isso, o projeto prioriza recall, precisão, F1 e a curva Precision-Recall. Também reporta ROC-AUC e Average Precision.

## Dados

- Fonte: [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)
- `Time`: tempo decorrido desde a primeira transação do conjunto.
- `Amount`: valor da transação.
- `Class`: 1 para fraude e 0 para normal.
- `V1` a `V28`: componentes obtidos por PCA para anonimização.

## Preparação

1. Leitura direta do CSV com pandas.
2. Inspeção de dimensões, valores ausentes, duplicatas e distribuição da variável-alvo.
3. Criação de `Amount_log` com `numpy.log1p`.
4. Remoção de `Amount` original e `Time` nesta primeira versão.
5. Separação treino/teste estratificada.
6. Padronização dentro de `Pipeline`, para evitar vazamento entre treino e teste.

## Modelos

- Regressão logística com pesos balanceados.
- Random Forest com `class_weight='balanced_subsample'`.
- XGBoost com `scale_pos_weight`.
- Busca de hiperparâmetros com `GridSearchCV`, validação cruzada estratificada e seleção por recall.
- Experimento adicional com undersampling e oversampling.

## Avaliação e explicabilidade

O notebook apresenta relatório de classificação, matriz de confusão, ROC e Precision-Recall. Compara limiares de decisão e inclui importância dos coeficientes e explicações SHAP.

**Importante:** preencha a seção de conclusões do notebook depois de executar o projeto. Não invente métricas: elas dependem da execução e do ambiente. O limiar 0,30 é apenas um exemplo inicial; deve ser escolhido com dados de validação e considerando o custo dos falsos positivos.

Como `V1` a `V28` são componentes PCA, SHAP explica a contribuição dos componentes para a previsão, mas não revela diretamente uma causa de negócio compreensível.

## Como executar

### Google Colab
1. Faça upload de `Projeto_Deteccao_Fraudes_Cartao.ipynb` no Google Colab.
2. Execute as células em ordem.
3. Se necessário, instale as dependências descomentando a linha `%pip install`.
4. Aguarde o download da base e a execução dos modelos.
5. Salve o notebook com as saídas e gráficos.

### Ambiente local
Instale Python 3.10+ e as dependências:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap imbalanced-learn jupyter
```

Abra o notebook:

```bash
jupyter notebook Projeto_Deteccao_Fraudes_Cartao.ipynb
```

## Diferenças e melhorias metodológicas

- A padronização está dentro dos pipelines para reduzir risco de data leakage.
- O limiar é examinado em validação separada, em vez de ser escolhido no teste.
- A busca de hiperparâmetros usa recall e validação cruzada estratificada.
- O reamostramento é feito dentro do pipeline, somente nos dados de treino de cada fold.
- O notebook compara métricas apropriadas ao desbalanceamento e inclui Average Precision.

## Estrutura

```text
projeto_fraudes_cartao/
├── Projeto_Deteccao_Fraudes_Cartao_final.ipynb
└── README.md
```

## Limitações

Este é um estudo educacional. Antes de uso real, seriam necessários validação temporal, avaliação de custos, monitoramento de deriva, controles de privacidade e validação operacional.
