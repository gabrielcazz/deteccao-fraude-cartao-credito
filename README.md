# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto de ciência de dados focado na identificação de transações fraudulentas em uma base altamente desbalanceada, utilizando pipelines do Scikit-Learn, ajuste de limiar de decisão e explicabilidade com SHAP.

## 1. O Problema e o Desafio do Desbalanceamento
A base utilizada contém transações reais onde apenas **0,17%** correspondem a fraudes (`Class = 1`) e **99,83%** são transações legítimas (`Class = 0`). 

Nesse cenário, a **acurácia é enganosa**: um modelo trivial que classifica todas as operações como normais atinge 99,83% de acurácia sem detectar nenhuma fraude. Por isso, a avaliação foi direcionada para a classe positiva:
- **Recall (Sensibilidade):** Prioridade principal para minimizar falsos negativos (fraudes que passam sem bloqueio).
- **Precisão:** Controle de falsos positivos para evitar bloquear cartões de clientes legítimos.
- **F1-Score e Curva Precision-Recall:** Equilíbrio entre captura de fraude e experiência do cliente.

## 2. Preparação dos Dados
- Coleta direta via URL (`pd.read_csv`) sem versionamento do arquivo CSV bruto no repositório.
- Transformação logarítmica (`np.log1p`) na variável `Amount` para reduzir assimetria de escala.
- Separação estratificada (`stratify=y`) entre treino (80%) e teste (20%).
- Padronização com `StandardScaler` ajustado exclusivamente nos dados de treino para evitar vazamento de dados (*data leakage*).

## 3. Comparação de Modelos (Classe Fraude)
*(Preencha a tabela abaixo após executar o notebook no Google Colab)*

| Modelo | Recall | Precisão | F1-Score |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Baseline) | - | - | - |
| Random Forest (`class_weight='balanced'`) | - | - | - |
| XGBoost (`scale_pos_weight`) | - | - | - |

## 4. Ajuste de Limiar e Explicabilidade (SHAP)
- **Limiar de Decisão:** Ao reduzir o corte de probabilidade de `0.50` para `0.30` no Pipeline otimizado via `GridSearchCV`, observa-se o aumento do Recall para capturar mais fraudes reais.
- **Insights do SHAP:** As variáveis transformadas por PCA (como `V14`, `V17` e `V12`) destacam-se como os principais fatores na decisão do modelo.

## 5. Evoluções Aplicadas ao Projeto
- Encapsulamento completo do fluxo (`StandardScaler` + Classificador) em `Pipeline` com busca de hiperparâmetros via `GridSearchCV` otimizado por `recall`.
- Avaliação adicional entre técnicas de balanceamento (`class_weight` vs. reamostragem com `imblearn`).
