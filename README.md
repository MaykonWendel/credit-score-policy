# 💳 Score e Política de Crédito

> Prever quem pode atrasar é só metade do trabalho. A outra metade é decidir **quem aprovar**.

[![App no Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-score-policy.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![LightGBM](https://img.shields.io/badge/Modelo-LightGBM-green)
![SHAP](https://img.shields.io/badge/Explicabilidade-SHAP-orange)

Projeto de ponta a ponta de risco de crédito: análise exploratória, modelagem, escolha do ponto de corte pelo retorno financeiro, explicabilidade e publicação de um simulador.

🔗 **Teste o simulador:** https://credit-score-policy.streamlit.app/

---

## 📌 Sumário

1. [O problema de negócio](#-o-problema-de-negócio)
2. [Resumo dos resultados](#-resumo-dos-resultados)
3. [Os dados](#-os-dados)
4. [Arquitetura do projeto](#-arquitetura-do-projeto)
5. [Análise exploratória](#-análise-exploratória)
6. [Preparação dos dados](#-preparação-dos-dados)
7. [Modelagem](#-modelagem)
8. [Como ler as métricas](#-como-ler-as-métricas)
9. [Política de crédito](#-política-de-crédito)
10. [Explicabilidade](#-explicabilidade)
11. [O simulador](#-o-simulador)
12. [Como rodar](#-como-rodar)
13. [Limitações](#-limitações)
14. [Próximos passos](#-próximos-passos)
15. [Aprendizados](#-aprendizados)

---

## 🎯 O problema de negócio

Toda instituição que concede crédito convive com dois erros possíveis:

| Decisão | O cliente paga | O cliente não paga |
|---|---|---|
| **Aprovar** | Receita | Perda de boa parte do valor |
| **Recusar** | Receita desperdiçada | Perda evitada |

Esses erros não custam o mesmo. Por isso, um bom modelo não basta: é preciso uma **política** que transforme a probabilidade estimada em decisão.

O projeto responde a três perguntas:

1. Qual é a probabilidade de um cliente ter dificuldade de pagamento?
2. A partir de qual probabilidade o pedido deve ser recusado?
3. Quais informações mais pesam nessa estimativa?

## 🏆 Resumo dos resultados

No conjunto de teste, sob **premissas hipotéticas** (ganho de 10% sobre bons pagadores e perda de 60% sobre inadimplentes):

| Política | Corte | Aprovação | Inadimplência nos aprovados | Lucro estimado | Ganho sobre aprovar todos |
|---|---|---|---|---|---|
| Aprovar todos | — | 100% | 8,1% | 1.750 mi | — |
| Modelo completo | 0,17 | 88,9% | 5,8% | 2.044 mi | **+16,8%** |
| Modelo enxuto (app) | 0,14 | 84,6% | 5,3% | 2.055 mi | **+17,4%** |

**Em palavras:** ao recusar cerca de 11% dos pedidos com o modelo completo, a inadimplência da carteira cai de 8,1% para 5,8% e o lucro estimado sobe cerca de 294 milhões.

Os valores estão na **moeda original da base**, não em reais. A diferença de lucro entre os modelos é de cerca de 0,5% e deve ser lida como empate.

## Os dados

- **Origem:** competição [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk), arquivo `application_train.csv`, obtido por uma cópia no Hugging Face.
- **Tamanho:** 307.511 pedidos e 122 colunas.
- **Unidade de análise:** cada linha é um pedido de crédito.
- **Alvo:** `TARGET = 1` indica que o cliente teve dificuldade de pagamento.
- **Desbalanceamento:** 282.686 casos negativos e 24.825 positivos (8,07%).

As colunas cobrem informações do pedido (valor, anuidade, preço do bem), do cliente (idade, emprego, escolaridade, família), do imóvel e três scores de fontes externas.

Os dados não estão no repositório e seguem as regras da competição.

## Arquitetura do projeto

```mermaid
flowchart LR
    A[Dados brutos] --> B[Tratamento e novas variáveis]
    B --> C[Treino, validação e teste]
    C --> D[Regressão logística e LightGBM]
    D --> E[Escolha do corte na validação]
    E --> F[Avaliação da política no teste]
    D --> G[SHAP]
    D --> H[App Streamlit]
```

```text
credit-score-policy/
├── app.py                  # simulador em Streamlit
├── src/
│   ├── dados.py            # carga, tratamento e divisão
│   ├── treino.py           # treino dos três modelos e métricas
│   ├── politica.py         # simulação de lucro e escolha do corte
│   └── explicar.py         # gráficos SHAP
├── notebooks/
│   └── 01_eda.ipynb        # análise exploratória
├── models/                 # modelo usado no app
├── reports/                # gráficos e curvas da política
├── tests/
│   └── test_politica.py    # teste do cálculo de lucro
├── requirements.txt        # dependências do app
└── packages.txt            # dependência de sistema do LightGBM
```

## 🔎 Análise exploratória

### Desbalanceamento

Apenas 8 em cada 100 clientes têm dificuldade de pagamento. Um modelo que dissesse que ninguém vai atrasar acertaria **91,9%** das vezes e seria inútil. Por isso a acurácia não foi usada.

### Idade

A inadimplência cai de forma consistente com a idade: cerca de 12% entre 18 e 25 anos e cerca de 5% entre 55 e 70 anos.

### Scores externos

| Variável | Média de quem paga | Média de quem atrasa |
|---|---|---|
| `EXT_SOURCE_1` | 0,511 | 0,387 |
| `EXT_SOURCE_2` | 0,523 | 0,411 |
| `EXT_SOURCE_3` | 0,521 | 0,391 |

A separação entre os grupos já indicava que seriam variáveis fortes.

### Valores ausentes

Várias colunas sobre o imóvel têm perto de 70% de vazios.

### Um valor que não faz sentido

`DAYS_EMPLOYED` tem máximo de **365.243 dias**, cerca de mil anos. É um código especial, presente em 55.374 linhas (18%). Se fosse tratado como número, distorceria a variável.

## Preparação dos dados

1. **Código especial:** `365243` em `DAYS_EMPLOYED` virou valor ausente.
2. **Novas variáveis:**
   - `IDADE_ANOS`: idade em anos
   - `ANOS_EMPREGO`: tempo de emprego em anos
   - `PARCELA_RENDA`: anuidade dividida pela renda
   - `CREDITO_RENDA`: valor do crédito dividido pela renda
3. **Colunas removidas:** o identificador (`SK_ID_CURR`), o alvo e o gênero (`CODE_GENDER`).
4. **Divisão estratificada**, mantendo a proporção de inadimplentes:

| Conjunto | Linhas | Para que serve |
|---|---|---|
| Treino | 184.506 (60%) | Ensinar o modelo |
| Validação | 61.502 (20%) | Early stopping e escolha do corte |
| Teste | 61.503 (20%) | Medir o resultado da política |

## Modelagem

### Três modelos

- **Regressão logística:** referência clássica em crédito, simples e interpretável. Usa imputação pela mediana (numéricas) ou pela moda (categóricas), padronização e one-hot encoding.
- **LightGBM completo:** árvores com boosting, que capturam relações não lineares e lidam com valores ausentes e categorias.
- **LightGBM enxuto:** apenas 8 variáveis, pensado para um app em que uma pessoa consiga preencher os campos.

### Configuração do LightGBM

| Parâmetro | Valor | Papel |
|---|---|---|
| `learning_rate` | 0,02 | Aprendizado gradual |
| `n_estimators` | até 3000 | Limite de árvores |
| `num_leaves` | 31 | Complexidade de cada árvore |
| `min_child_samples` | 100 | Evita regras baseadas em poucos casos |
| `subsample` / `colsample_bytree` | 0,8 | Amostragem de linhas e colunas |
| `reg_lambda` | 5 | Regularização |
| Early stopping | 100 rodadas | Para quando a validação deixa de melhorar |

O treino parou em 1.069 árvores no modelo completo e em 1.024 no enxuto.

### Resultados na validação

| Modelo | AUC | Gini | KS | AUC-PR |
|---|---|---|---|---|
| Regressão logística | 0,7434 | 0,4868 | 0,3632 | 0,2239 |
| **LightGBM completo** | **0,7579** | **0,5158** | **0,3839** | **0,2480** |
| LightGBM enxuto | 0,7441 | 0,4882 | 0,3639 | 0,2295 |

### Por que não usar SMOTE ou pesos de classe?

Essas técnicas alteram a proporção que o modelo enxerga e distorcem as probabilidades. Como a política compara a probabilidade com um corte de origem financeira, preservar sua escala é importante.

## Como ler as métricas

- **AUC:** sorteando um inadimplente e um bom pagador, é a chance de o modelo dar mais risco ao inadimplente. 0,5 é sorteio e 1,0 é separação perfeita.
- **Gini:** `2 × AUC − 1`. Traz a mesma informação em outra escala, muito usada em crédito.
- **KS:** maior distância entre a proporção de maus e de bons capturados em um mesmo corte.
- **AUC-PR:** resume precisão e cobertura da classe rara. A referência para um sorteio é a taxa de inadimplência, cerca de 0,08.

## 💰 Política de crédito

### Regra

Aprovar se a probabilidade estimada for **menor que o corte**.

### Premissas hipotéticas

- Bom pagador: ganho de 10% do valor emprestado.
- Inadimplente: perda de 60% do valor emprestado.

### Onde fica o empate

Para uma probabilidade de atraso `p`, o retorno esperado é zero quando:

```text
0,10 × (1 − p) = 0,60 × p
p = 0,10 / 0,70 ≈ 14,3%
```

Acima disso, o pedido tende a destruir valor. Os cortes encontrados (0,17 e 0,14) ficaram próximos desse número.

### Como o corte foi escolhido

1. Foram simulados 60 cortes entre 0,01 e 0,60 na **validação**.
2. Foi escolhido o de maior lucro.
3. Esse corte foi aplicado ao **teste**, que não participou da escolha.

![Lucro por taxa de aprovação](reports/lucro_completo.png)

A curva mostra o dilema: aprovar pouco desperdiça bons clientes, e aprovar demais acumula perdas.

## Explicabilidade

Em crédito, não basta prever: é preciso entender e justificar a decisão. O projeto usa **SHAP**, calculado sobre uma amostra de 2.000 pedidos do teste.

![Importância das variáveis com SHAP](reports/shap_geral.png)

**Como ler:** cada ponto é um cliente. À direita do zero, a variável aumentou o risco; à esquerda, reduziu. Vermelho indica valor alto, azul indica valor baixo e cinza indica variável categórica.

**Leituras principais:**

- Os três **scores externos** são as variáveis de maior peso: quanto maiores, menor o risco estimado.
- **Valor do crédito** alto tende a elevar o risco, enquanto **preço do bem** alto tende a reduzir. Uma hipótese é que importa quanto se empresta além do valor do bem.
- Mais **tempo de emprego** tende a reduzir o risco.

### Explicação individual

![Explicação de um cliente](reports/shap_cliente.png)

O gráfico mostra o que empurrou a estimativa de um cliente para cima ou para baixo. O SHAP descreve o modelo, não as causas da inadimplência.

## 🖥 O simulador

O [app](https://credit-score-policy.streamlit.app/) usa o modelo enxuto e tem duas partes:

1. **Política:** ao mover o ponto de corte, mudam a aprovação, a inadimplência e o lucro estimado.
2. **Pedido individual:** informando renda, crédito, anuidade, idade, emprego e scores, o app retorna a probabilidade e a decisão.

**Exemplo com os valores padrão (35 anos, 5 anos de emprego) e corte de 14%:**

| Scores externos | Probabilidade | Decisão |
|---|---|---|
| 0,50 / 0,50 / 0,50 | 7,0% | Aprovado |
| 0,01 / 0,01 / 0,01 | 67,7% | Recusado |

## ▶️ Como rodar

Comandos para Windows (PowerShell), com Python 3.13.

### 1. Clonar e instalar

```powershell
git clone https://github.com/MaykonWendel/credit-score-policy.git
cd credit-score-policy
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt shap matplotlib jupyter pytest
```

### 2. Abrir só o app

```powershell
streamlit run app.py
```

### 3. Reproduzir o projeto

Coloque `application_train.csv` em `data/` e rode:

```powershell
mkdir models -Force
python src/treino.py
python src/politica.py
python src/explicar.py
pytest
```

## ⚠️ Limitações

- A base não permite uma **validação temporal** por safra, que seria essencial em produção.
- As métricas de discriminação são da **validação**, também usada no early stopping, e podem ser um pouco otimistas.
- A **calibração** das probabilidades ainda não foi verificada.
- Só há desfecho de quem recebeu crédito (**viés de seleção**).
- Retirar o gênero **não garante um modelo justo**: outras variáveis podem funcionar como substitutas, e a idade é usada.
- A simulação de lucro ignora prazo, juros variáveis, recuperação por cliente e custo de capital.
- A base não é brasileira, e os resultados não devem ser extrapolados para o nosso mercado.

## 🚀 Próximos passos

- [ ] Medir AUC e KS no teste
- [ ] Avaliar a calibração das probabilidades
- [ ] Analisar a sensibilidade do lucro a diferentes margens e perdas
- [ ] Comparar taxas de aprovação e erro entre grupos
- [ ] Remover variáveis redundantes, como `DAYS_EMPLOYED` e `ANOS_EMPREGO`
- [ ] Usar as tabelas complementares da competição (histórico de crédito)
- [ ] Servir o modelo com FastAPI e Docker e monitorar drift (PSI)

## 📚 Aprendizados

- A métrica técnica é o começo: o valor aparece quando a previsão vira decisão.
- Acurácia engana em problemas desbalanceados.
- Um modelo simples é uma referência necessária para justificar um complexo.
- Menos variáveis podem entregar resultado próximo, com um produto mais fácil de usar.
- Declarar limitações faz parte do trabalho.

---

## 👤 Autor

**Maykon Wendel** · [GitHub](https://github.com/MaykonWendel)