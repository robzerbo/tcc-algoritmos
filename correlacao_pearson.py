import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================
# CRIAR PASTA DE SAÍDA
# ==========================================

PASTA_SAIDA = "analise_correlacao_pearson"

os.makedirs(PASTA_SAIDA, exist_ok=True)

arquivo = "M_FILTRADO"

df = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';'
    )

# ==========================================
# GERAR LISTA DE QUESTÕES
# ==========================================

def gera_colunas():
    return (
        [f'P_Q{i}_LC' for i in range(1, 46)] +
        [f'P_Q{i}_CH' for i in range(46, 91)] +
        [f'P_Q{i}_CN' for i in range(91, 136)] +
        [f'P_Q{i}_MT' for i in range(136, 181) if i not in [161, 164]]
    )

colunas_q = gera_colunas()

# ==========================================
# MATRIZ DE CORRELAÇÃO
# ==========================================

corr = df[colunas_q].corr(method='pearson')

# ==========================================
# SALVAR MATRIZ COMPLETA
# ==========================================

corr.to_csv(
    os.path.join(
        PASTA_SAIDA,
        "matriz_correlacao_pearson.csv"
    ),
    encoding="utf-8-sig"
)

# ==========================================
# LISTA DE PARES DE QUESTÕES
# ==========================================

correlacoes = []

for i in range(len(colunas_q)):
    for j in range(i + 1, len(colunas_q)):

        q1 = colunas_q[i]
        q2 = colunas_q[j]

        valor = corr.loc[q1, q2]

        correlacoes.append({
            'questao_1': q1,
            'questao_2': q2,
            'pearson': valor,
            'abs_pearson': abs(valor)
        })

corr_pares = pd.DataFrame(correlacoes)

# ==========================================
# ORDENAR DA MAIOR PARA MENOR
# ==========================================

corr_pares = corr_pares.sort_values(
    by='pearson',
    ascending=False
)

corr_pares.to_csv(
    os.path.join(
        PASTA_SAIDA,
        "correlacoes_ordenadas.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# TOP 100 MAIORES CORRELAÇÕES
# ==========================================

corr_pares.head(100).to_csv(
    os.path.join(
        PASTA_SAIDA,
        "top100_correlacoes.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

print("Arquivos gerados com sucesso.")