import os
import pandas as pd
import numpy as np
from sklearn.metrics import mutual_info_score

# ==========================================
# CRIAR PASTA DE SAÍDA
# ==========================================

PASTA_SAIDA = "analise_mutual_information"

os.makedirs(PASTA_SAIDA, exist_ok=True)

arquivo = "M_FILTRADO"

df = pd.read_csv(
    arquivo + '.csv',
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
# MATRIZ DE MUTUAL INFORMATION
# ==========================================

n = len(colunas_q)

mi_matrix = pd.DataFrame(
    np.zeros((n, n)),
    index=colunas_q,
    columns=colunas_q
)

pares = []

for i in range(n):

    q1 = colunas_q[i]
    x = df[q1]

    for j in range(i, n):

        q2 = colunas_q[j]
        y = df[q2]

        mi = mutual_info_score(x, y)

        mi_matrix.loc[q1, q2] = mi
        mi_matrix.loc[q2, q1] = mi

        if i != j:
            pares.append({
                'questao_1': q1,
                'questao_2': q2,
                'mutual_information': mi
            })

# ==========================================
# SALVAR MATRIZ COMPLETA
# ==========================================

mi_matrix.to_csv(
    os.path.join(
        PASTA_SAIDA,
        "matriz_mutual_information.csv"
    ),
    encoding="utf-8-sig"
)

# ==========================================
# LISTA DE PARES
# ==========================================

mi_pares = pd.DataFrame(pares)

mi_pares = mi_pares.sort_values(
    by='mutual_information',
    ascending=False
)

mi_pares.to_csv(
    os.path.join(
        PASTA_SAIDA,
        "mutual_information_ordenada.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# TOP 100
# ==========================================

mi_pares.head(100).to_csv(
    os.path.join(
        PASTA_SAIDA,
        "top100_mutual_information.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

print("Arquivos gerados com sucesso.")