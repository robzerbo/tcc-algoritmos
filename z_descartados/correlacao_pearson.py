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

# colunas_q = ['LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9', 'LC_H10', 'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16', 'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21', 'LC_H22', 'LC_H23', 'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30',
#               'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8', 'CH_H9', 'CH_H10', 'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15', 'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20', 'CH_H21', 'CH_H22', 'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29', 'CH_H30',
#               'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8', 'CN_H9', 'CN_H10', 'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20', 'CN_H21', 'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29', 'CN_H30',
#               'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10', 'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20', 'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29', 'MT_H30']


# ==========================================
# MATRIZ DE CORRELAÇÃO
# ==========================================

corr = df[colunas_q].corr(method='pearson')

# ==========================================
# SALVAR MATRIZ COMPLETA
# ==========================================

# corr.to_csv(
#     os.path.join(
#         PASTA_SAIDA,
#         "matriz_correlacao_pearson.csv"
#     ),
#     encoding="latin1"
# )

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
            'Q1': q1,
            'Q2': q2,
            'Pearson': valor,
            'abs_Pearson': abs(valor)
        })

corr_pares = pd.DataFrame(correlacoes)

# ==========================================
# ORDENAR DA MAIOR PARA MENOR
# ==========================================

corr_pares = corr_pares.sort_values(
    by='Pearson',
    ascending=False
)

corr_pares.to_csv(
    os.path.join(
        PASTA_SAIDA,
        "correlacoes_ordenadas.csv"
    ),
    index=False,
    encoding="latin1"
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
    encoding="latin1"
)

print("Arquivos gerados com sucesso.")