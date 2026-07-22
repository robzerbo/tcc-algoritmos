import pandas as pd
import numpy as np
from collections import defaultdict
import os
import matplotlib.pyplot as plt
import seaborn as sns

PASTA_SAIDA = "resultado_habilidades"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# ==========================================================
# 1. CARREGAR DADOS
# ==========================================================

# Respostas dos alunos (0 = erro, 1 = acerto)
df_resp = pd.read_csv(
    "M_FILTRADO.csv",
    sep=";",
    encoding="latin1"
)

# Itens ENEM
df_itens = pd.read_csv(
    "ITENS_PROVA_2023.csv",
    sep=";",
    encoding="latin1"
)

print(df_resp.columns.tolist())

colunas_socioeconomicas = ['TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025']

# ==========================================================
# 2. REMOVER ITENS ABANDONADOS
# ==========================================================

provas_azuis = {
    "LC": 1201,
    "CH": 1191,
    "MT": 1211,
    "CN": 1221
}

df_itens = df_itens[
    (
        (df_itens["CO_PROVA"] == df_itens["SG_AREA"].map(provas_azuis)) 
    )
].copy()

for area in ["LC", "CH", "CN", "MT"]:

    qtd = len(df_itens[df_itens["SG_AREA"] == area])

    print(area, qtd)

# ==========================================================
# 3. CRIAR MAPEAMENTO QUESTÃO -> HABILIDADE
# ==========================================================
areas = ["LC", "CH", "CN", "MT"]

# mapeamento "normal": coluna -> habilidade (não depende de idioma)
habilidade_por_questao = {}

# mapeamento das 5 questões de língua estrangeira do LC:
# coluna -> {0: habilidade_ingles, 1: habilidade_espanhol}
habilidade_lingua_por_questao = {}

for area in areas:
    itens_area = (
        df_itens[df_itens["SG_AREA"] == area]
        .sort_values(["CO_POSICAO", "TP_LINGUA"])
        .reset_index(drop=True)
    )
    for _, row in itens_area.iterrows(): 
        numero_questao = int(row["CO_POSICAO"])
        coluna_resposta = f"P_Q{numero_questao}_{area}"
        habilidade = f"{area}_H{int(row['CO_HABILIDADE'])}"

        if area == "LC" and numero_questao <= 5:
            tp = int(row["TP_LINGUA"])  # 0 = inglês, 1 = espanhol
            habilidade_lingua_por_questao.setdefault(coluna_resposta, {})[tp] = habilidade
        else:
            habilidade_por_questao[coluna_resposta] = habilidade

print("Questões (idioma único) mapeadas:", len(habilidade_por_questao))
print("Questões de língua estrangeira mapeadas:", len(habilidade_lingua_por_questao))

# ==========================================================
# 4. AGRUPAR QUESTÕES POR HABILIDADE
# ==========================================================
COL_IDIOMA = "TP_LINGUA"

questoes_por_habilidade = defaultdict(list)

# 4.1 colunas normais (mapeamento fixo)
for questao, habilidade in habilidade_por_questao.items():
    if questao in df_resp.columns:
        questoes_por_habilidade[habilidade].append(questao)

# 4.2 colunas de língua estrangeira: criamos colunas "virtuais" por habilidade,
# preenchidas só para quem fez aquele idioma (NaN para o resto, ignorado depois)
for coluna, mapa_idioma in habilidade_lingua_por_questao.items():
    if coluna not in df_resp.columns:
        continue
    for tp, habilidade in mapa_idioma.items():
        nome_col_virtual = f"{coluna}_tp{tp}"
        df_resp[nome_col_virtual] = df_resp[coluna].where(df_resp[COL_IDIOMA] == tp)
        questoes_por_habilidade[habilidade].append(nome_col_virtual)

print("Quantidade de habilidades (total):", len(questoes_por_habilidade))
# ==========================================================
# 5. CONSTRUIR MATRIZ ALUNO x HABILIDADE
# ==========================================================

dados_habilidades = {}

for habilidade, questoes in questoes_por_habilidade.items():
    dados_habilidades[habilidade] = (df_resp[questoes].mean(axis=1) > 0 ).astype(int) # Conjuntiva: 'mean == 1' // Disjuntiva: 'mean > 0'

df_habilidades = pd.DataFrame(dados_habilidades)

areas = ["LC", "CH", "CN", "MT"]

ordem_habilidades = [
    f"{area}_H{i}"
    for area in areas
    for i in range(1, 31)
]

# Retirado pois não está presente em questão da área de LC
ordem_habilidades.remove("LC_H2")

df_habilidades = df_habilidades[ordem_habilidades]

print()
print("Número de habilidades encontradas:", len(df_habilidades.columns))
print(df_habilidades.shape)

# ==========================================================
# 5.1 SALVAR MATRIZ ALUNO x HABILIDADE
# ==========================================================

colunas_socioeconomicas = ['TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'TP_LINGUA', 'NU_NOTA_REDACAO', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025']

df_habilidades_export = pd.concat(
    [
        df_resp[colunas_socioeconomicas].reset_index(drop=True),
        df_habilidades.reset_index(drop=True)
    ],
    axis=1
)

df_habilidades_export.to_csv(
    os.path.join(
        PASTA_SAIDA,
        "matriz_aluno_habilidade.csv"
    ),
    sep=";",
    encoding="latin1",
    index=False
)

print("Matriz aluno x habilidade salva.")

# ==========================================================
# 5.3 CONSTRUIR MATRIZ ALUNO x COMPETÊNCIA
# ==========================================================

# COMPETENCIAS_LC = {
#     "LC_C1": [1,2,3,4],
#     "LC_C2": [5,6,7,8],
#     "LC_C3": [9,10,11],
#     "LC_C4": [12,13,14],
#     "LC_C5": [15,16,17],
#     "LC_C6": [18,19,20],
#     "LC_C7": [21,22,23,24],
#     "LC_C8": [25,26,27],
#     "LC_C9": [28,29,30]
# }

# COMPETENCIAS_MT = {
#     "MT_C1": [1,2,3,4,5],
#     "MT_C2": [6,7,8,9],
#     "MT_C3": [10,11,12,13,14],
#     "MT_C4": [15,16,17,18],
#     "MT_C5": [19,20,21,22,23],
#     "MT_C6": [24,25,26],
#     "MT_C7": [27,28,29,30]
# }

# COMPETENCIAS_CN = {
#     "CN_C1": [1,2,3,4],
#     "CN_C2": [5,6,7],
#     "CN_C3": [8,9,10,11,12],
#     "CN_C4": [13,14,15,16],
#     "CN_C5": [17,18,19],
#     "CN_C6": [20,21,22,23],
#     "CN_C7": [24,25,26,27],
#     "CN_C8": [28,29,30]
# }

# COMPETENCIAS_CH = {
#     "CH_C1": [1,2,3,4,5],
#     "CH_C2": [6,7,8,9,10],
#     "CH_C3": [11,12,13,14,15],
#     "CH_C4": [16,17,18,19,20],
#     "CH_C5": [21,22,23,24,25],
#     "CH_C6": [26,27,28,29,30]
# }

# ==========================================================
# MATRIZ ALUNO x COMPETÊNCIA
# ==========================================================

# mapa_competencias = {}

# for comp, habilidades in COMPETENCIAS_LC.items():
#     for h in habilidades:
#         mapa_competencias[f"LC_H{h}"] = comp

# for comp, habilidades in COMPETENCIAS_MT.items():
#     for h in habilidades:
#         mapa_competencias[f"MT_H{h}"] = comp

# for comp, habilidades in COMPETENCIAS_CN.items():
#     for h in habilidades:
#         mapa_competencias[f"CN_H{h}"] = comp

# for comp, habilidades in COMPETENCIAS_CH.items():
#     for h in habilidades:
#         mapa_competencias[f"CH_H{h}"] = comp

# competencias = defaultdict(list)

# for habilidade in df_habilidades.columns:

#     comp = mapa_competencias.get(habilidade)

#     if comp:
#         competencias[comp].append(habilidade)



# ==========================================================
# 5.4 SALVAR MATRIZ ALUNO x COMPETÊNCIA
# ==========================================================

# dados_competencias = {}

# for comp, habilidades in competencias.items():

#     dados_competencias[comp] = (
#         df_habilidades[habilidades]
#         .mean(axis=1) == 1
#     ).astype(int)

# df_competencias = pd.DataFrame(dados_competencias)

# # df_competencias = df_competencias.round(4)

# ordem_competencias = [
#     "LC_C1","LC_C2","LC_C3","LC_C4","LC_C5","LC_C6","LC_C7","LC_C8","LC_C9",
#     "CH_C1","CH_C2","CH_C3","CH_C4","CH_C5","CH_C6",
#     "CN_C1","CN_C2","CN_C3","CN_C4","CN_C5","CN_C6","CN_C7","CN_C8",
#     "MT_C1","MT_C2","MT_C3","MT_C4","MT_C5","MT_C6","MT_C7"
# ]

# df_competencias = df_competencias[ordem_competencias]

# ==========================================================
# HEATMAP COMPETÊNCIA x COMPETÊNCIA
# ==========================================================

# corr_comp = df_competencias.corr(method="spearman")

# corr_comp.to_csv(
#     os.path.join(
#         PASTA_SAIDA,
#         "correlacao_competencias.csv"
#     ),
#     sep=";",
#     encoding="latin1"
# )

# plt.figure(figsize=(12,10))

# sns.heatmap(
#     corr_comp,
#     cmap="RdBu_r",
#     center=0,
#     vmin=-1,
#     vmax=1,
#     annot=True,
#     fmt=".2f"
# )

# plt.title("Correlação entre Competências")

# plt.tight_layout()

# plt.savefig(
#     os.path.join(
#         PASTA_SAIDA,
#         "heatmap_competencias.png"
#     ),
#     dpi=300
# )

# plt.show()

# df_competencias = pd.concat(
#     [
#         df_resp[colunas_socioeconomicas],
#         pd.DataFrame(dados_competencias)
#     ],
#     axis=1
# )

# df_competencias.to_csv(
#     os.path.join(PASTA_SAIDA, "matriz_aluno_competencia.csv"),
#     sep=";",
#     encoding="latin1",
#     index=False
# )

# print("Matriz aluno x competência salva.")
# print(df_competencias.shape)

# ==========================================================
# 6. CORRELAÇÃO ENTRE HABILIDADES
# ==========================================================

corr = df_habilidades.corr(method="pearson")

corr.to_csv(os.path.join(PASTA_SAIDA, "correlacao_habilidades.csv"), sep=";", encoding="latin1")

print()
print("Matriz de correlação salva.")

dist = 1 - corr.abs()

dist.to_csv(os.path.join(PASTA_SAIDA, "distancia_habilidades.csv"), sep=";", encoding="latin1")

# ==========================================================
# 7. TOP CORRELAÇÕES POSITIVAS
# ==========================================================

pares = []

for i in range(len(corr.columns)):

    for j in range(i + 1, len(corr.columns)):

        h1 = corr.columns[i]
        h2 = corr.columns[j]

        valor = corr.iloc[i, j]

        pares.append((h1, h2, valor))

top_corr = (
    pd.DataFrame(
        pares,
        columns=["Habilidade_1", "Habilidade_2", "Correlacao"]
    )
    .sort_values("Correlacao", ascending=False)
)

print()
print("TOP 20 CORRELAÇÕES POSITIVAS")
print(top_corr.head(20))

top_corr.to_csv(
    os.path.join(PASTA_SAIDA, "top_correlacoes_habilidades.csv"),
    sep=";",
    encoding="latin1",
    index=False
)

# ==========================================================
# 8. TOP CORRELAÇÕES NEGATIVAS
# ==========================================================

print()
print("TOP 20 CORRELAÇÕES NEGATIVAS")
print(top_corr.tail(20))

# ==========================================================
# 9. HEATMAP
# ==========================================================

plt.figure(figsize=(20, 16))

sns.heatmap(
    corr,
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title(
    "Correlação entre Habilidades do ENEM",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    os.path.join(PASTA_SAIDA, "heatmap_correlacao_habilidades.png"),
    dpi=300
)

plt.show()