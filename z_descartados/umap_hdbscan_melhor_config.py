import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import umap
import hdbscan

# =====================================================
# OCULTAR WARNINGS DO UMAP
# =====================================================
warnings.filterwarnings(
    "ignore",
    message="gradient function is not yet implemented.*"
)

warnings.filterwarnings(
    "ignore",
    message="n_jobs value 1 overridden.*"
)

pasta_saida = "umap_hdbscan"
os.makedirs(pasta_saida, exist_ok=True)

# =====================================================
# COLUNAS DAS HABILIDADES
# =====================================================
colunas_q = [
'LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9',
'LC_H10', 'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16',
'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21', 'LC_H22', 'LC_H23',
'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30',

'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8',
'CH_H9', 'CH_H10', 'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15',
'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20', 'CH_H21', 'CH_H22',
'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29',
'CH_H30',

'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8',
'CN_H9', 'CN_H10', 'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15',
'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20', 'CN_H21', 'CN_H22',
'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29',
'CN_H30',

'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8',
'MT_H9', 'MT_H10', 'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15',
'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20', 'MT_H21', 'MT_H22',
'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29',
'MT_H30'
]

# =====================================================
# CARREGAR BASE
# =====================================================
arquivo = "matriz_aluno_habilidade_conjuntivo.csv"

df = pd.read_csv(
    arquivo,
    sep=";",
    encoding="latin1"
)

# df = df[df["SG_UF_PROVA"] == "SD"]
# df = df.sample(frac=0.3, random_state=42)
df = df.dropna(subset=colunas_q)
df = df[df["SG_UF_PROVA"] == "SD"]

X = df[colunas_q].astype(bool)

# =====================================================
# MELHOR CONFIGURAÇÃO
# =====================================================
N_NEIGHBORS = 125
N_COMPONENTS = 2
MIN_DIST = 0.01
MIN_CLUSTER_SIZE = 750
MIN_SAMPLES = 562

# =====================================================
# UMAP
# =====================================================
print("Calculando UMAP...")

umap_model = umap.UMAP(
    n_neighbors=N_NEIGHBORS,
    n_components=N_COMPONENTS,
    min_dist=MIN_DIST,
    metric="jaccard",
    random_state=42
)

X_umap = umap_model.fit_transform(X)

# =====================================================
# HDBSCAN
# =====================================================
print("Executando HDBSCAN...")

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=MIN_CLUSTER_SIZE,
    min_samples=MIN_SAMPLES,
    metric="euclidean",
    gen_min_span_tree=True
)

clusters = clusterer.fit_predict(X_umap)

# =====================================================
# ESTATÍSTICAS
# =====================================================
df["CLUSTER"] = clusters

caminho_csv_completo = os.path.join(
    pasta_saida, "matriz_aluno_habilidade_clustered.csv"
)
df.to_csv(caminho_csv_completo, sep=";", index=False, encoding="latin1")
print(f"\nBase completa salva em: {caminho_csv_completo}")



total_registros = len(df)
n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
ruido_pct = np.mean(clusters == -1) * 100

# Tabela de frequências brutas e percentuais
df_stats = df["CLUSTER"].value_counts().reset_index()
df_stats.columns = ["CLUSTER", "quantidade"]
df_stats["porcentagem (%)"] = (
    df_stats["quantidade"] / total_registros * 100
).round(2)

# Mudar nome do cluster -1 para 'Ruído' para facilitar leitura
df_stats["nome_cluster"] = df_stats["CLUSTER"].apply(
    lambda x: "Ruído (-1)" if x == -1 else f"Cluster {x}"
)
df_stats = df_stats[["CLUSTER", "nome_cluster", "quantidade", "porcentagem (%)"]]

# Ordenar colocando Ruído primeiro ou ordenando por id do cluster
df_stats = df_stats.sort_values(by="CLUSTER").reset_index(drop=True)

# Salvar CSV das estatísticas dos clusters
caminho_stats_csv = os.path.join(pasta_saida, "estatisticas_clusters.csv")
df_stats.to_csv(caminho_stats_csv, sep=";", index=False, encoding="latin1")

print("\n========== RESULTADOS ==========")
print(f"Total de registros: {total_registros}")
print(f"Clusters encontrados : {n_clusters}")
print(f"Ruído               : {ruido_pct:.2f}%")
print(f"DBCV                : {clusterer.relative_validity_:.4f}")
print("\n--- Distribuição dos Clusters ---")
print(df_stats.to_string(index=False))

# =====================================================
# CORES
# =====================================================
cores = []

for c in clusters:
    if c == -1:
        cores.append("lightgray")
    else:
        cores.append(plt.cm.tab20(c % 20))

# =====================================================
# GRÁFICO DOS CLUSTERS
# =====================================================
plt.figure(figsize=(12, 10))
plt.scatter(X_umap[:, 0], X_umap[:, 1], c=cores, s=5, alpha=0.8)
plt.title(
    "UMAP + HDBSCAN\n"
    f"n_neighbors={N_NEIGHBORS} | "
    f"min_dist={MIN_DIST} | "
    f"min_cluster_size={MIN_CLUSTER_SIZE}"
)
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.tight_layout()

caminho_fig_clusters = os.path.join(pasta_saida, "grafico_clusters.png")
plt.savefig(caminho_fig_clusters, dpi=300)
plt.show()

# =====================================================
# MAPA DE CONFIANÇA
# =====================================================
plt.figure(figsize=(12, 10))
plt.scatter(
    X_umap[:, 0],
    X_umap[:, 1],
    c=clusterer.probabilities_,
    cmap="viridis",
    s=5,
)
plt.colorbar(label="Probabilidade")
plt.title("Confiança do HDBSCAN")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.tight_layout()

caminho_fig_confianca = os.path.join(pasta_saida, "grafico_confianca.png")
plt.savefig(caminho_fig_confianca, dpi=300)
plt.show()