import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.metrics import pairwise_distances

# =====================================================
# CONFIGURAÇÕES
# =====================================================

# def gera_colunas():
#         return (
#             [f'P_Q{i}_LC' for i in range(1, 46)] +
#             [f'P_Q{i}_CH' for i in range(46, 91)] +
#             [f'P_Q{i}_CN' for i in range(91, 136)] +
#             [f'P_Q{i}_MT' for i in range(136, 181)]
#         )

# colunasQ = gera_colunas()

col = [
    "LC_C1","LC_C2","LC_C3","LC_C4","LC_C5","LC_C6","LC_C7","LC_C8","LC_C9",
    "CH_C1","CH_C2","CH_C3","CH_C4","CH_C5","CH_C6",
    "CN_C1","CN_C2","CN_C3","CN_C4","CN_C5","CN_C6","CN_C7","CN_C8",
    "MT_C1","MT_C2","MT_C3","MT_C4","MT_C5","MT_C6","MT_C7"
]

ARQUIVO = "matriz_aluno_competencia"

# Pasta para salvar resultados
PASTA_SAIDA = "resultado_hierarquico"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# Intervalo de clusters para testar
MIN_CLUSTERS = 2
MAX_CLUSTERS = 15

# =====================================================
# CARREGAMENTO
# =====================================================

print("Lendo dados...")

df = pd.read_csv(
        ARQUIVO+'.csv',
        encoding='latin1',
        sep=';',
        nrows=10000
    )

# Mantém apenas colunas numéricas
X = df[col]

print("Formato:", X.shape)

# =====================================================
# MATRIZ DE DISTÂNCIA
# =====================================================

print("Calculando distâncias (euclidean)...")

dist_matrix = pdist(
    X,
    metric="euclidean"
)

# =====================================================
# AGRUPAMENTO HIERÁRQUICO
# =====================================================

print("Executando agrupamento hierárquico...")

Z = linkage(
    dist_matrix,
    method="ward"
)

# =====================================================
# DENDROGRAMA
# =====================================================

plt.figure(figsize=(18, 8))

dendrogram(
    Z,
    truncate_mode="lastp",
    p=30,
    leaf_rotation=90
)

plt.title("Dendrograma")
plt.xlabel("Clusters")
plt.ylabel("Distância")

plt.tight_layout()

plt.savefig(
    os.path.join(PASTA_SAIDA, "dendrograma.png"),
    dpi=300
)

plt.close()

# =====================================================
# AVALIAÇÃO
# =====================================================

resultados = []

print("Calculando métricas...")

for k in range(MIN_CLUSTERS, MAX_CLUSTERS + 1):

    labels = fcluster(
        Z,
        k,
        criterion="maxclust"
    )

    # Necessário para algumas métricas
    if len(np.unique(labels)) < 2:
        continue

    sil = silhouette_score(
        X,
        labels,
        metric="hamming"
    )

    db = davies_bouldin_score(
        X,
        labels
    )

    ch = calinski_harabasz_score(
        X,
        labels
    )

    resultados.append([
        k,
        sil,
        db,
        ch
    ])

metricas = pd.DataFrame(
    resultados,
    columns=[
        "clusters",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz"
    ]
)

metricas.to_csv(
    os.path.join(PASTA_SAIDA, "metricas.csv"),
    index=False
)

# =====================================================
# GRÁFICO SILHOUETTE
# =====================================================

plt.figure(figsize=(10, 6))

plt.plot(
    metricas["clusters"],
    metricas["silhouette"],
    marker="o"
)

plt.title("Silhouette Score")
plt.xlabel("Número de Clusters")
plt.ylabel("Score")

plt.grid(True)

plt.savefig(
    os.path.join(PASTA_SAIDA, "silhouette.png"),
    dpi=300
)

plt.close()

# =====================================================
# GRÁFICO DAVIES-BOULDIN
# =====================================================

plt.figure(figsize=(10, 6))

plt.plot(
    metricas["clusters"],
    metricas["davies_bouldin"],
    marker="o"
)

plt.title("Davies-Bouldin")
plt.xlabel("Número de Clusters")
plt.ylabel("Índice")

plt.grid(True)

plt.savefig(
    os.path.join(PASTA_SAIDA, "davies_bouldin.png"),
    dpi=300
)

plt.close()

# =====================================================
# GRÁFICO CALINSKI-HARABASZ
# =====================================================

plt.figure(figsize=(10, 6))

plt.plot(
    metricas["clusters"],
    metricas["calinski_harabasz"],
    marker="o"
)

plt.title("Calinski-Harabasz")
plt.xlabel("Número de Clusters")
plt.ylabel("Score")

plt.grid(True)

plt.savefig(
    os.path.join(PASTA_SAIDA, "calinski_harabasz.png"),
    dpi=300
)

plt.close()

# =====================================================
# MELHOR K PELO SILHOUETTE
# =====================================================

melhor_k = metricas.loc[
    metricas["silhouette"].idxmax(),
    "clusters"
]

print(f"Melhor número de clusters: {melhor_k}")

labels_finais = fcluster(
    Z,
    melhor_k,
    criterion="maxclust"
)

# =====================================================
# HEATMAP DOS CLUSTERS
# =====================================================

dados_plot = X.copy()
dados_plot["CLUSTER"] = labels_finais

dados_plot = dados_plot.sort_values(
    "CLUSTER"
)

plt.figure(figsize=(16, 10))

sns.heatmap(
    dados_plot.drop(columns="CLUSTER"),
    cmap="viridis",
    cbar=True
)

plt.title(
    f"Heatmap - {melhor_k} Clusters"
)

plt.savefig(
    os.path.join(PASTA_SAIDA, "heatmap_clusters.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# SALVAR CLUSTERS
# =====================================================

saida = df.copy()
saida["CLUSTER"] = labels_finais

saida.to_csv(
    os.path.join(PASTA_SAIDA, "dados_clusterizados.csv"),
    sep=";",
    index=False
)

print("Processo concluído!")
print("Resultados salvos em:", PASTA_SAIDA)