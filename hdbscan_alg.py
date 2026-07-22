import os
import pandas as pd
import numpy as np
import hdbscan
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import umap

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

PASTA_SAIDA = "resultado_hdbscan"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# ======================================
# CARREGAR DADOS
# ======================================

def gera_colunas():
        return (
            [f'P_Q{i}_LC' for i in range(1, 46)] +
            [f'P_Q{i}_CH' for i in range(46, 91)] +
            [f'P_Q{i}_CN' for i in range(91, 136)] +
            [f'P_Q{i}_MT' for i in range(136, 181) if i not in [161, 164]]
        )

# colunasQ = gera_colunas()

# colunasQ = [
#     "P_Q61_CH",
#     "P_Q62_CH",
#     "P_Q63_CH",
#     "P_Q65_CH",
#     "P_Q66_CH",
#     "P_Q67_CH",
#     "P_Q68_CH",
#     "P_Q86_CH",
#     "P_Q87_CH",
#     "P_Q89_CH",
#     "P_Q137_MT",
#     "P_Q149_MT",
#     "P_Q162_MT",
#     "P_Q166_MT",
#     "P_Q179_MT",
#     "P_Q180_MT"
# ]

# 6 LC + 19 CH + 2 CN + 14 MT = 41 questões
colunasQ = [
    "P_Q1_LC", "P_Q4_LC", "P_Q6_LC", "P_Q10_LC", "P_Q22_LC", "P_Q30_LC",
    
    "P_Q50_CH", "P_Q58_CH", "P_Q59_CH", "P_Q61_CH", "P_Q62_CH", 
    "P_Q63_CH", "P_Q65_CH", "P_Q66_CH", "P_Q67_CH", "P_Q68_CH",
    "P_Q69_CH", "P_Q70_CH", "P_Q75_CH", "P_Q76_CH", "P_Q82_CH",
    "P_Q86_CH", "P_Q87_CH", "P_Q89_CH",
    
    "P_Q93_CN", "P_Q130_CN",
    
    "P_Q137_MT", "P_Q141_MT", "P_Q143_MT", "P_Q149_MT",
    "P_Q151_MT", "P_Q153_MT", "P_Q156_MT", "P_Q162_MT",
    "P_Q166_MT", "P_Q169_MT", "P_Q174_MT", "P_Q176_MT",
    "P_Q179_MT", "P_Q180_MT"
]

# col = [
#     "LC_C1","LC_C2","LC_C3","LC_C4","LC_C5","LC_C6","LC_C7","LC_C8","LC_C9",
#     "CH_C1","CH_C2","CH_C3","CH_C4","CH_C5","CH_C6",
#     "CN_C1","CN_C2","CN_C3","CN_C4","CN_C5","CN_C6","CN_C7","CN_C8",
#     "MT_C1","MT_C2","MT_C3","MT_C4","MT_C5","MT_C6","MT_C7"
# ]

arquivo = "M_FILTRADO"

df = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';',
        # nrows=50000
    )

df = df.dropna(subset=colunasQ)

X = df[colunasQ].values

# ======================================
# HDBSCAN
# ======================================

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=30,
    min_samples=5,
    metric= 'euclidean',
)

labels = clusterer.fit_predict(X)

# ======================================
# ESTATÍSTICAS BÁSICAS
# ======================================

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = np.sum(labels == -1)

print(f"Clusters encontrados: {n_clusters}")
print(f"Ruídos: {n_noise}")

# ======================================
# MÉTRICAS
# ======================================

mask = labels != -1

metricas = {}

if len(set(labels[mask])) > 1:

    X_valid = X[mask]
    labels_valid = labels[mask]

    metricas["Silhouette"] = silhouette_score(
        X_valid,
        labels_valid,
        metric= 'jaccard'
    )

    # metricas["Davies-Bouldin"] = davies_bouldin_score(
    #     X_valid,
    #     labels_valid
    # )

    # metricas["Calinski-Harabasz"] = calinski_harabasz_score(
    #     X_valid,
    #     labels_valid
    # )

else:
    print("Não há clusters suficientes para calcular métricas.")
    exit()

print(metricas)

# ======================================
# SALVAR MÉTRICAS
# ======================================

pd.DataFrame([metricas]).to_csv(
    os.path.join(PASTA_SAIDA, "metricas_hdbscan.csv"),
    index=False
)

# ======================================
# HISTOGRAMA DOS CLUSTERS
# ======================================

plt.figure(figsize=(10,6))

cluster_sizes = pd.Series(labels)
cluster_sizes = cluster_sizes[cluster_sizes != -1]

cluster_sizes.value_counts().sort_index().plot(
    kind='bar'
)

plt.title("Tamanho dos Clusters")
plt.xlabel("Cluster")
plt.ylabel("Quantidade")

plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "clusters_tamanho.png"))
plt.close()

# ======================================
# DISTRIBUIÇÃO DOS RÓTULOS
# ======================================

plt.figure(figsize=(10,6))

sns.countplot(x=labels)

plt.title("Distribuição dos Clusters")
plt.xlabel("Cluster")
plt.ylabel("Frequência")

plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "distribuicao_clusters.png"))
plt.close()

# ======================================
# PROBABILIDADES DOS CLUSTERS
# ======================================

plt.figure(figsize=(10,6))

plt.hist(
    clusterer.probabilities_,
    bins=30
)

plt.title("Confiança do HDBSCAN")
plt.xlabel("Probabilidade")
plt.ylabel("Frequência")

plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "probabilidades_hdbscan.png"))
plt.close()

# ======================================
# SALVAR RESULTADO
# ======================================

resultado = df.copy()
resultado["CLUSTER"] = labels

resultado.to_csv(
    os.path.join(PASTA_SAIDA, "resultado_hdbscan.csv"),
    index=False
)

print("Finalizado.")