import os
import pandas as pd
import numpy as np

from sklearn.decomposition import TruncatedSVD
import hdbscan

import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.metrics import (
    silhouette_score
)


# =====================================================
# PASTA DE SAÍDA
# =====================================================

PASTA_SAIDA = "resultado_SVD_hdbscan"

os.makedirs(PASTA_SAIDA, exist_ok=True)

# =====================================================
# COLUNAS DAS QUESTÕES
# =====================================================

def gera_colunas():
    return (
        [f'P_Q{i}_LC' for i in range(1, 46)] +
        [f'P_Q{i}_CH' for i in range(46, 91)] +
        [f'P_Q{i}_CN' for i in range(91, 136)] +
        [f'P_Q{i}_MT' for i in range(136, 181) if i not in [161, 164]]
    )

colunas_q = gera_colunas()

# =====================================================
# MATRIZ DE ACERTOS/ERROS
# =====================================================

arquivo = "M_FILTRADO"

df = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';',
        nrows=10000
    )

df = df.dropna(subset=colunas_q)

X = df[colunas_q].astype(np.uint8)

# =====================================================
# TRUNCATED SVD
# =====================================================

svd_model = TruncatedSVD(
    n_components=100,
    random_state=42
)

X_svd = svd_model.fit_transform(X)

print(
    f"Variância explicada acumulada: "
    f"{svd_model.explained_variance_ratio_.sum():.4f}"
)

# =====================================================
# HDBSCAN
# =====================================================

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=100,
    min_samples=20,
    metric='euclidean',
    prediction_data=True
)

clusters = clusterer.fit_predict(X_svd)

# =====================================================
# SALVAR CLUSTERS
# =====================================================

df['cluster_svd_hdbscan'] = clusters

# =====================================================
# ESTATÍSTICAS DOS CLUSTERS
# =====================================================

estatisticas = (
    df['cluster_svd_hdbscan']
    .value_counts()
    .sort_index()
    .reset_index()
)

estatisticas.columns = [
    'cluster',
    'quantidade'
]

estatisticas.to_csv(
    os.path.join(
        PASTA_SAIDA,
        'estatisticas_clusters.csv'
    ),
    index=False,
    encoding='utf-8-sig'
)

# ======================================
# MÉTRICAS
# ======================================

mask = clusters != -1

metricas = {}

if len(set(clusters[mask])) > 1:

    X_valid = X[mask]
    clusters_valid = clusters[mask]

    metricas["Silhouette"] = silhouette_score(
        X_valid,
        clusters_valid,
        metric= 'jaccard'
    )

else:
    print("Não há clusters suficientes para calcular métricas.")

print(metricas)

# ======================================
# SALVAR MÉTRICAS
# ======================================

pd.DataFrame([metricas]).to_csv(
    os.path.join(PASTA_SAIDA, "metricas_hdbscan.csv"),
    index=False
)

# =====================================================
# SALVAR RESULTADOS SVD
# =====================================================

svd_df = pd.DataFrame(
    X_svd,
    columns=[f'SVD_{i+1}' for i in range(X_svd.shape[1])]
)

svd_df['cluster'] = clusters

svd_df.to_csv(
    os.path.join(
        PASTA_SAIDA,
        'embedding_svd.csv'
    ),
    index=False,
    encoding='utf-8-sig'
)

# =====================================================
# VISUALIZAÇÃO 3D
# =====================================================

svd_vis = TruncatedSVD(
    n_components=2,
    random_state=42
)

X_vis = svd_vis.fit_transform(X)

plot_df = pd.DataFrame({
    'SVD1': X_vis[:, 0],
    'SVD2': X_vis[:, 1],
    'cluster': clusters
})

# =====================================================
# GRÁFICO
# =====================================================

plt.figure(figsize=(12, 10))

sns.scatterplot(
    data=plot_df,
    x='SVD1',
    y='SVD2',
    hue='cluster',
    palette='tab20',
    s=12,
    linewidth=0
)

plt.title(
    'SVD + HDBSCAN'
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        PASTA_SAIDA,
        'svd_hdbscan.png'
    ),
    dpi=300
)

plt.close()

# =====================================================
# RESUMO
# =====================================================

n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)

ruido = np.mean(clusters == -1) * 100

print("\n========== RESULTADOS ==========")
print(f"Clusters encontrados: {n_clusters}")
print(f"Ruído: {ruido:.2f}%")

print("\nTamanho dos clusters:")
print(df['cluster_svd_hdbscan'].value_counts())