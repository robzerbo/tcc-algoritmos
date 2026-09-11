import os
import pandas as pd
import numpy as np

from sklearn.decomposition import PCA
import hdbscan

import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.metrics import (
    silhouette_score
)


# =====================================================
# PASTA DE SAÍDA
# =====================================================

PASTA_SAIDA = "resultado_PCA_hdbscan"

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
        nrows=50000
    )

df = df.dropna(subset=colunas_q)

X = df[colunas_q].astype(np.uint8)

# =====================================================
# PCA
# =====================================================

pca_model = PCA(
    n_components=50,
    random_state=42
)

X_pca = pca_model.fit_transform(X)

# =====================================================
# HDBSCAN
# =====================================================

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=50,
    min_samples=20,
    metric='euclidean',
    prediction_data=True
)

clusters = clusterer.fit_predict(X_pca)

# =====================================================
# SALVAR CLUSTERS
# =====================================================

df['CLUSTER'] = clusters

df.to_csv(
    os.path.join(
        PASTA_SAIDA,
        'base_clusterizada.csv'
    ),
    index=False,
    encoding='latin1',
    sep=';'
)

# =====================================================
# ESTATÍSTICAS DOS CLUSTERS
# =====================================================

estatisticas = (
    df['CLUSTER']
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
    encoding='latin1',
    sep=';'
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
# SALVAR RESULTADOS PCA
# =====================================================

pca_df = pd.DataFrame(
    X_pca,
    columns=[f'PCA_{i+1}' for i in range(X_pca.shape[1])]
)

pca_df['cluster'] = clusters

pca_df.to_csv(
    os.path.join(
        PASTA_SAIDA,
        'embedding_pca.csv'
    ),
    index=False,
    encoding='utf-8-sig'
)

# =====================================================
# VISUALIZAÇÃO 3D
# =====================================================

pca_vis = PCA(
    n_components=2,
    random_state=42
)

X_vis = pca_vis.fit_transform(X)

plot_df = pd.DataFrame({
    'PCA1': X_vis[:, 0],
    'PCA2': X_vis[:, 1],
    'cluster': clusters
})

# =====================================================
# GRÁFICO
# =====================================================

plt.figure(figsize=(12, 10))

sns.scatterplot(
    data=plot_df,
    x='PCA1',
    y='PCA2',
    hue='cluster',
    palette='tab20',
    s=12,
    linewidth=0
)

plt.title(
    'PCA + HDBSCAN'
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        PASTA_SAIDA,
        'pca_hdbscan.png'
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
print(df['CLUSTER'].value_counts())