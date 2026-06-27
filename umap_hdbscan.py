import os
import pandas as pd
import numpy as np

import umap
import hdbscan

import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.metrics import (
    silhouette_score
)


# =====================================================
# PASTA DE SAÍDA
# =====================================================

PASTA_SAIDA = "resultado_UMAP_hdbscan"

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
# UMAP
# =====================================================

umap_model = umap.UMAP(
    n_neighbors=30,
    # min_dist=0.00,
    n_components=2,
    metric='jaccard',
    random_state=42
)

X_umap = umap_model.fit_transform(X)

# =====================================================
# HDBSCAN
# =====================================================

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=300,
    min_samples=50,
    metric='euclidean',
    prediction_data=True
)

clusters = clusterer.fit_predict(X_umap)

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
    'CLUSTER',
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
X_umap_array = np.array(X_umap)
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

    metricas["Silhouette_UMAP"] = silhouette_score(
        X_umap_array[mask],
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
# SALVAR RESULTADOS UMAP
# =====================================================

umap_df = pd.DataFrame(
    X_umap,
    columns=[f'UMAP_{i+1}' for i in range(X_umap.shape[1])]
)

umap_df['CLUSTER'] = clusters

umap_df.to_csv(
    os.path.join(
        PASTA_SAIDA,
        'embedding_umap.csv'
    ),
    index=False,
    encoding='latin1',
    sep=';'
)

# =====================================================
# VISUALIZAÇÃO 3D
# =====================================================

umap_vis = umap.UMAP(
    n_neighbors=30,
    # min_dist=0.00,
    n_components=2,
    metric='jaccard',
    random_state=42
)

X_vis = umap_vis.fit_transform(X)

plot_df = pd.DataFrame({
    'UMAP1': X_vis[:, 0],
    'UMAP2': X_vis[:, 1],
    'CLUSTER': clusters
})

# =====================================================
# GRÁFICO
# =====================================================

plt.figure(figsize=(12, 10))

sns.scatterplot(
    data=plot_df,
    x='UMAP1',
    y='UMAP2',
    hue='CLUSTER',
    palette='tab20',
    s=12,
    linewidth=0
)

plt.title(
    'UMAP + HDBSCAN'
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        PASTA_SAIDA,
        'umap_hdbscan.png'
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