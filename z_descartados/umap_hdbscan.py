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

PASTA_SAIDA = "resultado_UMAP_hdbscan_habilidades"

os.makedirs(PASTA_SAIDA, exist_ok=True)

# =====================================================
# COLUNAS DAS QUESTÕES
# =====================================================

# def gera_colunas():
#     return (
#         [f'P_Q{i}_LC' for i in range(1, 46)] +
#         [f'P_Q{i}_CH' for i in range(46, 91)] +
#         [f'P_Q{i}_CN' for i in range(91, 136)] +
#         [f'P_Q{i}_MT' for i in range(136, 181) if i not in [161, 164]]
#     )

# colunas_q = gera_colunas()

# TODAS AS HABILIDADES
colunas_q = ['LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9', 'LC_H10', 'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16', 'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21', 'LC_H22', 'LC_H23', 'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30', 'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8', 'CH_H9', 'CH_H10', 'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15', 'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20', 'CH_H21', 'CH_H22', 'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29', 'CH_H30', 'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8', 'CN_H9', 'CN_H10', 'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20', 'CN_H21', 'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29', 'CN_H30', 'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10', 'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20', 'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29', 'MT_H30']

# =====================================================
# MATRIZ DE ACERTOS/ERROS
# =====================================================

arquivo = "matriz_aluno_habilidade_conjuntivo"

df = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';'
    )

# df = df.sample(frac=0.15, random_state=42)

df = df.dropna(subset=colunas_q)

X = df[colunas_q].astype(bool)

# =====================================================
# UMAP
# =====================================================

umap_model = umap.UMAP(
    n_neighbors=75,
    n_components=2,
    min_dist=0.01,
    metric='jaccard',
    random_state=42
)

X_umap = umap_model.fit_transform(X)

# =====================================================
# HDBSCAN
# =====================================================

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=250,
    min_samples=25,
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
# RESUMO
# =====================================================

n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)

ruido = np.mean(clusters == -1) * 100

print("\n========== RESULTADOS ==========")
print(f"Clusters encontrados: {n_clusters}")
print(f"Ruído: {ruido:.2f}%")

print("\nTamanho dos clusters:")
print(df['CLUSTER'].value_counts())