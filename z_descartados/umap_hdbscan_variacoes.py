import os
import pandas as pd
import numpy as np
import umap
import hdbscan
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
import warnings
import gc

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="umap.umap_",
    message="gradient function is not yet implemented.*"
)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="umap.umap_",
    message="n_jobs value 1 overridden.*"
)

# =====================================================
# PASTA DE SAÍDA
# =====================================================
PASTA_SAIDA = "resultado_grid_search_umap_hdbscan_SD"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# =====================================================
# COLUNAS DAS HABILIDADES
# =====================================================
colunas_q = ['LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9', 'LC_H10', 'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16', 'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21', 'LC_H22', 'LC_H23', 'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30',
              'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8', 'CH_H9', 'CH_H10', 'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15', 'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20', 'CH_H21', 'CH_H22', 'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29', 'CH_H30',
              'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8', 'CN_H9', 'CN_H10', 'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20', 'CN_H21', 'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29', 'CN_H30',
              'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10', 'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20', 'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29', 'MT_H30']

# =====================================================
# MATRIZ DE ACERTOS/ERROS
# =====================================================
arquivo = "matriz_aluno_habilidade_conjuntivo"
df = pd.read_csv(
    arquivo + '.csv',
    encoding='latin1',
    sep=';'
)



df = df[df["SG_UF_PROVA"] == "SD"]
# df = df.sample(frac=0.15, random_state=42)

df = df.dropna(subset=colunas_q)
X = df[colunas_q].astype(bool)

del df
gc.collect()

# =====================================================
# PARÂMETROS DO GRID SEARCH
# =====================================================
# Ajuste essas listas conforme o tempo disponível. UMAP é a parte mais
# cara: por isso ele é calculado UMA VEZ por valor de n_components, e
# reaproveitado para todos os min_cluster_size testados naquele embedding.
# LISTA_N_COMPONENTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50]
# LISTA_MIN_CLUSTER_SIZE = [10, 20, 30, 40, 50, 100, 150, 200, 300, 500]
# LISTA_N_NEIGHBORS = [10, 20, 30, 50, 75, 100]

# TESTE 1
# LISTA_N_NEIGHBORS = [50, 75, 100, 125]
# LISTA_MIN_DIST = [0.01, 0.0, 0.1] 
# LISTA_N_COMPONENTS = [2, 3, 5] 
# LISTA_MIN_CLUSTER_SIZE = [250, 500, 750, 1000]
# LISTA_MIN_SAMPLES = [0.01, 0.1, 0.25, 0.5, 0.75, 1.0]

# TESTE 2
LISTA_N_NEIGHBORS = [30, 60]
LISTA_N_COMPONENTS = [2, 3] 
LISTA_MIN_CLUSTER_SIZE = [350, 700, 1750, 3500, 7000]
LISTA_MIN_SAMPLES = [10, 20, 30, 40, 50, 100]


# qt_exec_umap = len(LISTA_N_COMPONENTS) * len(LISTA_N_NEIGHBORS) * len(LISTA_MIN_DIST) 
qt_exec_umap = len(LISTA_N_COMPONENTS) * len(LISTA_N_NEIGHBORS)
qt_exec_hdbscan = len(LISTA_MIN_CLUSTER_SIZE) * len(LISTA_MIN_SAMPLES)
# qt_exec = len(LISTA_N_COMPONENTS) * len(LISTA_MIN_CLUSTER_SIZE) * len(LISTA_N_NEIGHBORS) * len(LISTA_MIN_SAMPLES)

# Fixados nesta rodada (variar depois, como refinamento, se necessário)
# N_NEIGHBORS_FIXO = 30
METRICA_UMAP = 'jaccard'
METRICA_HDBSCAN = 'euclidean'
RANDOM_STATE = 42

# =====================================================
# GRID SEARCH: n_components x min_cluster_size
# =====================================================
resultados = []
# embeddings_por_n_components = {}
exec_atual_umap = 1
exec_atual_hdbscan = 1

for n_neighbors in LISTA_N_NEIGHBORS:
    print(f"Execução {exec_atual_umap} de {qt_exec_umap} do UMAP ({exec_atual_umap/qt_exec_umap*100:.2f}%)")
    # print(f"[UMAP] Calculando embedding para n_neighbors={n_neighbors}...")
    # for min_dist in LISTA_MIN_DIST:
    #     print(f"Execução {exec_atual_umap} de {qt_exec_umap} do UMAP ({exec_atual_umap/qt_exec_umap*100:.2f}%)")
        # print(f"[UMAP] Calculando embedding para min_dist={min_dist}...")
    for n_comp in LISTA_N_COMPONENTS:
        print(f"Execução {exec_atual_umap} de {qt_exec_umap} do UMAP ({exec_atual_umap/qt_exec_umap*100:.2f}%)")
        # print(f"[UMAP] Calculando embedding para n_components={n_comp}...")
        umap_model = umap.UMAP(
            n_neighbors=n_neighbors,
            n_components=n_comp,
            # min_dist=min_dist,
            metric=METRICA_UMAP,
            random_state=RANDOM_STATE,
            low_memory=True,
        )
        X_umap = umap_model.fit_transform(X)
        # embeddings_por_n_components[n_comp] = X_umap
        exec_atual_umap +=1 
        exec_atual_hdbscan = 1
        for min_cs in LISTA_MIN_CLUSTER_SIZE:
            print(f"Execução {exec_atual_hdbscan} de {qt_exec_hdbscan} do HDBSCAN ({exec_atual_hdbscan/qt_exec_hdbscan*100:.2f}%)")
            # print(f"  [HDBSCAN] min_cluster_size={min_cs}...")
            for min_samples in LISTA_MIN_SAMPLES:
                min_sample = max(2, round(min_cs * min_samples))
                print(f"Execução {exec_atual_hdbscan} de {qt_exec_hdbscan} do HDBSCAN ({exec_atual_hdbscan/qt_exec_hdbscan*100:.2f}%)")
                # print(f"  [HDBSCAN] min_samples={min_sample}...")
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=min_cs,
                    min_samples= min_sample,
                    metric=METRICA_HDBSCAN,
                    gen_min_span_tree=True
                )
                clusters = clusterer.fit_predict(X_umap)

                mask = clusters != -1
                n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
                ruido_pct = np.mean(clusters == -1) * 100

                dbcv = np.nan
                silhouette_umap = np.nan

                # Métricas só fazem sentido com >= 2 clusters e amostras suficientes
                if n_clusters > 1 and mask.sum() > n_clusters:
                    try:
                        dbcv = clusterer.relative_validity_
                    except Exception as e:
                        print(f"Falha ao calcular DBCV ({e})")

                    try:
                        # Silhouette calculado APENAS sobre pontos clusterizados (sem ruído),
                        # no espaço UMAP, para não distorcer o resultado com os -1.
                        silhouette_umap = silhouette_score(
                            X_umap[mask],
                            clusters[mask],
                            metric='euclidean'
                        )
                    except Exception as e:
                        print(f"Falha ao calcular silhouette ({e})")
                else:
                    print(f"Não há clusters suficientes (n_clusters={n_clusters})")

                resultados.append({
                    'n_components': n_comp,
                    'min_cluster_size': min_cs,
                    'min_samples': min_sample,
                    'n_neighbors': n_neighbors,
                    # 'min_dist': min_dist,
                    'n_clusters': n_clusters,
                    'ruido_pct': ruido_pct,
                    'dbcv': dbcv,
                    'silhouette_umap': silhouette_umap
                })

                del clusterer
                del clusters
                gc.collect()


                exec_atual_hdbscan += 1

            pd.DataFrame(resultados).to_csv(
                os.path.join(PASTA_SAIDA, 'grid_search_resultados.csv'),
                index=False, sep=';'
            )
            del X_umap
            del umap_model
            gc.collect()

            del X_umap
            del umap_model
            gc.collect()

                    

# df_resultados = pd.DataFrame(resultados)
# df_resultados.to_csv(
#     os.path.join(PASTA_SAIDA, 'grid_search_resultados.csv'),
#     index=False,
#     sep=';'
# )

# =====================================================
# HEATMAPS
# =====================================================
# def plot_heatmap(df_res, valor_col, titulo, fname, cmap='viridis'):
#     pivot = df_res.pivot(
#         index='min_cluster_size',
#         columns='n_components',
#         values=valor_col
#     )
#     plt.figure(figsize=(10, 7))
#     sns.heatmap(pivot, annot=True, fmt='.2f', cmap=cmap)
#     plt.title(titulo)
#     plt.xlabel('n_components (UMAP)')
#     plt.ylabel('min_cluster_size (HDBSCAN)')
#     plt.tight_layout()
#     plt.savefig(os.path.join(PASTA_SAIDA, fname), dpi=150)
#     plt.close()

# for n_neighbors in LISTA_N_NEIGHBORS:

#     df_temp = df_resultados[
#         df_resultados["n_neighbors"] == n_neighbors
#     ]

#     plot_heatmap(
#         df_temp,
#         'ruido_pct',
#         f'Percentual de Ruído (%) - n_neighbors={n_neighbors}',
#         f'heatmap_ruido_nn_{n_neighbors}.png',
#         cmap='rocket_r'
#     )

#     plot_heatmap(
#         df_temp,
#         'dbcv',
#         f'DBCV - n_neighbors={n_neighbors}',
#         f'heatmap_dbcv_nn_{n_neighbors}.png',
#         cmap='viridis'
#     )

#     plot_heatmap(
#         df_temp,
#         'silhouette_umap',
#         f'Silhouette - n_neighbors={n_neighbors}',
#         f'heatmap_silhouette_nn_{n_neighbors}.png',
#         cmap='viridis'
#     )

#     plot_heatmap(
#         df_temp,
#         'n_clusters',
#         f'Número de Clusters - n_neighbors={n_neighbors}',
#         f'heatmap_clusters_nn_{n_neighbors}.png',
#         cmap='crest'
#     )

# =====================================================
# RESUMO / MELHORES COMBINAÇÕES
# =====================================================
# print("\n========== TOP 10 combinações por DBCV ==========")
# print(
#     df_resultados
#     .sort_values('dbcv', ascending=False)
#     .head(10)
#     .to_string(index=False)
# )

# print("\n========== TOP 10 combinações por Silhouette (UMAP) ==========")
# print(
#     df_resultados
#     .sort_values('silhouette_umap', ascending=False)
#     .head(10)
#     .to_string(index=False)
# )

print(f"\nResultados completos salvos em: {PASTA_SAIDA}/grid_search_resultados.csv")
# print(f"Heatmaps salvos em: {PASTA_SAIDA}/heatmap_*.png")