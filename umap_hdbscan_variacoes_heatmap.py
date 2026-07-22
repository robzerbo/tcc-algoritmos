import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PASTA_SAIDA = "heatmaps"

os.makedirs(PASTA_SAIDA, exist_ok=True)

arquivo = "grid_search_resultados"
df_resultados = pd.read_csv(
    arquivo + '.csv',
    encoding='latin1',
    sep=';'
)

metricas = {
    "dbcv": "DBCV",
    "silhouette_umap": "Silhouette",
    "ruido_pct": "Ruído (%)",
    "n_clusters": "Nº Clusters"
}

for metrica, titulo in metricas.items():

    pasta = os.path.join(PASTA_SAIDA, metrica)
    os.makedirs(pasta, exist_ok=True)

    for n_comp in sorted(df_resultados["n_components"].unique()):

        for n_neigh in sorted(df_resultados["n_neighbors"].unique()):

            for min_dist in sorted(df_resultados["min_dist"].unique()):

                df = df_resultados[
                    (df_resultados["n_components"] == n_comp) &
                    (df_resultados["n_neighbors"] == n_neigh) &
                    (df_resultados["min_dist"] == min_dist)
                ]

                tabela = df.pivot(
                    index="min_cluster_size",
                    columns="min_samples",
                    values=metrica
                )

                plt.figure(figsize=(12,5))

                sns.heatmap(
                    tabela,
                    annot=True,
                    fmt=".3f",
                    cmap="viridis"
                )

                plt.title(
                    f"{titulo}\n"
                    f"Components={n_comp} | "
                    f"Neighbors={n_neigh} | "
                    f"MinDist={min_dist}"
                )

                plt.xlabel("min_samples")
                plt.ylabel("min_cluster_size")

                nome = (
                    f"{metrica}_"
                    f"comp{n_comp}_"
                    f"neigh{n_neigh}_"
                    f"dist{min_dist}.png"
                )

                plt.tight_layout()
                plt.savefig(os.path.join(pasta, nome), dpi=300)
                plt.close()