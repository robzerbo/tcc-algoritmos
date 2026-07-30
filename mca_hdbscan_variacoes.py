import os
import pandas as pd
import numpy as np
import prince
import hdbscan
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# =====================================================
# PASTA DE SAÍDA
# =====================================================
PASTA_SAIDA = "resultado_grid_search_mca_hdbscan"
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
# df = df[df["SG_UF_PROVA"] == "SD"]
df = df.sample(frac=0.5, random_state=42)
df = df.dropna(subset=colunas_q)
X = df[colunas_q].astype(np.uint8)

# MCA exige colunas categóricas, não numéricas — 0/1 vira "0"/"1" como níveis
X_cat = X.astype(str)

# =====================================================
# PARÂMETROS DO GRID SEARCH
# =====================================================
# MCA não tem n_neighbors nem min_dist (isso é específico de UMAP/vizinhança
# local). O único parâmetro da redução é n_components — como no PCA.
LISTA_N_COMPONENTS = [2]
LISTA_MIN_CLUSTER_SIZE = [10, 25, 50, 75, 100, 150, 200]
LISTA_MIN_SAMPLES = [0.1, 0.25, 0.5, 0.75, 1.0]

qt_exec_mca = len(LISTA_N_COMPONENTS)
qt_exec_hdbscan = len(LISTA_MIN_CLUSTER_SIZE) * len(LISTA_MIN_SAMPLES)

METRICA_HDBSCAN = 'euclidean'  # correto: já estamos no espaço contínuo do MCA
RANDOM_STATE = 42

# =====================================================
# GRID SEARCH: n_components (MCA) x min_cluster_size x min_samples (HDBSCAN)
# =====================================================
resultados = []
embeddings_por_n_components = {}
inertia_por_n_components = {}

exec_atual_mca = 1
for n_comp in LISTA_N_COMPONENTS:
    print(f"Execução {exec_atual_mca} de {qt_exec_mca} do MCA ({exec_atual_mca/qt_exec_mca*100:.2f}%)")
    # print(f"[MCA] Calculando embedding para n_components={n_comp}...")

    mca_model = prince.MCA(
        n_components=n_comp,
        n_iter=10,
        random_state=RANDOM_STATE,
        engine="sklearn",
        correction="benzecri"
    )
    mca_model = mca_model.fit(X_cat)
    X_mca = mca_model.transform(X_cat).to_numpy()

    embeddings_por_n_components[n_comp] = X_mca
    inertia_por_n_components[n_comp] = mca_model.percentage_of_variance_[:n_comp].sum()
    # print(f"[MCA] Inércia acumulada explicada: {inertia_por_n_components[n_comp]:.2f}%")

    exec_atual_mca += 1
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
                min_samples=min_sample,
                metric=METRICA_HDBSCAN,
                gen_min_span_tree=True,
                prediction_data=False
            )
            clusters = clusterer.fit_predict(X_mca)
            mask = clusters != -1
            n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
            ruido_pct = np.mean(clusters == -1) * 100

            dbcv = np.nan
            silhouette_mca = np.nan
            if n_clusters > 1 and mask.sum() > n_clusters:
                try:
                    dbcv = clusterer.relative_validity_
                except Exception as e:
                    print(f"Falha ao calcular DBCV ({e})")
                try:
                    silhouette_mca = silhouette_score(
                        X_mca[mask],
                        clusters[mask],
                        metric='euclidean'
                    )
                except Exception as e:
                    print(f"Falha ao calcular silhouette ({e})")
            # else:
                # print(f"Não há clusters suficientes (n_clusters={n_clusters})")

            resultados.append({
                'n_components': n_comp,
                'inertia_explicada_pct': inertia_por_n_components[n_comp],
                'min_cluster_size': min_cs,
                'min_samples': min_sample,
                'n_clusters': n_clusters,
                'ruido_pct': ruido_pct,
                'dbcv': dbcv,
                'silhouette_mca': silhouette_mca
            })
            exec_atual_hdbscan += 1

df_resultados = pd.DataFrame(resultados)
df_resultados.to_csv(
    os.path.join(PASTA_SAIDA, 'grid_search_resultados_mca.csv'),
    index=False,
    sep=';'
)

# =====================================================
# RESUMO / MELHORES COMBINAÇÕES
# =====================================================
print("\n========== TOP 10 combinações por DBCV ==========")
print(
    df_resultados
    .sort_values('dbcv', ascending=False)
    .head(10)
    .to_string(index=False)
)
print("\n========== TOP 10 combinações por Silhouette (MCA) ==========")
print(
    df_resultados
    .sort_values('silhouette_mca', ascending=False)
    .head(10)
    .to_string(index=False)
)

print(f"\nResultados completos salvos em: {PASTA_SAIDA}/grid_search_resultados_mca.csv")