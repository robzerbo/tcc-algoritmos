import os
import pandas as pd
import numpy as np
import umap
import hdbscan
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
import warnings
from sklearn.preprocessing import MinMaxScaler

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
PASTA_SAIDA = "resultado_grid_search_hdbscan"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# =====================================================
# COLUNAS DAS HABILIDADES
# =====================================================
# colunas_q = ['LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9', 'LC_H10', 'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16', 'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21', 'LC_H22', 'LC_H23', 'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30',
#               'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8', 'CH_H9', 'CH_H10', 'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15', 'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20', 'CH_H21', 'CH_H22', 'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29', 'CH_H30',
#               'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8', 'CN_H9', 'CN_H10', 'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20', 'CN_H21', 'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29', 'CN_H30',
#               'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10', 'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20', 'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29', 'MT_H30']

# =====================================================
# MATRIZ DE ACERTOS/ERROS
# =====================================================
arquivo = "RA_matriz_aluno_habilidade_conjuntivo_lift_top_30"
df = pd.read_csv(
    arquivo + '.csv',
    encoding='latin1',
    sep=';'
)


def extrair_vocabulario(regras):
    vocab = set()
    for _, regra in regras.iterrows():
        antecedentes = [x.strip() for x in regra['antecedents'].split(",")]
        consequentes = [x.strip() for x in regra['consequents'].split(",")]
        vocab.update(antecedentes)
        vocab.update(consequentes)
    return sorted(vocab)

colunas = extrair_vocabulario(df)

print("Questoes: ", colunas)

def vetorizar_regras(regras, colunas):
    col_idx = {c: i for i, c in enumerate(colunas)}
    binarios = []
    continuos = []
    
    for _, regra in regras.iterrows():
        v_bin = np.zeros(len(colunas)) # , dtype=bool adequação para booleano
        antecedentes = [x.strip() for x in regra['antecedents'].split(",")]
        consequentes = [x.strip() for x in regra['consequents'].split(",")]
        
        for item in antecedentes + consequentes:
            if item in col_idx:
                v_bin[col_idx[item]] = 1 # True adequação para booleano
        
        binarios.append(v_bin)
        # print('Binario: ', v_bin)
        continuos.append([regra['support'], regra['confidence'], regra['lift']])
    
    binarios = np.array(binarios)
    continuos = MinMaxScaler().fit_transform(np.array(continuos))
    
    return binarios
    # return np.concatenate([binarios, continuos], axis=1)

V = vetorizar_regras(df, colunas)
print(f"Shape da matriz de vetores: {V.shape}")
print(V.dtype)
# =====================================================
# PARÂMETROS DO GRID SEARCH
# =====================================================

LISTA_MIN_CLUSTER_SIZE = [10, 20, 30, 50, 75, 100, 125, 150]
LISTA_MIN_SAMPLES = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

qt_exec = len(LISTA_MIN_CLUSTER_SIZE) * len(LISTA_MIN_SAMPLES)

METRICA_HDBSCAN = 'jaccard'  # 'euclidean', 'manhattan', 'cosine', 'precomputed', 'hamming', 'jaccard'
RANDOM_STATE = 42

# =====================================================
# GRID SEARCH: n_components x min_cluster_size
# =====================================================
resultados = []
embeddings_por_n_components = {}
exec_atual = 1

for min_cs in LISTA_MIN_CLUSTER_SIZE:
    print(f"  [HDBSCAN] min_cluster_size={min_cs}...")
    for min_samples in LISTA_MIN_SAMPLES:
        min_sample = max(1, round(min_cs * min_samples))
        print(f"  [HDBSCAN] min_samples={min_sample}...")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cs,
            min_samples= min_sample,
            metric=METRICA_HDBSCAN,
            gen_min_span_tree=True,
            prediction_data=False
        )
        clusters = clusterer.fit_predict(V)

        mask = clusters != -1
        n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
        ruido_pct = np.mean(clusters == -1) * 100

        dbcv = np.nan
        silhouette = np.nan

        # Métricas só fazem sentido com >= 2 clusters e amostras suficientes
        if n_clusters > 1 and mask.sum() > n_clusters:
            try:
                dbcv = clusterer.relative_validity_
            except Exception as e:
                print(f"Falha ao calcular DBCV ({e})")

            try:
                # Silhouette calculado APENAS sobre pontos clusterizados (sem ruído),
                # no espaço UMAP, para não distorcer o resultado com os -1.
                silhouette = silhouette_score(
                    V[mask],
                    clusters[mask],
                    metric='euclidean'
                )
            except Exception as e:
                print(f"Falha ao calcular silhouette ({e})")
        else:
            print(f"Não há clusters suficientes (n_clusters={n_clusters})")

        resultados.append({
            'min_cluster_size': min_cs,
            'min_samples': min_sample,
            'n_clusters': n_clusters,
            'ruido_pct': ruido_pct,
            'dbcv': dbcv,
            'silhouette': silhouette
        })
        exec_atual += 1

df_resultados = pd.DataFrame(resultados)
df_resultados.to_csv(
    os.path.join(PASTA_SAIDA, 'grid_search_resultados.csv'),
    index=False,
    sep=';'
)

print(f"\nResultados completos salvos em: {PASTA_SAIDA}/grid_search_resultados.csv")
