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
PASTA_SAIDA = "resultado_grid_search_hdbscan_regras"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# =====================================================
# MATRIZ DE ACERTOS/ERROS
# =====================================================
arquivo = "RA_SA_30_LIFT2"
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
        # for item in consequentes:
            if item in col_idx:
                v_bin[col_idx[item]] = 1 # True adequação para booleano ou 1 para calculo euclidiano

        binarios.append(v_bin)
        # print('Binario: ', v_bin)
        # continuos.append([regra['support'], regra['confidence'], regra['lift']])
        # print('Continuo: ', [regra['support'], regra['confidence'], regra['lift']])

    binarios = np.array(binarios)
    # continuos = MinMaxScaler().fit_transform(np.array(continuos))

    return binarios
    # return np.concatenate([binarios, continuos], axis=1)

# print(f"Regras originais (linhas do df): {df.shape[0]}")
V = vetorizar_regras(df, colunas)
# print(f"Regras vetorizadas (antes da remoção de duplicadas): {V.shape[0]}")

# # Únicos + contagem de quantas regras colapsaram em cada vetor
# V_unicos, indices_inversos, contagens = np.unique(
#     V, axis=0, return_inverse=True, return_counts=True
# )
# print(f"Vetores únicos (depois da remoção de duplicadas): {V_unicos.shape[0]}")
# print(f"Total de duplicatas removidas: {V.shape[0] - V_unicos.shape[0]}")

# # Distribuição de quantas regras colapsam por vetor único (útil para ver o tamanho dos grupos)
# print("\nDistribuição de colapsos (regras por vetor único):")
# print(pd.Series(contagens).describe())

# # Top vetores mais colapsados (possíveis 'hub' patterns)
# top_colapsos = pd.Series(contagens).sort_values(ascending=False).head(10)
# print("\nTop 10 vetores com mais regras colapsadas:")
# print(top_colapsos)


print(f"Shape da matriz de vetores: {V.shape}")
print(V.dtype)
# =====================================================
# PARÂMETROS DO GRID SEARCH
# =====================================================

LISTA_MIN_CLUSTER_SIZE = [10, 20, 30, 40, 50, 75, 100]
LISTA_MIN_SAMPLES = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9, 1.0]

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

        # -----------------------------------------------------------
        # Cluster com maior e menor número de regras (pontos), quando
        # a configuração encontrou ao menos um cluster (ignorando ruído -1)
        # -----------------------------------------------------------
        maior_cluster_id = np.nan
        maior_cluster_qtd_regras = np.nan
        menor_cluster_id = np.nan
        menor_cluster_qtd_regras = np.nan

        if n_clusters > 0:
            cluster_ids, contagens = np.unique(clusters[mask], return_counts=True)
            idx_maior = np.argmax(contagens)
            idx_menor = np.argmin(contagens)

            maior_cluster_id = int(cluster_ids[idx_maior])
            maior_cluster_qtd_regras = int(contagens[idx_maior])
            menor_cluster_id = int(cluster_ids[idx_menor])
            menor_cluster_qtd_regras = int(contagens[idx_menor])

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
                    metric='jaccard'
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
            'silhouette': silhouette,
            'maior_cluster_id': maior_cluster_id,
            'maior_cluster_qtd_regras': maior_cluster_qtd_regras,
            'menor_cluster_id': menor_cluster_id,
            'menor_cluster_qtd_regras': menor_cluster_qtd_regras
        })
        exec_atual += 1

df_resultados = pd.DataFrame(resultados)
df_resultados.to_csv(
    os.path.join(PASTA_SAIDA, 'grid_search_resultados.csv'),
    index=False,
    sep=';'
)

print(f"\nResultados completos salvos em: {PASTA_SAIDA}/grid_search_resultados.csv")