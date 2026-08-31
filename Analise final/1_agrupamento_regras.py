import os
import pandas as pd
import numpy as np
import hdbscan
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.preprocessing import MinMaxScaler, StandardScaler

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

arquivo = "RA_CORR_54_SUP_15_LIFT_18"

df = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';',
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
    n = len(colunas)

    blocos_antecedente = []
    blocos_consequente = []
    continuos = []

    for _, regra in regras.iterrows():
        v_ante = np.zeros(n)
        v_cons = np.zeros(n)

        antecedentes = [x.strip() for x in regra['antecedents'].split(",")]
        consequentes = [x.strip() for x in regra['consequents'].split(",")]

        for item in antecedentes:
            if item in col_idx:
                v_ante[col_idx[item]] = 1

        for item in consequentes:
            if item in col_idx:
                v_cons[col_idx[item]] = 1

        blocos_antecedente.append(v_ante)
        blocos_consequente.append(v_cons)
        continuos.append([regra['support'], regra['confidence'], regra['lift']])

    blocos_antecedente = np.array(blocos_antecedente)
    blocos_consequente = np.array(blocos_consequente)
    continuos = StandardScaler().fit_transform(np.array(continuos))

    return np.concatenate([blocos_antecedente, blocos_consequente, continuos], axis=1)


V = vetorizar_regras(df, colunas)
print(f"Shape da matriz de vetores: {V.shape}")
print(V.dtype)

# ======================================
# HDBSCAN
# ======================================

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=10,
    metric= 'euclidean',
    gen_min_span_tree=True,
)

labels = clusterer.fit_predict(V)

# ======================================
# ESTATÍSTICAS BÁSICAS
# ======================================

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
ruido_pct = np.mean(labels == -1) * 100
print(f"Clusters encontrados: {n_clusters}")
print(f"Ruídos: {ruido_pct:.2f}%")

# ======================================
# MÉTRICAS
# ======================================

mask = labels != -1

resultados = []

if len(set(labels[mask])) > 1:

    dbcv = np.nan
    silhouette = np.nan

    try:
        dbcv = clusterer.relative_validity_
    except Exception as e:
        print(f"Falha ao calcular DBCV ({e})")

    try:
        silhouette = silhouette_score(
            V[mask],
            labels[mask],
            metric='euclidean'
        )
    except Exception as e:
        print(f"Falha ao calcular silhouette ({e})")

    resultados.append({
        'n_clusters': n_clusters,
        'ruido_pct': ruido_pct,
        'dbcv': dbcv,
        'silhouette': silhouette
    })

else:
    print("Não há clusters suficientes para calcular métricas.")
    exit()



# ======================================
# SALVAR MÉTRICAS
# ======================================

df_resultados = pd.DataFrame(resultados)
df_resultados.to_csv(
    os.path.join(PASTA_SAIDA, 'metricas.csv'),
    index=False,
    sep=';'
)

# ======================================
# HISTOGRAMA DOS CLUSTERS
# ======================================

plt.figure(figsize=(10,6))

cluster_sizes = pd.Series(labels)
cluster_sizes = cluster_sizes[cluster_sizes != -1]

counts = cluster_sizes.value_counts().sort_index()

ax = counts.plot(kind='bar')

# Adiciona o valor no topo de cada barra
for container in ax.containers:
    ax.bar_label(container, fmt='%d', padding=3)

plt.title("Tamanho dos Clusters")
plt.xlabel("Cluster")
plt.ylabel("Quantidade")

plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, "clusters_tamanho.png"), dpi=300)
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