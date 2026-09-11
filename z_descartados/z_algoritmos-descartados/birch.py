from sklearn.cluster import Birch
import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

col = [
    "LC_C1","LC_C2","LC_C3","LC_C4","LC_C5","LC_C6","LC_C7","LC_C8","LC_C9",
    "CH_C1","CH_C2","CH_C3","CH_C4","CH_C5","CH_C6",
    "CN_C1","CN_C2","CN_C3","CN_C4","CN_C5","CN_C6","CN_C7","CN_C8",
    "MT_C1","MT_C2","MT_C3","MT_C4","MT_C5","MT_C6","MT_C7"
]

arquivo = "matriz_aluno_competencia"

df = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';',
        nrows=100000
    )

df = df.dropna(subset=col)

X = df[col].values


birch = Birch(
    threshold=2.0,      # tamanho máximo dos microclusters
    branching_factor=50, # máximo de filhos por nó
    n_clusters=None      # gera apenas microclusters
)

df["cluster_birch"] = birch.fit_predict(X)

print("Número de clusters:", df["cluster_birch"].nunique())
print(df["cluster_birch"].value_counts())

perfil_clusters = (
    df.groupby("cluster_birch")[col]
      .mean()
      .round(3)
)

print(perfil_clusters)




score = silhouette_score(X, df["cluster_birch"])

print(f"Silhouette: {score:.4f}")


score = calinski_harabasz_score(
    X,
    df["cluster_birch"]
)

print(score)

score = davies_bouldin_score(
    X,
    df["cluster_birch"]
)

print(score)
