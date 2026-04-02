import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

BASE = 'M_KM3_DISC'

df = pd.read_csv(
    BASE+".csv", 
    sep=";", 
    encoding="latin1"
)

colNumericas = [
    'NU_NOTA_MT',
    'NU_NOTA_CN',
    'NU_NOTA_CH',
    'NU_NOTA_LC',
    'NU_NOTA_REDACAO'
]

def kMeansTestMetrics(df, colNumericas):
    
    df_sample = df.sample(n=50000, random_state=42)

    df_sample = df_sample.dropna(subset=colNumericas)

    X = df_sample[colNumericas]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    inertia = []
    silhouette = []
    dbi = []
    calinski = []

    K_range = range(2, 11)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = kmeans.fit_predict(X_scaled)

        inertia.append(kmeans.inertia_)
        silhouette.append(silhouette_score(X_scaled, labels))
        dbi.append(davies_bouldin_score(X_scaled, labels))
        calinski.append(calinski_harabasz_score(X_scaled, labels))

    plt.figure(figsize=(12, 8))

    # Elbow
    plt.subplot(2, 2, 1)
    plt.plot(K_range, inertia, marker='o')
    plt.title("Método Elbow (Inertia)")
    plt.xlabel("K")
    plt.ylabel("Inertia")

    # Silhouette
    plt.subplot(2, 2, 2)
    plt.plot(K_range, silhouette, marker='o')
    plt.title("Coeficiente de Silhueta")
    plt.xlabel("K")

    # DBI
    plt.subplot(2, 2, 3)
    plt.plot(K_range, dbi, marker='o')
    plt.title("Davies-Bouldin Index")
    plt.xlabel("K")

    # Calinski-Harabasz
    plt.subplot(2, 2, 4)
    plt.plot(K_range, calinski, marker='o')
    plt.title("Calinski-Harabasz Index")
    plt.xlabel("K")

    plt.tight_layout()
    plt.show()

# kMeansTestMetrics(df, colNumericas)

def kMeansBestK(df, colNumericas):

    df_model = df.dropna(subset=colNumericas).copy()

    X = df_model[colNumericas]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k = 5

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df_model['cluster'] = kmeans.fit_predict(X_scaled)

    # cria a coluna no DB original
    df['cluster'] = None
    df.loc[df_model.index, 'cluster'] = df_model['cluster']

    df.to_csv(BASE+'_KMB'+str(best_k)+'.csv', sep=';', index=False)

    # Distribuição por quantidade de registros em cada cluster
    cluster_counts = df_model['cluster'].value_counts().sort_index()

    plt.figure(figsize=(14, 10))
    
    ax1 = plt.subplot(3, 2, 1)
    cluster_counts.plot(kind='bar', ax=ax1)
    plt.title("Distribuição dos Clusters")
    plt.xlabel("Cluster")
    plt.ylabel("Quantidade")

    # Distribuição pela média das notas
    ax2 = plt.subplot(3, 2, 2)
    media_notas = df_model.groupby('cluster')[colNumericas].mean()
    media_notas.plot(kind='bar', ax=ax2)
    plt.title("Média das Notas por Cluster")
    plt.ylabel("Nota Média")
    plt.xticks(rotation=0)

    if 'TP_SEXO' in df_model.columns:
        ax3 = plt.subplot(3, 2, 3)
        sexo = pd.crosstab(df_model['cluster'], df_model['TP_SEXO'], normalize='index')
        sexo.plot(kind='bar', stacked=True, ax=ax3)
        plt.title("Distribuição por Sexo dentro dos Clusters")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)

    
    if 'TP_COR_RACA' in df_model.columns:
        ax4 = plt.subplot(3, 2, 4)
        cor = pd.crosstab(df_model['cluster'], df_model['TP_COR_RACA'], normalize='index')
        cor.plot(kind='bar', stacked=True, ax=ax4)
        plt.title("Distribuição por Cor/Raça dentro dos Clusters")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)

    
    if 'TP_ESCOLA' in df_model.columns:
        ax5 = plt.subplot(3, 2, 5)
        escola = pd.crosstab(df_model['cluster'], df_model['TP_ESCOLA'], normalize='index')
        escola.plot(kind='bar', stacked=True, ax=ax5)
        plt.title("Distribuição por Tipo de Escola")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)
    
    plt.tight_layout()
    plt.show()

kMeansBestK(df, colNumericas)