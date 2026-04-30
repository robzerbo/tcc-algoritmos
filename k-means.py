import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, QuantileTransformer
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

BASE = 'M_F_MAP_A_CR'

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

# colCategoricas = [
#     'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_COR_RACA', 'TP_ESCOLA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006',
#     'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL', 'SG_UF_PROVA', 
#     'TP_LINGUA', 
#     # 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 
#     # 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025'
# ]

# colCategoricas = ['TP_COR_RACA', 'TP_ESCOLA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q006']

# colCategoricas = [
#     'TP_FAIXA_ETARIA', 'TP_COR_RACA', 'TP_ESCOLA', 'Q001', 'Q002', 'Q004', 'Q005', 'Q006',
#     'TP_ST_CONCLUSAO', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL',  
#     'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q019', 
#     'Q023'
# ]

# colCatOrd = [
#     'TP_FAIXA_ETARIA', 'TP_COR_RACA',  'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006',
#     'TP_ST_CONCLUSAO', 'Q009', 'Q011', 'Q013', 'Q014', 'Q022', 'Q024', 'Q025'
# ]

# colCatNom = [
#     'TP_SEXO', 'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA',
# ]

def kMeansTestMetrics(df, colNumericas):
    
    # df_sample = df.sample(n=100000, random_state=42)

    df = df.dropna(subset=colNumericas)
    X = df[colNumericas]
    
    # df_sample = df_sample.dropna(subset=colNumericas + colCategoricas)
    # X = df_sample[colNumericas + colCategoricas]

    # versao com colunas numericas apenas
    scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
    X_scaled = scaler.fit_transform(X)

    # pipeline = Pipeline([
    #     ("robust", RobustScaler()),
    #     ("minmax", MinMaxScaler())
    # ])

    # X_scaled = pipeline.fit_transform(X)

    # pipe_ordinal = Pipeline([
    #     ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
    #     ('scaler', StandardScaler())
    # ])


    # # versao com colunas categoricas
    # preprocessor = ColumnTransformer(
    #     transformers=[
    #         ('num', MinMaxScaler(), colNumericas),
    #         # ('ord', pipe_ordinal, colCatOrd),
    #         ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), colCategoricas)
    #     ]
    # )

    # X_processed = preprocessor.fit_transform(X)

    inertia = []
    silhouette = []
    dbi = []
    calinski = []

    maxClusters = 11
    KRangeElbow = range(1, maxClusters)
    KRangeOthers = range(2, maxClusters)

    for k in KRangeElbow:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, verbose=1, max_iter=2000)
        labels = kmeans.fit_predict(X_scaled)

        inertia.append(kmeans.inertia_)
    
    for k in KRangeOthers:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, verbose=1, max_iter=2000)
        labels = kmeans.fit_predict(X_scaled)

        silhouette.append(silhouette_score(X_scaled, labels))
        dbi.append(davies_bouldin_score(X_scaled, labels))        
        calinski.append(calinski_harabasz_score(X_scaled, labels))

    plt.figure(figsize=(12, 8))

    # Elbow
    plt.subplot(2, 2, 1)
    plt.plot(KRangeElbow, inertia, marker='o')
    plt.title("Método Elbow (Inertia)")
    plt.xlabel("K")
    plt.ylabel("Inertia")

    # Silhouette
    plt.subplot(2, 2, 2)
    plt.plot(KRangeOthers, silhouette, marker='o')
    plt.title("Coeficiente de Silhueta")
    plt.xlabel("K")

    # DBI
    plt.subplot(2, 2, 3)
    plt.plot(KRangeOthers, dbi, marker='o')
    plt.title("Davies-Bouldin Index")
    plt.xlabel("K")

    # Calinski-Harabasz
    plt.subplot(2, 2, 4)
    plt.plot(KRangeOthers, calinski, marker='o')
    plt.title("Calinski-Harabasz Index")
    plt.xlabel("K")

    plt.tight_layout()
    plt.show()

    print("Valore de Silhouette: ")
    print(silhouette)

# kMeansTestMetrics(df, colNumericas)

def kMeansBestK(df, colNumericas):

    df_model = df.dropna(subset=colNumericas).copy()

    X = df_model[colNumericas]

    scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
    X_scaled = scaler.fit_transform(X)

    best_k = 3

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20, max_iter=2000)
    df_model['CLUSTER'] = kmeans.fit_predict(X_scaled)

    # cria a coluna no DB original
    df['CLUSTER'] = None
    df.loc[df_model.index, 'CLUSTER'] = df_model['CLUSTER']

    df.to_csv(BASE+'_KMB'+str(best_k)+'.csv', sep=';', index=False)

    # Distribuição por quantidade de registros em cada cluster
    cluster_counts = df_model['CLUSTER'].value_counts().sort_index()

    plt.figure(figsize=(14, 10))
    
    ax1 = plt.subplot(3, 2, 1)
    cluster_counts.plot(kind='bar', ax=ax1)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title("Distribuição dos Clusters")
    plt.xlabel("Cluster")
    plt.ylabel("Quantidade")

    # Distribuição pela média das notas
    ax2 = plt.subplot(3, 2, 2)
    media_notas = df_model.groupby('CLUSTER')[colNumericas].mean()
    media_notas.plot(kind='bar', ax=ax2)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title("Média das Notas por Cluster")
    plt.ylabel("Nota Média")
    plt.xticks(rotation=0)

    if 'TP_SEXO' in df_model.columns:
        ax3 = plt.subplot(3, 2, 3)
        sexo = pd.crosstab(df_model['CLUSTER'], df_model['TP_SEXO'], normalize='index')
        sexo.plot(kind='bar', stacked=True, ax=ax3)
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title("Distribuição por Sexo dentro dos Clusters")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)

    
    if 'TP_COR_RACA' in df_model.columns:
        ax4 = plt.subplot(3, 2, 4)
        cor = pd.crosstab(df_model['CLUSTER'], df_model['TP_COR_RACA'], normalize='index')
        cor.plot(kind='bar', stacked=True, ax=ax4)
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title("Distribuição por Cor/Raça dentro dos Clusters")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)

    
    if 'TP_ESCOLA' in df_model.columns:
        ax5 = plt.subplot(3, 2, 5)
        escola = pd.crosstab(df_model['CLUSTER'], df_model['TP_ESCOLA'], normalize='index')
        escola.plot(kind='bar', stacked=True, ax=ax5)
        ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title("Distribuição por Tipo de Escola")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)
    
    if 'SG_UF_PROVA' in df_model.columns:
        ax6 = plt.subplot(3, 2, 6)
        ufAplicacao = pd.crosstab(df_model['CLUSTER'], df_model['SG_UF_PROVA'], normalize='index')
        ufAplicacao.plot(kind='bar', stacked=True, ax=ax6)
        ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title("Distribuição por Estado")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)
    
    plt.tight_layout()
    plt.show()

kMeansBestK(df, colNumericas)