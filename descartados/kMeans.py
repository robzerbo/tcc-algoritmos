import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, QuantileTransformer
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    silhouette_samples
)
import seaborn as sns
from kmodes.kmodes import KModes

sns.set(style="whitegrid", font_scale=1.2)
plt.rcParams["figure.figsize"] = (8, 5)

BASE = 'matriz_aluno_competencia'

# df = pd.read_csv(
#     BASE+".csv", 
#     sep=";", 
#     encoding="latin1"
# )

# colNumericas = [
#     'NU_NOTA_MT',
#     'NU_NOTA_CN',
#     'NU_NOTA_CH',
#     'NU_NOTA_LC',
#     'NU_NOTA_REDACAO'
# ]

# colCategoricas = [
#     'TP_FAIXA_ETARIA', 
#     'TP_SEXO', 
#     'TP_COR_RACA', 
#     'TP_ESCOLA', 
#     'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL',
#     'SG_UF_PROVA', 'TP_LINGUA', 
#     'Q001', 'Q002', 
#     'Q003', 'Q004', 
#     'Q005', 
#     'Q006', 
#     'Q007', 'Q008', 'Q009', 'Q010', 
#     'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 
#     'Q021', 'Q022', 'Q023', 'Q024', 'Q025'
# ]

# colFinais = [
#     'NOTA_TRANS', 'MAX_ESC', 'MAX_OCUP', 'RENDA_PERCAP_TRANS', 'ESCOLA', 'ASP_PO'
# ]

def gera_colunas():
        return (
            [f'P_Q{i}_LC' for i in range(1, 46)] +
            [f'P_Q{i}_CH' for i in range(46, 91)] +
            [f'P_Q{i}_CN' for i in range(91, 136)] +
            [f'P_Q{i}_MT' for i in range(136, 181)]
        )

colunasQ = gera_colunas()

col = [
    "LC_C1","LC_C2","LC_C3","LC_C4","LC_C5","LC_C6","LC_C7","LC_C8","LC_C9",
    "CH_C1","CH_C2","CH_C3","CH_C4","CH_C5","CH_C6",
    "CN_C1","CN_C2","CN_C3","CN_C4","CN_C5","CN_C6","CN_C7","CN_C8",
    "MT_C1","MT_C2","MT_C3","MT_C4","MT_C5","MT_C6","MT_C7"
]

def plotGrafico(metrica, melhorK, intervaloK, titulo, xLabel, yLabel, abreviacaoMetrica):
    plt.figure()
    plt.plot(intervaloK, metrica, marker='o')
    plt.axvline(melhorK, linestyle='--', alpha=0.7, color='red', label=f'Melhor K = {melhorK}')
    plt.title(titulo)
    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    plt.xticks(intervaloK)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"grafico_{abreviacaoMetrica}.png", dpi=500, bbox_inches='tight')
    plt.close()

def plotSilhouetteAnalysis(X_scaled, range_n_clusters):

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for ax, n_clusters in zip(axes, range_n_clusters):

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20, max_iter=2000)
        cluster_labels = kmeans.fit_predict(X_scaled)

        silhouette_avg = silhouette_score(X_scaled, cluster_labels)
        sample_silhouette_values = silhouette_samples(X_scaled, cluster_labels)

        y_lower = 10

        for i in range(n_clusters):
            values = sample_silhouette_values[cluster_labels == i]
            values.sort()

            size = values.shape[0]
            y_upper = y_lower + size

            color = plt.cm.nipy_spectral(float(i) / n_clusters)

            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                values,
                facecolor=color,
                edgecolor=color,
                alpha=0.7
            )

            ax.text(-0.05, y_lower + 0.5 * size, str(i))
            y_lower = y_upper + 10

        ax.axvline(x=silhouette_avg, color="red", linestyle="--", label=f"Média = {silhouette_avg:.2f}")

        ax.set_title(f"Silhouette plot (k = {n_clusters})")
        ax.set_xlabel("Coeficiente de Silhouette")
        ax.set_ylabel("Amostras")
        ax.legend()

        ax.set_xlim([-0.2, 1])
        ax.set_ylim([0, len(X_scaled) + (n_clusters + 1) * 10])
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    
    plt.savefig(f"grafico_Silhoueta_detalhado.png", dpi=500, bbox_inches='tight')
    plt.close()

def kMeansTestMetrics(df, colunasQ):
    
    print("Análise de Métricas para K-Means")

    print("Iniciando tratamento de dados...")

    df_sample = df.sample(n=100000, random_state=42)

    # df = df.dropna(subset=colNumericas)
    # X = df[colNumericas]
    
    df_sample = df_sample.dropna(subset=colunasQ)
    # X = df_sample[colunasQ]

    # APENAS NOTAS
    # scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
    # X_scaled = scaler.fit_transform(X)

    # cat_pipeline = Pipeline(steps=[
    #     ('encoder', OrdinalEncoder()),
    #     ('scaler', MinMaxScaler())  
    # ])

    # NOTAS + CATEGORICAS
    # preprocessor = ColumnTransformer(
    #     transformers=[
    #         ('num', QuantileTransformer(output_distribution='uniform', random_state=42), colNumericas),
    #         ('cat', cat_pipeline, colCategoricas)
    #         # ('cat', Pipeline(steps=[
    #         #     ('ordinal', OrdinalEncoder()),
    #         #     ('scaler', MinMaxScaler())
    #         # ]), colCategoricas)
    #     ]
    # )
    # X_scaled = preprocessor.fit_transform(X)
    X_scaled = df_sample[colunasQ].values

    print("Dados tratados, iniciando análise de métricas...")

    plotSilhouetteAnalysis(X_scaled, [2, 3, 4, 5])

    print("Análise de Silhouette detalhada concluída.")

    inertia = []
    silhouette = []
    dbi = []
    calinski = []

    maxClusters = 11
    KRangeElbow = range(1, maxClusters)
    KRangeOthers = range(2, maxClusters)

    for k in KRangeElbow:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=2000, verbose=1)
        labels = kmeans.fit_predict(X_scaled)

        inertiaScore = kmeans.inertia_
        print(f"K={k} Inertia: {inertiaScore}")
        
        inertia.append(inertiaScore)
    
    print("Análise de Inertia concluída.")
    
    for k in KRangeOthers:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=2000)
        labels = kmeans.fit_predict(X_scaled)
        
        silhouetteScore = silhouette_score(X_scaled, labels)
        print(f"K={k} Silhouette Score: {silhouetteScore}")

        dbiScore = davies_bouldin_score(X_scaled, labels)
        print(f"K={k} DBI Score: {dbiScore}")

        ichScore = calinski_harabasz_score(X_scaled, labels)
        print(f"K={k} CHI Score: {ichScore}")

        silhouette.append(silhouetteScore)
        dbi.append(dbiScore)        
        calinski.append(ichScore)

    print("Análise de métricas concluída.")
    
    best_k = 1
    plotGrafico(inertia, best_k, KRangeElbow, "Método Elbow", "Número de Clusters (K)", "Inertia", "Elbow")

    best_k_s = KRangeOthers[silhouette.index(max(silhouette))]
    plotGrafico(silhouette, best_k_s, KRangeOthers, "Coeficiente de Silhueta", "Número de Clusters (K)", "Score", "Silhoueta")
    
    best_k_dbi = KRangeOthers[dbi.index(min(dbi))]
    plotGrafico(dbi, best_k_dbi, KRangeOthers, "Davies-Bouldin Index", "Número de Clusters (K)", "DBI", "DBI")

    best_k_ch = KRangeOthers[calinski.index(max(calinski))]
    plotGrafico(calinski, best_k_ch, KRangeOthers, "Calinski-Harabasz Index", "Número de Clusters (K)", "Score", "CHI")

# kMeansTestMetrics(df, col)

def kMeansBestK(df, colNumericas):

    # df_model = df.dropna(subset=colNumericas).copy()
    # X = df_model[colNumericas]

    df_model = df.dropna(subset=colNumericas).copy()
    X = df_model[colNumericas].values

    # scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
    # X_scaled = scaler.fit_transform(X)

    # preprocessor = ColumnTransformer(
    #     transformers=[
    #         ('num', QuantileTransformer(output_distribution='uniform', random_state=42), colNumericas),
    #         ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), colCategoricas)
    #     ]
    # )
    # X_scaled = preprocessor.fit_transform(X)

    best_k = 2

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20, max_iter=2000)
    # df_model['CLUSTER'] = kmeans.fit_predict(X_scaled)
    df_model['CLUSTER'] = kmeans.fit_predict(X)

    # cria a coluna no DB original
    df['CLUSTER'] = None
    df.loc[df_model.index, 'CLUSTER'] = df_model['CLUSTER']

    df.to_csv(BASE+'_KMB'+str(best_k)+'.csv', sep=';', index=False)

    # Distribuição por quantidade de registros em cada cluster
    # cluster_counts = df_model['CLUSTER'].value_counts().sort_index()

    # plt.figure(figsize=(14, 10))
    
    # ax1 = plt.subplot(3, 2, 1)
    # cluster_counts.plot(kind='bar', ax=ax1)
    # ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    # plt.title("Distribuição dos Clusters")
    # plt.xlabel("Cluster")
    # plt.ylabel("Quantidade")

    # # Distribuição pela média das notas
    # ax2 = plt.subplot(3, 2, 2)
    # media_notas = df_model.groupby('CLUSTER')[colNumericas].mean()
    # media_notas.plot(kind='bar', ax=ax2)
    # ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    # plt.title("Média das Notas por Cluster")
    # plt.ylabel("Nota Média")
    # plt.xticks(rotation=0)

    # if 'TP_SEXO' in df_model.columns:
    #     ax3 = plt.subplot(3, 2, 3)
    #     sexo = pd.crosstab(df_model['CLUSTER'], df_model['TP_SEXO'], normalize='index')
    #     sexo.plot(kind='bar', stacked=True, ax=ax3)
    #     ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    #     plt.title("Distribuição por Sexo dentro dos Clusters")
    #     plt.ylabel("Proporção")
    #     plt.xticks(rotation=0)

    
    # if 'TP_COR_RACA' in df_model.columns:
    #     ax4 = plt.subplot(3, 2, 4)
    #     cor = pd.crosstab(df_model['CLUSTER'], df_model['TP_COR_RACA'], normalize='index')
    #     cor.plot(kind='bar', stacked=True, ax=ax4)
    #     ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    #     plt.title("Distribuição por Cor/Raça dentro dos Clusters")
    #     plt.ylabel("Proporção")
    #     plt.xticks(rotation=0)

    
    # if 'TP_ESCOLA' in df_model.columns:
    #     ax5 = plt.subplot(3, 2, 5)
    #     escola = pd.crosstab(df_model['CLUSTER'], df_model['TP_ESCOLA'], normalize='index')
    #     escola.plot(kind='bar', stacked=True, ax=ax5)
    #     ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    #     plt.title("Distribuição por Tipo de Escola")
    #     plt.ylabel("Proporção")
    #     plt.xticks(rotation=0)
    
    # if 'SG_UF_PROVA' in df_model.columns:
    #     ax6 = plt.subplot(3, 2, 6)
    #     ufAplicacao = pd.crosstab(df_model['CLUSTER'], df_model['SG_UF_PROVA'], normalize='index')
    #     ufAplicacao.plot(kind='bar', stacked=True, ax=ax6)
    #     ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    #     plt.title("Distribuição por Estado")
    #     plt.ylabel("Proporção")
    #     plt.xticks(rotation=0)
    
    # plt.tight_layout()
    # plt.show()

# kMeansBestK(df, col)

def kMeans(df, k, colNumericas):

    df_model = df.dropna(subset=colNumericas).copy()

    X = df_model[colNumericas]

    scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=2000)
    df_model['CLUSTER'] = kmeans.fit_predict(X_scaled)

    df['CLUSTER'] = None
    df.loc[df_model.index, 'CLUSTER'] = df_model['CLUSTER']

    return df

    