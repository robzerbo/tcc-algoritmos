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

df = pd.read_csv(
    BASE+".csv", 
    sep=";", 
    encoding="latin1"
)

# def gera_colunas():
#         return (
#             [f'P_Q{i}_LC' for i in range(1, 46)] +
#             [f'P_Q{i}_CH' for i in range(46, 91)] +
#             [f'P_Q{i}_CN' for i in range(91, 136)] +
#             [f'P_Q{i}_MT' for i in range(136, 181)]
#         )

# colunasQ = gera_colunas()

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

        kmodes = KModes(
            n_clusters=n_clusters,
            init='Huang',
            n_init=10,
            verbose=1,
            random_state=42
        )
        cluster_labels = kmodes.fit_predict(X_scaled)

        silhouette_avg = silhouette_score(X_scaled, cluster_labels, metric='hamming')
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

def kModesTestMetrics(df, colunasQ):
    
    df_sample = df.sample(n=100000, random_state=42)

    # df = df.dropna(subset=colNumericas)
    # X = df[colNumericas]
    
    df_sample = df_sample.dropna(subset=colunasQ)
    X = df_sample[colunasQ]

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
    # X_scaled = df_sample[colunasQ].values

    print("Dados tratados, iniciando análise de métricas...")

    plotSilhouetteAnalysis(X, [2, 3, 4, 5])

    print("Análise de Silhouette detalhada concluída.")

    inertia = []
    silhouette = []
    dbi = []
    calinski = []

    costs = []

    maxClusters = 11
    KRangeElbow = range(1, maxClusters)
    KRangeOthers = range(2, maxClusters)

    for k in KRangeElbow:
        # kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=2000, verbose=1)
        # labels = kmeans.fit_predict(X_scaled)

        # inertiaScore = kmeans.inertia_
        # print(f"K={k} Inertia: {inertia}")
        
        # inertia.append(inertiaScore)

        kmodes = KModes(
            n_clusters=k,
            init='Huang',
            n_init=10,
            verbose=1,
            random_state=42
        )

        labels = kmodes.fit_predict(X)

        cost = kmodes.cost_

        print(f"K={k} Cost: {cost}")

        costs.append(cost)
    
    print("Análise de Custo concluída.")

    for k in KRangeOthers:
        # kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=2000, verbose=1)
        # labels = kmeans.fit_predict(X_scaled)

        kmodes = KModes(
            n_clusters=k,
            init='Huang',
            n_init=10,
            verbose=1,
            random_state=42
        )

        labels = kmodes.fit_predict(X)
        
        silhouetteScore = silhouette_score(X, labels, metric='hamming')
        print(f"K={k} Silhouette Score: {silhouetteScore}")

        dbiScore = davies_bouldin_score(X, labels)
        print(f"K={k} DBI Score: {dbiScore}")

        ichScore = calinski_harabasz_score(X, labels)
        print(f"K={k} CHI Score: {ichScore}")

        silhouette.append(silhouetteScore)
        dbi.append(dbiScore)        
        calinski.append(ichScore)

    print("Análise de métricas concluída.")

    best_k = 1
    plotGrafico(costs, best_k, KRangeElbow, "Método Elbow", "Número de Clusters (K)", "Cost", "Elbow")

    best_k_s = KRangeOthers[silhouette.index(max(silhouette))]
    plotGrafico(silhouette, best_k_s, KRangeOthers, "Coeficiente de Silhueta", "Número de Clusters (K)", "Score", "Silhoueta")
    
    best_k_dbi = KRangeOthers[dbi.index(min(dbi))]
    plotGrafico(dbi, best_k_dbi, KRangeOthers, "Davies-Bouldin Index", "Número de Clusters (K)", "DBI", "DBI")

    best_k_ch = KRangeOthers[calinski.index(max(calinski))]
    plotGrafico(calinski, best_k_ch, KRangeOthers, "Calinski-Harabasz Index", "Número de Clusters (K)", "Score", "CHI")

kModesTestMetrics(df, col)

def kModesBestK(df, colunasQ):

    df_model = df.dropna(subset=colunasQ).copy()
    X = df_model[colunasQ]

    best_k = 2

    kmodes = KModes(n_clusters=best_k, random_state=42, n_init=20, max_iter=2000)
    df_model['CLUSTER'] = kmodes.fit_predict(X)

    df['CLUSTER'] = None
    df.loc[df_model.index, 'CLUSTER'] = df_model['CLUSTER']

    df.to_csv(BASE+'_KMB'+str(best_k)+'.csv', sep=';', index=False)

# kModesBestK(df, colunasQ)