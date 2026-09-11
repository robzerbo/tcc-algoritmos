import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.datasets import load_iris, load_wine
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

# --- FUNÇÕES AUXILIARES DE PLOTAGEM ---
# Caso você já tenha as suas, pode substituí-las. Estas garantem que o script funcione sozinho.

def plotGrafico(metric_values, best_k, k_range, title, xlabel, ylabel):
    plt.figure(figsize=(7, 4))
    plt.plot(k_range, metric_values, marker='o', color='b', linestyle='--')
    plt.axvline(x=best_k, color='r', linestyle=':', label=f'K sugerido = {best_k}')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.show()

def plotSilhouetteAnalysis(X_scaled, k_list):
    fig, axes = plt.subplots(1, len(k_list), figsize=(16, 4), sharey=True)
    for i, k in enumerate(k_list):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = kmeans.fit_predict(X_scaled)
        silhouette_avg = silhouette_score(X_scaled, labels)
        sample_silhouette_values = silhouette_samples(X_scaled, labels)
        
        y_lower = 10
        for j in range(k):
            ith_cluster_silhouette_values = sample_silhouette_values[labels == j]
            ith_cluster_silhouette_values.sort()
            size_cluster_i = ith_cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster_i
            color = cm.nipy_spectral(float(j) / k)
            axes[i].fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values, facecolor=color, edgecolor=color, alpha=0.7)
            y_lower = y_upper + 10
            
        axes[i].set_title(f"K = {k}\nScore: {silhouette_avg:.2f}")
        axes[i].axvline(x=silhouette_avg, color="red", linestyle="--")
    plt.suptitle("Análise de Silhueta por Cluster (Espessura do Bloco)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# --- FUNÇÃO PRINCIPAL ADAPTADA ---

def kMeansTestMetrics(df, colNumericas, dataset_name="Dataset"):
    print(f"\n" + "="*50)
    print(f" Executando K-Means & Métricas para: {dataset_name}")
    print("="*50)
    
    # Limpeza de nulos e cópia para evitar warnings do pandas
    df = df.dropna(subset=colNumericas).copy()
    X = df[colNumericas]
    
    # Ajuste: Geração do X_scaled via StandardScaler (Essencial para K-Means)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
  
    # Executa a análise gráfica individual por cluster
    # plotSilhouetteAnalysis(X_scaled, [2, 3, 4, 5])

    inertia = []
    silhouette = []
    dbi = []
    calinski = []

    maxClusters = 11
    KRangeElbow = range(1, maxClusters)
    KRangeOthers = range(2, maxClusters)

    # Cálculo do Elbow (Inertia)
    # for k in KRangeElbow:
    #     kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=2000)
    #     kmeans.fit(X_scaled)
    #     inertiaScore = kmeans.inertia_
    #     print(f"K={k} | Inertia: {inertiaScore:.2f}")
    #     inertia.append(inertiaScore)
    
    # print("-" * 30)
    
    # Cálculo das demais métricas de validação
    for k in KRangeOthers:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=2000)
        labels = kmeans.fit_predict(X_scaled)
        
        # silhouetteScore = silhouette_score(X_scaled, labels)
        dbiScore = davies_bouldin_score(X_scaled, labels)
        ichScore = calinski_harabasz_score(X_scaled, labels)
        
        # print(f"K={k} | Silhouette: {silhouetteScore:.4f} | DBI: {dbiScore:.4f} | CHI: {ichScore:.2f}")

        # silhouette.append(silhouetteScore)
        dbi.append(dbiScore)        
        calinski.append(ichScore)

    # Identificação automática dos melhores K baseado nas curvas (com cast para list do range)
    k_others_list = list(KRangeOthers)
    
    # best_k_elbow = 3 # Definido estático como 3 para exemplo visual clássico no Elbow
    # best_k_s = k_others_list[silhouette.index(max(silhouette))]
    best_k_dbi = k_others_list[dbi.index(min(dbi))]
    best_k_ch = k_others_list[calinski.index(max(calinski))]

    # Plot dos 4 gráficos finais
    # plotGrafico(inertia, best_k_elbow, KRangeElbow, f"Método Elbow - {dataset_name}", "Número de Clusters (K)", "Inertia")
    # plotGrafico(silhouette, best_k_s, k_others_list, f"Coeficiente de Silhueta - {dataset_name}", "Número de Clusters (K)", "Score")
    plotGrafico(dbi, best_k_dbi, k_others_list, f"Davies-Bouldin Index - {dataset_name}", "Número de Clusters (K)", "DBI")
    plotGrafico(calinski, best_k_ch, k_others_list, f"Calinski-Harabasz Index - {dataset_name}", "Número de Clusters (K)", "Score")


# =====================================================================
# PIPELINE DE EXECUÇÃO
# =====================================================================

if __name__ == "__main__":
    
    # 1. Execução com o IRIS DATASET
    iris = load_iris()
    df_iris = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    kMeansTestMetrics(df_iris, iris.feature_names, dataset_name="Iris Dataset")

    # 2. Execução com o WINE DATASET
    wine = load_wine()
    df_wine = pd.DataFrame(data=wine.data, columns=wine.feature_names)
    kMeansTestMetrics(df_wine, wine.feature_names, dataset_name="Wine Dataset")