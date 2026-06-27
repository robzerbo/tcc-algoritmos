import pandas as pd
import numpy as np
import hdbscan
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

arquivo = "RA_M_FILTRADO_lift"

ra = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';'
    )

colunas = ['P_Q62_CH', 'P_Q65_CH', 'P_Q86_CH', 'P_Q63_CH', 'P_Q76_CH', 'P_Q130_CN', 'P_Q162_MT', 'P_Q180_MT', 'P_Q89_CH', 'P_Q61_CH', 'P_Q6_LC', 'P_Q68_CH', 'P_Q137_MT', 'P_Q149_MT', 'P_Q82_CH', 'P_Q30_LC', 'P_Q179_MT', 'P_Q166_MT', 'P_Q156_MT', 'P_Q151_MT', 'P_Q22_LC', 'P_Q141_MT', 'P_Q174_MT', 'P_Q10_LC', 'P_Q93_CN', 'P_Q106_CN', 'P_Q17_LC', 'P_Q169_MT', 'P_Q176_MT', 'P_Q56_CH', 'P_Q157_MT', 'P_Q16_LC', 'P_Q143_MT', 'P_Q58_CH']
# 'P_Q5_LC' -> retirada por envolver ingles/espanhol
# =====================================================
# VETORIZAR AS REGRAS
# =====================================================
def vetorizar_regras(regras, colunas):
    binarios = []
    continuos = []
    
    for _, regra in regras.iterrows():
        v_bin = np.zeros(len(colunas))
        for item in regra['antecedents']:
            if item in colunas:
                v_bin[colunas.index(item)] = 1
        for item in regra['consequents']:
            if item in colunas:
                v_bin[colunas.index(item)] = 1
        binarios.append(v_bin)
        continuos.append([regra['support'], regra['confidence'], regra['lift']])
    
    binarios = np.array(binarios)
    continuos = MinMaxScaler().fit_transform(np.array(continuos))
    
    return np.concatenate([binarios, continuos], axis=1)

V = vetorizar_regras(ra, colunas)
print(f"Shape da matriz de vetores: {V.shape}")

# =====================================================
# HDBSCAN NAS REGRAS
# =====================================================
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=500,   
    min_samples=50,
    metric='euclidean',
    prediction_data=True
)
clusters_regras = clusterer.fit_predict(V)

mask = clusters_regras != -1

if mask.sum() > 1 and len(set(clusters_regras[mask])) > 1:
    silhouette = silhouette_score(
        V[mask],
        clusters_regras[mask],
        metric='euclidean'
    )
    print(f"Silhouette: {silhouette:.4f}")
else:
    print("Clusters insuficientes para calcular Silhouette.")

ra['CLUSTER'] = clusters_regras

arquivo_saida = arquivo + "_clusterizado.csv"

ra.to_csv(
    arquivo_saida,
    sep=';',
    encoding='latin1',
    index=False
)

print(f"Arquivo salvo: {arquivo_saida}")

n_clusters = len(set(clusters_regras)) - (1 if -1 in clusters_regras else 0)
ruido = np.mean(clusters_regras == -1) * 100
print(f"Clusters de regras: {n_clusters}")
print(f"Ruído: {ruido:.2f}%")

tamanhos = ra['CLUSTER'].value_counts().sort_index()
print(tamanhos)

for cluster_id in sorted(ra['CLUSTER'].unique()):
    if cluster_id == -1:
        continue
    subset = ra[ra['CLUSTER'] == cluster_id]
    print(f"\n=== Cluster {cluster_id} ({len(subset)} regras) ===")
    print(subset.nlargest(5, 'lift')[['antecedents', 'consequents', 'support', 'confidence', 'lift']])


for cluster_id in sorted(ra['CLUSTER'].unique()):
    if cluster_id == -1:
        continue
    subset = ra[ra['CLUSTER'] == cluster_id]
    itens = []
    for _, row in subset.iterrows():
        # parse da string para lista de itens
        antecedentes = [x.strip() for x in str(row['antecedents']).split(',')]
        consequentes = [x.strip() for x in str(row['consequents']).split(',')]
        itens.extend(antecedentes)
        itens.extend(consequentes)
    frequencia_cluster = pd.Series(itens).value_counts().head(5)
    print(f"\nCluster {cluster_id}: {frequencia_cluster.index.tolist()}")