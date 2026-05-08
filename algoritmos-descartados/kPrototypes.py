import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from kmodes.kprototypes import KPrototypes
import time
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


BASE = 'M_KM_ALL'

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

colCategoricas = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_COR_RACA', 'TP_ESCOLA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006',
    'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL', 'SG_UF_PROVA', 
    'TP_LINGUA', 
    'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 
    'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025'
]

def kPrototypesTestK(df, colNumericas, colCategoricas):
    start = time.perf_counter()
    
    df_sample = df.sample(n=500000, random_state=42)
    
    df_model = df_sample[colNumericas + colCategoricas].dropna().copy()

    for col in colCategoricas:
        df_model[col] = df_model[col].astype(str)

    scaler = StandardScaler()
    df_model[colNumericas] = scaler.fit_transform(df_model[colNumericas])

    X = df_model.values
    categorical_idx = [df_model.columns.get_loc(col) for col in colCategoricas]

    costs = []
    K_range = range(1, 11)

    for k in K_range:
        kproto = KPrototypes(
            n_clusters=k, 
            init='Cao', 
            verbose=2,
            max_iter=20,
            gamma=6.0
        )
        kproto.fit_predict(X, categorical=categorical_idx)
        costs.append(kproto.cost_)

    end = time.perf_counter()

    print(f"Tempo de execução: {end - start:.4f} segundos")

    plt.plot(K_range, costs, marker='o')
    plt.title("Elbow Method (K-Prototypes)")
    plt.xlabel("K")
    plt.ylabel("Cost")
    plt.show()

kPrototypesTestK(df, colNumericas, colCategoricas)

def kPrototypesBestK(df, colNumericas, colCategoricas):

    df_model = df[colNumericas + colCategoricas].copy()

    df_model = df_model.sample(n=50000, random_state=42)

    df_model = df_model.dropna()

    for col in colCategoricas:
        df_model[col] = df_model[col].astype(str)

    scaler = StandardScaler()
    df_model[colNumericas] = scaler.fit_transform(df_model[colNumericas])

    X = df_model.values

    categorical_idx = [df_model.columns.get_loc(col) for col in colCategoricas]

    best_k = 2

    kproto = KPrototypes(
        n_clusters=best_k,
        init='Cao',
        n_init= 10,
        verbose=2,
        max_iter=20,
        gamma=2.0
    )

    clusters = kproto.fit_predict(X, categorical=categorical_idx)

    df_model['cluster'] = clusters

    df['cluster'] = None
    df.loc[df_model.index, 'cluster'] = df_model['cluster']

    df.to_csv(BASE+'_KPROTO'+str(best_k)+'.csv', sep=';', index=False)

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
    
    if 'SG_UF_PROVA' in df_model.columns:
        ax6 = plt.subplot(3, 2, 6)
        ufAplicacao = pd.crosstab(df_model['cluster'], df_model['SG_UF_PROVA'], normalize='index')
        ufAplicacao.plot(kind='bar', stacked=True, ax=ax6)
        plt.title("Distribuição por Estado")
        plt.ylabel("Proporção")
        plt.xticks(rotation=0)
    
    plt.tight_layout()
    plt.show()

# kPrototypesBestK(df, colNumericas, colCategoricas)


def calcular_dissimilaridade(df, col_numericas, col_categoricas, 
                             sample_linhas=20000, sample_pares=50000):

    # 🔹 Amostra de linhas
    df_sample = df.sample(n=min(sample_linhas, len(df)), random_state=42)

    # =========================
    # 🔹 NUMÉRICAS
    # =========================
    X_num = df_sample[col_numericas].dropna()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    n = X_scaled.shape[0]

    # 🔹 amostragem de pares
    idx1 = np.random.randint(0, n, sample_pares)
    idx2 = np.random.randint(0, n, sample_pares)

    diffs = X_scaled[idx1] - X_scaled[idx2]
    distancias = np.sqrt(np.sum(diffs**2, axis=1))

    d_num = np.mean(distancias)

    # =========================
    # 🔹 CATEGÓRICAS
    # =========================
    d_cat_list = []

    for col in col_categoricas:
        probs = df_sample[col].value_counts(normalize=True)
        gini = 1 - np.sum(probs**2)
        d_cat_list.append(gini)

    d_cat = np.mean(d_cat_list)

    # =========================
    # 🔹 GAMMA
    # =========================
    gamma = d_num / d_cat if d_cat != 0 else 0

    # =========================
    # 🔹 OUTPUT
    # =========================
    print(f"Dissimilaridade Numérica: {d_num:.4f}")
    print(f"Dissimilaridade Categórica: {d_cat:.4f}")
    print(f"Gamma sugerido: {gamma:.4f}")

# calcular_dissimilaridade(df, colNumericas, colCategoricas)

# Dissimilaridade Numérica: 2.8692
# Dissimilaridade Catergórica: 0.4863
# gamma ideal ~5.9006


def comparar_kmeans_kproto(df, colNumericas, colCategoricas, k=2, sample_size=50000):

    # 🔥 1. Amostra única
    df_sample = df.sample(n=sample_size, random_state=42).copy()

    # 🔥 2. Remover nulos
    df_sample = df_sample.dropna(subset=colNumericas + colCategoricas)

    # =========================
    # 🔵 K-MEANS
    # =========================
    X_num = df_sample[colNumericas]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, verbose=2)
    labels_kmeans = kmeans.fit_predict(X_scaled)

    # =========================
    # 🟢 K-PROTOTYPES
    # =========================
    df_kproto = df_sample[colNumericas + colCategoricas].copy()

    # converter categóricas
    for col in colCategoricas:
        df_kproto[col] = df_kproto[col].astype(str)

    # normalizar numéricas
    df_kproto[colNumericas] = scaler.transform(df_kproto[colNumericas])

    X_kproto = df_kproto.values

    categorical_idx = [
        df_kproto.columns.get_loc(col) for col in colCategoricas
    ]

    kproto = KPrototypes(
        n_clusters=k,
        init='Cao',
        n_init=10,
        max_iter=20,
        gamma=1.0,
        verbose=2
    )

    labels_kproto = kproto.fit_predict(X_kproto, categorical=categorical_idx)

    # =========================
    # 📊 ARI
    # =========================
    ari = adjusted_rand_score(labels_kmeans, labels_kproto)

    print(f"ARI (KMeans vs K-Prototypes): {ari:.4f}")

    # =========================
    # 📊 DataFrame comparativo
    # =========================
    df_result = df_sample.copy()
    df_result['cluster_kmeans'] = labels_kmeans
    df_result['cluster_kproto'] = labels_kproto

    return df_result, ari

# comparar_kmeans_kproto(df, colNumericas, colCategoricas)