"""
Algoritmo Genético com PyGAD para Seleção de Features
Base: ENEM | Clustering: K-Means | Fitness: Silhouette Score
"""

import pandas as pd
import numpy as np
import pygad
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler, QuantileTransformer

# ==============================================================
# 1. CARREGAMENTO DA BASE
# ==============================================================

# Substitua pelo caminho da sua base filtrada
df = pd.read_csv("M_F_CR_RD.csv", sep=';', encoding='latin1')

df = df.sample(n=50000, random_state=42)


# ==============================================================
# 2. DEFINIÇÃO DAS COLUNAS
# ==============================================================

# Colunas numéricas contínuas
COLUNAS_NUMERICAS = [
    "NU_NOTA_CN",
    "NU_NOTA_CH",
    "NU_NOTA_LC",
    "NU_NOTA_MT",
    "NU_NOTA_REDACAO",
    # adicione outras colunas numéricas aqui
]

# Colunas categóricas (serão tratadas com One-Hot Encoding)
COLUNAS_CATEGORICAS = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_COR_RACA', 'TP_ESCOLA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006',
    'TP_ST_CONCLUSAO', 'SG_UF_PROVA', 'TP_LINGUA', 'TP_ANO_CONCLUIU', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL',
    'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 
    'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025'
]
# 
# ==============================================================
# 3. PRÉ-PROCESSAMENTO
# ==============================================================

TODAS_COLUNAS = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS
df_proc = df[TODAS_COLUNAS].copy()

# --- 3.1 Remoção de linhas com nulos ---
df_proc = df_proc.dropna()
print(f"Registros após remoção de nulos: {len(df_proc)}")

# --- 3.2 One-Hot Encoding nas categóricas ---
# drop_first=False para manter todas as categorias e rastrear os nomes
df_encoded = pd.get_dummies(
    df_proc,
    columns=COLUNAS_CATEGORICAS,
    drop_first=False,       # Mantenha False para rastrear nomes corretamente
    dtype=float
)

# Guarda os nomes de todas as features após o encoding
ALL_FEATURE_NAMES = df_encoded.columns.tolist()
print(f"Total de features após One-Hot Encoding: {len(ALL_FEATURE_NAMES)}")
print(f"  - Numéricas originais : {len(COLUNAS_NUMERICAS)}")
print(f"  - Geradas pelo OHE    : {len(ALL_FEATURE_NAMES) - len(COLUNAS_NUMERICAS)}")

# --- 3.3 Normalização (StandardScaler apenas nas numéricas) ---
# As colunas OHE já são binárias (0/1), não precisam de escala
scaler = QuantileTransformer(output_distribution='uniform', random_state=42)
df_encoded[COLUNAS_NUMERICAS] = scaler.fit_transform(df_encoded[COLUNAS_NUMERICAS])

X_scaled = df_encoded.values
NUM_FEATURES = X_scaled.shape[1]

# ==============================================================
# 4. PARÂMETROS DO K-MEANS
# ==============================================================

N_CLUSTERS = 3  # Ajuste conforme sua análise (ex: cotistas, não-cotistas, etc.)

ALPHA = 0.05          # 3% de penalidade por atributo normalizado
LIMITE_MINIMO = 5

# ==============================================================
# 5. FUNÇÃO DE FITNESS
# ==============================================================

def fitness_func(ga_instance, solution, solution_idx):
    """
    Cada 'solution' é um vetor binário de tamanho NUM_FEATURES.
    1 = feature selecionada, 0 = feature ignorada.
    O fitness é o Silhouette Score do K-Means com as features selecionadas.
    """
    # Índices das features selecionadas
    selected_indices = np.where(solution > 0.5)[0]

    # Precisa de ao menos 2 features para clustering fazer sentido
    if len(selected_indices) < LIMITE_MINIMO:
        return 0.0

    X_subset = X_scaled[:, selected_indices]

    try:
        kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_subset)

        # Silhouette Score: varia de -1 a 1 (quanto maior, melhor)
        score = silhouette_score(X_subset, labels, sample_size=10000, random_state=42)
        
        # Penalidade relativa — só ativa acima do mínimo aceitável
        # excesso = max(0, len(selected_indices) - LIMITE_MINIMO)
        # penalidade = ALPHA * (excesso / NUM_FEATURES)

        # fitness = score * (1 - penalidade)
        
        # return float(fitness)
        return float(score)
    except Exception:
        return 0.0

# ==============================================================
# 6. CONFIGURAÇÃO DO ALGORITMO GENÉTICO
# ==============================================================

ga_instance = pygad.GA(
    # --- Estrutura da solução ---
    num_genes=NUM_FEATURES,           # Um gene por feature (0 ou 1)
    gene_type=float,
    init_range_low=0,
    init_range_high=1,

    # --- População e gerações ---
    num_generations=100,               # Número de gerações
    sol_per_pop=50,                   # Tamanho da população

    # --- Seleção ---
    num_parents_mating=10,            # Pais selecionados por geração
    parent_selection_type="tournament",  # Seleção por torneio

    # --- Crossover ---
    crossover_type="uniform",         # Crossover uniforme
    crossover_probability=0.8,

    # --- Mutação ---
    mutation_type="random",
    mutation_probability=0.1,         # 10% de chance de mutação por gene
    mutation_by_replacement=True,
    random_mutation_min_val=0,
    random_mutation_max_val=1,

    # --- Fitness ---
    fitness_func=fitness_func,

    # --- Elitismo ---
    keep_elitism=2,                   # Mantém os 2 melhores de cada geração

    # --- Callbacks ---
    on_generation=lambda ga: print(
        f"Geração {ga.generations_completed:>3} | "
        f"Melhor Silhouette: {ga.best_solution()[1]:.4f} | "
        f"Features selecionadas: {int(np.sum(ga.best_solution()[0] > 0.5))}"
    ),
)

# ==============================================================
# 7. EXECUÇÃO
# ==============================================================

print("=" * 60)
print("Iniciando Algoritmo Genético para Seleção de Features")
print(f"Total de features disponíveis: {NUM_FEATURES}")
print(f"Clusters K-Means: {N_CLUSTERS}")
print("=" * 60)

ga_instance.run()

# ==============================================================
# 8. RESULTADOS
# ==============================================================

solution, solution_fitness, solution_idx = ga_instance.best_solution()

selected_indices = np.where(solution > 0.5)[0]
selected_features = [ALL_FEATURE_NAMES[i] for i in selected_indices]

# Separa features selecionadas por tipo para facilitar a interpretação
selected_numericas = [f for f in selected_features if f in COLUNAS_NUMERICAS]
selected_ohe = [f for f in selected_features if f not in COLUNAS_NUMERICAS]

print("\n" + "=" * 60)
print("RESULTADO FINAL")
print("=" * 60)
print(f"Melhor Silhouette Score    : {solution_fitness:.4f}")
print(f"Total de features selecionadas: {len(selected_features)}")
print(f"  - Numéricas : {selected_numericas}")
print(f"  - Categóricas (OHE): {selected_ohe}")

# ==============================================================
# 9. CLUSTERING FINAL COM AS FEATURES SELECIONADAS
# ==============================================================

X_final = X_scaled[:, selected_indices]

kmeans_final = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
labels_final = kmeans_final.fit_predict(X_final)

# Adiciona os clusters ao dataframe processado
df_resultado = df_encoded.copy()
df_resultado["cluster"] = labels_final

print("\nDistribuição dos clusters:")
print(df_resultado["cluster"].value_counts().sort_index())

print("\nMédia das features numéricas por cluster:")
print(df_resultado.groupby("cluster")[selected_numericas].mean().round(2) if selected_numericas else "Nenhuma numérica selecionada.")

# Salva resultado
df_resultado.to_csv("resultado_clusters_enem.csv", index=False)
print("\nResultado salvo em: resultado_clusters_enem.csv")

# ==============================================================
# 10. GRÁFICO DE EVOLUÇÃO DO FITNESS
# ==============================================================

ga_instance.plot_fitness(title="Evolução do Silhouette Score por Geração")