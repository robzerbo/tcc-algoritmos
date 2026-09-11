import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import gc
import os
import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*datetime\.datetime\.utcnow\(\) is deprecated.*",
    category=DeprecationWarning
)
# =========================
# CONFIGURAÇÕES
# =========================
ARQUIVO = "matriz_aluno_habilidade_com_cluster_30_11"

COLUNA_CLUSTER = "CLUSTER"  

PASTA_SAIDA = "resultados_fpgrowth"

# Colunas socioeconômicas: 33 (Todas)
# COLUNAS_SOCIO = [
#     'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA',
#     'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA',
#     'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008',
#     'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016',
#     'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025',
# ]

# Colunas socioeconômicas: CORR >= 0,3 (23)
# COLUNAS_SOCIO = [
#     "Q001", "Q002", "Q003", "Q004", "Q006", "Q007", "Q008",
#     "Q009", "Q010", "Q012", "Q013", "Q014", "Q016", "Q017",
#     "Q018", "Q019", "Q021", "Q022", "Q024", "Q025",
#     "SG_UF_PROVA", "TP_COR_RACA", "TP_ESCOLA"
# ]

# Colunas socioeconômicas: CORR >= 0,4 (18)
# COLUNAS_SOCIO = [
#     "Q001", "Q002", "Q003", "Q004", "Q006", "Q008", "Q009",
#     "Q010", "Q013", "Q014", "Q016", "Q018", "Q019", "Q021",
#     "Q022", "Q024", "SG_UF_PROVA", "TP_ESCOLA"
# ]

# COLUNAS SELECIONADAS VIA CHI-SQUARE
# 10
# COLUNAS_SOCIO = ['TP_ESCOLA', 'TP_LINGUA', 'Q004', 'Q006', 'Q007', 'Q008', 'Q010', 'Q018', 'Q019', 'Q024']
# 15
COLUNAS_SOCIO = ['TP_ESCOLA', 'TP_LINGUA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q006', 'Q007', 'Q008', 'Q010', 'Q013', 'Q016', 'Q018', 'Q019', 'Q024']
# 20
# COLUNAS_SOCIO = ['TP_COR_RACA', 'TP_ESCOLA', 'TP_LINGUA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q006', 'Q007', 'Q008', 'Q010', 'Q013', 'Q016', 'Q017', 'Q018', 'Q019', 'Q021', 'Q022', 'Q023', 'Q024']


# Colunas de habilidades da prova: 119 (Todas)
COLUNAS_HABILIDADES = [
    'LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9', 'LC_H10',
    'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16', 'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20',
    'LC_H21', 'LC_H22', 'LC_H23', 'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30',
    'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8', 'CH_H9', 'CH_H10',
    'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15', 'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20',
    'CH_H21', 'CH_H22', 'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29', 'CH_H30',
    'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8', 'CN_H9', 'CN_H10',
    'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20',
    'CN_H21', 'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29', 'CN_H30',
    'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10',
    'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20',
    'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29', 'MT_H30',
]


def construir_transacoes(df_subset, colunas, modo):
    """
    modo == 'binario'    -> item entra na transação só quando o valor da coluna é '1'
                             (ex.: acerto de uma habilidade da prova).
    modo == 'categorico' -> item entra sempre, na forma "COLUNA=VALOR"
                             (ex.: variáveis socioeconômicas, majoritariamente não binárias).
    """
    transactions = []
    for _, row in df_subset.iterrows():
        itens = []
        for col in colunas:
            valor = row[col]
            if modo == 'binario':
                if valor == '1':
                    itens.append(col)
            else:  # categorico
                itens.append(f"{col}={valor}")
        transactions.append(itens)
    return transactions


def rodar_fpgrowth(df_subset, colunas, modo, support, confidence, lift_min, save_prefix):
    """
    Pipeline completo (transações -> one-hot -> filtro de suporte -> FP-Growth ->
    regras -> filtro -> deduplicação -> salvar CSV) para um subconjunto de colunas
    (socioeconômico OU habilidades) dentro de um único cluster.
    """
    print(f"--- Rodando FP-Growth para: {save_prefix} ---")
    print("Registros no cluster:", len(df_subset))

    if len(df_subset) == 0 or len(colunas) == 0:
        print("Sem registros ou sem colunas válidas, pulando.")
        print("---")
        return

    # ---- Transações ----
    transactions = construir_transacoes(df_subset, colunas, modo)

    todos_itens = set()
    for t in transactions:
        todos_itens.update(t)
    print("Quantidade de itens distintos:", len(todos_itens))

    if len(todos_itens) == 0:
        print("Nenhum item encontrado, pulando.")
        print("---")
        return

    # ---- One-hot encoding ----
    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions, sparse=True)
    df_encoded = pd.DataFrame.sparse.from_spmatrix(te_array, columns=te.columns_)
    df_encoded = df_encoded.astype('bool')
    del transactions, te_array
    gc.collect()
    print("One-hot concluído:", df_encoded.shape)

    # ---- Filtro de suporte mínimo por coluna (reduz custo do FP-Growth) ----
    total_linhas = len(df_encoded)
    suportes = df_encoded.sum() / total_linhas
    colunas_validas = suportes[suportes >= support].index
    df_filtrado = df_encoded[colunas_validas]
    print(f"Colunas: {df_encoded.shape[1]} -> {df_filtrado.shape[1]} após filtro de suporte mínimo ({support})")
    del df_encoded
    gc.collect()

    if df_filtrado.shape[1] == 0:
        print("Nenhuma coluna atingiu o suporte mínimo, pulando.")
        print("---")
        return

    # ---- FP-Growth ----
    frequent_items = fpgrowth(df_filtrado, min_support=support, use_colnames=True)
    print("Itemsets encontrados:", len(frequent_items))
    # print(frequent_items)
    del df_filtrado
    gc.collect()

    if len(frequent_items) == 0:
        print("Nenhum itemset frequente encontrado, pulando.")
        print("---")
        return

    # ---- Regras de associação ----
    rules = association_rules(frequent_items, metric="confidence", min_threshold=confidence)
    print("Regras geradas:", len(rules))

    rules = rules[(rules['lift'] > lift_min) & (rules['confidence'] > confidence)]
    print(f"Regras filtradas por Lift > {lift_min} e Confiança > {confidence}:", len(rules))

    if len(rules) == 0:
        print("Nenhuma regra restante após o filtro, pulando.")
        print("---")
        return

    rules = rules.copy()
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))

    # ---- Deduplicação: mesmo conjunto de itens no antecedente + consequente ----
    def normaliza_regra(row):
        itens = row["antecedents"] + ", " + row["consequents"]
        itens_lista = sorted(i.strip() for i in itens.split(","))
        return tuple(itens_lista)

    rules["regraNormalizada"] = rules.apply(normaliza_regra, axis=1)
    rules = (
        rules.sort_values("lift", ascending=False)
        .drop_duplicates(subset="regraNormalizada", keep="first")
    )
    print("Regras após remoção de duplicadas (mesmo conjunto de itens):", len(rules))

    # ---- Salvar ----
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    caminho = os.path.join(PASTA_SAIDA, f"{save_prefix}_lift.csv")
    rules.sort_values(by='lift', ascending=False)[
        ['antecedents', 'consequents', 'support', 'confidence', 'lift']
    ].to_csv(caminho, index=False, sep=';')
    print("Arquivo salvo:", caminho)
    print("---")

    del rules, frequent_items
    gc.collect()


# =========================
# 1. LEITURA
# =========================
df = pd.read_csv(ARQUIVO + '.csv', encoding='latin1', dtype=str, low_memory=False)
tam_df = len(df)
print("Dados carregados:", df.shape)
print("---")

if COLUNA_CLUSTER not in df.columns:
    raise ValueError(
        f"A coluna de cluster '{COLUNA_CLUSTER}' não foi encontrada no CSV. "
        f"Ajuste a variável COLUNA_CLUSTER no topo do script. "
        f"Colunas disponíveis: {list(df.columns)}"
    )

# Confere se as colunas socioeconômicas/habilidades configuradas realmente existem no CSV
colunas_socio_existentes = [c for c in COLUNAS_SOCIO if c in df.columns]
faltando_socio = [c for c in COLUNAS_SOCIO if c not in df.columns]
if faltando_socio:
    print("AVISO: colunas socioeconômicas não encontradas no CSV (serão ignoradas):", faltando_socio)

colunas_habilidades_existentes = [c for c in COLUNAS_HABILIDADES if c in df.columns]
faltando_habilidades = [c for c in COLUNAS_HABILIDADES if c not in df.columns]
if faltando_habilidades:
    print("AVISO: colunas de habilidades não encontradas no CSV (serão ignoradas):", faltando_habilidades)

clusters = sorted(df[COLUNA_CLUSTER].dropna().unique().tolist())
print("Clusters encontrados:", clusters)
print("---")

# =========================
# 2. RODAR FP-GROWTH POR CLUSTER, SEPARADO EM SOCIOECONÔMICO E HABILIDADES
# =========================
for cluster_id in clusters:
    df_cluster = df[df[COLUNA_CLUSTER] == cluster_id]
    tam = len(df_cluster)
    print(f"\n=========== CLUSTER {cluster_id} ({tam} registros) ===========")

    # ---- Socioeconômico ----
    if cluster_id == '-1': 
        SUPPORT = 0.1
        CONFIDENCE = 0.7
        LIFT = 1.8
    elif cluster_id == '1':
        SUPPORT = 0.1
        CONFIDENCE = 0.7
        LIFT = 1.8
    else:
        SUPPORT = 0.1
        CONFIDENCE = 0.7
        LIFT = 1.8
    
    rodar_fpgrowth(
        df_cluster,
        colunas_socio_existentes,
        modo='categorico',
        support=SUPPORT,
        confidence=CONFIDENCE,
        lift_min=LIFT,
        save_prefix=f"RA_SOCIOEC_CLUSTER_{cluster_id}",
    )

    # if cluster_id == '-1': 
    #     SUPPORT = 0.05
    #     CONFIDENCE = 0.3
    #     LIFT = 1.0
    # elif cluster_id == '0':
    #     SUPPORT = 0.1
    #     CONFIDENCE = 0.7
    #     LIFT = 1.5
    # elif cluster_id == '1':
    #     SUPPORT = 0.15
    #     CONFIDENCE = 0.7
    #     LIFT = 1.5
    # else:
    #     SUPPORT = 0.05
    #     CONFIDENCE = 0.7
    #     LIFT = 1.5

    # # ---- Habilidades da prova ----
    # rodar_fpgrowth(
    #     df_cluster,
    #     colunas_habilidades_existentes,
    #     modo='binario',
    #     support=SUPPORT,
    #     confidence=CONFIDENCE,
    #     lift_min=LIFT,
    #     save_prefix=f"RA_HABILIDADES_CLUSTER_{cluster_id}",
    # )

    del df_cluster
    gc.collect()

del df
gc.collect()
print("\nProcessamento concluído para todos os clusters.")