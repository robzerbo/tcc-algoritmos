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

# ---- Filtragem de redundância (novo) ----
# (1) Restringe o FP-Growth a itemsets fechados antes de gerar regras: um itemset X
#     é fechado quando nenhum superconjunto dele (dentre os itemsets frequentes) tem
#     exatamente o mesmo suporte. Elimina na origem boa parte das cadeias de
#     antecedente/consequente quase idênticos.
POSTPROC_ITEMSETS_FECHADOS = True

# (2) Poda pós-hoc de regras "dominadas": uma regra é removida quando existe outra
#     regra mais geral (antecedente subconjunto, consequente superconjunto) cuja
#     métrica de referência já é quase tão boa quanto a dela. MELHORIA_MINIMA é o
#     ganho mínimo (em fração, ex. 0.02 = 2 pontos percentuais de confiança) que a
#     versão mais específica precisa ter sobre a mais geral pra sobreviver à poda.
POSTPROC_REGRAS_NAO_REDUNDANTES = True
MELHORIA_MINIMA = 0.02
METRICA_MELHORIA = "confidence"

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
COLUNAS_SOCIO = ['TP_ESCOLA', 'TP_LINGUA', 'Q004', 'Q006', 'Q007', 'Q008', 'Q010', 'Q018', 'Q019', 'Q024']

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


# =========================
# FILTROS DE REDUNDÂNCIA
# =========================
def filtrar_itemsets_fechados(frequent_items):
    """
    Mantém apenas itemsets fechados: um itemset X é fechado quando nenhum
    superconjunto Y ⊃ X presente em frequent_items tem o mesmo suporte (dentro de
    uma tolerância numérica). Um itemset não-fechado é redundante -- adicionar
    aqueles itens extras não mudou o suporte, então ele não carrega informação
    além do superconjunto que já está na lista.
    """
    if len(frequent_items) == 0:
        return frequent_items

    itemsets = frequent_items['itemsets'].tolist()
    supports = frequent_items['support'].tolist()
    n = len(itemsets)

    por_tamanho = {}
    for i, iset in enumerate(itemsets):
        por_tamanho.setdefault(len(iset), []).append(i)
    tamanhos_ordenados = sorted(por_tamanho.keys())

    eh_fechado = [True] * n
    tol = 1e-9
    for i in range(n):
        Xi = itemsets[i]
        si = supports[i]
        len_i = len(Xi)
        for tam in tamanhos_ordenados:
            if tam <= len_i:
                continue
            for j in por_tamanho[tam]:
                if Xi < itemsets[j]:  # subconjunto estrito
                    if abs(supports[j] - si) < tol:
                        eh_fechado[i] = False
                        break
            if not eh_fechado[i]:
                break

    resultado = frequent_items[pd.Series(eh_fechado, index=frequent_items.index)].reset_index(drop=True)
    return resultado


def podar_regras_redundantes(rules, min_improvement=0.02, metric="confidence"):
    """
    Remove regras "dominadas": uma regra r2 é redundante se existe uma regra r1
    mais geral (antecedente de r1 ⊆ antecedente de r2 E consequente de r1 ⊇
    consequente de r2) cuja métrica de referência já é quase tão boa quanto a de
    r2 -- ou seja, r2 não acrescenta informação suficiente além do que a regra
    mais geral já demonstra.

    Critério: mantém r2 apenas se, para toda regra mais geral r1 encontrada no
    conjunto, metrica(r2) > metrica(r1) + min_improvement. Regras sem nenhuma
    regra mais geral no conjunto são sempre mantidas (elas já são a regra mais
    geral da sua própria "família").

    Implementado com bitmasks (cada item distinto vira um bit) para as checagens
    de subconjunto/superconjunto ficarem O(1) por par em vez de comparar
    frozensets repetidamente. Ainda assim é O(n²) no número de regras -- se ficar
    lento demais em algum cluster/domínio, aperte support/confidence/lift antes
    de chamar esta função pra reduzir n primeiro.
    """
    if len(rules) == 0:
        return rules

    rules = rules.reset_index(drop=True)

    universo = set()
    for s in rules['antecedents']:
        universo.update(s)
    for s in rules['consequents']:
        universo.update(s)
    item_para_bit = {item: (1 << i) for i, item in enumerate(sorted(universo))}

    def para_bitmask(itens):
        m = 0
        for it in itens:
            m |= item_para_bit[it]
        return m

    ant_bits = rules['antecedents'].apply(para_bitmask).to_numpy()
    con_bits = rules['consequents'].apply(para_bitmask).to_numpy()
    metricas = rules[metric].to_numpy()
    ant_pop = [bin(b).count("1") for b in ant_bits]
    con_pop = [bin(b).count("1") for b in con_bits]
    n = len(rules)

    # Agrupa índices por (tamanho do antecedente, tamanho do consequente): uma
    # regra só pode ser "mais geral" que outra se tiver antecedente menor-ou-igual
    # e consequente maior-ou-igual, então dá pra pular buckets incompatíveis.
    por_tamanho = {}
    for j in range(n):
        por_tamanho.setdefault((ant_pop[j], con_pop[j]), []).append(j)
    tamanhos_disponiveis = sorted(por_tamanho.keys())

    manter = [True] * n
    for i in range(n):
        ai, ci, mi = ant_bits[i], con_bits[i], metricas[i]
        api, cpi = ant_pop[i], con_pop[i]
        for (ta, tc) in tamanhos_disponiveis:
            if ta > api or tc < cpi:
                continue
            for j in por_tamanho[(ta, tc)]:
                if j == i:
                    continue
                aj, cj, mj = ant_bits[j], con_bits[j], metricas[j]
                if (aj & ai) == aj and (cj & ci) == ci:
                    if mi <= mj + min_improvement:
                        manter[i] = False
                        break
            if not manter[i]:
                break

    return rules[pd.Series(manter, index=rules.index)].reset_index(drop=True)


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


def rodar_fpgrowth(df_subset, colunas, modo, support, confidence, lift_min, save_prefix,
                    usar_itemsets_fechados=POSTPROC_ITEMSETS_FECHADOS,
                    usar_poda_nao_redundante=POSTPROC_REGRAS_NAO_REDUNDANTES,
                    melhoria_minima=MELHORIA_MINIMA,
                    metrica_melhoria=METRICA_MELHORIA):
    """
    Pipeline completo (transações -> one-hot -> filtro de suporte -> FP-Growth ->
    itemsets fechados -> regras -> filtro por lift/confiança -> poda de redundância
    -> deduplicação -> salvar CSV) para um subconjunto de colunas (socioeconômico OU
    habilidades) dentro de um único cluster.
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
    del df_filtrado
    gc.collect()
    if len(frequent_items) == 0:
        print("Nenhum itemset frequente encontrado, pulando.")
        print("---")
        return
    # ---- Itemsets fechados (calculado à parte -- NÃO filtra frequent_items aqui) ----
    # mlxtend.association_rules precisa da tabela COMPLETA de itemsets frequentes pra
    # conseguir procurar o suporte de qualquer subconjunto (antecedente/consequente) ao
    # gerar as regras. Se a gente remove os não-fechados antes, o lookup interno dele
    # quebra com KeyError assim que algum antecedente/consequente cai fora da tabela.
    # Por isso: calculamos o conjunto de itemsets fechados aqui, mas só aplicamos o
    # filtro DEPOIS que as regras já foram geradas (abaixo).
    itemsets_fechados = None
    if usar_itemsets_fechados:
        fechados_df = filtrar_itemsets_fechados(frequent_items)
        itemsets_fechados = set(fechados_df['itemsets'])
        print(f"Itemsets fechados: {len(frequent_items)} -> {len(itemsets_fechados)}")
    # ---- Regras de associação (a partir da tabela completa de itemsets) ----
    rules = association_rules(frequent_items, metric="confidence", min_threshold=confidence)
    print("Regras geradas:", len(rules))
    if usar_itemsets_fechados and itemsets_fechados is not None:
        antes = len(rules)
        combinados = rules.apply(lambda r: r['antecedents'] | r['consequents'], axis=1)
        rules = rules[combinados.apply(lambda s: s in itemsets_fechados)]
        print(f"Regras geradas a partir de itemsets fechados: {antes} -> {len(rules)}")
        if len(rules) == 0:
            print("Nenhuma regra restante após restringir a itemsets fechados, pulando.")
            print("---")
            return
    rules = rules[(rules['lift'] > lift_min) & (rules['confidence'] > confidence)]
    print(f"Regras filtradas por Lift > {lift_min} e Confiança > {confidence}:", len(rules))
    if len(rules) == 0:
        print("Nenhuma regra restante após o filtro, pulando.")
        print("---")
        return
    rules = rules.copy()

    # ---- Poda de regras redundantes (dominância + melhoria mínima) ----
    if usar_poda_nao_redundante:
        antes = len(rules)
        rules = podar_regras_redundantes(rules, min_improvement=melhoria_minima, metric=metrica_melhoria)
        print(f"Regras após poda de redundância (não-dominadas): {antes} -> {len(rules)}")
        if len(rules) == 0:
            print("Nenhuma regra restante após a poda, pulando.")
            print("---")
            return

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
        SUPPORT = 0.05
        CONFIDENCE = 0.7
        LIFT = 1.8
    elif cluster_id == '1':
        SUPPORT = 0.05
        CONFIDENCE = 0.7
        LIFT = 1.8
    else:
        SUPPORT = 0.05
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