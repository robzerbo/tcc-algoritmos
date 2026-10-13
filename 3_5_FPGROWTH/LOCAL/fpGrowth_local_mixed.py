import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from sklearn.preprocessing import QuantileTransformer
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
ARQUIVO = "M_FTM_C_R"

COLUNA_CLUSTER = "CLUSTER"

PASTA_SAIDA = "resultados_fpgrowth"

# Tipo de regra mantida na saída (filtro aplicado DEPOIS de gerar as regras a
# partir da tabela completa de itemsets frequentes, para não quebrar o lookup
# de suporte que o mlxtend usa para calcular confiança e lift):
#   'socio_para_hab' -> antecedente só socioeconômico, consequente só habilidades
#                       (ex.: Renda=10-20SM, Escola=Privada -> CH_H7)
#   'hab_para_socio' -> antecedente só habilidades, consequente só socioeconômico
#   'mistas'         -> qualquer regra cujo itemset total tenha pelo menos um
#                       item socioeconômico E pelo menos uma habilidade,
#                       independente do lado do "→"
#   'todas'          -> sem filtro (inclui socio<->socio e hab<->hab puras)
TIPO_REGRAS = 'todas'

# Tamanho máximo dos itemsets no FP-Growth (None = sem limite).
MAX_LEN = 6

# Melhoria relativa mínima de lift para a poda de dominância (ver
# poda_regras_dominadas). None = poda desativada.
MELHORIA_MINIMA_LIFT = None

COLUNAS_NOTAS_OBJETIVAS = ['NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT']

NOME_COLUNA_DESEMPENHO = 'NOTA'

ROTULOS_DESEMPENHO = ['B', 'M', 'A']

COLUNAS_SOCIO = ['CorRaca', 'Escola', 'LingEstr', 'EscPai', 'EscMae', 'OcupPai', 'OcupMae', 'Renda']

# Colunas de habilidades da prova: 119 (Todas)
COLUNAS_HABILIDADES = [
    'LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9', 'LC_H10',
    'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16', 'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21',
    'LC_H22', 'LC_H23', 'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30',
    'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8', 'CH_H9', 'CH_H10',
    'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15', 'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19',
    'CH_H20', 'CH_H21', 'CH_H22', 'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29', 'CH_H30',
    'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8', 'CN_H9', 'CN_H10',
    'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20',
    'CN_H21', 'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29', 'CN_H30',
    'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10',
    'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20',
    'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29', 'MT_H30',
]

# Habilidades comuns às regras de todos os clusters (retiradas da mineração).
# HABILIDADES_RETIRADAS = ['CH_H10', 'LC_H21', 'CH_H2', 'LC_H20', 'LC_H6', 'CH_H20', 'LC_H18', 'CH_H30']
HABILIDADES_RETIRADAS = []

# Ordem de execução das áreas: CH por último, por ser a mais pesada.
# Cada área é minerada separadamente e salva em um CSV próprio.
ORDEM_AREAS = ['CN', 'MT', 'LC', 'CH']

CLUSTER_ID = '1'
SUPPORT = 0.03
CONFIDENCE = 0.8
LIFT = 1.0


# =========================
# FUNÇÕES
# =========================
def construir_onehot(df_subset, colunas_categoricas, colunas_binarias):
    """
    Monta diretamente a matriz one-hot (booleana) com os dois tipos de item
    juntos, na mesma transação:
      - colunas categóricas (socioeconômicas / NOTA) -> um item por valor,
        no formato "COLUNA=VALOR" (valores ausentes não geram item);
      - colunas binárias (habilidades) -> item "CH_H7" presente só quando o
        valor é '1' (habilidade acertada).
    Equivale ao TransactionEncoder sobre transações mistas, mas vetorizado
    (sem iterrows), o que é muito mais rápido em bases grandes.
    """
    partes = []
    if colunas_categoricas:
        partes.append(pd.get_dummies(
            df_subset[colunas_categoricas],
            prefix=colunas_categoricas, prefix_sep='=', dtype=bool,
        ))
    if colunas_binarias:
        partes.append(df_subset[colunas_binarias].eq('1'))
    return pd.concat(partes, axis=1).reset_index(drop=True)


def eh_item_socio(item):
    # Itens categóricos têm "=" (ex.: Renda=0-2SM); habilidades não (ex.: CH_H7).
    return '=' in item


def tipo_lado(itens):
    n_socio = sum(eh_item_socio(i) for i in itens)
    if n_socio == len(itens):
        return 'SOCIO'
    if n_socio == 0:
        return 'HAB'
    return 'MISTO'


def filtrar_por_tipo(rules, tipo_regras):
    if tipo_regras == 'todas':
        return rules
    if tipo_regras == 'socio_para_hab':
        return rules[(rules['tipo_ant'] == 'SOCIO') & (rules['tipo_cons'] == 'HAB')]
    if tipo_regras == 'hab_para_socio':
        return rules[(rules['tipo_ant'] == 'HAB') & (rules['tipo_cons'] == 'SOCIO')]
    if tipo_regras == 'mistas':
        tem_socio = rules['itemset'].apply(lambda s: any(eh_item_socio(i) for i in s))
        tem_hab = rules['itemset'].apply(lambda s: any(not eh_item_socio(i) for i in s))
        return rules[tem_socio & tem_hab]
    raise ValueError(f"TIPO_REGRAS inválido: {tipo_regras}")


def poda_regras_dominadas(rules, melhoria_minima_relativa):
    """
    Remove regras cujo itemset total (antecedente ∪ consequente) é
    superconjunto próprio do itemset de outra regra do mesmo conjunto,
    quando o lift não melhora o suficiente sobre a melhor generalização.
    A decisão é tomada sobre o conjunto ORIGINAL completo (não sequencial).
    """
    rules = (
        rules.sort_values(['lift', 'confidence'], ascending=[False, False])
        .drop_duplicates(subset='itemset', keep='first')
    )
    n = len(rules)
    if n <= 1:
        return rules

    itemsets = rules['itemset'].tolist()
    lifts = rules['lift'].tolist()
    tamanhos = [len(s) for s in itemsets]
    manter = [True] * n

    for i in range(n):
        melhor_generalizacao = None
        for j in range(n):
            if i == j or tamanhos[j] >= tamanhos[i]:
                continue
            if itemsets[j] < itemsets[i]:
                if melhor_generalizacao is None or lifts[j] > melhor_generalizacao:
                    melhor_generalizacao = lifts[j]
        if melhor_generalizacao is not None:
            melhoria = (lifts[i] - melhor_generalizacao) / melhor_generalizacao
            if melhoria < melhoria_minima_relativa:
                manter[i] = False

    n_removidas = manter.count(False)
    if n_removidas:
        print(f"Regras removidas por dominância (limiar de melhoria de lift = {melhoria_minima_relativa}): {n_removidas}")
    return rules[pd.Series(manter, index=rules.index)]


def rodar_fpgrowth_misto(df_subset, colunas_categoricas, colunas_binarias,
                         support, confidence, lift_min, save_prefix,
                         tipo_regras=TIPO_REGRAS, max_len=MAX_LEN):
    """
    Pipeline (one-hot misto -> filtro de suporte -> FP-Growth -> regras ->
    filtro lift/confiança -> filtro de tipo de regra -> deduplicação por
    itemset -> poda de dominância opcional -> salvar CSV), minerando
    variáveis socioeconômicas (+ NOTA) e habilidades JUNTAS.
    """
    print(f"--- Rodando FP-Growth misto (socio + habilidades) para: {save_prefix} ---")
    print("Registros no cluster:", len(df_subset))

    if len(df_subset) == 0 or (not colunas_categoricas and not colunas_binarias):
        print("Sem registros ou sem colunas válidas, pulando.\n---")
        return

    # ---- One-hot ----
    df_encoded = construir_onehot(df_subset, colunas_categoricas, colunas_binarias)
    print("One-hot concluído:", df_encoded.shape)

    # ---- Filtro de suporte mínimo por item ----
    suportes = df_encoded.mean()
    colunas_validas = suportes[suportes >= support].index
    df_filtrado = df_encoded[colunas_validas]
    n_socio_validos = sum(eh_item_socio(c) for c in colunas_validas)
    print(
        f"Itens: {df_encoded.shape[1]} -> {df_filtrado.shape[1]} após filtro de suporte mínimo ({support}) "
        f"[socio: {n_socio_validos} | habilidades: {df_filtrado.shape[1] - n_socio_validos}]"
    )
    del df_encoded
    gc.collect()

    if df_filtrado.shape[1] == 0:
        print("Nenhum item atingiu o suporte mínimo, pulando.\n---")
        return

    # ---- FP-Growth ----
    frequent_items = fpgrowth(df_filtrado, min_support=support, use_colnames=True, max_len=max_len)
    print("Itemsets encontrados:", len(frequent_items))
    del df_filtrado
    gc.collect()

    if len(frequent_items) == 0:
        print("Nenhum itemset frequente encontrado, pulando.\n---")
        return

    # ---- Regras de associação ----
    rules = association_rules(frequent_items, metric="confidence", min_threshold=confidence)
    print("Regras geradas:", len(rules))
    del frequent_items
    gc.collect()

    rules = rules[(rules['lift'] > lift_min) & (rules['confidence'] > confidence)]
    print(f"Regras filtradas por Lift > {lift_min} e Confiança > {confidence}:", len(rules))
    if len(rules) == 0:
        print("Nenhuma regra restante após o filtro, pulando.\n---")
        return

    rules = rules.copy()
    rules['itemset'] = [frozenset(a) | frozenset(c) for a, c in zip(rules['antecedents'], rules['consequents'])]
    rules['tipo_ant'] = rules['antecedents'].apply(tipo_lado)
    rules['tipo_cons'] = rules['consequents'].apply(tipo_lado)

    # ---- Filtro por tipo de regra (socio x habilidades) ----
    antes = len(rules)
    rules = filtrar_por_tipo(rules, tipo_regras)
    print(f"Regras após filtro de tipo '{tipo_regras}': {len(rules)} (removidas: {antes - len(rules)})")
    if len(rules) == 0:
        print("Nenhuma regra do tipo pedido sobrou, pulando.\n---")
        return

    # ---- Mesmo itemset total, divisões diferentes: fica a de maior lift ----
    # (aplicado depois do filtro de tipo, então a divisão mantida é a melhor
    # entre as que respeitam o tipo pedido)
    antes = len(rules)
    rules = (
        rules.sort_values('lift', ascending=False)
        .drop_duplicates(subset='itemset', keep='first')
    )
    print(f"Regras após remoção de partições duplicadas do mesmo itemset: {len(rules)} (removidas: {antes - len(rules)})")

    # ---- Poda de dominância (opcional) ----
    if MELHORIA_MINIMA_LIFT is not None:
        rules = poda_regras_dominadas(rules, MELHORIA_MINIMA_LIFT)
        print(f"Regras após poda de dominância: {len(rules)}")

    # ---- Formatar e salvar ----
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    caminho = os.path.join(PASTA_SAIDA, f"{save_prefix}.csv")
    rules.sort_values(by='lift', ascending=False)[
        ['antecedents', 'consequents', 'support', 'confidence', 'lift']
    ].to_csv(caminho, index=False, sep=';')
    print("Arquivo salvo:", caminho)
    print("---")

    del rules
    gc.collect()


# =========================
# 1. LEITURA
# =========================
df = pd.read_csv(ARQUIVO + '.csv', encoding='latin1', dtype=str, low_memory=False)
print("Dados carregados:", df.shape)
print("---")

if COLUNA_CLUSTER not in df.columns:
    raise ValueError(
        f"A coluna de cluster '{COLUNA_CLUSTER}' não foi encontrada no CSV. "
        f"Colunas disponíveis: {list(df.columns)}"
    )

# =========================
# 1.1 NOTA (discretização via QuantileTransformer)
# =========================
# Calculado uma única vez, sobre a base inteira, ANTES de separar o cluster
# — a discretização é ajustada sobre a distribuição da população geral,
# não recalculada dentro do cluster.
faltando_notas = [c for c in COLUNAS_NOTAS_OBJETIVAS if c not in df.columns]
if faltando_notas:
    raise ValueError(
        f"Colunas de notas objetivas não encontradas no CSV: {faltando_notas}. "
        f"Ajuste COLUNAS_NOTAS_OBJETIVAS no topo do script. "
        f"Colunas disponíveis: {list(df.columns)}"
    )

notas_objetivas = df[COLUNAS_NOTAS_OBJETIVAS].apply(pd.to_numeric, errors='coerce')
n_invalidas = notas_objetivas.isna().any(axis=1).sum()
if n_invalidas:
    print(f"AVISO: {n_invalidas} registros com nota objetiva ausente/não numérica — ficarão como {NOME_COLUNA_DESEMPENHO} ausente (NaN), verifique a limpeza upstream.")

# Média aritmética simples das 4 notas objetivas (sem redação).
media_geral = notas_objetivas.mean(axis=1)
mascara_valida = media_geral.notna()

qt = QuantileTransformer(output_distribution='uniform', random_state=42)
media_geral_uniforme = qt.fit_transform(
    media_geral[mascara_valida].to_numpy().reshape(-1, 1)
).ravel()

n_faixas = len(ROTULOS_DESEMPENHO)
bordas_faixas = [i / n_faixas for i in range(n_faixas + 1)]
categorias_validas = pd.cut(
    media_geral_uniforme,
    bins=bordas_faixas,
    labels=ROTULOS_DESEMPENHO,
    include_lowest=True,
)

df[NOME_COLUNA_DESEMPENHO] = pd.NA
df.loc[mascara_valida, NOME_COLUNA_DESEMPENHO] = categorias_validas.astype(str)

print(
    df[NOME_COLUNA_DESEMPENHO].value_counts(normalize=True, dropna=False)
    .rename("proporcao")
    .to_string()
)
print("---")

del notas_objetivas, media_geral, media_geral_uniforme, categorias_validas
gc.collect()

# Confere colunas existentes
colunas_socio_existentes = [c for c in COLUNAS_SOCIO if c in df.columns]
faltando_socio = [c for c in COLUNAS_SOCIO if c not in df.columns]
if faltando_socio:
    print("AVISO: colunas socioeconômicas não encontradas no CSV (serão ignoradas):", faltando_socio)
# NOTA entra sempre na mineração, junto com as variáveis socioeconômicas.
colunas_socio_existentes = colunas_socio_existentes + [NOME_COLUNA_DESEMPENHO]
print("Colunas categóricas (socioeconômicas + NOTA):", colunas_socio_existentes)

colunas_habilidades_existentes = [c for c in COLUNAS_HABILIDADES
                                  if c in df.columns and c not in HABILIDADES_RETIRADAS]
faltando_habilidades = [c for c in COLUNAS_HABILIDADES if c not in df.columns]
if faltando_habilidades:
    print("AVISO: colunas de habilidades não encontradas no CSV (serão ignoradas):", faltando_habilidades)
print("Habilidades retiradas:", HABILIDADES_RETIRADAS)
print("---")

# =========================
# 2. FP-GROWTH NO CLUSTER 1 — SOCIOECONÔMICO + NOTA + HABILIDADES, POR ÁREA
# =========================
df_cluster = df[df[COLUNA_CLUSTER] == CLUSTER_ID].reset_index(drop=True)
del df
gc.collect()
print(f"\n=========== CLUSTER {CLUSTER_ID} ({len(df_cluster)} registros) ===========")

for area in ORDEM_AREAS:
    habilidades_area = [c for c in colunas_habilidades_existentes if c.startswith(f"{area}_")]
    print(f"\n########## ÁREA {area} ({len(habilidades_area)} habilidades) ##########")

    df_area = df_cluster[colunas_socio_existentes + habilidades_area]

    rodar_fpgrowth_misto(
        df_area,
        colunas_categoricas=colunas_socio_existentes,
        colunas_binarias=habilidades_area,
        support=SUPPORT,
        confidence=CONFIDENCE,
        lift_min=LIFT,
        save_prefix=f"RA_SOCIO_HAB_{area}_CLUSTER_{CLUSTER_ID}",
    )

    del df_area
    gc.collect()

del df_cluster
gc.collect()
print("\nProcessamento concluído para todas as áreas.")