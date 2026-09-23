import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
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
ARQUIVO = "M_FTM_C"

COLUNA_CLUSTER = "CLUSTER"

PASTA_SAIDA = "resultados_fpgrowth"

# Melhoria relativa mínima de lift que uma regra precisa ter sobre a sua
# melhor generalização disponível (outra regra cujo itemset total é
# subconjunto próprio do dela) para não ser considerada redundante.
# Ex.: 0.02 = a regra mais específica precisa ter lift pelo menos 2% maior
# do que a melhor generalização; caso contrário ela é removida e a
# generalização (mais simples) é quem permanece.
#
# Usamos sempre LIFT como métrica de comparação nesse filtro, nunca
# confiança: quando o antecedente é fixo e o consequente cresce, a
# confiança cai por construção matemática (suporte é anti-monótono), então
# comparar confiança nesse eixo não carrega informação nenhuma sobre se a
# regra mais específica vale a pena. O lift, por normalizar pela
# probabilidade marginal do consequente, é comparável nos três casos de
# regra aninhada (mesmo consequente, mesmo antecedente, ou caso misto em
# que um item muda de lado entre antecedente/consequente).
# MELHORIA_MINIMA_LIFT = 0.05

# Colunas das notas objetivas usadas para construir a variável de desempenho
# NOTA: a média aritmética simples das 4 notas objetivas (sem redação),
# discretizada via QuantileTransformer, calculada sobre a população inteira,
# antes de qualquer separação por cluster — mesma lógica da etapa de
# seleção de atributos socioeconômicos por qui-quadrado: primeiro
# selecionamos as variáveis socioeconômicas mais ligadas a esse desempenho,
# agora perguntamos qual perfil dentro de cada cluster realmente concentra
# cada faixa de desempenho.
# AJUSTAR os nomes abaixo se forem diferentes em M_FTM_C.
COLUNAS_NOTAS_OBJETIVAS = ['NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT']

NOME_COLUNA_DESEMPENHO = 'NOTA'

# Rótulos das faixas de desempenho (frequência ~1/n cada, onde n é a
# quantidade de rótulos abaixo), na ordem correspondente às faixas de menor
# para maior valor da variável transformada.
#
# Alterado de 3 para 5 faixas (MB/B/M/A/MA) a pedido, para observar
# empiricamente o efeito da granularidade maior sobre a mineração local:
# com 5 faixas, cada uma parte de ~20% da população geral (contra ~33% com
# 3), o que tende a reduzir o suporte de cada faixa dentro de cada
# combinação de atributos socioeconômicos por cluster — o objetivo aqui é
# justamente medir o tamanho desse efeito nas regras geradas, não assumir
# de antemão se compensa ou não.
ROTULOS_DESEMPENHO = ['B', 'M', 'A']

# Colunas socioeconômicas: 33 (Todas)
# COLUNAS_SOCIO = [
#     'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA',
#     'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA',
#     'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008',
#     'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016',
#     'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025',
# ]

# chi2 corrigido >= 0,3
# COLUNAS_SOCIO = ['TP_ESCOLA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q006', 'Q008', 'Q024']

# chi2 corrigido >= 0,2
COLUNAS_SOCIO = ['TP_COR_RACA', 'TP_ESCOLA', 'TP_LINGUA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q006', 'Q008', 'Q009', 'Q010', 'Q013', 'Q016', 'Q018', 'Q019', 'Q024']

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
                             (ex.: variáveis socioeconômicas e NOTA,
                             majoritariamente não binárias, ou que precisam
                             aparecer explicitamente em todos os seus valores).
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


def poda_regras_dominadas(rules, melhoria_minima_relativa):
    """
    Remove regras cujo itemset total (antecedente ∪ consequente) é
    superconjunto próprio do itemset de outra regra presente no mesmo
    conjunto, quando o lift não melhora o suficiente sobre a melhor
    generalização disponível.

    Esse único teste (baseado em subconjunto de itemset, sem se importar
    de que lado do "→" cada item está) cobre de forma unificada os três
    tipos de redundância entre regras aninhadas:
      1) mesmo consequente, antecedente cresce;
      2) mesmo antecedente, consequente cresce;
      3) caso misto: nem antecedente nem consequente batem exatamente,
         mas o itemset total de uma regra é subconjunto do da outra
         (por exemplo um item que migra de lado entre as duas regras).

    A comparação é sempre feita em cima do LIFT (nunca confiança), pelos
    motivos explicados no comentário de MELHORIA_MINIMA_LIFT acima.

    Regras sem nenhuma generalização presente no conjunto (itemset
    "mínimo" dentro do conjunto de regras) são sempre mantidas — não há
    nada para comparar.

    Importante: a decisão de manter/remover cada regra é calculada em
    cima do conjunto ORIGINAL completo (antes de remover qualquer coisa),
    não de forma sequencial — assim o resultado não depende da ordem de
    remoção, e cada regra é avaliada de forma independente contra a
    melhor generalização que ela tinha disponível.
    """

    n = len(rules)
    if n <= 1:
        return rules

    rules = (
        rules.sort_values(['lift', 'confidence'], ascending=[False, False])
        .drop_duplicates(subset='itemset', keep='first')
    )

    itemsets = rules['itemset'].tolist()
    lifts = rules['lift'].tolist()
    tamanhos = [len(s) for s in itemsets]

    manter = [True] * n

    for i in range(n):
        itemset_i = itemsets[i]
        tam_i = tamanhos[i]
        melhor_generalizacao = None

        for j in range(n):
            if i == j:
                continue
            # uma generalização precisa ter itemset estritamente menor
            # (checagem barata antes do teste de subconjunto, mais caro)
            if tamanhos[j] >= tam_i:
                continue
            if itemsets[j] < itemset_i:  # subconjunto próprio
                if melhor_generalizacao is None or lifts[j] > melhor_generalizacao:
                    melhor_generalizacao = lifts[j]

        if melhor_generalizacao is not None:
            melhoria = (lifts[i] - melhor_generalizacao) / melhor_generalizacao
            if melhoria < melhoria_minima_relativa:
                manter[i] = False

    n_removidas = manter.count(False)
    if n_removidas:
        print(f"Regras removidas por dominância de uma generalização (limiar de melhoria de lift = {melhoria_minima_relativa}): {n_removidas}")

    return rules[pd.Series(manter, index=rules.index)]

def rodar_fpgrowth(df_subset, colunas, modo, support, confidence, lift_min, save_prefix, exigir_item_de_coluna=None):
    """
    Pipeline completo (transações -> one-hot -> filtro de suporte -> FP-Growth ->
    regras -> filtro -> filtro de coluna-alvo (opcional) -> deduplicação ->
    poda de dominância -> salvar CSV) para um subconjunto de colunas
    (socioeconômico OU habilidades) dentro de um único cluster.

    exigir_item_de_coluna: se definido (ex.: 'NOTA'), mantém só as regras
    finais em que algum item dessa coluna aparece em QUALQUER posição da
    regra — antecedente ou consequente — sozinho ou combinado com outros
    itens (ex.: mantém tanto 'NOTA=B -> Q006=0' quanto 'Q006=0 -> NOTA=B,
    Q018=A' quanto 'Q006=0, NOTA=B -> Q018=A'). O filtro é aplicado DEPOIS
    de gerar as regras a partir da tabela completa de itemsets frequentes
    (nunca antes, pois restringir os itemsets frequentes de entrada quebra
    o lookup interno de suporte que o mlxtend usa para calcular confiança e
    lift de qualquer divisão antecedente/consequente).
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

    del frequent_items
    gc.collect()

    rules = rules[(rules['lift'] > lift_min) & (rules['confidence'] > confidence)]
    print(f"Regras filtradas por Lift > {lift_min} e Confiança > {confidence}:", len(rules))

    if len(rules) == 0:
        print("Nenhuma regra restante após o filtro, pulando.")
        print("---")
        return

    rules = rules.copy()

    # Itemset total (antecedente ∪ consequente) como frozenset. Mantemos
    # antecedents/consequents como frozenset até o fim do processamento —
    # só viram string formatada na hora de salvar o CSV, no final.
    rules['itemset'] = rules.apply(
        lambda r: frozenset(r['antecedents']) | frozenset(r['consequents']), axis=1
    )

    # ---- Filtro opcional: manter só regras que envolvem a coluna-alvo ----
    # Aplicado sobre o itemset total (antecedente ∪ consequente), então
    # cobre as três formas possíveis: a coluna sozinha no antecedente,
    # sozinha no consequente, ou combinada com outros itens em qualquer um
    # dos dois lados. O que sobra descarta só as regras puramente entre as
    # demais variáveis (ex. socioeconômico <-> socioeconômico), que não
    # dizem respeito à variável de interesse.
    if exigir_item_de_coluna is not None:
        prefixo_coluna = f"{exigir_item_de_coluna}="
        antes_filtro_coluna = len(rules)
        rules = rules[rules['itemset'].apply(
            lambda itemset: any(item.startswith(prefixo_coluna) for item in itemset)
        )]
        print(
            f"Regras filtradas para conter algum item de '{exigir_item_de_coluna}' "
            f"(antecedente ou consequente, sozinho ou combinado): {len(rules)} "
            f"(removidas: {antes_filtro_coluna - len(rules)})"
        )
        if len(rules) == 0:
            print(f"Nenhuma regra envolvendo '{exigir_item_de_coluna}' sobrou, pulando.")
            print("---")
            return

    # ---- Filtro 1: mesmo itemset total, divisões diferentes entre antecedente/consequente ----
    # Duas regras vindas do mesmo itemset (A∪C idêntico) têm o mesmo suporte
    # de A∪C por definição — o que muda é só a divisão antecedente/consequente,
    # que afeta confiança e lift. Ficamos só com a divisão de maior lift.
    antes = len(rules)
    rules = (
        rules.sort_values('lift', ascending=False)
        .drop_duplicates(subset='itemset', keep='first')
    )
    print(f"Regras após remoção de partições duplicadas do mesmo itemset: {len(rules)} (removidas: {antes - len(rules)})")

    # ---- Formatar para exportação ----
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))
    rules = rules.drop(columns=['itemset'])

    # ---- Salvar ----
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
tam_df = len(df)
print("Dados carregados:", df.shape)
print("---")

if COLUNA_CLUSTER not in df.columns:
    raise ValueError(
        f"A coluna de cluster '{COLUNA_CLUSTER}' não foi encontrada no CSV. "
        f"Ajuste a variável COLUNA_CLUSTER no topo do script. "
        f"Colunas disponíveis: {list(df.columns)}"
    )

# =========================
# 1.1 NOTA (discretização em 5 faixas via QuantileTransformer)
# =========================
# Calculado uma única vez, sobre a base inteira (todos os clusters + ruído),
# ANTES de qualquer separação por cluster — a discretização é ajustada sobre
# a distribuição da população geral, não recalculada dentro de cada cluster.
# Se fosse recalculada por cluster, todo cluster teria por construção
# aproximadamente a mesma proporção em cada faixa (~1/5 cada), o que
# esconderia justamente a pergunta que essa variável existe para responder:
# dado que a clusterização não é uma partição limpa por nota, qual perfil
# dentro de cada cluster de fato concentra cada faixa de desempenho.
faltando_notas = [c for c in COLUNAS_NOTAS_OBJETIVAS if c not in df.columns]
if faltando_notas:
    raise ValueError(
        f"Colunas de notas objetivas não encontradas no CSV: {faltando_notas}. "
        f"Ajuste COLUNAS_NOTAS_OBJETIVAS no topo do script. "
        f"Colunas disponíveis: {list(df.columns)}"
    )

notas_objetivas = df[COLUNAS_NOTAS_OBJETIVAS].apply(pd.to_numeric, errors='coerce')
# Se as notas estiverem com vírgula decimal em vez de ponto, ajuste antes do
# to_numeric, ex.: df[COLUNAS_NOTAS_OBJETIVAS].apply(lambda s: s.str.replace(',', '.')).apply(pd.to_numeric)
n_invalidas = notas_objetivas.isna().any(axis=1).sum()
if n_invalidas:
    print(f"AVISO: {n_invalidas} registros com nota objetiva ausente/não numérica — ficarão como {NOME_COLUNA_DESEMPENHO} ausente (NaN), verifique a limpeza upstream.")

# Média aritmética simples das 4 notas objetivas (sem redação).
media_geral = notas_objetivas.mean(axis=1)
mascara_valida = media_geral.notna()

# QuantileTransformer (Scikit-learn, PEDREGOSA et al., 2011) transforma os
# valores do atributo de forma que cada quantil resultante contenha uma
# proporção equivalente de registros, mapeando a variável para uma
# distribuição uniforme em [0, 1] e reduzindo o impacto de valores extremos
# na definição dos intervalos. A preferência por esse método se deu por já
# ter sido usado em estudos anteriores com bons resultados, sobretudo por
# reduzir a influência de outliers no agrupamento, conforme demonstrado em
# Silva, Morino e Sato (2014), Silva et al. (2020), Silva (2021), Macêdo et
# al. (2024) e Alves e Cortes (2026). n_quantiles foi mantido no valor
# padrão da biblioteca — esse parâmetro controla só a resolução interna da
# transformação (quantos pontos são usados para estimar a função de
# distribuição acumulada), e é independente do número de FAIXAS finais em
# que a variável já transformada é discretizada logo a seguir (ver
# ROTULOS_DESEMPENHO no topo do script).
qt = QuantileTransformer(output_distribution='uniform', random_state=42)
media_geral_uniforme = qt.fit_transform(
    media_geral[mascara_valida].to_numpy().reshape(-1, 1)
).ravel()

# N faixas de largura igual sobre a distribuição uniforme resultante do
# QuantileTransformer (N = len(ROTULOS_DESEMPENHO)) equivalem a N faixas de
# frequência aproximadamente igual sobre a nota média original.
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

# Confere se as colunas socioeconômicas/habilidades configuradas realmente existem no CSV
colunas_socio_existentes = [c for c in COLUNAS_SOCIO if c in df.columns]
faltando_socio = [c for c in COLUNAS_SOCIO if c not in df.columns]
if faltando_socio:
    print("AVISO: colunas socioeconômicas não encontradas no CSV (serão ignoradas):", faltando_socio)

# NOTA entra sempre na mineração socioeconômica local por cluster, além das
# variáveis selecionadas por qui-quadrado — é o alvo (agora em cinco
# faixas) cujo perfil socioeconômico dentro de cada cluster queremos
# caracterizar, incluindo os perfis intermediários e não só os extremos de
# desempenho baixo/alto.
colunas_socio_existentes = colunas_socio_existentes + [NOME_COLUNA_DESEMPENHO]
print("Colunas para mineração socioeconômica local (com alvo de desempenho):", colunas_socio_existentes)

colunas_habilidades_existentes = [c for c in COLUNAS_HABILIDADES if c in df.columns]
faltando_habilidades = [c for c in COLUNAS_HABILIDADES if c not in df.columns]
if faltando_habilidades:
    print("AVISO: colunas de habilidades não encontradas no CSV (serão ignoradas):", faltando_habilidades)

clusters = sorted(df[COLUNA_CLUSTER].dropna().unique().tolist())
clusters = [c for c in clusters if c != '-1']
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
    # if cluster_id == '-1':
    #     SUPPORT = 0.1
    #     CONFIDENCE = 0.7
    #     LIFT = 1.0
    # elif cluster_id == '1':
    # if cluster_id == '0' or cluster_id == '2':
    #     SUPPORT = 0.05
    #     CONFIDENCE = 0.7
    #     LIFT = 1.5
    # elif cluster_id == '1':
    #     SUPPORT = 0.03
    #     CONFIDENCE = 0.7
    #     LIFT = 1.5
    # else:
    #     SUPPORT = 0.1
    #     CONFIDENCE = 0.7
    #     LIFT = 1.5

    # rodar_fpgrowth(
    #     df_cluster,
    #     colunas_socio_existentes,
    #     modo='categorico',
    #     support=SUPPORT,
    #     confidence=CONFIDENCE,
    #     lift_min=LIFT,
    #     save_prefix=f"RA_SOCIOEC_CLUSTER_{cluster_id}",
    #     # exigir_item_de_coluna=NOME_COLUNA_DESEMPENHO,
    # )

    # if cluster_id == '-1':
    #     SUPPORT = 0.05
    #     CONFIDENCE = 0.3
    #     LIFT = 1.0
    # elif cluster_id == '0':
    if cluster_id == '0' or cluster_id == '2':
        SUPPORT = 0.05
        CONFIDENCE = 0.7
        LIFT = 1.0
    elif cluster_id == '1':
        SUPPORT = 0.15 # ver se n vai crachar a ram do pc (descer aos poucos)
        CONFIDENCE = 0.8
        LIFT = 1.0
    else:
        SUPPORT = 0.05
        CONFIDENCE = 0.7
        LIFT = 1.0

    # ---- Habilidades da prova ----
    rodar_fpgrowth(
        df_cluster,
        colunas_habilidades_existentes,
        modo='binario',
        support=SUPPORT,
        confidence=CONFIDENCE,
        lift_min=LIFT,
        save_prefix=f"RA_HABILIDADES_CLUSTER_{cluster_id}",
    )

    del df_cluster
    gc.collect()

del df
gc.collect()
print("\nProcessamento concluído para todos os clusters.")