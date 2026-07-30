import ast
import re

import numpy as np
import pandas as pd

PATH_BASE_ENEM = "matriz_aluno_habilidade_conjuntivo.csv"
PATH_REGRAS = "resultado_hdbscan.csv"

COL_ID = "NU_INSCRICAO"

# Padrão regex para detectar automaticamente as colunas de habilidade/descritor
# na base do ENEM (ex.: LC_H1, CH_H2, MT_H15, CN_H8...). Ajuste se seu padrão
# de nomenclatura for diferente.
PADRAO_DESCRITOR = re.compile(r"^(LC|CH|MT|CN)_H\d+$")

COL_ANTECEDENTE = "antecedents"
COL_CONSEQUENTE = "consequents"
COL_CONFIDENCE = "confidence"
COL_CLUSTER_REGRA = "cluster"

SOMENTE_ANTECEDENTE = True   # usar só o antecedente para definir "perfil do cluster"
TOP_N_DESCRITORES = None     # None = todos os descritores que aparecem nas regras do cluster; ou defina um inteiro (ex.: 10, 20)
MIN_FREQ_DESCRITORES = None  # alternativa a TOP_N_DESCRITORES (contagem mínima)

PATH_SAIDA_BASE = "base_enem_com_cluster.csv"
PATH_SAIDA_RANKING = "ranking_descritores_por_cluster.csv"

# ============================================================
# Parsing robusto da coluna antecedents/consequents do CSV de regras
# ============================================================
def parse_conjunto_descritores(valor):
    """
    Converte a representação em texto de antecedente/consequente (como salva
    em CSV) para um set() de strings. Suporta os formatos mais comuns:
      - "frozenset({'CH_H2', 'MT_H15'})"
      - "{'CH_H2', 'MT_H15'}"
      - "['CH_H2', 'MT_H15']"
      - "CH_H2,MT_H15"  ou  "CH_H2;MT_H15"
    """
    if isinstance(valor, (set, frozenset, list, tuple)):
        return set(valor)

    texto = str(valor).strip()

    # remove wrapper "frozenset(...)" se presente
    m = re.match(r"^frozenset\((.*)\)$", texto)
    if m:
        texto = m.group(1)

    # tenta interpretar como literal Python (set/list/tuple)
    try:
        obj = ast.literal_eval(texto)
        if isinstance(obj, (set, frozenset, list, tuple)):
            return set(obj)
        return {str(obj)}
    except (ValueError, SyntaxError):
        pass

    # fallback: separado por vírgula ou ponto-e-vírgula
    separador = ";" if ";" in texto else ","
    itens = [x.strip().strip("'\"") for x in texto.split(separador)]
    return {x for x in itens if x}


def carregar_regras(path_regras):
    df = pd.read_csv(path_regras)
    df[COL_ANTECEDENTE] = df[COL_ANTECEDENTE].apply(parse_conjunto_descritores)
    df[COL_CONSEQUENTE] = df[COL_CONSEQUENTE].apply(parse_conjunto_descritores)
    return df


# ============================================================
# Detecção das colunas de descritor na base do ENEM
# ============================================================
def detectar_colunas_descritor(df, col_id, padrao=PADRAO_DESCRITOR):
    colunas = [c for c in df.columns if padrao.match(c)]
    if not colunas:
        raise ValueError(
            "Nenhuma coluna de descritor foi detectada com o padrão regex "
            f"'{padrao.pattern}'. Ajuste PADRAO_DESCRITOR em CONFIG ou passe "
            "a lista de colunas manualmente."
        )
    return colunas


# ============================================================
# ETAPA A: descritores dominantes por cluster (com contagem de frequência)
# ============================================================
def calcular_descritores_dominantes(rules_df, col_cluster=COL_CLUSTER_REGRA,
                                     only_antecedent=SOMENTE_ANTECEDENTE,
                                     top_n=TOP_N_DESCRITORES,
                                     min_freq=MIN_FREQ_DESCRITORES):
    """
    Retorna:
      dominantes: dict {cluster_id: set(descritores)}
      ranking: DataFrame long-format [cluster, descritor, frequencia],
               ordenado por frequência decrescente dentro de cada cluster
               -> usado para responder "quais descritores mais importantes
               de cada cluster".
    """
    df = rules_df[rules_df[col_cluster] != -1].copy()

    dominantes = {}
    linhas_ranking = []

    for cluster_id, grupo in df.groupby(col_cluster):
        descritores = []
        for _, row in grupo.iterrows():
            descritores.extend(row[COL_ANTECEDENTE])
            if not only_antecedent:
                descritores.extend(row[COL_CONSEQUENTE])

        freq = pd.Series(descritores).value_counts()

        if top_n is not None:
            conjunto = set(freq.head(top_n).index)
        elif min_freq is not None:
            conjunto = set(freq[freq >= min_freq].index)
        else:
            conjunto = set(freq.index)

        dominantes[cluster_id] = conjunto

        for descritor, contagem in freq.items():
            linhas_ranking.append({
                "cluster": cluster_id,
                "descritor": descritor,
                "frequencia": contagem,
                "selecionado_como_dominante": descritor in conjunto,
            })

    ranking = pd.DataFrame(linhas_ranking).sort_values(
        ["cluster", "frequencia"], ascending=[True, False]
    ).reset_index(drop=True)

    return dominantes, ranking


# ============================================================
# ETAPA B: atribuição de alunos a clusters via Jaccard (vetorizado)
# ============================================================
def atribuir_alunos_a_clusters(base_df, dominantes, col_id=COL_ID, colunas_descritor=None):
    if colunas_descritor is None:
        colunas_descritor = detectar_colunas_descritor(base_df, col_id)

    cluster_ids = list(dominantes.keys())
    n_clusters = len(cluster_ids)
    n_descritores = len(colunas_descritor)

    A = base_df[colunas_descritor].to_numpy(dtype=np.int8)

    col_index = {c: i for i, c in enumerate(colunas_descritor)}
    B = np.zeros((n_clusters, n_descritores), dtype=np.int8)
    descritores_ignorados = set()
    for i, c in enumerate(cluster_ids):
        for desc in dominantes[c]:
            if desc in col_index:
                B[i, col_index[desc]] = 1
            else:
                descritores_ignorados.add(desc)

    if descritores_ignorados:
        print(
            f"[aviso] {len(descritores_ignorados)} descritor(es) presentes nas "
            "regras não foram encontrados na base do ENEM e foram ignorados no "
            f"cálculo do Jaccard: {sorted(descritores_ignorados)[:10]}"
            + (" ..." if len(descritores_ignorados) > 10 else "")
        )

    tam_A = A.sum(axis=1, keepdims=True)
    tam_B = B.sum(axis=1, keepdims=True).T

    intersecao = A @ B.T
    uniao = tam_A + tam_B - intersecao
    uniao_segura = np.where(uniao == 0, 1, uniao)
    jaccard = np.where(uniao == 0, 0.0, intersecao / uniao_segura)

    melhor_idx = jaccard.argmax(axis=1)
    melhor_jaccard = jaccard.max(axis=1)
    cluster_atribuido = np.array(cluster_ids)[melhor_idx]

    sem_habilidade = (tam_A.flatten() == 0)
    sem_overlap = (melhor_jaccard == 0)
    cluster_atribuido = np.where(sem_habilidade | sem_overlap, -1, cluster_atribuido)

    return pd.DataFrame({
        col_id: base_df[col_id].values,
        "cluster": cluster_atribuido,
        "jaccard_max": melhor_jaccard,
    })


# ============================================================
# MAIN
# ============================================================
def main():
    print(f"Lendo base do ENEM: {PATH_BASE_ENEM}")
    base = pd.read_csv(PATH_BASE_ENEM)

    print(f"Lendo base de regras clusterizadas: {PATH_REGRAS}")
    regras = carregar_regras(PATH_REGRAS)

    colunas_descritor = detectar_colunas_descritor(base, COL_ID)
    print(f"{len(colunas_descritor)} colunas de descritor detectadas na base do ENEM.")

    print("Calculando descritores dominantes por cluster...")
    dominantes, ranking = calcular_descritores_dominantes(regras)

    for cluster_id, descritores in dominantes.items():
        print(f"  Cluster {cluster_id}: {len(descritores)} descritores dominantes")

    print("Atribuindo alunos aos clusters via Jaccard...")
    atribuicao = atribuir_alunos_a_clusters(base, dominantes, colunas_descritor=colunas_descritor)

    base_final = base.merge(atribuicao, on=COL_ID, how="left")

    print("\nDistribuição de alunos por cluster:")
    print(base_final["cluster"].value_counts().sort_index())

    base_final.to_csv(PATH_SAIDA_BASE, sep=';', encoding='latin1', index=False)
    ranking.to_csv(PATH_SAIDA_RANKING, sep=';', encoding='latin1', index=False)

    print(f"\nBase salva em: {PATH_SAIDA_BASE}")
    print(f"Ranking de descritores por cluster salvo em: {PATH_SAIDA_RANKING}")

    print("\nTop 5 descritores mais importantes (frequência) por cluster:")
    for cluster_id, grupo in ranking.groupby("cluster"):
        print(f"\n  Cluster {cluster_id}:")
        print(grupo.head(5)[["descritor", "frequencia"]].to_string(index=False))


if __name__ == "__main__":
    main()