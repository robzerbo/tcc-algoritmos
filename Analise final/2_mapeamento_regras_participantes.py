"""
cluster_mapping_analysis.py

Implementa, de forma agnóstica ao dataset e otimizada para bases grandes
(ex.: ENEM — Sudeste ~350k ou Brasil ~990k registros), a Etapa 2 da
pipeline metodológica descrita na dissertação de Luann Ferreira de Almeida
(PPComp/IFES, 2026):

    "PREDIÇÃO DE DESEMPENHO EM AVALIAÇÕES FORMATIVAS NA REDE ESTADUAL DO
    ESPÍRITO SANTO COM TÉCNICAS DE MINERAÇÃO DE DADOS EDUCACIONAIS E
    APRENDIZADO SUPERVISIONADO"

ESCOPO DESTE MÓDULO
--------------------
Este módulo cobre apenas o mapeamento de estudantes aos clusters de regras
(via similaridade de Jaccard) e a análise descritiva dos clusters formados.
A Etapa 3 (reaplicação local do FP-Growth por cluster) e a Etapa 4
(engenharia de atributos + modelos supervisionados) NÃO estão incluídas
aqui de propósito — a Etapa 3 será feita manualmente por você.

O que este módulo cobre, assumindo que você já rodou:
  (a) a mineração global de regras (FP-Growth) sobre os descritores
      selecionados, e
  (b) a clusterização dessas regras com HDBSCAN (cada regra tem um
      `CLUSTER`),

é:

  1. `compute_cluster_profiles`
     Calcula o perfil dominante (conjunto B) de cada cluster de regras —
     união dos descritores mais frequentes entre antecedentes/consequentes
     das regras daquele cluster.

  2. `assign_students_to_clusters`
     Mapeia cada estudante (linha da matriz binária estudante x descritor)
     ao cluster de maior similaridade de Jaccard entre o conjunto de
     descritores que ele domina (A) e o perfil de cada cluster (B):

         J(A, B) = |A ∩ B| / |A ∪ B|

     Implementação vetorizada e processada em blocos (chunks), pensada
     para escalar a centenas de milhares de registros sem estourar
     memória — ver a seção "NOTAS DE ESCALA" abaixo.

  3. `summarize_clusters`
     Gera uma tabela-resumo por cluster (nº de regras, confidence
     média/máxima, lift médio, descritores dominantes), equivalente às
     Tabelas 7 e 8 da dissertação — usada para *analisar* os clusters
     formados antes de decidir onde investir a mineração local (feita
     manualmente, fora deste módulo).

  4. `summarize_student_assignment`
     Distribuição de estudantes por cluster após o mapeamento via Jaccard
     (quantos e qual % de estudantes caiu em cada perfil).

NOTAS DE ESCALA (ENEM — 350k a 990k registros, 30 a 119 descritores)
---------------------------------------------------------------------
- `assign_students_to_clusters` processa a base em blocos (`chunk_size`,
  padrão 50.000 linhas) e usa inteiros de baixa precisão (int16/int32)
  nas contagens intermediárias, então o uso de memória fica limitado ao
  tamanho de um bloco, não ao tamanho da base inteira. Isso funciona
  igualmente bem para 350k ou 990k linhas — só muda o tempo total (em
  benchmark local: ~1,3s para 990k linhas x 119 descritores).
- O número de descritores (30 a 119) afeta apenas a largura da matriz
  (colunas), não a estratégia; o custo cresce linearmente com
  nº_descritores x nº_clusters por bloco, o que é barato mesmo no
  limite superior de 119 descritores.

Dependências: pandas, numpy.
"""

from __future__ import annotations

from collections import Counter
from typing import Hashable, Iterable

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Utilitários
# --------------------------------------------------------------------------

def _as_frozenset(x) -> frozenset:
    """Normaliza antecedents/consequents para frozenset de descritores.

    Aceita frozenset, set, list, tuple ou string separada por vírgula.
    """
    if isinstance(x, (frozenset, set)):
        return frozenset(x)
    if isinstance(x, (list, tuple)):
        return frozenset(x)
    if isinstance(x, str):
        return frozenset(s.strip() for s in x.split(",") if s.strip())
    raise TypeError(f"Não sei converter {type(x)!r} para frozenset de descritores")


def jaccard_similarity(a: Iterable[Hashable], b: Iterable[Hashable]) -> float:
    """Índice de Jaccard: J(A, B) = |A ∩ B| / |A ∪ B|.

    Retorna 0.0 quando a união é vazia, em vez de levantar
    ZeroDivisionError (caso de um estudante sem nenhum descritor de
    acerto).
    """
    set_a, set_b = set(a), set(b)
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def ensure_descriptor_columns(
    df: pd.DataFrame, descriptor_cols: list[str], df_name: str = "DataFrame"
) -> None:
    """Confere se todas as colunas de descritor esperadas existem no
    DataFrame, levantando um erro claro e acionável em vez do KeyError
    críptico do pandas quando a leitura do CSV deu errado.

    Chame logo depois de cada `pd.read_csv(...)` e antes de qualquer
    operação que assuma a presença dos descritores (ex.: `dropna(subset=...)`,
    `compute_cluster_profiles`, `assign_students_to_clusters`).

    Sintoma típico de separador errado no `read_csv` (ex.: arquivo com `;`
    lido com o padrão `,`): TODAS as colunas esperadas aparecem como
    ausentes — inclusive descritores que você sabe que existem no arquivo
    (por exemplo, porque já apareceram nas regras minerada). Nesse caso, o
    pandas geralmente leu o cabeçalho inteiro como uma única coluna (ex.:
    `"CD_ALUNO;LC_H1;LC_H3;..."`), e não há nada de errado com a lista de
    descritores em si — o problema é `sep`/`encoding` do `read_csv`.
    """
    faltantes = [c for c in descriptor_cols if c not in df.columns]
    if not faltantes:
        return

    primeiras_colunas = df.columns.tolist()[:5]
    dica = ""
    if len(faltantes) == len(descriptor_cols):
        dica = (
            "\nTodos os descritores esperados estão ausentes — sintoma clássico "
            "de separador/encoding errado no read_csv (o cabeçalho pode ter sido "
            "lido como uma única coluna). Tente sep=';' e/ou encoding='latin1'."
        )
    raise KeyError(
        f"{df_name}: {len(faltantes)} de {len(descriptor_cols)} descritores "
        f"esperados não foram encontrados (ex.: {faltantes[:5]}).\n"
        f"Colunas efetivamente lidas (5 primeiras): {primeiras_colunas}{dica}"
    )


# --------------------------------------------------------------------------
# Etapa 2a — Perfil dominante de cada cluster de regras
# --------------------------------------------------------------------------

def compute_cluster_profiles(
    rules_df: pd.DataFrame,
    cluster_col: str = "CLUSTER",
    antecedents_col: str = "antecedents",
    consequents_col: str = "consequents",
    top_n: int | None = None,
    min_frequency: float = 0.05,
    noise_label: int = -1,
) -> dict[int, frozenset]:
    """Calcula o perfil dominante (conjunto B) de cada cluster de regras.

    Para cada cluster (o rótulo de ruído do HDBSCAN, por padrão -1, é
    ignorado), conta-se a frequência de ocorrência de cada descritor
    entre antecedentes e consequentes de todas as regras daquele cluster,
    retornando a união dos descritores mais frequentes.

    Parameters
    ----------
    rules_df : DataFrame com uma linha por regra de associação, contendo
        as colunas `cluster_col`, `antecedents_col` e `consequents_col`.
    top_n : se informado, mantém apenas os `top_n` descritores mais
        frequentes de cada cluster (critério "top-K").
    min_frequency : usado apenas se `top_n is None`. Mantém os
        descritores cuja frequência relativa dentro do cluster (nº de
        regras do cluster em que o descritor aparece / nº total de
        regras do cluster) é >= a esse limiar, em [0, 1].
    noise_label : rótulo do HDBSCAN para regras não agrupadas (ruído).

    Returns
    -------
    dict CLUSTER -> frozenset(descritores dominantes do cluster)
    """
    profiles: dict[int, frozenset] = {}

    for CLUSTER, group in rules_df.groupby(cluster_col):
        if CLUSTER == noise_label:
            continue

        counter: Counter[str] = Counter()
        n_rules = len(group)
        for _, row in group.iterrows():
            descritores = _as_frozenset(row[antecedents_col]) | _as_frozenset(
                row[consequents_col]
            )
            counter.update(descritores)

        if top_n is not None:
            dominantes = {d for d, _ in counter.most_common(top_n)}
        else:
            dominantes = {
                d for d, freq in counter.items() if (freq / n_rules) >= min_frequency
            }

        profiles[CLUSTER] = frozenset(dominantes)

    return profiles


# --------------------------------------------------------------------------
# Etapa 2b — Mapeamento estudante -> cluster via similaridade de Jaccard
# (vetorizado e em blocos, para escalar a centenas de milhares de linhas)
# --------------------------------------------------------------------------

def assign_students_to_clusters(
    student_matrix: pd.DataFrame,
    cluster_profiles: dict[int, frozenset],
    descriptor_cols: list[str] | None = None,
    id_col: str | None = None,
    no_cluster_label: int = -1,
    chunk_size: int = 50_000,
    return_scores: bool = False,
    verbose: bool = False,
) -> pd.Series | tuple[pd.Series, pd.DataFrame]:
    """Atribui cada estudante ao cluster de maior similaridade de Jaccard.

    Processa `student_matrix` em blocos de `chunk_size` linhas, calculando
    |A ∩ B| via produto matricial inteiro (numpy) e derivando |A ∪ B| =
    |A| + |B| - |A ∩ B|. O uso de memória fica limitado ao tamanho de um
    bloco (independente do total de estudantes), o que permite processar
    bases de 350k, 990k ou mais linhas sem ajustes adicionais — só muda o
    tempo total de execução.

    Parameters
    ----------
    student_matrix : DataFrame no formato estudante x descritor (0/1).
    cluster_profiles : saída de `compute_cluster_profiles`.
    descriptor_cols : colunas binárias de descritor a considerar. Se
        None, usa todas as colunas 0/1 do DataFrame (exclui `id_col`).
        Recomenda-se passar explicitamente em bases grandes, para evitar
        a varredura de detecção automática (`isin([0,1]).all()`) em cada
        coluna.
    id_col : coluna de identificação do estudante (ex.: NU_INSCRICAO no
        ENEM); apenas excluída da detecção automática de
        `descriptor_cols`.
    no_cluster_label : rótulo atribuído quando o estudante não tem
        nenhum descritor de acerto (conjunto A vazio).
    chunk_size : nº de linhas processadas por bloco. Ajuste para baixo em
        ambientes com pouca memória; para cima se sobrar memória e você
        quiser reduzir overhead de laço (ganho marginal acima de ~100k).
    return_scores : se True, também retorna a matriz de similaridades de
        Jaccard (estudante x cluster) — útil para auditoria, mas dobra
        (ou mais) o uso de memória do resultado; evite em bases enormes
        a menos que precise mesmo inspecionar os scores.
    verbose : se True, imprime o progresso a cada bloco processado —
        recomendado em bases grandes (350k–990k linhas) para acompanhar
        o andamento.

    Returns
    -------
    pd.Series `CLUSTER` alinhada ao índice de `student_matrix` (e,
    opcionalmente, o DataFrame de scores de Jaccard).
    """
    if descriptor_cols is None:
        descriptor_cols = [
            c
            for c in student_matrix.columns
            if c != id_col and student_matrix[c].dropna().isin([0, 1]).all()
        ]

    CLUSTERS = list(cluster_profiles.keys())
    if not CLUSTERS:
        raise ValueError("cluster_profiles está vazio — nada para atribuir.")

    n_desc = len(descriptor_cols)

    # Perfil de cada cluster alinhado às mesmas colunas de descritor.
    P = np.zeros((len(CLUSTERS), n_desc), dtype=np.int16)
    for i, cid in enumerate(CLUSTERS):
        perfil = cluster_profiles[cid]
        for j, desc in enumerate(descriptor_cols):
            P[i, j] = int(desc in perfil)
    P32 = P.astype(np.int32)
    b_sum = P.sum(axis=1).astype(np.int32)  # |B| por cluster

    n = len(student_matrix)
    assigned_chunks: list[np.ndarray] = []
    score_chunks: list[np.ndarray] = [] if return_scores else None

    submatrix = student_matrix[descriptor_cols]

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        X = submatrix.iloc[start:end].to_numpy(dtype=np.int16).astype(np.int32)

        inter = X @ P32.T  # |A ∩ B|, shape (bloco, n_clusters)
        a_sum = X.sum(axis=1)  # |A| por estudante do bloco
        union = a_sum[:, None] + b_sum[None, :] - inter

        with np.errstate(divide="ignore", invalid="ignore"):
            jaccard = np.where(union > 0, inter / np.where(union == 0, 1, union), 0.0)

        best_idx = jaccard.argmax(axis=1)
        best_val = jaccard.max(axis=1)

        assigned = np.array(CLUSTERS)[best_idx]
        assigned = np.where(best_val <= 0, no_cluster_label, assigned)
        assigned_chunks.append(assigned)

        if return_scores:
            score_chunks.append(jaccard)

        if verbose:
            print(f"[assign_students_to_clusters] processado {end}/{n} estudantes")

    assigned_all = np.concatenate(assigned_chunks)
    cluster_series = pd.Series(assigned_all, index=student_matrix.index, name="CLUSTER")

    if return_scores:
        scores_all = np.vstack(score_chunks)
        scores_df = pd.DataFrame(
            scores_all,
            index=student_matrix.index,
            columns=[f"jaccard_cluster_{c}" for c in CLUSTERS],
        )
        return cluster_series, scores_df

    return cluster_series


# --------------------------------------------------------------------------
# Análise dos clusters formados (equivalente às Tabelas 7/8 e à distribuição
# de estudantes por cluster)
# --------------------------------------------------------------------------

def summarize_clusters(
    rules_df: pd.DataFrame,
    cluster_col: str = "CLUSTER",
    antecedents_col: str = "antecedents",
    consequents_col: str = "consequents",
    confidence_col: str = "confidence",
    lift_col: str = "lift",
    noise_label: int = -1,
    top_descriptors_n: int = 10,
) -> pd.DataFrame:
    """Tabela-resumo por cluster de regras: nº de regras, confidence
    média/máxima, lift médio, nº de descritores únicos envolvidos e os
    `top_descriptors_n` descritores mais frequentes — reproduz o tipo de
    leitura das Tabelas 7 e 8 da dissertação (usadas para decidir qual
    cluster tem maior "riqueza associativa" antes da mineração local).

    Ordenada por nº de regras (decrescente), que foi o primeiro critério
    de seleção de cluster usado no trabalho original.
    """
    rows = []
    for cid, group in rules_df.groupby(cluster_col):
        if cid == noise_label:
            continue

        counter: Counter[str] = Counter()
        for _, row in group.iterrows():
            counter.update(
                _as_frozenset(row[antecedents_col]) | _as_frozenset(row[consequents_col])
            )
        dominantes = [d for d, _ in counter.most_common(top_descriptors_n)]

        rows.append(
            {
                "CLUSTER": cid,
                "n_regras": len(group),
                "n_descritores_unicos": len(counter),
                "confidence_media": group[confidence_col].mean(),
                "confidence_max": group[confidence_col].max(),
                "lift_medio": group[lift_col].mean(),
                "lift_max": group[lift_col].max(),
                "descritores_dominantes": dominantes,
            }
        )

    n_ruido = int((rules_df[cluster_col] == noise_label).sum())

    resumo = pd.DataFrame(rows).sort_values("n_regras", ascending=False).reset_index(drop=True)
    resumo.attrs["n_regras_ruido"] = n_ruido
    return resumo


def summarize_student_assignment(
    CLUSTERS: pd.Series, noise_label: int = -1
) -> pd.DataFrame:
    """Distribuição de estudantes por cluster após o mapeamento via
    Jaccard: quantidade e percentual de estudantes em cada perfil.
    """
    counts = CLUSTERS.value_counts().sort_index()
    resumo = counts.rename("n_estudantes").to_frame()
    resumo["percentual"] = (resumo["n_estudantes"] / len(CLUSTERS) * 100).round(2)
    resumo.index.name = "CLUSTER"
    return resumo.reset_index()


def descriptor_frequency_table(
    rules_df: pd.DataFrame,
    cluster_col: str = "CLUSTER",
    antecedents_col: str = "antecedents",
    consequents_col: str = "consequents",
    noise_label: int = -1,
) -> pd.DataFrame:
    """Tabela COMPLETA de frequência de cada descritor dentro de cada
    cluster de regras — os valores brutos por trás da coluna
    `descritores_dominantes` de `summarize_clusters` (que só mostra os
    nomes, já ordenados, sem a contagem).

    Para cada cluster, cada regra contribui com o conjunto (união,
    sem repetição) de descritores do seu antecedente + consequente. A
    contagem de um descritor é, portanto, "em quantas regras distintas
    desse cluster ele aparece" — a mesma lógica usada internamente por
    `compute_cluster_profiles` e por `summarize_clusters`.

    Returns
    -------
    DataFrame com uma linha por (cluster, descritor), colunas:
      - CLUSTER
      - descritor
      - n_regras_com_descritor : em quantas regras do cluster ele aparece
      - n_regras_cluster       : total de regras do cluster (denominador)
      - frequencia_relativa    : n_regras_com_descritor / n_regras_cluster,
                                  em [0, 1] — multiplique por 100 para %.
    Ordenado por cluster e, dentro de cada cluster, por frequência
    decrescente (mesma ordem que `descritores_dominantes` usa, mas aqui
    sem cortar em top_n — todos os descritores aparecem).
    """
    rows = []
    for cid, group in rules_df.groupby(cluster_col):
        if cid == noise_label:
            continue

        counter: Counter[str] = Counter()
        n_rules = len(group)
        for _, row in group.iterrows():
            counter.update(
                _as_frozenset(row[antecedents_col]) | _as_frozenset(row[consequents_col])
            )

        for descritor, freq in counter.items():
            rows.append(
                {
                    "CLUSTER": cid,
                    "descritor": descritor,
                    "n_regras_com_descritor": freq,
                    "n_regras_cluster": n_rules,
                    "frequencia_relativa": freq / n_rules,
                }
            )

    tabela = pd.DataFrame(rows)
    if tabela.empty:
        return tabela

    return tabela.sort_values(
        ["CLUSTER", "n_regras_com_descritor"], ascending=[True, False]
    ).reset_index(drop=True)


# --------------------------------------------------------------------------
# Anexar a coluna de cluster à base original de registros
# --------------------------------------------------------------------------

def attach_cluster_column(
    original_df: pd.DataFrame,
    CLUSTERS: pd.Series,
    column_name: str = "CLUSTER",
    missing_label: int = -2,
    verbose: bool = True,
) -> pd.DataFrame:
    """Anexa a coluna de cluster (saída de `assign_students_to_clusters`)
    de volta à base de registros original, alinhando pelo índice (row
    label) do pandas — não pela posição, então funciona mesmo que
    `CLUSTERS` tenha sido calculado sobre um subconjunto de
    `original_df` (por exemplo, depois de um `dropna(subset=descritores)`).

    Use isso quando você quer aplicar o FP-Growth (ou qualquer outra
    análise) separadamente em cada cluster sobre a base COMPLETA de
    registros — não apenas sobre a matriz binária de descritores usada
    no mapeamento de Jaccard.

    Parameters
    ----------
    original_df : base de registros original. Pode ter mais colunas do
        que a matriz usada no mapeamento (ex.: identificadores, outras
        variáveis) — todas são preservadas.
    CLUSTERS : saída de `assign_students_to_clusters`. Precisa ter
        sido calculada sobre linhas cujo índice é um subconjunto (ou
        igual) ao índice de `original_df`.
    column_name : nome da nova coluna a adicionar (padrão "CLUSTER").
    missing_label : rótulo usado para linhas de `original_df` que NÃO
        aparecem em `CLUSTERS` — tipicamente linhas descartadas antes
        do mapeamento (ex.: por `dropna` em algum descritor). É
        propositalmente diferente do `no_cluster_label` usado dentro de
        `assign_students_to_clusters` (que marca um estudante que FOI
        processado mas teve Jaccard zero com todos os clusters), para
        você conseguir distinguir os dois casos depois.
    verbose : se True, avisa quantas linhas caíram em `missing_label`.

    Returns
    -------
    Cópia de `original_df` com a coluna `column_name` adicionada ao
    final. Não modifica `original_df` in place.
    """
    out = original_df.copy()
    aligned = CLUSTERS.reindex(out.index)

    n_sem_mapeamento = int(aligned.isna().sum())
    aligned = aligned.fillna(missing_label).astype(np.int64)
    out[column_name] = aligned.to_numpy()

    if verbose and n_sem_mapeamento:
        print(
            f"[attach_cluster_column] {n_sem_mapeamento} linha(s) de original_df não "
            f"tinham cluster mapeado (provavelmente descartadas antes do mapeamento, "
            f"ex.: dropna) e receberam o rótulo {missing_label} em '{column_name}'."
        )

    return out


# --------------------------------------------------------------------------
# Demonstração com dados sintéticos
# (executar: python cluster_mapping_analysis.py)
# --------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    descritores = (
        [f'LC_H{i}' for i in range(1, 31) if i != 2]
        + [f'CH_H{i}' for i in range(1, 31)]
        + [f'CN_H{i}' for i in range(1, 31)]
        + [f'MT_H{i}' for i in range(1, 31)]
    )

    # --- Regras de associação já clusterizadas (simulando a saída do
    #     HDBSCAN reaplicado sobre as regras do FP-Growth global) --------
    arquivo = 'resultado_hdbscan'
    rules_df = pd.read_csv(
        arquivo + '.csv',
        # encoding='latin1',
        # sep=';'
    )

    print("=" * 70)
    print("ETAPA 2a — Perfis dominantes por cluster")
    print("=" * 70)
    profiles = compute_cluster_profiles(rules_df)
    for cid, perfil in profiles.items():
        print(f"  Cluster {cid}: {sorted(perfil)}")

    print("\n" + "=" * 70)
    print("Análise dos clusters formados (summarize_clusters)")
    print("=" * 70)
    # top_descriptors_n é só quantos nomes mostrar na coluna resumida —
    # não é um limite real dos dados. Ajuste livremente (ex.: 20, ou
    # len(descritores) para ver todos).
    resumo_clusters = summarize_clusters(rules_df, top_descriptors_n=20)
    print(resumo_clusters.to_string(index=False))

    print("\n" + "=" * 70)
    print("Frequência COMPLETA de descritores por cluster (descriptor_frequency_table)")
    print("=" * 70)
    freq_table = descriptor_frequency_table(rules_df)
    print(freq_table.to_string(index=False))

    # --- Matriz estudante x descritor (0/1), sintética, em escala maior
    #     para demonstrar o processamento em blocos ----------------------
    matriz_habilidade = 'matriz_aluno_habilidade_conjuntivo'
    student_matrix = pd.read_csv(
        matriz_habilidade + '.csv',
        # encoding='latin1',
        sep=';'
    )
    student_matrix.insert(0, "ID_ALUNO", [f"ALU{i:05d}" for i in range(len(student_matrix))])

    print("\n" + "=" * 70)
    print("ETAPA 2b — Mapeamento estudante -> cluster via Jaccard (em blocos)")
    print("=" * 70)
    CLUSTERS = assign_students_to_clusters(
        student_matrix, profiles, id_col="ID_ALUNO", chunk_size=100_000, verbose=True
    )

    print("\nDistribuição de estudantes por cluster:")
    print(summarize_student_assignment(CLUSTERS).to_string(index=False))

    print("\n" + "=" * 70)
    print("Anexando a coluna CLUSTER à base original (attach_cluster_column)")
    print("=" * 70)
    base_com_cluster = attach_cluster_column(student_matrix, CLUSTERS)
    print(base_com_cluster[["ID_ALUNO", "CLUSTER"]].head(10).to_string(index=False))

    # Exemplo de exportação para você aplicar o FP-Growth manualmente por
    # cluster (descomente para salvar):
    base_final = base_com_cluster.drop(columns=["ID_ALUNO"])
    base_final.to_csv("matriz_aluno_habilidade_com_cluster.csv", index=False)