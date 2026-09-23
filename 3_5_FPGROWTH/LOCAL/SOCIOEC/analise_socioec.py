"""
analisar_regras_locais.py

Analisa os CSVs de regras de associacao geradas pela mineracao LOCAL por
cluster (FP-Growth por cluster, dominio socioeconomico ou habilidades) e
gera as tabelas e a figura usadas no texto da monografia.

Espera arquivos CSV separados por ';', com colunas:
    antecedents;consequents;support;confidence;lift
onde 'antecedents'/'consequents' sao listas de itens separadas por ", "
(ex.: "Q004=A, Q006=0, Q016=A").

Os caminhos dos arquivos de entrada (um por cluster) e a pasta de saida
sao definidos diretamente na secao "Configuracao editavel" abaixo,
em ARQUIVOS_ENTRADA -- edite os caminhos ali conforme o nome/local
dos seus arquivos.

O conjunto de regras de cada cluster e filtrado logo na leitura para
lift >= LIMIAR_LIFT_TRABALHO -- todas as analises abaixo (resumo, top
por lift, regras representativas, familias, frequencia diferencial)
operam sobre esse subconjunto, nao sobre a base bruta completa.

Nota sobre suporte: os cortes de suporte minimo usados na mineracao FP-Growth
que gerou estes CSVs ja foram calibrados por cluster para equivaler a
aproximadamente o mesmo numero absoluto de estudantes (nao ao mesmo
percentual) -- diferencas de suporte medio entre clusters aqui refletem
essa calibracao, nao necessariamente uma diferenca real de homogeneidade
entre as populacoes dos clusters.

Os rankings de "regras mais relevantes" (top por lift bruto e regras
representativas de desempenho, por lift e por suporte) usam selecao
gulosa com diversidade: a regra de maior metrica entra primeiro; cada
regra seguinte so entra se sua similaridade de Jaccard (sobre o itemset
completo, antecedente uniao consequente) com TODAS as ja selecionadas
ficar abaixo de LIMIAR_JACCARD_DIVERSIDADE -- isso evita que o ranking
fique so com variacoes quase-identicas de uma mesma regra.

Gera, na pasta de saida:
    00_resumo_clusters.csv
    01_top_lift_bruto.csv
    02_regras_representativas_desempenho_lift.csv
    03_regras_representativas_desempenho_suporte.csv
    04_frequencia_diferencial_itens.csv
    05_familias_itemset.csv
    06_presenca_desempenho.csv
    figura_comparativo_clusters_boxplot.png

Uso:
    python analisar_regras_locais.py

Dependencias: pandas, numpy, matplotlib (pip install pandas numpy matplotlib)
"""

from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd
import numpy as np

# ------------------------------------------------------------------ #
# Configuracao editavel
# ------------------------------------------------------------------ #

# Um arquivo CSV por cluster. Edite os caminhos conforme o nome/local
# dos seus arquivos -- a chave (0, 1, 2, 3, ...) e o numero do cluster
# que vai aparecer na coluna "cluster" de todas as saidas.
ARQUIVOS_ENTRADA = {
    0: Path("RA_SOCIOEC_CLUSTER_0.csv"),
    1: Path("RA_SOCIOEC_CLUSTER_1.csv"),
    2: Path("RA_SOCIOEC_CLUSTER_2.csv"),
    3: Path("RA_SOCIOEC_CLUSTER_3.csv"),
}

# Pasta onde os CSVs e a figura de resultado serao salvos (criada se nao existir)
PASTA_SAIDA = Path("RESULTADO_ANALISE")

# Corte de trabalho: todas as analises usam so regras com lift >= este valor.
LIMIAR_LIFT_TRABALHO = 1.5

# Quantas regras mostrar em cada ranking (top por lift bruto, e por
# desempenho/lift, desempenho/suporte)
TOP_N = 5

# Duas regras so podem estar juntas num ranking se a similaridade de Jaccard
# entre seus itemsets completos ficar ABAIXO deste limiar (0-1). Quanto menor,
# mais diverso o ranking; 0.5 ja evita repetir a mesma regra com 1 item trocado.
LIMIAR_JACCARD_DIVERSIDADE = 0.5

# Prefixo da coluna/item que identifica a faixa de desempenho nas regras
# (ex.: itens no formato "NOTA=A", "NOTA=B", "NOTA=M")
PREFIXO_DESEMPENHO = "NOTA="

# Para cada cluster, qual valor de desempenho e o "representativo" pretendido
# no texto (ajuste conforme o mapeamento de cluster->desempenho do seu trabalho).
# Ex.: cluster 1 = maior desempenho (A), clusters 0 e 2 = intermediario (M),
# cluster 3 = desempenho baixo (B).
NIVEL_DESEMPENHO_ALVO_POR_CLUSTER = {
    0: "M",
    1: "A",
    2: "M",
    3: "B",
}

# Limiar de destaque (em % de frequencia) usado para marcar, na frequencia
# diferencial, quais itens sao bastante distintivos de um cluster em relacao
# a media geral dos quatro clusters.
LIMIAR_DESTAQUE_DIFERENCIAL = 10.0

# Quantas familias (no minimo) uma combinacao de regras quase-duplicadas
# precisa ter para entrar no relatorio de familias
TAMANHO_MINIMO_FAMILIA = 2


# ------------------------------------------------------------------ #
# Carregamento e parsing
# ------------------------------------------------------------------ #

def _itens(celula: str):
    """Converte 'Q004=A, Q006=0, Q016=A' em frozenset({'Q004=A','Q006=0','Q016=A'})."""
    return frozenset(x.strip() for x in celula.split(","))


def carregar_regras(caminho: Path) -> pd.DataFrame:
    df = pd.read_csv(caminho, sep=";")
    df["itens_antecedente"] = df["antecedents"].map(_itens)
    df["itens_consequente"] = df["consequents"].map(_itens)
    df["itens_totais"] = [a | c for a, c in zip(df["itens_antecedente"], df["itens_consequente"])]
    df["n_itens"] = df["itens_totais"].map(len)
    return df


def carregar_todos(arquivos: dict, limiar_lift: float) -> dict:
    dfs = {}
    for cluster, caminho in sorted(arquivos.items()):
        print(f"Lendo cluster {cluster}: {caminho}")
        df = carregar_regras(caminho)
        antes = len(df)
        df = df[df["lift"] >= limiar_lift].reset_index(drop=True)
        print(f"  {antes} regras -> {len(df)} regras com lift >= {limiar_lift} "
              f"({100 * len(df) / antes:.1f}%)")
        dfs[cluster] = df
    return dfs


# ------------------------------------------------------------------ #
# Selecao gulosa com diversidade (Jaccard sobre o itemset completo)
# ------------------------------------------------------------------ #

def _jaccard(a: frozenset, b: frozenset) -> float:
    uniao = a | b
    if not uniao:
        return 0.0
    return len(a & b) / len(uniao)


def selecionar_top_diverso(df: pd.DataFrame, coluna_metrica: str, n: int,
                            limiar_jaccard: float = LIMIAR_JACCARD_DIVERSIDADE) -> pd.DataFrame:
    """Ordena por coluna_metrica (desc) e seleciona gulosamente ate n regras,
    pulando qualquer candidata cuja similaridade de Jaccard com alguma regra
    ja selecionada seja >= limiar_jaccard. Se a diversidade nao bastar para
    preencher n regras, completa com as melhores restantes (garante sempre
    n linhas, quando existem candidatas suficientes)."""
    candidatos = df.sort_values(coluna_metrica, ascending=False).reset_index(drop=True)
    selecionados = []
    itemsets_selecionados = []
    restantes = []
    for idx, row in candidatos.iterrows():
        itemset = row["itens_totais"]
        if not itemsets_selecionados:
            selecionados.append(idx)
            itemsets_selecionados.append(itemset)
        else:
            sim_max = max(_jaccard(itemset, s) for s in itemsets_selecionados)
            if sim_max < limiar_jaccard:
                selecionados.append(idx)
                itemsets_selecionados.append(itemset)
            else:
                restantes.append(idx)
        if len(selecionados) >= n:
            break
    if len(selecionados) < n:
        for idx in restantes:
            if idx in selecionados:
                continue
            selecionados.append(idx)
            if len(selecionados) >= n:
                break
    resultado = candidatos.loc[selecionados].copy()
    resultado.insert(0, "rank", range(1, len(resultado) + 1))
    return resultado


# ------------------------------------------------------------------ #
# 0) Tabela-resumo por cluster
# ------------------------------------------------------------------ #

def resumo_por_cluster(dfs: dict) -> pd.DataFrame:
    linhas = []
    for cluster, df in sorted(dfs.items()):
        linhas.append({
            "cluster": cluster,
            "n_regras": len(df),
            "suporte_medio": df["support"].mean(),
            "confianca_media": df["confidence"].mean(),
            "lift_medio": df["lift"].mean(),
            "lift_maximo": df["lift"].max(),
        })
    return pd.DataFrame(linhas).round(4)


# ------------------------------------------------------------------ #
# 1) Top N por lift bruto, com diversidade
# ------------------------------------------------------------------ #

def top_n_por_lift(dfs: dict, n: int) -> pd.DataFrame:
    partes = []
    for cluster, df in sorted(dfs.items()):
        top = selecionar_top_diverso(df, "lift", n)
        top.insert(0, "cluster", cluster)
        top["contem_desempenho"] = top["itens_totais"].map(
            lambda s: any(i.startswith(PREFIXO_DESEMPENHO) for i in s)
        )
        partes.append(top[["cluster", "rank", "antecedents", "consequents",
                            "support", "confidence", "lift", "contem_desempenho"]])
    return pd.concat(partes, ignore_index=True)


# ------------------------------------------------------------------ #
# 2/3) Regras representativas por faixa de desempenho, por cluster
#      (uma versao ordenada por lift, outra por suporte -- ambas diversas)
# ------------------------------------------------------------------ #

def _candidatas_desempenho(df: pd.DataFrame, item_alvo: str) -> pd.DataFrame:
    def posicao(row):
        no_ante = item_alvo in row["itens_antecedente"]
        no_cons = item_alvo in row["itens_consequente"]
        if no_ante and no_cons:
            return "ambos"
        if no_ante:
            return "antecedente"
        if no_cons:
            return "consequente"
        return None

    candidatas = df[df["itens_totais"].map(lambda s: item_alvo in s)].copy()
    candidatas["posicao_desempenho"] = candidatas.apply(posicao, axis=1)
    return candidatas


def regras_representativas_desempenho(dfs: dict, mapa_nivel: dict, n: int,
                                       ordenar_por: str) -> pd.DataFrame:
    """ordenar_por: 'lift' ou 'support'."""
    partes = []
    for cluster, df in sorted(dfs.items()):
        nivel = mapa_nivel.get(cluster)
        if nivel is None:
            continue
        item_alvo = f"{PREFIXO_DESEMPENHO}{nivel}"
        candidatas = _candidatas_desempenho(df, item_alvo)
        top = selecionar_top_diverso(candidatas, ordenar_por, n)
        top.insert(0, "cluster", cluster)
        top.insert(1, "nivel_desempenho_alvo", nivel)
        top.insert(2, "total_regras_candidatas", len(candidatas))
        partes.append(top[["cluster", "nivel_desempenho_alvo", "rank",
                            "total_regras_candidatas", "antecedents", "consequents",
                            "support", "confidence", "lift", "posicao_desempenho"]])
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


# ------------------------------------------------------------------ #
# 4) Frequencia diferencial (desvio contra a media geral dos 4 clusters)
# ------------------------------------------------------------------ #
#
# Para cada item, a base de comparacao e a MESMA para todos os clusters:
# a media simples das frequencias do item nos 4 clusters (nao a media dos
# "outros 3", que mudava a base de linha para linha e tornava os desvios
# de clusters diferentes incomparaveis entre si).

def frequencia_diferencial(dfs: dict, limiar_destaque: float) -> pd.DataFrame:
    freq_por_cluster = {}
    for cluster, df in dfs.items():
        contador = Counter()
        for itens in df["itens_totais"]:
            contador.update(itens)
        n = len(df)
        freq_por_cluster[cluster] = {item: 100 * c / n for item, c in contador.items()}

    todos_itens = set()
    for freqs in freq_por_cluster.values():
        todos_itens.update(freqs.keys())

    clusters = sorted(freq_por_cluster.keys())
    linhas = []
    for item in sorted(todos_itens):
        freqs_item = [freq_por_cluster[c].get(item, 0.0) for c in clusters]
        media_geral = float(np.mean(freqs_item))
        for cluster, freq_cluster in zip(clusters, freqs_item):
            linhas.append({
                "item": item,
                "cluster": cluster,
                "freq_pct_no_cluster": freq_cluster,
                "freq_pct_media_geral": media_geral,
                "desvio_pct": freq_cluster - media_geral,
            })
    resultado = pd.DataFrame(linhas)
    resultado["desvio_abs_pct"] = resultado["desvio_pct"].abs()
    resultado["acima_do_limiar"] = resultado["desvio_abs_pct"] >= limiar_destaque
    resultado = resultado.sort_values(["cluster", "desvio_abs_pct"], ascending=[True, False])
    return resultado.drop(columns="desvio_abs_pct").round(2)


# ------------------------------------------------------------------ #
# 5) Familias de itemset (agrupamento de regras quase-duplicadas)
# ------------------------------------------------------------------ #
#
# Duas regras entram na mesma familia se seus itemsets completos
# (antecedente uniao consequente) compartilham um subconjunto de
# tamanho (k-1), ou seja, diferem em no maximo 1 item (adicionado,
# removido ou trocado). O agrupamento e transitivo (union-find): se A
# esta ligado a B e B a C, os tres ficam na mesma familia, mesmo que A
# e C difiram em mais de 1 item entre si.
#
# Para cada familia, alem do tamanho e da faixa de lift, a saida traz a
# lista "achatada" dos atributos da regra de maior lift da familia
# (uniao de antecedente e consequente, ordenada) -- pensada para ser lida
# em prosa como "o conjunto de atributos X, Y, Z aparece em N regras".

class UniaoBusca:
    def __init__(self, n):
        self.pai = list(range(n))

    def encontrar(self, x):
        while self.pai[x] != x:
            self.pai[x] = self.pai[self.pai[x]]
            x = self.pai[x]
        return x

    def unir(self, x, y):
        rx, ry = self.encontrar(x), self.encontrar(y)
        if rx != ry:
            self.pai[rx] = ry


def atribuir_familias(df: pd.DataFrame) -> pd.Series:
    n = len(df)
    ub = UniaoBusca(n)
    assinaturas = defaultdict(list)
    for idx, itens in enumerate(df["itens_totais"]):
        for item in itens:
            assinatura = frozenset(itens - {item})
            assinaturas[assinatura].append(idx)
    for grupo in assinaturas.values():
        if len(grupo) > 1:
            primeiro = grupo[0]
            for outro in grupo[1:]:
                ub.unir(primeiro, outro)
    raizes = [ub.encontrar(i) for i in range(n)]
    mapa_id = {}
    ids = []
    for r in raizes:
        if r not in mapa_id:
            mapa_id[r] = len(mapa_id)
        ids.append(mapa_id[r])
    return pd.Series(ids, index=df.index)


def familias_de_itemset(dfs: dict, min_tamanho_para_listar: int) -> pd.DataFrame:
    partes = []
    for cluster, df in sorted(dfs.items()):
        df = df.copy()
        total_cluster = len(df)
        df["familia_id"] = atribuir_familias(df)
        df["contem_desempenho"] = df["itens_totais"].map(
            lambda s: any(i.startswith(PREFIXO_DESEMPENHO) for i in s)
        )
        resumo = df.groupby("familia_id").agg(
            tamanho_familia=("lift", "size"),
            lift_minimo=("lift", "min"),
            lift_maximo=("lift", "max"),
            lift_medio=("lift", "mean"),
            alguma_regra_com_desempenho=("contem_desempenho", "any"),
        ).reset_index()
        resumo["pct_do_cluster"] = 100 * resumo["tamanho_familia"] / total_cluster

        # regra representativa = maior lift dentro da familia
        idx_representante = df.groupby("familia_id")["lift"].idxmax()
        representantes = df.loc[idx_representante, ["familia_id", "antecedents",
                                                      "consequents", "itens_totais"]]
        representantes = representantes.copy()
        representantes["atributos_representativos"] = representantes["itens_totais"].map(
            lambda s: ", ".join(sorted(s))
        )
        resumo = resumo.merge(
            representantes[["familia_id", "antecedents", "consequents",
                             "atributos_representativos"]],
            on="familia_id",
        )

        resumo.insert(0, "cluster", cluster)
        resumo = resumo.sort_values("tamanho_familia", ascending=False)
        resumo = resumo[resumo["tamanho_familia"] >= min_tamanho_para_listar]
        partes.append(resumo)
    resultado = pd.concat(partes, ignore_index=True)
    return resultado.round(3)


# ------------------------------------------------------------------ #
# 6) Presenca de desempenho (NOTA=X) por cluster
# ------------------------------------------------------------------ #

def presenca_desempenho(dfs: dict, prefixo: str) -> pd.DataFrame:
    linhas = []
    for cluster, df in sorted(dfs.items()):
        n = len(df)
        valores = set()
        for itens in df["itens_totais"]:
            for item in itens:
                if item.startswith(prefixo):
                    valores.add(item)
        for valor in sorted(valores):
            n_ante = df["itens_antecedente"].map(lambda s: valor in s).sum()
            n_cons = df["itens_consequente"].map(lambda s: valor in s).sum()
            n_qualquer = df["itens_totais"].map(lambda s: valor in s).sum()
            linhas.append({
                "cluster": cluster,
                "valor_desempenho": valor,
                "n_regras_antecedente": n_ante,
                "pct_antecedente": 100 * n_ante / n,
                "n_regras_consequente": n_cons,
                "pct_consequente": 100 * n_cons / n,
                "n_regras_qualquer_posicao": n_qualquer,
                "pct_qualquer_posicao": 100 * n_qualquer / n,
            })
    return pd.DataFrame(linhas).round(2)


# ------------------------------------------------------------------ #
# Figura: boxplot comparativo de suporte / confianca / lift por cluster
# ------------------------------------------------------------------ #

def gerar_figura_boxplot(dfs: dict, pasta_saida: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("AVISO: matplotlib nao instalado -- pulei a geracao da figura. "
              "Instale com 'pip install matplotlib' para gera-la.")
        return

    CORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    SURFACE = "#fcfcfb"
    GRID = "#e1e0d9"
    AXIS = "#c3c2b7"
    MUTED = "#898781"
    INK = "#0b0b0b"
    INK2 = "#52514e"

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    clusters = sorted(dfs.keys())
    metricas = [("support", "Suporte"), ("confidence", "Confiança"), ("lift", "Lift")]

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), facecolor=SURFACE)
    for ax, (col, titulo) in zip(axes, metricas):
        ax.set_facecolor(SURFACE)
        valores = [dfs[c][col].values for c in clusters]
        bp = ax.boxplot(
            valores, positions=range(len(clusters)), widths=0.55, patch_artist=True,
            showfliers=False,
            medianprops=dict(color=INK, linewidth=1.6),
            whiskerprops=dict(color=AXIS, linewidth=1.2),
            capprops=dict(color=AXIS, linewidth=1.2),
            boxprops=dict(linewidth=0),
            zorder=3,
        )
        for patch, cor in zip(bp["boxes"], CORES):
            patch.set_facecolor(cor)
            patch.set_alpha(0.85)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_xticks(range(len(clusters)))
        ax.set_xticklabels([f"Cluster {c}" for c in clusters], color=INK2, fontsize=9)
        ax.tick_params(axis="y", colors=MUTED, labelsize=8)
        ax.set_title(titulo, color=INK, fontsize=11, fontweight="bold", pad=10, loc="left")

    fig.tight_layout(rect=[0, 0, 1, 1])
    caminho = pasta_saida / "figura_comparativo_clusters_boxplot.png"
    fig.savefig(caminho, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva em: {caminho}")


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    dfs = carregar_todos(ARQUIVOS_ENTRADA, LIMIAR_LIFT_TRABALHO)

    print("Calculando tabela-resumo por cluster...")
    resumo_por_cluster(dfs).to_csv(PASTA_SAIDA / "00_resumo_clusters.csv", index=False)

    print(f"Calculando top {TOP_N} por lift bruto (com diversidade)...")
    top_n_por_lift(dfs, TOP_N).to_csv(PASTA_SAIDA / "01_top_lift_bruto.csv", index=False)

    print("Selecionando regras representativas por desempenho (lift, com diversidade)...")
    regras_representativas_desempenho(
        dfs, NIVEL_DESEMPENHO_ALVO_POR_CLUSTER, TOP_N, ordenar_por="lift"
    ).to_csv(PASTA_SAIDA / "02_regras_representativas_desempenho_lift.csv", index=False)

    print("Selecionando regras representativas por desempenho (suporte, com diversidade)...")
    regras_representativas_desempenho(
        dfs, NIVEL_DESEMPENHO_ALVO_POR_CLUSTER, TOP_N, ordenar_por="support"
    ).to_csv(PASTA_SAIDA / "03_regras_representativas_desempenho_suporte.csv", index=False)

    print("Calculando frequencia diferencial (desvio vs. media geral dos 4 clusters)...")
    frequencia_diferencial(dfs, LIMIAR_DESTAQUE_DIFERENCIAL).to_csv(
        PASTA_SAIDA / "04_frequencia_diferencial_itens.csv", index=False)

    print("Agrupando regras em familias de itemset...")
    familias_de_itemset(dfs, TAMANHO_MINIMO_FAMILIA).to_csv(
        PASTA_SAIDA / "05_familias_itemset.csv", index=False)

    print("Calculando presenca de NOTA por cluster...")
    presenca_desempenho(dfs, PREFIXO_DESEMPENHO).to_csv(PASTA_SAIDA / "06_presenca_desempenho.csv", index=False)

    print("Gerando figura comparativa (boxplot suporte/confianca/lift)...")
    gerar_figura_boxplot(dfs, PASTA_SAIDA)

    print(f"\nPronto. Resultados em: {PASTA_SAIDA}")


if __name__ == "__main__":
    main()