import os
import re
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats

pd.set_option("display.max_columns", 50)

# ---------------------------------------------------------------------------
# Paleta e estilo (inalterados — mesma identidade visual de antes)
# ---------------------------------------------------------------------------

# Paleta categórica (ordem fixa — nunca "ciclar" além de 8 categorias)
CATEGORICAL = [
    "#2a78d6",  # azul
    "#eb6834",  # laranja
    "#1baf7a",  # água
    "#eda100",  # amarelo
    "#e87ba4",  # magenta
    "#008300",  # verde
    "#4a3aa7",  # violeta
    "#e34948",  # vermelho
]

# Cor fixa e neutra para o cluster de ruído (-1) do HDBSCAN.
# Fica de fora do "orçamento" da paleta categórica: o ruído não é mais uma
# categoria como as outras, é a ausência de categoria — por isso não deve
# competir por um matiz nem mudar de cor conforme os clusters testados mudam.
NOISE_COLOR = "#726f66"

# Rampa sequencial (um matiz só, claro -> escuro) para heatmaps de magnitude (0 a 1, contagens etc.)
SEQ_BLUE = mcolors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#2a78d6", "#1c5cab", "#0d366b"]
)

# Rampa divergente (para z-scores, algo pode ficar acima ou abaixo da média geral)
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "diverging_blue_red", ["#e34948", "#f0efec", "#2a78d6"]
)

INK = "#0b0b0b"
INK_MUTED = "#898781"
GRID = "#e1e0d9"

plt.rcParams.update({
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def cluster_label(c):
    """Rótulo legível para um cluster; -1 vira 'Ruído' em vez de um número solto."""
    return "Ruído" if c == -1 else f"Cluster {c}"


def assign_cluster_colors(clusters):
    """Mapeia cada cluster para uma cor fixa e consistente em todos os gráficos.

    O cluster -1 (ruído do HDBSCAN), quando presente, sempre recebe NOISE_COLOR
    e não consome uma posição da paleta categórica — os demais clusters recebem
    as cores de CATEGORICAL em ordem crescente.
    """
    clusters_sorted = sorted(clusters)
    non_noise = [c for c in clusters_sorted if c != -1]
    if len(non_noise) > len(CATEGORICAL):
        raise ValueError(
            f"Há {len(non_noise)} clusters (fora o ruído) e a paleta fixa cobre {len(CATEGORICAL)}. "
            "Agrupe clusters residuais ou estenda a paleta manualmente."
        )
    color_map = {c: CATEGORICAL[i] for i, c in enumerate(non_noise)}
    if -1 in clusters_sorted:
        color_map[-1] = NOISE_COLOR
    return color_map


def slugify(texto):
    """'Ciências da Natureza' -> 'ciencias_da_natureza' (para nome de arquivo)."""
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    texto = re.sub(r"[^\w\s-]", "", texto).strip().lower()
    return re.sub(r"[\s-]+", "_", texto)


# ---------------------------------------------------------------------------
# Onde os gráficos e os CSVs são salvos
# ---------------------------------------------------------------------------
#
# Cada gráfico é salvo INDIVIDUALMENTE (um arquivo .png por gráfico, pronto
# para colocar na monografia) dentro de OUTPUT_DIR. Cada tabela é salva em
# CSV dentro de CSV_DIR, com valores brutos (contagens) e percentuais lado a
# lado, para poder citar números exatos no texto sem precisar reabrir o
# notebook. Nada é aberto em tela durante a execução — o script só desenha
# ou calcula, salva e fecha.
OUTPUT_DIR = "graficos"
CSV_DIR = "csv_exports"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

FIG_DPI = 200  # qualidade boa o bastante para impressão/monografia


def save_fig(fig, nome_arquivo):
    caminho = os.path.join(OUTPUT_DIR, nome_arquivo)
    # bbox_inches="tight" garante que a legenda/colorbar, mesmo quando ficam
    # fora da área dos eixos, sejam incluídas no arquivo salvo.
    fig.savefig(caminho, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"salvo: {caminho}")


def save_csv(df_out, nome_arquivo, index=True):
    caminho = os.path.join(CSV_DIR, nome_arquivo)
    df_out.to_csv(caminho, index=index, float_format="%.4f")
    print(f"csv salvo: {caminho}")


# ---------------------------------------------------------------------------
# Carga dos dados
# ---------------------------------------------------------------------------
DATA_PATH = "matriz_aluno_habilidade_com_cluster.csv"
df = pd.read_csv(DATA_PATH, sep=None, engine="python")
df["CLUSTER"] = df["CLUSTER"].astype("Int64")

print(df.shape)
df.head()

# Ordem e cores de cluster calculadas uma única vez e reaproveitadas em todos
# os gráficos abaixo, para que um mesmo cluster tenha sempre a mesma cor.
CLUSTERS_ORDER = sorted(df["CLUSTER"].dropna().unique())
CLUSTER_COLORS = assign_cluster_colors(CLUSTERS_ORDER)

DEFAULT_KIND = "line"  # "line" (padrão, pedido pela Luciana) ou "heatmap"


def _legend_below(ax, ncol=None, y=-0.16):
    """Legenda centralizada abaixo do gráfico — mesmo padrão em todo o script."""
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol or min(len(CLUSTERS_ORDER), 4),
        frameon=False, fontsize=8,
    )


# ---------------------------------------------------------------------------
# 1) Tamanho de cada cluster
# ---------------------------------------------------------------------------
def plot_tamanho_clusters(df, cluster_col="CLUSTER"):
    cluster_sizes = df[cluster_col].value_counts().sort_index()
    cluster_pct = (cluster_sizes / cluster_sizes.sum() * 100).round(1)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(
        [cluster_label(c) for c in cluster_sizes.index],
        cluster_sizes.values,
        color=[CLUSTER_COLORS[c] for c in cluster_sizes.index],
        width=0.6,
    )
    for bar, pct in zip(bars, cluster_pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{pct}%",
                ha="center", va="bottom", fontsize=9, color=INK)

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Nº de candidatos")
    ax.set_title("Tamanho de cada cluster")
    ax.tick_params(axis="x", rotation=90 if len(CLUSTERS_ORDER) > 4 else 0)
    ax.grid(axis="x", visible=False)
    save_fig(fig, "01_tamanho_dos_clusters.png")

    return pd.DataFrame({"n": cluster_sizes, "%": cluster_pct})


def export_tamanho_clusters(df, cluster_col="CLUSTER"):
    """Mesma informação do gráfico 1, em CSV (n bruto + % por cluster)."""
    cluster_sizes = df[cluster_col].value_counts().sort_index()
    cluster_pct = (cluster_sizes / cluster_sizes.sum() * 100).round(2)
    out = pd.DataFrame({
        "cluster": [cluster_label(c) for c in cluster_sizes.index],
        "n_alunos": cluster_sizes.values,
        "pct_alunos": cluster_pct.values,
    })
    save_csv(out, "01_tamanho_dos_clusters.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 2) Notas por área (boxplot) — um arquivo por área
# ---------------------------------------------------------------------------
NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]
NOTAS_LABEL = {
    "NU_NOTA_CN": "Ciências da Natureza",
    "NU_NOTA_CH": "Ciências Humanas",
    "NU_NOTA_LC": "Linguagens e Códigos",
    "NU_NOTA_MT": "Matemática",
    "NU_NOTA_REDACAO": "Redação",
}


def plot_notas_por_area(df, notas=NOTAS, cluster_col="CLUSTER"):
    for nota in notas:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        data_por_cluster = [df.loc[df[cluster_col] == c, nota].dropna() for c in CLUSTERS_ORDER]

        bp = ax.boxplot(
            data_por_cluster,
            tick_labels=[cluster_label(c) for c in CLUSTERS_ORDER],
            patch_artist=True,
            widths=0.55,
            medianprops=dict(color=INK, linewidth=1.5),
            flierprops=dict(marker="o", markersize=3, markerfacecolor=INK_MUTED, markeredgecolor="none"),
            meanline = True,
            showmeans = True
        )
        for patch, c in zip(bp["boxes"], CLUSTERS_ORDER):
            patch.set_facecolor(CLUSTER_COLORS[c])
            patch.set_alpha(0.85)
            patch.set_edgecolor(INK)
            patch.set_linewidth(0.8)

        ax.set_title(NOTAS_LABEL[nota], fontsize=11)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Nota")
        ax.tick_params(axis="x", rotation=90 if len(CLUSTERS_ORDER) > 4 else 0)
        ax.grid(axis="x", visible=False)
        save_fig(fig, f"02_notas_{slugify(NOTAS_LABEL[nota])}.png")


def export_notas_estatisticas(df, notas=NOTAS, cluster_col="CLUSTER"):
    """Estatísticas descritivas (média, mediana, desvio, quartis, min/max)
    de cada nota, por cluster — os números exatos por trás do boxplot."""
    linhas = []
    for nota in notas:
        for c in CLUSTERS_ORDER:
            serie = df.loc[df[cluster_col] == c, nota].dropna()
            linhas.append({
                "area": NOTAS_LABEL[nota],
                "cluster": cluster_label(c),
                "n": len(serie),
                "media": serie.mean(),
                "mediana": serie.median(),
                "desvio_padrao": serie.std(),
                "q1": serie.quantile(0.25),
                "q3": serie.quantile(0.75),
                "minimo": serie.min(),
                "maximo": serie.max(),
            })
    out = pd.DataFrame(linhas)
    save_csv(out, "02_notas_estatisticas_por_cluster.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 3) Perfil socioeconômico por cluster (Q1–Q25) — um arquivo por questão
# ---------------------------------------------------------------------------
#
# A Luciana pediu para trocar os heatmaps por gráficos de linha (uma cor por
# cluster, eixo X com as categorias A, B, C... e eixo Y com o valor/% —
# assim fica mais fácil ver "a barriga da curva" de cada cluster). As duas
# opções ficam disponíveis via `kind`: troque DEFAULT_KIND para "heatmap" a
# qualquer momento para comparar, mas o padrão pedido por ela é "line".

# Questões socioeconômicas 1 a 25 (gera os códigos e mantém só os que existem
# na base, então não depende de o dataset ter exatamente 25 colunas).
QUESTION_COLS = [f"Q{n:03d}" for n in range(1, 26) if f"Q{n:03d}" in df.columns]


def _crosstab_pct(df, coluna, cluster_col):
    """% de respondentes de cada categoria, dentro de cada cluster (soma 100% por linha)."""
    categorias = sorted(df[coluna].dropna().unique())
    tab = pd.crosstab(df[cluster_col], df[coluna], normalize="index") * 100
    tab = tab.reindex(index=CLUSTERS_ORDER, columns=categorias, fill_value=0)
    return tab, categorias


def plot_perfil_socioeconomico(df, cols=QUESTION_COLS, cluster_col="CLUSTER", kind=DEFAULT_KIND):
    """Um arquivo .png por questão (ex.: Q001, Q002, ...), comparando os clusters.

    kind="line": uma linha colorida por cluster (padrão pedido pela Luciana).
    kind="heatmap": grade cluster × categoria coloreada por %, como antes.
    """
    if kind not in ("line", "heatmap"):
        raise ValueError("kind precisa ser 'line' ou 'heatmap'")
    if not cols:
        print("Nenhuma coluna Q001..Q025 encontrada na base — nada a desenhar.")
        return

    for q in cols:
        tab, categorias = _crosstab_pct(df, q, cluster_col)

        fig, ax = plt.subplots(figsize=(6, 4.3))
        if kind == "heatmap":
            im = ax.imshow(tab.values, cmap=SEQ_BLUE, vmin=0, vmax=100, aspect="auto")
            ax.set_xticks(range(len(categorias)))
            ax.set_xticklabels(categorias, fontsize=9)
            ax.set_yticks(range(len(CLUSTERS_ORDER)))
            ax.set_yticklabels([cluster_label(c) for c in CLUSTERS_ORDER], fontsize=9)
            if tab.shape[1] <= 10:
                for i in range(tab.shape[0]):
                    for j in range(tab.shape[1]):
                        valor = tab.values[i, j]
                        cor_texto = "white" if valor > 55 else INK
                        ax.text(j, i, f"{valor:.0f}", ha="center", va="center", fontsize=7, color=cor_texto)
            fig.colorbar(im, ax=ax, label="% dentro do cluster")
        else:  # line
            x = range(len(categorias))
            for c in CLUSTERS_ORDER:
                ax.plot(
                    x, tab.loc[c].values,
                    color=CLUSTER_COLORS[c], linewidth=2, marker="o",
                    markersize=5, markeredgewidth=0, label=cluster_label(c),
                )
            ax.set_xticks(list(x))
            ax.set_xticklabels(categorias, fontsize=9)
            ax.set_ylim(0, max(100, tab.values.max() * 1.1))
            ax.set_ylabel("% dentro do cluster")
            ax.grid(axis="x", visible=False)
            _legend_below(ax)

        ax.set_title(q, fontsize=11)
        save_fig(fig, f"03_socioeconomico_{q}_{kind}.png")


def export_perfil_socioeconomico_csv(df, cols=QUESTION_COLS, cluster_col="CLUSTER"):
    """Contagem bruta (n) + % dentro do cluster, para cada categoria de cada
    questão socioeconômica — os números exatos por trás dos gráficos de linha."""
    if not cols:
        print("Nenhuma coluna Q001..Q025 encontrada na base — nada a exportar.")
        return None

    linhas = []
    for q in cols:
        contagem = pd.crosstab(df[cluster_col], df[q]).reindex(CLUSTERS_ORDER, fill_value=0)
        pct = (pd.crosstab(df[cluster_col], df[q], normalize="index") * 100).reindex(CLUSTERS_ORDER, fill_value=0)
        for c in CLUSTERS_ORDER:
            for categoria in contagem.columns:
                linhas.append({
                    "questao": q,
                    "categoria": categoria,
                    "cluster": cluster_label(c),
                    "n": int(contagem.loc[c, categoria]),
                    "pct_dentro_do_cluster": round(pct.loc[c, categoria], 2),
                })
    out = pd.DataFrame(linhas)
    save_csv(out, "03_perfil_socioeconomico_bruto_e_pct.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 4) Variáveis demográficas — um arquivo por variável
# ---------------------------------------------------------------------------
# A Luciana sugeriu trocar o gráfico de estado civil pelo de região do país
# (estado civil quase não varia nessa amostra — a maioria é solteira, por
# serem adolescentes). A coluna de UF confirmada é SG_UF_PROVA.
REGIAO_COL = "SG_UF_PROVA"
DEMOGRAFICAS = {
    "TP_SEXO": "Sexo",
    "TP_COR_RACA": "Cor/raça (código)",
    "TP_ESCOLA": "Tipo de escola (código)",
    REGIAO_COL: "UF da prova",
}


def crosstab_100(df, coluna, cluster_col="CLUSTER", max_categorias=8):
    serie = df[coluna].astype("category")
    top = serie.value_counts().index[: max_categorias - 1]
    serie_agrupada = serie.where(serie.isin(top), other="Outros")
    tab = pd.crosstab(df[cluster_col], serie_agrupada, normalize="index") * 100
    return tab.reindex(CLUSTERS_ORDER, axis=0)


def plot_demograficas(df, demograficas=DEMOGRAFICAS, cluster_col="CLUSTER"):
    for col, label in demograficas.items():
        tab = crosstab_100(df, col, cluster_col)

        fig, ax = plt.subplots(figsize=(6, 5))
        bottom = np.zeros(len(tab))
        for i, categoria in enumerate(tab.columns):
            ax.bar([cluster_label(c) for c in tab.index], tab[categoria], bottom=bottom,
                   color=CATEGORICAL[i % len(CATEGORICAL)], label=str(categoria), width=0.65,
                   edgecolor="white", linewidth=1)
            bottom += tab[categoria].values

        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Cluster")
        ax.set_ylabel("% dentro do cluster")
        ax.tick_params(axis="x", rotation=90 if len(CLUSTERS_ORDER) > 4 else 0)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
        ax.grid(axis="x", visible=False)
        save_fig(fig, f"04_demografico_{slugify(label)}.png")


def export_demograficas_csv(df, demograficas=DEMOGRAFICAS, cluster_col="CLUSTER", max_categorias=8):
    """Contagem bruta (n) + % dentro do cluster para cada variável demográfica."""
    linhas = []
    for col, label in demograficas.items():
        serie = df[col].astype("category")
        top = serie.value_counts().index[: max_categorias - 1]
        serie_agrupada = serie.where(serie.isin(top), other="Outros")

        contagem = pd.crosstab(df[cluster_col], serie_agrupada).reindex(CLUSTERS_ORDER, fill_value=0)
        pct = (pd.crosstab(df[cluster_col], serie_agrupada, normalize="index") * 100).reindex(CLUSTERS_ORDER, fill_value=0)

        for c in CLUSTERS_ORDER:
            for categoria in contagem.columns:
                linhas.append({
                    "variavel": label,
                    "categoria": str(categoria),
                    "cluster": cluster_label(c),
                    "n": int(contagem.loc[c, categoria]),
                    "pct_dentro_do_cluster": round(pct.loc[c, categoria], 2),
                })
    out = pd.DataFrame(linhas)
    save_csv(out, "04_demografico_bruto_e_pct.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 5) Acertos por habilidade — um arquivo por área
# ---------------------------------------------------------------------------
AREAS = ["LC", "CH", "CN", "MT"]
AREA_LABEL = {"LC": "Linguagens e Códigos", "CH": "Ciências Humanas",
              "CN": "Ciências da Natureza", "MT": "Matemática"}


def habilidade_num(col, prefixo):
    return int(col.replace(f"{prefixo}_H", ""))


def plot_habilidades(df, areas=AREAS, cluster_col="CLUSTER", kind=DEFAULT_KIND):
    """Um arquivo .png por área (LC, CH, CN, MT), comparando os clusters.

    kind="line": uma linha colorida por cluster (padrão pedido pela Luciana).
    kind="heatmap": grade cluster × habilidade coloreada por % de acerto, como antes.
    """
    if kind not in ("line", "heatmap"):
        raise ValueError("kind precisa ser 'line' ou 'heatmap'")

    for area in areas:
        cols = [c for c in df.columns if c.startswith(f"{area}_H")]
        cols = sorted(cols, key=lambda c: habilidade_num(c, area))
        if not cols:
            print(f"Nenhuma coluna de habilidade encontrada para a área {area} — pulando.")
            continue

        # % de acerto (0 a 100) por cluster — mesma escala nas duas variantes.
        taxa_acerto = df.groupby(cluster_col)[cols].mean().reindex(CLUSTERS_ORDER) * 100
        labels_x = [c.replace(f"{area}_H", "H") for c in cols]

        fig, ax = plt.subplots(figsize=(9, 5))
        if kind == "heatmap":
            im = ax.imshow(taxa_acerto.values, cmap=SEQ_BLUE, vmin=0, vmax=100, aspect="auto")
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(labels_x, rotation=90, fontsize=8)
            ax.set_yticks(range(len(taxa_acerto)))
            ax.set_yticklabels([cluster_label(c) for c in taxa_acerto.index], fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8, label="% de acerto")
        else:  # line
            x = range(len(cols))
            for c in CLUSTERS_ORDER:
                ax.plot(
                    x, taxa_acerto.loc[c].values,
                    color=CLUSTER_COLORS[c], linewidth=2, marker="o",
                    markersize=4, markeredgewidth=0, label=cluster_label(c),
                )
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels_x, rotation=90, fontsize=8)
            ax.set_ylim(0, 100)
            ax.set_ylabel("% de acerto")
            ax.grid(axis="x", visible=False)
            _legend_below(ax, y=-0.22)

        ax.set_title(AREA_LABEL[area], fontsize=11)
        save_fig(fig, f"05_habilidades_{slugify(AREA_LABEL[area])}_{kind}.png")


# ---------------------------------------------------------------------------
# Exportação de CSVs — parte nova, pedida para comparar clusters com precisão
# ---------------------------------------------------------------------------
#
# Os gráficos acima ilustram a diferença entre clusters visualmente, mas para
# escrever o texto com precisão ("a habilidade X tem Y% de acerto no cluster
# A contra Z% no cluster B, diferença estatisticamente significativa") é
# melhor ter os números exatos — em contagem bruta e em percentual — numa
# tabela. As funções abaixo geram isso em CSV, reaproveitando os mesmos
# cálculos que já alimentam os gráficos, e acrescentam duas coisas que os
# gráficos não mostram: um teste de significância (qui-quadrado) e um
# tamanho de efeito (Cramér's V) por habilidade, e dois recortes prontos
# (ranking de disparidade e perfil de assinatura por cluster) para facilitar
# a escrita da seção de caracterização dos clusters.

def cramers_v(tabela_contingencia):
    """Tamanho de efeito para associação entre duas variáveis categóricas
    (aqui: uma habilidade binária x o cluster). 0 = nenhuma associação entre
    pertencer a um cluster e acertar/errar aquela habilidade; valores mais
    altos (até 1) = associação mais forte."""
    chi2_stat, _, _, _ = stats.chi2_contingency(tabela_contingencia, correction=False)
    n = tabela_contingencia.values.sum()
    r, k = tabela_contingencia.shape
    if n == 0 or min(r - 1, k - 1) == 0:
        return np.nan
    return np.sqrt((chi2_stat / n) / min(r - 1, k - 1))


def export_habilidades_detalhado(df, areas=AREAS, cluster_col="CLUSTER"):
    """O pedido central: uma linha por habilidade, com % de acerto E n bruto
    (acertos e total de alunos) por cluster, % de acerto global, o gap entre
    o cluster de maior e o de menor acerto (em pontos percentuais), e um
    teste de qui-quadrado + Cramér's V dizendo se essa diferença é
    estatisticamente significativa e o quão forte ela é.

    Gera um CSV por área e um CSV único com todas as áreas juntas (mais fácil
    de ordenar/filtrar depois, por exemplo no Excel).
    """
    todas_linhas = []
    tabelas_por_area = {}

    for area in areas:
        cols = [c for c in df.columns if c.startswith(f"{area}_H")]
        cols = sorted(cols, key=lambda c: habilidade_num(c, area))
        if not cols:
            continue

        linhas_area = []
        for col in cols:
            linha = {"area": AREA_LABEL[area], "habilidade": col.replace(f"{area}_H", "H")}

            pcts = {}
            for c in CLUSTERS_ORDER:
                sub = df.loc[df[cluster_col] == c, col]
                n_total = int(sub.notna().sum())
                n_acertos = int(sub.sum())
                pct = 100 * n_acertos / n_total if n_total else np.nan
                pcts[c] = pct
                linha[f"{cluster_label(c)}_n_acertos"] = n_acertos
                linha[f"{cluster_label(c)}_n_total"] = n_total
                linha[f"{cluster_label(c)}_pct_acerto"] = round(pct, 2) if pd.notna(pct) else np.nan

            n_total_global = int(df[col].notna().sum())
            pct_global = 100 * df[col].sum() / n_total_global if n_total_global else np.nan
            linha["global_pct_acerto"] = round(pct_global, 2) if pd.notna(pct_global) else np.nan

            valores_pct = [v for v in pcts.values() if pd.notna(v)]
            linha["gap_pontos_percentuais"] = (
                round(max(valores_pct) - min(valores_pct), 2) if len(valores_pct) > 1 else np.nan
            )

            # Significância: tabela de contingência cluster x acerto (0/1).
            tabela = pd.crosstab(df[cluster_col], df[col])
            chi2_stat, p_valor, v_cramer = np.nan, np.nan, np.nan
            if tabela.shape[0] > 1 and tabela.shape[1] > 1:
                try:
                    chi2_stat, p_valor, _, _ = stats.chi2_contingency(tabela, correction=False)
                    v_cramer = cramers_v(tabela)
                except ValueError:
                    pass
            linha["chi2"] = round(chi2_stat, 2) if pd.notna(chi2_stat) else np.nan
            linha["p_valor"] = p_valor
            linha["cramers_v"] = round(v_cramer, 4) if pd.notna(v_cramer) else np.nan

            linhas_area.append(linha)
            todas_linhas.append(linha)

        tabela_area = pd.DataFrame(linhas_area)
        tabelas_por_area[area] = tabela_area
        save_csv(tabela_area, f"05_habilidades_detalhado_{slugify(AREA_LABEL[area])}.csv", index=False)

    tabela_geral = pd.DataFrame(todas_linhas)
    save_csv(tabela_geral, "05_habilidades_detalhado_todas_areas.csv", index=False)
    return tabela_geral, tabelas_por_area


def export_media_habilidades_por_area(df, areas=AREAS, cluster_col="CLUSTER"):
    """'Uma média geral das habilidades de cada área', por cluster: pega a %
    de acerto de cada habilidade daquela área e tira a média simples entre
    as habilidades, por cluster — mais a média global (todos os alunos,
    todos os clusters) como referência de comparação."""
    linhas = []
    for area in areas:
        cols = [c for c in df.columns if c.startswith(f"{area}_H")]
        if not cols:
            continue

        taxa_por_cluster = df.groupby(cluster_col)[cols].mean().reindex(CLUSTERS_ORDER) * 100
        media_por_cluster = taxa_por_cluster.mean(axis=1)  # média das habilidades, por cluster
        media_global = df[cols].mean().mean() * 100

        for c in CLUSTERS_ORDER:
            linhas.append({
                "area": AREA_LABEL[area],
                "cluster": cluster_label(c),
                "n_habilidades_na_area": len(cols),
                "media_pct_acerto_da_area": round(media_por_cluster.loc[c], 2),
            })
        linhas.append({
            "area": AREA_LABEL[area],
            "cluster": "Global (todos)",
            "n_habilidades_na_area": len(cols),
            "media_pct_acerto_da_area": round(media_global, 2),
        })

    out = pd.DataFrame(linhas)
    save_csv(out, "06_media_habilidades_por_area_e_cluster.csv", index=False)
    return out


def export_ranking_disparidade_habilidades(tabela_geral, top_n=30):
    """Ordena as habilidades pelo gap (em pontos percentuais) entre o cluster
    de maior e o de menor acerto — direto pra apontar, no texto, quais
    habilidades mais diferenciam os perfis encontrados. Use top_n=None para
    exportar a lista inteira em vez de só as top_n."""
    out = tabela_geral.sort_values("gap_pontos_percentuais", ascending=False).reset_index(drop=True)
    if top_n:
        out = out.head(top_n)
    save_csv(out, "07_ranking_disparidade_habilidades.csv", index=False)
    return out


def export_perfil_assinatura_clusters(tabela_geral, top_n=10):
    """Para cada cluster: as habilidades onde ele mais se destaca ACIMA da
    média global (pontos fortes / "assinatura" do perfil) e as que ele mais
    fica ABAIXO da média global (pontos fracos). Ajuda a caracterizar/nomear
    cada cluster no texto sem precisar vasculhar a tabela completa."""
    linhas = []
    for c in CLUSTERS_ORDER:
        col_pct = f"{cluster_label(c)}_pct_acerto"
        if col_pct not in tabela_geral.columns:
            continue

        diff = tabela_geral[["area", "habilidade", col_pct, "global_pct_acerto"]].copy()
        diff["diferenca_vs_global"] = diff[col_pct] - diff["global_pct_acerto"]

        fortes = diff.sort_values("diferenca_vs_global", ascending=False).head(top_n)
        for _, r in fortes.iterrows():
            linhas.append({
                "cluster": cluster_label(c), "tipo": "ponto_forte", "area": r["area"],
                "habilidade": r["habilidade"], "pct_acerto_cluster": r[col_pct],
                "pct_acerto_global": r["global_pct_acerto"], "diferenca_pp": round(r["diferenca_vs_global"], 2),
            })

        fracos = diff.sort_values("diferenca_vs_global", ascending=True).head(top_n)
        for _, r in fracos.iterrows():
            linhas.append({
                "cluster": cluster_label(c), "tipo": "ponto_fraco", "area": r["area"],
                "habilidade": r["habilidade"], "pct_acerto_cluster": r[col_pct],
                "pct_acerto_global": r["global_pct_acerto"], "diferenca_pp": round(r["diferenca_vs_global"], 2),
            })

    out = pd.DataFrame(linhas)
    save_csv(out, "08_perfil_assinatura_por_cluster.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Executa tudo e salva cada gráfico em graficos/ e cada tabela em csv_exports/
# ---------------------------------------------------------------------------
resumo_clusters = plot_tamanho_clusters(df)
print(resumo_clusters)
export_tamanho_clusters(df)

plot_notas_por_area(df)
export_notas_estatisticas(df)

plot_perfil_socioeconomico(df, kind=DEFAULT_KIND)
export_perfil_socioeconomico_csv(df)

plot_demograficas(df)
export_demograficas_csv(df)

plot_habilidades(df, kind=DEFAULT_KIND)
tabela_geral_habilidades, _ = export_habilidades_detalhado(df)
export_media_habilidades_por_area(df)
export_ranking_disparidade_habilidades(tabela_geral_habilidades, top_n=30)
export_perfil_assinatura_clusters(tabela_geral_habilidades, top_n=10)

# Para gerar também a versão em heatmap (fica em arquivos separados, não
# sobrescreve os de linha — o nome do arquivo já indica o tipo):
# plot_perfil_socioeconomico(df, kind="heatmap")
# plot_habilidades(df, kind="heatmap")

print(f"\nTodos os gráficos foram salvos em: {os.path.abspath(OUTPUT_DIR)}")
print(f"Todos os CSVs foram salvos em: {os.path.abspath(CSV_DIR)}")