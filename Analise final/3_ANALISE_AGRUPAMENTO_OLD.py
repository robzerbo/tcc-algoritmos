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
# Onde os gráficos são salvos
# ---------------------------------------------------------------------------
#
# Cada gráfico é salvo INDIVIDUALMENTE (um arquivo .png por gráfico, pronto
# para colocar na monografia) dentro desta pasta. Nada é aberto em tela
# durante a execução — o script só desenha, salva e fecha cada figura.

OUTPUT_DIR = "graficos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FIG_DPI = 200  # qualidade boa o bastante para impressão/monografia


def save_fig(fig, nome_arquivo):
    caminho = os.path.join(OUTPUT_DIR, nome_arquivo)
    # bbox_inches="tight" garante que a legenda/colorbar, mesmo quando ficam
    # fora da área dos eixos, sejam incluídas no arquivo salvo.
    fig.savefig(caminho, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"salvo: {caminho}")


# ---------------------------------------------------------------------------
# Carga dos dados
# ---------------------------------------------------------------------------

DATA_PATH = "M_FTM_C.csv"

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
    serie = df[coluna]
    contagem = serie.value_counts()
    top = contagem.index[: max_categorias - 1]
    if len(contagem) > len(top):
        serie_agrupada = serie.where(serie.isin(top), other="Outros")
    else:
        serie_agrupada = serie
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
# Executa tudo e salva cada gráfico em graficos_tcc/
# ---------------------------------------------------------------------------

resumo_clusters = plot_tamanho_clusters(df)
print(resumo_clusters)

plot_notas_por_area(df)
plot_perfil_socioeconomico(df, kind=DEFAULT_KIND)
plot_demograficas(df)
plot_habilidades(df, kind=DEFAULT_KIND)

# Para gerar também a versão em heatmap (fica em arquivos separados, não
# sobrescreve os de linha — o nome do arquivo já indica o tipo):
# plot_perfil_socioeconomico(df, kind="heatmap")
# plot_habilidades(df, kind="heatmap")

print(f"\nTodos os gráficos foram salvos em: {os.path.abspath(OUTPUT_DIR)}")