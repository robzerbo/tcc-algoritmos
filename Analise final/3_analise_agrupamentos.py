import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats

pd.set_option("display.max_columns", 50)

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

def cluster_color_map(clusters):
    """Mapeia cada cluster (em ordem crescente) para uma cor fixa da paleta categórica."""
    clusters_sorted = sorted(clusters)
    if len(clusters_sorted) > len(CATEGORICAL):
        raise ValueError(
            f"Há {len(clusters_sorted)} clusters e a paleta fixa cobre {len(CATEGORICAL)}. "
            "Agrupe clusters residuais ou estenda a paleta manualmente."
        )
    return {c: CATEGORICAL[i] for i, c in enumerate(clusters_sorted)}


DATA_PATH = "matriz_aluno_habilidade_com_cluster.csv"

df = pd.read_csv(DATA_PATH, sep=None, engine="python")
df["CLUSTER"] = df["CLUSTER"].astype("Int64")

print(df.shape)
df.head()

cluster_sizes = df["CLUSTER"].value_counts().sort_index()
cluster_pct = (cluster_sizes / cluster_sizes.sum() * 100).round(1)

color_map = cluster_color_map(cluster_sizes.index.tolist())

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(
    cluster_sizes.index.astype(str),
    cluster_sizes.values,
    color=[color_map[c] for c in cluster_sizes.index],
    width=0.6,
)
for bar, pct in zip(bars, cluster_pct.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{pct}%",
            ha="center", va="bottom", fontsize=9, color=INK)

ax.set_xlabel("Cluster")
ax.set_ylabel("Nº de candidatos")
ax.set_title("Tamanho de cada cluster")
ax.grid(axis="x", visible=False)
plt.tight_layout()
plt.show()

pd.DataFrame({"n": cluster_sizes, "%": cluster_pct})

NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]
NOTAS_LABEL = {
    "NU_NOTA_CN": "Ciências da Natureza",
    "NU_NOTA_CH": "Ciências Humanas",
    "NU_NOTA_LC": "Linguagens e Códigos",
    "NU_NOTA_MT": "Matemática",
    "NU_NOTA_REDACAO": "Redação",
}

clusters_sorted = sorted(df["CLUSTER"].dropna().unique())
color_map = cluster_color_map(clusters_sorted)

fig, axes = plt.subplots(1, len(NOTAS), figsize=(4 * len(NOTAS), 4.5), sharey=False)
for ax, nota in zip(axes, NOTAS):
    data_por_cluster = [df.loc[df["CLUSTER"] == c, nota].dropna() for c in clusters_sorted]
    bp = ax.boxplot(
        data_por_cluster,
        labels=[str(c) for c in clusters_sorted],
        patch_artist=True,
        widths=0.55,
        medianprops=dict(color=INK, linewidth=1.5),
        flierprops=dict(marker="o", markersize=3, markerfacecolor=INK_MUTED, markeredgecolor="none"),
    )
    for patch, c in zip(bp["boxes"], clusters_sorted):
        patch.set_facecolor(color_map[c])
        patch.set_alpha(0.85)
        patch.set_edgecolor(INK)
        patch.set_linewidth(0.8)
    ax.set_title(NOTAS_LABEL[nota], fontsize=10)
    ax.set_xlabel("Cluster")
    ax.grid(axis="x", visible=False)

axes[0].set_ylabel("Nota")
plt.tight_layout()
plt.show()

Q_COLS = [c for c in df.columns if c.startswith("Q0") and len(c) == 4]
clusters_sorted = sorted(df["CLUSTER"].dropna().unique())

N_POR_LINHA = 5
n_linhas = int(np.ceil(len(Q_COLS) / N_POR_LINHA))
fig, axes = plt.subplots(n_linhas, N_POR_LINHA, figsize=(4.2 * N_POR_LINHA, 3.6 * n_linhas))
axes = axes.flatten()

last_im = None
for ax, q in zip(axes, Q_COLS):
    categorias = sorted(df[q].dropna().unique())  # categorias reais da base, sem conversão
    tab = pd.crosstab(df["CLUSTER"], df[q], normalize="index") * 100
    tab = tab.reindex(index=clusters_sorted, columns=categorias, fill_value=0)

    im = ax.imshow(tab.values, cmap=SEQ_BLUE, vmin=0, vmax=100, aspect="auto")
    last_im = im

    ax.set_xticks(range(len(categorias)))
    ax.set_xticklabels(categorias, fontsize=8)
    ax.set_yticks(range(len(clusters_sorted)))
    ax.set_yticklabels([str(c) for c in clusters_sorted], fontsize=8)
    ax.set_title(q, fontsize=10)

    # anota o % em cada célula quando a grade não fica poluída demais
    if tab.shape[1] <= 10:
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                valor = tab.values[i, j]
                cor_texto = "white" if valor > 55 else INK
                ax.text(j, i, f"{valor:.0f}", ha="center", va="center", fontsize=6, color=cor_texto)

# esconde eixos sobrando quando Q_COLS não preenche a grade toda
for ax in axes[len(Q_COLS):]:
    ax.set_visible(False)

fig.suptitle("Perfil socioeconômico por cluster — % de respondentes por categoria em cada pergunta",
              y=1.005, fontsize=13)
fig.subplots_adjust(right=0.9, top=0.95, hspace=0.7, wspace=0.5)
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
fig.colorbar(last_im, cax=cbar_ax, label="% dentro do cluster")
plt.show()

DEMOGRAFICAS = {
    "TP_SEXO": "Sexo",
    "TP_COR_RACA": "Cor/raça (código)",
    "TP_ESCOLA": "Tipo de escola (código)",
    "TP_ESTADO_CIVIL": "Estado civil (código)",
}

def crosstab_100(df, coluna, cluster_col="CLUSTER", max_categorias=8):
    serie = df[coluna].astype("category")
    top = serie.value_counts().index[: max_categorias - 1]
    serie_agrupada = serie.where(serie.isin(top), other="Outros")
    tab = pd.crosstab(df[cluster_col], serie_agrupada, normalize="index") * 100
    return tab.reindex(sorted(tab.index), axis=0)

fig, axes = plt.subplots(1, len(DEMOGRAFICAS), figsize=(5 * len(DEMOGRAFICAS), 5), sharey=True)
for ax, (col, label) in zip(axes, DEMOGRAFICAS.items()):
    tab = crosstab_100(df, col)
    bottom = np.zeros(len(tab))
    for i, categoria in enumerate(tab.columns):
        ax.bar(tab.index.astype(str), tab[categoria], bottom=bottom,
               color=CATEGORICAL[i % len(CATEGORICAL)], label=str(categoria), width=0.65,
               edgecolor="white", linewidth=1)
        bottom += tab[categoria].values
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Cluster")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    ax.grid(axis="x", visible=False)

axes[0].set_ylabel("% dentro do cluster")
plt.tight_layout()
plt.show()

AREAS = ["LC", "CH", "CN", "MT"]
AREA_LABEL = {"LC": "Linguagens e Códigos", "CH": "Ciências Humanas",
              "CN": "Ciências da Natureza", "MT": "Matemática"}

def habilidade_num(col, prefixo):
    return int(col.replace(f"{prefixo}_H", ""))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for ax, area in zip(axes, AREAS):
    cols = [c for c in df.columns if c.startswith(f"{area}_H")]
    cols = sorted(cols, key=lambda c: habilidade_num(c, area))
    if not cols:
        ax.set_visible(False)
        continue
    taxa_acerto = df.groupby("CLUSTER")[cols].mean()

    im = ax.imshow(taxa_acerto.values, cmap=SEQ_BLUE, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace(f"{area}_H", "H") for c in cols], rotation=90, fontsize=7)
    ax.set_yticks(range(len(taxa_acerto)))
    ax.set_yticklabels([f"Cluster {c}" for c in taxa_acerto.index], fontsize=8)
    ax.set_title(AREA_LABEL[area], fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="% de acerto")

plt.tight_layout()
plt.show()

