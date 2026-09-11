"""
analisar_clusters_hdbscan.py

Le o CSV de regras rotuladas por cluster (colunas: antecedents, consequents,
support, confidence, lift, CLUSTER) e gera, na pasta de saida:

  1. tabela_tamanho_clusters.csv   - tamanho de cada cluster (incl. ruido -1),
                                      suporte/confianca/lift medios
  2. tabela_frequencia_habilidades.csv - frequencia absoluta e relativa de cada
                                      habilidade em cada cluster (formato longo)
  3. tabela_frequencia_habilidades_pivot.csv - mesma info em formato largo
                                      (habilidade x cluster), so freq. relativa,
                                      pronta pra virar tabela do texto
  1. fig_tabela_tamanho_clusters.png - tabela (imagem, estilo artigo cientifico)
                                      com tamanho de cada cluster (incl. ruido -1)
                                      e suporte/confianca/lift medios
  2. tabela_frequencia_habilidades.csv - frequencia absoluta e relativa de cada
                                      habilidade em cada cluster (formato longo)
  3. tabela_frequencia_habilidades_pivot.csv - mesma info em formato largo
                                      (habilidade x cluster), so freq. relativa,
                                      pronta pra virar tabela do texto
  4. fig_tamanho_clusters.png      - grafico de barras dos tamanhos de cluster
  5. fig_frequencia_habilidades.png - heatmap habilidade x cluster (freq. relativa)
  6. fig_metricas_medias.png       - suporte/confianca/lift medios por cluster

Uso:
    Ajuste CAMINHO_CSV e PASTA_SAIDA logo abaixo e rode:
    python3 analisar_clusters_hdbscan.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Configuracao — edite aqui em vez de passar argumentos na linha de comando
# ---------------------------------------------------------------------------
CAMINHO_CSV = "resultado_hdbscan.csv"
PASTA_SAIDA = "analise"

# ---------------------------------------------------------------------------
# Paleta (extraida de dataviz/references/palette.md — ja validada para
# distincao de cor sob daltonismo; usada como veio, sem reordenar)
# ---------------------------------------------------------------------------
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
CINZA_RUIDO = "#a9a7a0"
AZUL_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#0d366b"]
BRANCO_AMARELO_VERMELHO = ["#ffffff", "#fff2b8", "#ffd400", "#f4a641", "#e34948", "#a3201f"]
TINTA_PRIMARIA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
TINTA_MUTED = "#898781"
GRADE = "#e1e0d9"
EIXO = "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": EIXO,
    "axes.labelcolor": TINTA_SECUNDARIA,
    "text.color": TINTA_PRIMARIA,
    "xtick.color": TINTA_SECUNDARIA,
    "ytick.color": TINTA_SECUNDARIA,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

AREA_ORDEM = ["CH", "LC", "MT", "CN"]
AREA_NOME = {"CH": "Ciências Humanas", "LC": "Linguagens e Códigos",
             "MT": "Matemática", "CN": "Ciências da Natureza"}


def carregar(caminho_csv):
    df = pd.read_csv(caminho_csv)
    esperado = {"antecedents", "consequents", "support", "confidence", "lift", "CLUSTER"}
    faltando = esperado - set(df.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes no CSV: {faltando}")

    def extrair_habilidades(texto):
        if pd.isna(texto):
            return []
        return [h.strip() for h in str(texto).split(",") if h.strip()]

    df["_antecedentes"] = df["antecedents"].apply(extrair_habilidades)
    df["_consequentes"] = df["consequents"].apply(extrair_habilidades)
    df["_habilidades"] = df.apply(
        lambda r: sorted(set(r["_antecedentes"]) | set(r["_consequentes"])), axis=1
    )
    return df


def rotulo_cluster(c):
    return "Ruído (-1)" if c == -1 else f"Cluster {c}"


# ---------------------------------------------------------------------------
# Tabela 1 — tamanho dos clusters + metricas medias
# ---------------------------------------------------------------------------
def tabela_tamanho_clusters(df):
    total = len(df)
    linhas = []
    for c, g in df.groupby("CLUSTER"):
        linhas.append({
            "CLUSTER": c,
            "rotulo": rotulo_cluster(c),
            "n_regras": len(g),
            "pct_regras": 100 * len(g) / total,
            "suporte_medio": g["support"].mean(),
            "confianca_media": g["confidence"].mean(),
            "lift_medio": g["lift"].mean(),
        })
    tab = pd.DataFrame(linhas)
    # ordena: clusters em ordem crescente, ruido por ultimo
    tab["_ordem"] = tab["CLUSTER"].apply(lambda c: (0, c) if c != -1 else (1, 0))
    tab = tab.sort_values("_ordem").drop(columns="_ordem").reset_index(drop=True)

    total_row = pd.DataFrame([{
        "CLUSTER": "total", "rotulo": "Total",
        "n_regras": total, "pct_regras": 100.0,
        "suporte_medio": df["support"].mean(),
        "confianca_media": df["confidence"].mean(),
        "lift_medio": df["lift"].mean(),
    }])
    return pd.concat([tab, total_row], ignore_index=True)


# ---------------------------------------------------------------------------
# Tabela 2 — frequencia de habilidades por cluster
# ---------------------------------------------------------------------------
def tabela_frequencia_habilidades(df, incluir_ruido=True):
    alvo = df if incluir_ruido else df[df["CLUSTER"] != -1]
    linhas = []
    for c, g in alvo.groupby("CLUSTER"):
        n_regras_cluster = len(g)
        contagem = {}
        for hs in g["_habilidades"]:
            for h in hs:
                contagem[h] = contagem.get(h, 0) + 1
        for h, n in contagem.items():
            linhas.append({
                "CLUSTER": c,
                "rotulo": rotulo_cluster(c),
                "area": h.split("_")[0],
                "habilidade": h,
                "n_regras_com_habilidade": n,
                "n_regras_cluster": n_regras_cluster,
                "freq_relativa": n / n_regras_cluster,
            })
    tab = pd.DataFrame(linhas)
    tab["area"] = pd.Categorical(tab["area"], categories=AREA_ORDEM, ordered=True)
    tab = tab.sort_values(["CLUSTER", "area", "freq_relativa"],
                           ascending=[True, True, False]).reset_index(drop=True)
    return tab


def pivot_frequencia(tab_longa, valor="freq_relativa"):
    piv = tab_longa.pivot_table(index="habilidade", columns="rotulo",
                                 values=valor, fill_value=0.0)
    # ordena linhas por area (extraida do nome) e depois por freq media desc
    area = piv.index.to_series().str.split("_").str[0]
    piv["_area"] = pd.Categorical(area, categories=AREA_ORDEM, ordered=True)
    piv["_media"] = piv.drop(columns="_area").mean(axis=1)
    piv = piv.sort_values(["_area", "_media"], ascending=[True, False])
    piv = piv.drop(columns=["_area", "_media"])
    return piv


# ---------------------------------------------------------------------------
# Figura 1 — tamanho dos clusters
# ---------------------------------------------------------------------------
def fig_tamanho_clusters(tab, caminho_saida):
    dados = tab[tab["CLUSTER"] != "total"].copy()
    cores = [CINZA_RUIDO if c == -1 else CATEGORICAL[i % len(CATEGORICAL)]
             for i, c in enumerate(dados["CLUSTER"])]
    # cor fixa por identidade do cluster (nao por posicao): ruido sempre cinza,
    # clusters 0..4 sempre nas mesmas cores
    cores = []
    for c in dados["CLUSTER"]:
        if c == -1:
            cores.append(CINZA_RUIDO)
        else:
            cores.append(CATEGORICAL[int(c) % len(CATEGORICAL)])

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    x = np.arange(len(dados))
    barras = ax.bar(x, dados["n_regras"], color=cores, width=0.62,
                     edgecolor="white", linewidth=0.5)

    ax.set_yscale("log")
    ax.set_ylabel("Nº de regras (escala log)")
    ax.set_xticks(x)
    ax.set_xticklabels(dados["rotulo"], rotation=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRADE, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)

    for xi, (n, pct) in zip(x, zip(dados["n_regras"], dados["pct_regras"])):
        ax.text(xi, n * 1.12, f"{n:,}".replace(",", ".") + f"\n({pct:.1f}%)",
                 ha="center", va="bottom", fontsize=8.5, color=TINTA_SECUNDARIA)

    ax.set_title("Tamanho dos clusters de regras (escala logarítmica)",
                  fontsize=11, color=TINTA_PRIMARIA, pad=14, loc="left")
    fig.tight_layout()
    fig.savefig(caminho_saida, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tabela 1 (imagem) — tamanho dos clusters + metricas medias
# Estilo "artigo cientifico" (tabela de tres linhas / booktabs): sem cor de
# fundo, sem linhas verticais, so regras horizontais (topo, sob o cabecalho,
# base), fonte serifada.
# ---------------------------------------------------------------------------
def fig_tabela_tamanho_clusters(tab, caminho_saida, casas_decimais=3):
    tab = tab.copy()
    for col in ["pct_regras", "suporte_medio", "confianca_media", "lift_medio"]:
        tab[col] = tab[col].round(casas_decimais)

    # cabecalhos em duas linhas — reduz a largura horizontal exigida por
    # coluna e evita colisao de texto entre colunas vizinhas
    colunas = ["Cluster", "Nº de\nregras", "% de\nregras",
               "Suporte\nmédio", "Confiança\nmédia", "Lift\nmédio"]
    linhas_txt = []
    for _, r in tab.iterrows():
        eh_ruido = r["rotulo"] == "Ruído (-1)"
        linhas_txt.append([
            r["rotulo"],
            f"{int(r['n_regras']):,}".replace(",", "."),
            f"{r['pct_regras']:.1f}%",
            "---" if eh_ruido else f"{r['suporte_medio']:.{casas_decimais}f}",
            "---" if eh_ruido else f"{r['confianca_media']:.{casas_decimais}f}",
            "---" if eh_ruido else f"{r['lift_medio']:.{casas_decimais}f}",
        ])

    n_linhas = len(linhas_txt)

    # coordenadas em POLEGADAS (mesma unidade da figura) — evita confundir
    # fracao de eixo (0..1) com altura de linha
    fig_w = 6.25
    margem_topo = 0.35
    altura_header = 0.30
    altura_linha = 0.34
    margem_base = 0.30
    fig_h = margem_topo + altura_header + n_linhas * altura_linha + margem_base

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)

    x_esq = 0.12
    x_dir = [2.00, 3.00, 4.00, 5.00, 6.00]

    y_regra_topo = fig_h - margem_topo * 0.35
    y_header = fig_h - margem_topo - altura_header * 0.3
    y_regra_sob_header = fig_h - margem_topo - altura_header

    with plt.rc_context({"font.family": "serif",
                          "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"]}):
        ax.text(x_esq, y_header, colunas[0], ha="left", va="center",
                 fontsize=10.5, fontweight="bold", color="black")
        for xc, rotulo_col in zip(x_dir, colunas[1:]):
            ax.text(xc, y_header, rotulo_col, ha="right", va="center",
                     fontsize=10.5, fontweight="bold", color="black", linespacing=1.15)

        for i, linha in enumerate(linhas_txt):
            y = y_regra_sob_header - (i + 0.62) * altura_linha
            rotulo = tab.iloc[i]["rotulo"]
            negrito = rotulo == "Total"
            peso = "bold" if negrito else "normal"

            # regra fina separando o ruido (nao e um cluster de fato) e
            # regra acima do total (linha de fechamento)
            if rotulo == "Ruído (-1)":
                y_regra = y_regra_sob_header - i * altura_linha
                ax.plot([0, fig_w], [y_regra, y_regra], color=GRADE, linewidth=0.7)
            if rotulo == "Total":
                y_regra = y_regra_sob_header - i * altura_linha
                ax.plot([0, fig_w], [y_regra, y_regra], color="black", linewidth=0.8)

            ax.text(x_esq, y, linha[0], ha="left", va="center",
                     fontsize=10, fontweight=peso, color="black")
            for xc, valor in zip(x_dir, linha[1:]):
                ax.text(xc, y, valor, ha="right", va="center",
                         fontsize=10, fontweight=peso, color="black")

        y_base = y_regra_sob_header - n_linhas * altura_linha

    ax.plot([0, fig_w], [y_regra_topo, y_regra_topo], color="black", linewidth=1.3)
    ax.plot([0, fig_w], [y_regra_sob_header, y_regra_sob_header], color="black", linewidth=0.8)
    ax.plot([0, fig_w], [y_base, y_base], color="black", linewidth=1.3)

    fig.savefig(caminho_saida)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figura 2 — heatmap de frequencia de habilidades
# ---------------------------------------------------------------------------
def fig_frequencia_habilidades(piv, caminho_saida, destaque=0.80):
    fig, ax = plt.subplots(figsize=(6.5, max(6, 0.28 * len(piv))), dpi=200)
    dados = piv.values
    im = ax.imshow(dados, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "branco_amarelo_vermelho", BRANCO_AMARELO_VERMELHO), vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(np.arange(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    ax.tick_params(axis="both", length=0)
    for edge in ax.spines.values():
        edge.set_visible(False)

    # linhas de grade sutis entre celulas (cinza, nao branco — celulas com
    # frequencia 0 tambem ficam brancas nesta paleta e precisam de borda visivel)
    ax.set_xticks(np.arange(-.5, piv.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, piv.shape[0], 1), minor=True)
    ax.grid(which="minor", color=GRADE, linewidth=0.8)
    ax.grid(which="major", visible=False)

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = dados[i, j]
            if v <= 0:
                # habilidade realmente nao aparece nesse cluster — marca
                # explicita em vez de deixar a celula muda
                ax.text(j, i, "NA", ha="center", va="center",
                         fontsize=6.5, color=TINTA_MUTED, style="italic")
                continue
            cor_texto = "white" if v > 0.62 else TINTA_PRIMARIA
            peso = "bold" if v >= destaque else "normal"
            ax.text(j, i, f"{v*100:.1f}", ha="center", va="center",
                     fontsize=6.7, color=cor_texto, fontweight=peso)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Frequência relativa na cluster (%)", fontsize=8.5, color=TINTA_SECUNDARIA)
    cbar.ax.tick_params(length=0, labelsize=7.5)
    cbar.set_ticks([0, .25, .5, .75, 1.0])
    cbar.set_ticklabels(["0", "25", "50", "75", "100"])

    ax.set_title(f"Frequência relativa de cada habilidade por cluster\n"
                  f"(negrito: ≥ {int(destaque*100)}% das regras do cluster)",
                  fontsize=10.5, color=TINTA_PRIMARIA, pad=12, loc="left")
    fig.tight_layout()
    fig.savefig(caminho_saida, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figura 3 — metricas medias (suporte / confianca / lift) por cluster
# ---------------------------------------------------------------------------
def fig_metricas_medias(tab, caminho_saida):
    dados = tab[tab["CLUSTER"] != "total"].copy()
    cores = [CINZA_RUIDO if c == -1 else CATEGORICAL[int(c) % len(CATEGORICAL)]
             for c in dados["CLUSTER"]]

    metricas = [("suporte_medio", "Suporte médio"),
                ("confianca_media", "Confiança média"),
                ("lift_medio", "Lift médio")]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=200)
    x = np.arange(len(dados))
    for ax, (col, titulo) in zip(axes, metricas):
        ax.bar(x, dados[col], color=cores, width=0.62, edgecolor="white", linewidth=0.5)
        ax.set_title(titulo, fontsize=10, color=TINTA_PRIMARIA, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(dados["rotulo"], rotation=45, ha="right", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRADE, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0)
        for xi, v in zip(x, dados[col]):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5,
                     color=TINTA_SECUNDARIA)
        if col == "lift_medio":
            ax.axhline(1.0, color=TINTA_MUTED, linewidth=0.8, linestyle="--")

    fig.suptitle("Métricas médias das regras por cluster", fontsize=11,
                  color=TINTA_PRIMARIA, x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(caminho_saida, bbox_inches="tight")
    plt.close(fig)


def main():
    caminho_csv = CAMINHO_CSV
    pasta_saida = PASTA_SAIDA
    os.makedirs(pasta_saida, exist_ok=True)

    df = carregar(caminho_csv)

    tab1 = tabela_tamanho_clusters(df)

    tab2_longa = tabela_frequencia_habilidades(df, incluir_ruido=True)
    tab2_longa.to_csv(os.path.join(pasta_saida, "tabela_frequencia_habilidades.csv"), index=False)

    tab2_sem_ruido = tab2_longa[tab2_longa["CLUSTER"] != -1]
    piv_freq = pivot_frequencia(tab2_sem_ruido, valor="freq_relativa")
    piv_freq.to_csv(os.path.join(pasta_saida, "tabela_frequencia_habilidades_pivot.csv"))

    fig_tabela_tamanho_clusters(tab1, os.path.join(pasta_saida, "fig_tabela_tamanho_clusters.png"))
    fig_tamanho_clusters(tab1, os.path.join(pasta_saida, "fig_tamanho_clusters.png"))
    fig_frequencia_habilidades(piv_freq, os.path.join(pasta_saida, "fig_frequencia_habilidades.png"))
    fig_metricas_medias(tab1, os.path.join(pasta_saida, "fig_metricas_medias.png"))

    print("Tabela 1 — tamanho dos clusters:")
    print(tab1.to_string(index=False))
    print()
    print(f"Arquivos gerados em: {os.path.abspath(pasta_saida)}")


if __name__ == "__main__":
    main()