"""
gerar_tabelas_cientificas.py

Script a parte de 'analisar_regras_locais.py'. Le os CSVs que aquele script
gera (pasta RESULTADO_ANALISE) e renderiza, em PNG, as tabelas no estilo
usado em artigos cientificos / ABNT: apenas linhas horizontais (regra de
topo, regra sob o cabecalho, regra de rodape -- nenhuma linha vertical),
tipografia serifada, legenda "Tabela N - titulo" ACIMA da tabela e nota de
fonte abaixo -- prontas para inserir como figura no texto da monografia.

Pre-requisito: rodar analisar_regras_locais.py antes (ou apontar
PASTA_ENTRADA para uma pasta com os mesmos 7 CSVs que ele gera).

Uso:
    python gerar_tabelas_cientificas.py

Dependencias: pandas, matplotlib (pip install pandas matplotlib)
"""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ #
# Configuracao editavel
# ------------------------------------------------------------------ #

# Pasta onde estao os CSVs gerados por analisar_regras_locais.py
PASTA_ENTRADA = Path("RESULTADO_ANALISE")

# Pasta onde as imagens das tabelas serao salvas (criada se nao existir)
PASTA_SAIDA = PASTA_ENTRADA / "tabelas_cientificas"

# Limiar de diferenca (%) usado para filtrar a tabela comparativa de
# frequencia diferencial -- deve bater com LIMIAR_DESTAQUE_DIFERENCIAL do
# analisar_regras_locais.py (o CSV 04 ja vem com a coluna 'acima_do_limiar'
# calculada nesse valor; mudar aqui NAO recalcula, so filtra o que ja existe)
USAR_APENAS_ACIMA_DO_LIMIAR = True

# Nota de fonte padrao (estilo ABNT: "Fonte: ...", sem ponto final duplicado)
FONTE_TABELAS = "Fonte: elaborada pelo autor."

# Fonte tipografica das tabelas -- "serif" aproxima Times New Roman (padrao
# ABNT); troque para "sans-serif" se preferir o mesmo estilo do restante do
# texto em fonte sem serifa.
FAMILIA_FONTE = "serif"

DPI = 220


# ------------------------------------------------------------------ #
# Formatacao numerica no padrao brasileiro (virgula decimal, ponto de milhar)
# ------------------------------------------------------------------ #

def fmt_milhar(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def fmt_pct(x, casas=1) -> str:
    """x ja em escala 0-1 (ex.: suporte/confianca do CSV de regras)."""
    return f"{x * 100:.{casas}f}".replace(".", ",") + "%"


def fmt_pct_direto(x, casas=1) -> str:
    """x ja em escala 0-100 (ex.: colunas freq_pct_* do CSV diferencial)."""
    return f"{x:.{casas}f}".replace(".", ",") + "%"


def fmt_num(x, casas=2) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def fmt_regra(antecedents: str, consequents: str) -> str:
    return f"{antecedents} → {consequents}"


# ------------------------------------------------------------------ #
# Renderizador generico de tabela em estilo cientifico (so linhas horizontais)
# ------------------------------------------------------------------ #

def renderizar_tabela(
    cabecalhos: list,
    linhas: list,
    alinhamentos: list,
    caminho_saida: Path,
    legenda: str,
    numero_tabela: str = "",
    nota_extra: str = None,
    fonte_texto: str = FONTE_TABELAS,
    fontsize_corpo: int = 11,
    fontsize_titulo: int = 12,
    fontsize_fonte: int = 9,
    familia_fonte: str = FAMILIA_FONTE,
    largura_maxima_pol: float = 9.5,
) -> None:
    """Desenha uma tabela (cabecalhos + linhas de string ja formatadas) no
    estilo 'so linhas horizontais' (booktabs/ABNT) e salva como PNG.

    alinhamentos: lista com 'left'/'right'/'center', uma por coluna.
    """
    n_cols = len(cabecalhos)
    n_linhas_dado = len(linhas)
    pad_x = 14   # padding horizontal por celula, em pontos
    pad_y_linha = 10  # altura extra por linha, em pontos

    # --- passo 1: figura de medicao, so para obter larguras de texto reais ---
    fig_medir = plt.figure()
    renderer = fig_medir.canvas.get_renderer()

    def largura_pt(texto, negrito=False, italico=False, tamanho=fontsize_corpo):
        t = fig_medir.text(
            0, 0, texto, fontsize=tamanho,
            fontweight="bold" if negrito else "normal",
            style="italic" if italico else "normal",
            family=familia_fonte,
        )
        fig_medir.canvas.draw()
        bbox = t.get_window_extent(renderer=renderer)
        # bbox.width esta em pixels da figura de medicao; convertida para
        # pontos via o dpi dessa figura (72 pt = 1 pol)
        largura = bbox.width / fig_medir.dpi * 72
        t.remove()
        return largura

    def quebrar_linhas(texto, largura_max_pt, negrito=False, italico=False, tamanho=fontsize_corpo):
        """Quebra 'texto' em varias linhas para caber em largura_max_pt,
        medindo largura real (nao um chute de n-caracteres). 'tamanho' deve
        bater com o fontsize usado depois para desenhar essa mesma linha."""
        if not texto:
            return []
        palavras = texto.split(" ")
        linhas_saida = []
        atual = ""
        for palavra in palavras:
            candidato = (atual + " " + palavra).strip()
            if not atual or largura_pt(candidato, negrito=negrito, italico=italico, tamanho=tamanho) <= largura_max_pt:
                atual = candidato
            else:
                linhas_saida.append(atual)
                atual = palavra
        if atual:
            linhas_saida.append(atual)
        return linhas_saida

    larguras_col = []
    for j, cab in enumerate(cabecalhos):
        maior = largura_pt(str(cab), negrito=True)
        for linha in linhas:
            maior = max(maior, largura_pt(str(linha[j])))
        larguras_col.append(maior + 2 * pad_x)

    largura_total_pt = sum(larguras_col)
    largura_total_pol = largura_total_pt / 72
    escala = 1.0
    if largura_total_pol > largura_maxima_pol:
        escala = largura_maxima_pol / largura_total_pol
        larguras_col = [w * escala for w in larguras_col]
        largura_total_pt = sum(larguras_col)
        largura_total_pol = largura_maxima_pol

    margem_pt = 10
    # largura disponivel para texto corrido (titulo/fonte/nota), igual a
    # largura da tabela -- titulo e notas quebram linha para caber aqui em
    # vez de estourar a figura para o lado
    largura_disponivel_pt = largura_total_pt

    titulo = f"Tabela {numero_tabela} – {legenda}" if numero_tabela else legenda
    linhas_titulo = quebrar_linhas(titulo, largura_disponivel_pt, negrito=True, tamanho=fontsize_titulo)
    linhas_fonte = quebrar_linhas(fonte_texto, largura_disponivel_pt, tamanho=fontsize_fonte)
    linhas_nota = quebrar_linhas(nota_extra, largura_disponivel_pt, italico=True, tamanho=fontsize_fonte) if nota_extra else []

    plt.close(fig_medir)

    altura_linha_pt = fontsize_corpo * 1.9 + pad_y_linha
    linha_titulo_pt = fontsize_titulo * 1.35
    gap_titulo_tabela_pt = fontsize_titulo * 1.25
    altura_titulo_pt = linha_titulo_pt * len(linhas_titulo) + gap_titulo_tabela_pt

    linha_fonte_pt = fontsize_fonte * 1.55
    gap_tabela_fonte_pt = fontsize_fonte * 1.6
    altura_fonte_pt = gap_tabela_fonte_pt + linha_fonte_pt * (len(linhas_fonte) + len(linhas_nota))

    altura_tabela_pt = altura_linha_pt * (n_linhas_dado + 1)  # +1 = cabecalho
    altura_total_pt = altura_titulo_pt + altura_tabela_pt + altura_fonte_pt + 2 * margem_pt
    largura_fig_pol = largura_total_pol + 2 * margem_pt / 72
    altura_fig_pol = altura_total_pt / 72

    fig = plt.figure(figsize=(largura_fig_pol, altura_fig_pol), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, largura_fig_pol * 72)
    ax.set_ylim(0, altura_total_pt)
    ax.invert_yaxis()
    ax.axis("off")

    x0 = margem_pt
    y = margem_pt

    # --- titulo (legenda ABNT: "Tabela N - texto", acima da tabela), quebrado
    # em varias linhas se nao couber na largura da tabela ---
    for i, linha_titulo in enumerate(linhas_titulo):
        ax.text(x0, y + fontsize_titulo + i * linha_titulo_pt, linha_titulo,
                 fontsize=fontsize_titulo, fontweight="bold", family=familia_fonte,
                 color="#0b0b0b", ha="left", va="baseline")
    y += altura_titulo_pt

    y_topo_tabela = y
    x_cols = []
    xc = x0
    for w in larguras_col:
        x_cols.append(xc)
        xc += w
    x_fim_tabela = xc

    # --- regra de topo ---
    ax.hlines(y, x0, x_fim_tabela, color="#0b0b0b", linewidth=1.4)
    y += altura_linha_pt * 0.15

    # --- cabecalho ---
    y_texto_cab = y + fontsize_corpo * 1.15
    for j, cab in enumerate(cabecalhos):
        xa = x_cols[j]
        w = larguras_col[j]
        align = alinhamentos[j]
        if align == "left":
            tx, ha = xa + pad_x, "left"
        elif align == "right":
            tx, ha = xa + w - pad_x, "right"
        else:
            tx, ha = xa + w / 2, "center"
        ax.text(tx, y_texto_cab, str(cab), fontsize=fontsize_corpo, fontweight="bold",
                 family=familia_fonte, color="#0b0b0b", ha=ha, va="baseline")
    y += altura_linha_pt

    # --- regra sob o cabecalho ---
    ax.hlines(y - altura_linha_pt * 0.15, x0, x_fim_tabela, color="#0b0b0b", linewidth=0.9)

    # --- linhas de dados ---
    for linha in linhas:
        y_texto = y + fontsize_corpo * 1.15
        for j, valor in enumerate(linha):
            xa = x_cols[j]
            w = larguras_col[j]
            align = alinhamentos[j]
            if align == "left":
                tx, ha = xa + pad_x, "left"
            elif align == "right":
                tx, ha = xa + w - pad_x, "right"
            else:
                tx, ha = xa + w / 2, "center"
            ax.text(tx, y_texto, str(valor), fontsize=fontsize_corpo,
                     family=familia_fonte, color="#0b0b0b", ha=ha, va="baseline")
        y += altura_linha_pt

    # --- regra de rodape ---
    ax.hlines(y - altura_linha_pt * 0.15, x0, x_fim_tabela, color="#0b0b0b", linewidth=1.4)
    y += altura_linha_pt * 0.15

    # --- nota de fonte (ABNT: alinhada a esquerda, fonte menor), tambem
    # quebrada em varias linhas se necessario ---
    y_fonte = y + gap_tabela_fonte_pt
    for linha_fonte in linhas_fonte:
        ax.text(x0, y_fonte, linha_fonte, fontsize=fontsize_fonte, family=familia_fonte,
                 color="#3a3a3a", ha="left", va="baseline")
        y_fonte += linha_fonte_pt
    for linha_nota in linhas_nota:
        ax.text(x0, y_fonte, linha_nota, fontsize=fontsize_fonte, family=familia_fonte,
                 style="italic", color="#3a3a3a", ha="left", va="baseline")
        y_fonte += linha_fonte_pt

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho_saida, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"  {caminho_saida.name}")


# ------------------------------------------------------------------ #
# Montagem de cada tabela a partir dos CSVs de RESULTADO_ANALISE
# ------------------------------------------------------------------ #

def tabela_resumo(pasta_entrada: Path, pasta_saida: Path):
    df = pd.read_csv(pasta_entrada / "00_resumo_clusters.csv")
    cabecalhos = ["Cluster", "N regras", "Suporte médio", "Confiança média",
                  "Lift médio", "Lift máximo"]
    linhas = []
    for _, r in df.iterrows():
        linhas.append([
            int(r["cluster"]), fmt_milhar(r["n_regras"]), fmt_pct(r["suporte_medio"]),
            fmt_pct(r["confianca_media"]), fmt_num(r["lift_medio"]), fmt_num(r["lift_maximo"]),
        ])
    renderizar_tabela(
        cabecalhos, linhas,
        alinhamentos=["center", "right", "right", "right", "right", "right"],
        caminho_saida=pasta_saida / "tabela_00_resumo.png",
        legenda="Síntese das regras de associação por cluster (lift ≥ 1,5)",
        numero_tabela="1",
    )


def _tabela_regras(df_cluster: pd.DataFrame, legenda: str, numero_tabela: str,
                    caminho_saida: Path, nota_extra: str = None):
    cabecalhos = ["Regra", "Suporte", "Confiança", "Lift"]
    linhas = []
    for _, r in df_cluster.iterrows():
        linhas.append([
            fmt_regra(r["antecedents"], r["consequents"]),
            fmt_pct(r["support"]), fmt_pct(r["confidence"]), fmt_num(r["lift"]),
        ])
    renderizar_tabela(
        cabecalhos, linhas,
        alinhamentos=["left", "right", "right", "right"],
        caminho_saida=caminho_saida,
        legenda=legenda,
        numero_tabela=numero_tabela,
        nota_extra=nota_extra,
        largura_maxima_pol=11.5,
    )


def tabelas_regras_por_cluster(pasta_entrada: Path, pasta_saida: Path):
    top_lift = pd.read_csv(pasta_entrada / "01_top_lift_bruto.csv")
    desemp_lift = pd.read_csv(pasta_entrada / "02_regras_representativas_desempenho_lift.csv")
    desemp_sup = pd.read_csv(pasta_entrada / "03_regras_representativas_desempenho_suporte.csv")

    letras = {0: "a", 1: "b", 2: "c"}  # nao usado diretamente; ver loop abaixo
    for cluster in sorted(top_lift["cluster"].unique()):
        sub = top_lift[top_lift["cluster"] == cluster].sort_values("rank")
        _tabela_regras(
            sub, f"Regras de maior lift, Cluster {cluster}", f"2.{cluster}a",
            pasta_saida / f"tabela_{cluster}a_top_lift.png",
        )

    for cluster in sorted(desemp_lift["cluster"].unique()):
        sub = desemp_lift[desemp_lift["cluster"] == cluster].sort_values("rank")
        nivel = sub["nivel_desempenho_alvo"].iloc[0]
        n_cand = fmt_milhar(sub["total_regras_candidatas"].iloc[0])
        _tabela_regras(
            sub, f"Regras envolvendo desempenho (NOTA={nivel}), maior lift — Cluster {cluster}",
            f"2.{cluster}b", pasta_saida / f"tabela_{cluster}b_desempenho_lift.png",
            nota_extra=f"{n_cand} regras candidatas no total (NOTA={nivel} presente na regra).",
        )

    for cluster in sorted(desemp_sup["cluster"].unique()):
        sub = desemp_sup[desemp_sup["cluster"] == cluster].sort_values("rank")
        nivel = sub["nivel_desempenho_alvo"].iloc[0]
        n_cand = fmt_milhar(sub["total_regras_candidatas"].iloc[0])
        _tabela_regras(
            sub, f"Regras envolvendo desempenho (NOTA={nivel}), maior suporte — Cluster {cluster}",
            f"2.{cluster}c", pasta_saida / f"tabela_{cluster}c_desempenho_suporte.png",
            nota_extra=f"{n_cand} regras candidatas no total (NOTA={nivel} presente na regra).",
        )


def tabela_diferencial(pasta_entrada: Path, pasta_saida: Path, so_acima_limiar: bool):
    df = pd.read_csv(pasta_entrada / "04_frequencia_diferencial_itens.csv")
    if so_acima_limiar and "acima_do_limiar" in df.columns:
        df = df[df["acima_do_limiar"]]
    df = df.sort_values(["cluster", "desvio_pct"], key=lambda s: s if s.name != "desvio_pct" else s.abs(),
                         ascending=[True, False])
    cabecalhos = ["Cluster", "Item", "% no cluster", "% média geral", "Diferença"]
    linhas = []
    for _, r in df.iterrows():
        linhas.append([
            int(r["cluster"]), r["item"],
            fmt_pct_direto(r["freq_pct_no_cluster"]),
            fmt_pct_direto(r["freq_pct_media_geral"]),
            ("+" if r["desvio_pct"] >= 0 else "−") + fmt_pct_direto(abs(r["desvio_pct"])),
        ])
    clusters_ausentes = sorted(set(pd.read_csv(pasta_entrada / "00_resumo_clusters.csv")["cluster"])
                                - set(df["cluster"].unique()))
    nota = None
    if clusters_ausentes:
        nomes = ", ".join(str(c) for c in clusters_ausentes)
        nota = (f"Nota: cluster(s) {nomes} não apresentam item com diferença "
                f"igual ou superior ao limiar em relação à média geral.")
    renderizar_tabela(
        cabecalhos, linhas,
        alinhamentos=["center", "left", "right", "right", "right"],
        caminho_saida=pasta_saida / "tabela_diferencial.png",
        legenda="Atributos com maior diferença em relação à média geral dos quatro clusters",
        numero_tabela="3",
        nota_extra=nota,
    )


def tabela_familias(pasta_entrada: Path, pasta_saida: Path, n_por_cluster: int = 1):
    df = pd.read_csv(pasta_entrada / "05_familias_itemset.csv")
    cabecalhos = ["Cluster", "Atributos", "N regras", "% do cluster", "Lift (mín.–máx.)"]
    linhas = []
    for cluster in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == cluster].sort_values("tamanho_familia", ascending=False).head(n_por_cluster)
        for _, r in sub.iterrows():
            linhas.append([
                int(cluster), r["atributos_representativos"], fmt_milhar(r["tamanho_familia"]),
                fmt_num(r["pct_do_cluster"], 1) + "%",
                f"{fmt_num(r['lift_minimo'])}–{fmt_num(r['lift_maximo'])}",
            ])
    renderizar_tabela(
        cabecalhos, linhas,
        alinhamentos=["center", "left", "right", "right", "right"],
        caminho_saida=pasta_saida / "tabela_familias.png",
        legenda="Conjunto de atributos mais frequente (maior família de regras quase-duplicadas) por cluster",
        numero_tabela="4",
        largura_maxima_pol=11.5,
    )


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    print(f"Lendo CSVs de: {PASTA_ENTRADA}")
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    print("Gerando tabela-resumo...")
    tabela_resumo(PASTA_ENTRADA, PASTA_SAIDA)

    print("Gerando tabelas de regras por cluster (top lift, desempenho/lift, desempenho/suporte)...")
    tabelas_regras_por_cluster(PASTA_ENTRADA, PASTA_SAIDA)

    print("Gerando tabela comparativa de frequência diferencial...")
    tabela_diferencial(PASTA_ENTRADA, PASTA_SAIDA, USAR_APENAS_ACIMA_DO_LIMIAR)

    print("Gerando tabela de famílias de itemset...")
    tabela_familias(PASTA_ENTRADA, PASTA_SAIDA)

    print(f"\nPronto. Imagens em: {PASTA_SAIDA}")


if __name__ == "__main__":
    main()