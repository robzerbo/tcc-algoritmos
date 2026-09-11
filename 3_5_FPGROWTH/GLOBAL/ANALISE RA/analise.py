import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sem interface grafica (necessario em servidor/CLI)
import matplotlib.pyplot as plt
import pandas as pd

# ==== CONFIGURACAO (usada quando o script roda sem argumentos de linha de comando) ====
LIFT = '_LIFT_20'  # sufixo do arquivo CSV de regras a ler (ex.: "_LIFT_20" para "RA_CORR_TARGET_SUP_10_LIFT_20.csv")
CAMINHO_CSV = "RA_CORR_TARGET_SUP_10"+LIFT+".csv"  # caminho do CSV de regras a ler
SAIDA_DIR = "resultados"+LIFT  # ex.: "resultados" para salvar os CSVs de saida; None so imprime
TOP_N = 119  # quantas habilidades mostrar em cada ranking impresso
TOP_N_TABELAS_IMAGEM = 10  # quantas linhas colocar nas tabelas exportadas como imagem
ORDENAR_RECORTE_REGRAS_POR = "lift"  # metrica usada para ordenar o recorte de regras (support/confidence/lift)
DPI_IMAGENS = 300  # resolucao das imagens (tabelas e boxplot), adequada para artigo cientifico
# =======================================================================================
COLUNAS_ESPERADAS = {"antecedents", "consequents", "support", "confidence", "lift"}

# Rotulos em portugues usados nas figuras/tabela exportadas como imagem.
_ROTULOS_LINHA_METRICAS = {
    "mean": "Média",
    "median": "Mediana",
    "std": "Desvio padrão",
    "min": "Mínimo",
    "max": "Máximo",
}
_ROTULOS_COLUNA_METRICAS = {
    "support": "Suporte",
    "confidence": "Confiança",
    "lift": "Lift",
}


def _dividir_itens(celula) -> list:
    """Transforma "CH_H10, CH_H16, LC_H7" em ["CH_H10", "CH_H16", "LC_H7"]."""
    if pd.isna(celula):
        return []
    return [item.strip() for item in str(celula).split(",") if item.strip()]


def carregar_regras(caminho_csv: str) -> pd.DataFrame:
    """Le o CSV de regras de associacao a partir do caminho informado.
    Espera colunas separadas por ';': antecedents, consequents, support,
    confidence, lift — com os itens de antecedents/consequents separados por
    vírgula dentro da célula (ex.: "CH_H10, CH_H16, LC_H7").
    """
    caminho = Path(caminho_csv)
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo CSV nao encontrado: {caminho.resolve()}")
    df = pd.read_csv(caminho, sep=";")
    faltando = COLUNAS_ESPERADAS - set(df.columns)
    if faltando:
        raise ValueError(
            f"Colunas ausentes no CSV: {faltando}. "
            f"Esperado (separado por ';'): {sorted(COLUNAS_ESPERADAS)}"
        )
    df["antecedents_list"] = df["antecedents"].apply(_dividir_itens)
    df["consequents_list"] = df["consequents"].apply(_dividir_itens)
    return df


def estatisticas_metricas(df: pd.DataFrame) -> pd.DataFrame:
    return df[["support", "confidence", "lift"]].agg(["mean", "median", "std", "min", "max"])


def tamanhos_medios(df: pd.DataFrame) -> dict:
    tam_ant = df["antecedents_list"].apply(len)
    tam_con = df["consequents_list"].apply(len)
    tam_regra = tam_ant + tam_con
    return {
        "tamanho_medio_antecedente": tam_ant.mean(),
        "tamanho_medio_consequente": tam_con.mean(),
        "tamanho_medio_regra": tam_regra.mean(),
    }


def frequencia_habilidades(df: pd.DataFrame):
    """Retorna 3 DataFrames (antecedente, consequente, geral) com frequencia absoluta
    e percentual sobre o total de regras. A frequencia "geral" soma as ocorrencias em
    ambos os lados (uma habilidade que aparece em N regras como antecedente e M como
    consequente conta N+M no total)."""
    cont_ant, cont_con = Counter(), Counter()
    for lst in df["antecedents_list"]:
        cont_ant.update(lst)
    for lst in df["consequents_list"]:
        cont_con.update(lst)
    cont_geral = cont_ant + cont_con
    n_regras = len(df)

    def para_df(contador):
        d = pd.DataFrame(contador.items(), columns=["habilidade", "frequencia"])
        d["percentual_regras"] = (d["frequencia"] / n_regras * 100).round(2)
        return d.sort_values("frequencia", ascending=False).reset_index(drop=True)

    return para_df(cont_ant), para_df(cont_con), para_df(cont_geral)


def _renderizar_tabela_imagem(
    dados_celulas: list,
    rotulos_coluna: list,
    caminho_saida: Path,
    rotulos_linha: list | None = None,
    alinhamento_colunas: list | None = None,
    dpi: int = DPI_IMAGENS,
    escala_linha: float = 1.6,
) -> None:
    """Renderiza uma tabela generica (lista de listas de strings ja formatadas)
    como imagem (PNG), em estilo de tabela de artigo cientifico: fonte serifada,
    sem linhas verticais, apenas 3 linhas horizontais (topo, sob o cabecalho e
    base). `alinhamento_colunas` aceita "left"/"center"/"right" por coluna de
    dados (padrao: "center" em todas).
    """
    n_linhas = len(dados_celulas)
    n_colunas = len(rotulos_coluna)
    if alinhamento_colunas is None:
        alinhamento_colunas = ["center"] * n_colunas

    largura_por_coluna = [
        max(
            len(str(rotulos_coluna[c])),
            max((len(str(linha[c])) for linha in dados_celulas), default=0),
        )
        for c in range(n_colunas)
    ]
    largura_rotulo_linha = max((len(str(r)) for r in rotulos_linha), default=0) if rotulos_linha else 0

    fig_largura = 0.6 + 0.10 * largura_rotulo_linha + sum(0.11 * w for w in largura_por_coluna)
    fig_altura = 0.8 + 0.42 * (n_linhas + 1)

    with plt.rc_context({"font.family": "serif", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(fig_largura, fig_altura))
        ax.axis("off")

        tab = ax.table(
            cellText=dados_celulas,
            rowLabels=rotulos_linha,
            colLabels=rotulos_coluna,
            cellLoc="center",
            rowLoc="center",
            loc="center",
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(11)
        tab.scale(1, escala_linha)

        # Larguras de coluna proporcionais ao conteudo (em caracteres), para que
        # colunas com texto longo (ex.: Antecedente/Consequente) nao fiquem
        # espremidas nem sobrepostas as colunas vizinhas.
        larguras_completas = ([largura_rotulo_linha] if rotulos_linha else []) + largura_por_coluna
        total_caracteres = sum(larguras_completas) or 1
        fracoes_largura = [max(w, 1) / total_caracteres for w in larguras_completas]

        # Estilo "booktabs": remove todas as bordas e desenha apenas 3 regras
        # horizontais (linha de topo, linha sob o cabecalho e linha de base),
        # sem nenhuma linha vertical entre as celulas.
        for (linha, coluna), celula in tab.get_celld().items():
            idx_largura = coluna + 1 if rotulos_linha else coluna
            celula.set_width(fracoes_largura[idx_largura])

            celula.set_linewidth(0)
            celula.visible_edges = ""
            if linha == 0:
                celula.set_text_props(weight="bold")
                celula.visible_edges = "TB"
                celula.set_linewidth(1.2)
            elif linha == n_linhas:
                celula.visible_edges = "B"
                celula.set_linewidth(1.0)
            if coluna >= 0 and alinhamento_colunas[coluna] != "center":
                celula._loc = alinhamento_colunas[coluna]
                celula.get_text().set_ha(alinhamento_colunas[coluna])
                celula.PAD = 0.02

        fig.tight_layout()
        fig.savefig(caminho_saida, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def gerar_imagem_tabela_metricas(
    metricas: pd.DataFrame, caminho_saida: Path, dpi: int = DPI_IMAGENS
) -> None:
    """Renderiza a tabela de estatisticas descritivas (suporte, confianca, lift)
    como uma imagem (PNG), no formato de tabela de artigo cientifico.
    """
    tabela = metricas.rename(index=_ROTULOS_LINHA_METRICAS, columns=_ROTULOS_COLUNA_METRICAS)
    tabela = tabela.round(4)

    dados_celulas = [[f"{v:.4f}" for v in linha] for linha in tabela.to_numpy()]
    _renderizar_tabela_imagem(
        dados_celulas=dados_celulas,
        rotulos_coluna=tabela.columns.tolist(),
        rotulos_linha=tabela.index.tolist(),
        caminho_saida=caminho_saida,
        dpi=dpi,
        escala_linha=1.7,
    )


def gerar_imagem_recorte_regras(
    df: pd.DataFrame,
    caminho_saida: Path,
    top: int = TOP_N_TABELAS_IMAGEM,
    ordenar_por: str = ORDENAR_RECORTE_REGRAS_POR,
    dpi: int = DPI_IMAGENS,
) -> None:
    """Renderiza o recorte das `top` regras — por padrao, as de maior lift — como
    imagem (PNG), com as colunas Antecedente, Consequente, Suporte, Confianca e
    Lift, no mesmo formato usado em tabelas de artigo cientifico.
    """
    recorte = df.sort_values(ordenar_por, ascending=False).head(top)

    rotulos_coluna = ["Antecedente", "Consequente", "Suporte", "Confiança", "Lift"]
    dados_celulas = [
        [
            linha["antecedents"],
            linha["consequents"],
            f"{linha['support']:.3f}",
            f"{linha['confidence']:.3f}",
            f"{linha['lift']:.3f}",
        ]
        for _, linha in recorte.iterrows()
    ]
    alinhamento_colunas = ["left", "left", "center", "center", "center"]

    _renderizar_tabela_imagem(
        dados_celulas=dados_celulas,
        rotulos_coluna=rotulos_coluna,
        caminho_saida=caminho_saida,
        alinhamento_colunas=alinhamento_colunas,
        dpi=dpi,
        escala_linha=1.5,
    )


def gerar_imagem_frequencia(
    freq_df: pd.DataFrame,
    caminho_saida: Path,
    top: int = TOP_N_TABELAS_IMAGEM,
    rotulo_frequencia: str = "Frequência",
    dpi: int = DPI_IMAGENS,
) -> None:
    """Renderiza as `top` habilidades mais frequentes de um ranking (antecedente,
    consequente ou geral) como imagem (PNG) de tabela, com as colunas
    Habilidade, `rotulo_frequencia` e % das regras.
    """
    recorte = freq_df.head(top)

    rotulos_coluna = ["Habilidade", rotulo_frequencia, "% das regras"]
    dados_celulas = [
        [
            linha["habilidade"],
            f"{int(linha['frequencia'])}",
            f"{linha['percentual_regras']:.2f}",
        ]
        for _, linha in recorte.iterrows()
    ]
    alinhamento_colunas = ["left", "center", "center"]

    _renderizar_tabela_imagem(
        dados_celulas=dados_celulas,
        rotulos_coluna=rotulos_coluna,
        caminho_saida=caminho_saida,
        alinhamento_colunas=alinhamento_colunas,
        dpi=dpi,
        escala_linha=1.5,
    )


def gerar_boxplot_metricas(
    df: pd.DataFrame, caminho_saida: Path, dpi: int = DPI_IMAGENS
) -> None:
    """Gera um boxplot (um painel por metrica) para suporte, confianca e lift,
    em estilo sobrio (fonte serifada, sem molduras superiores/direitas, poucas
    cores), adequado para figuras de artigo cientifico. Cada caixa mostra a
    mediana (linha solida) e a media (linha tracejada), alem dos valores atipicos.
    """
    colunas = ["support", "confidence", "lift"]
    cor_caixa = "#4C72B0"

    with plt.rc_context({"font.family": "serif", "font.size": 11}):
        fig, eixos = plt.subplots(1, len(colunas), figsize=(9, 4))

        for eixo, coluna in zip(eixos, colunas):
            dados = df[coluna].dropna().values
            eixo.boxplot(
                dados,
                vert=True,
                widths=0.5,
                patch_artist=True,
                showmeans=False,
                meanline=False,
                medianprops={"color": "black", "linewidth": 1.2},
                meanprops={"color": "firebrick", "linewidth": 1.0, "linestyle": "--"},
                boxprops={"facecolor": cor_caixa, "edgecolor": "black", "linewidth": 1.0},
                whiskerprops={"color": "black", "linewidth": 1.0},
                capprops={"color": "black", "linewidth": 1.0},
                flierprops={
                    "marker": "o",
                    "markersize": 3,
                    "markerfacecolor": "none",
                    "markeredgecolor": "black",
                },
            )
            eixo.set_xticks([])
            eixo.set_xlabel(_ROTULOS_COLUNA_METRICAS[coluna])
            eixo.spines["top"].set_visible(False)
            eixo.spines["right"].set_visible(False)
            eixo.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
            eixo.set_axisbelow(True)

        # Legenda unica (mediana x media) valida para os 3 paineis.
        linha_mediana = plt.Line2D([0], [0], color="black", linewidth=1.2, label="Mediana")
        linha_media = plt.Line2D(
            [0], [0], color="firebrick", linewidth=1.0, linestyle="--", label="Média"
        )
        fig.legend(
            handles=[linha_mediana, linha_media],
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.5, 1.04),
            frameon=False,
        )

        fig.tight_layout()
        fig.savefig(caminho_saida, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def gerar_relatorio(
    caminho_csv: str,
    saida_dir: str | None = None,
    top: int = 20,
    dpi_imagens: int = DPI_IMAGENS,
    top_imagens: int = TOP_N_TABELAS_IMAGEM,
) -> None:
    df = carregar_regras(caminho_csv)
    n_regras = len(df)
    metricas = estatisticas_metricas(df)
    tamanhos = tamanhos_medios(df)
    freq_ant, freq_con, freq_geral = frequencia_habilidades(df)

    print(f"Arquivo: {caminho_csv}")
    print(f"Total de regras: {n_regras}\n")

    print("=== Suporte, confianca e lift (estatisticas descritivas) ===")
    print(metricas.round(4).to_string())
    print()

    print("=== Tamanho medio ===")
    for chave, valor in tamanhos.items():
        print(f"{chave}: {valor:.3f}")
    print()

    print(f"=== Top {top} habilidades no ANTECEDENTE ===")
    print(freq_ant.head(top).to_string(index=False))
    print()

    print(f"=== Top {top} habilidades no CONSEQUENTE ===")
    print(freq_con.head(top).to_string(index=False))
    print()

    print(f"=== Top {top} habilidades em GERAL (antecedente + consequente) ===")
    print(freq_geral.head(top).to_string(index=False))
    print()

    print(f"Habilidades distintas presentes nas regras: {freq_geral['habilidade'].nunique()}")

    if saida_dir:
        saida = Path(saida_dir)
        saida.mkdir(parents=True, exist_ok=True)

        metricas.to_csv(saida / "metricas_regras.csv")
        freq_ant.to_csv(saida / "frequencia_antecedente.csv", index=False)
        freq_con.to_csv(saida / "frequencia_consequente.csv", index=False)
        freq_geral.to_csv(saida / "frequencia_geral.csv", index=False)

        resumo = pd.DataFrame([{
            "total_regras": n_regras,
            "suporte_medio": df["support"].mean(),
            "confianca_media": df["confidence"].mean(),
            "lift_medio": df["lift"].mean(),
            **tamanhos,
            "habilidades_unicas": freq_geral["habilidade"].nunique(),
        }])
        resumo.to_csv(saida / "resumo_geral.csv", index=False)

        caminho_tabela_img = saida / "tabela_metricas.png"
        caminho_boxplot_img = saida / "boxplot_metricas.png"
        caminho_recorte_img = saida / f"recorte_regras_top_{ORDENAR_RECORTE_REGRAS_POR}.png"
        caminho_freq_ant_img = saida / "tabela_frequencia_antecedente.png"
        caminho_freq_con_img = saida / "tabela_frequencia_consequente.png"
        caminho_freq_geral_img = saida / "tabela_frequencia_geral.png"

        gerar_imagem_tabela_metricas(metricas, caminho_tabela_img, dpi=dpi_imagens)
        gerar_boxplot_metricas(df, caminho_boxplot_img, dpi=dpi_imagens)
        gerar_imagem_recorte_regras(
            df, caminho_recorte_img, top=top_imagens,
            ordenar_por=ORDENAR_RECORTE_REGRAS_POR, dpi=dpi_imagens,
        )
        gerar_imagem_frequencia(
            freq_ant, caminho_freq_ant_img, top=top_imagens,
            rotulo_frequencia="Frequência", dpi=dpi_imagens,
        )
        gerar_imagem_frequencia(
            freq_con, caminho_freq_con_img, top=top_imagens,
            rotulo_frequencia="Frequência", dpi=dpi_imagens,
        )
        gerar_imagem_frequencia(
            freq_geral, caminho_freq_geral_img, top=top_imagens,
            rotulo_frequencia="Frequência", dpi=dpi_imagens,
        )

        print(f"\nArquivos salvos em: {saida.resolve()}")
        print("  - metricas_regras.csv")
        print("  - frequencia_antecedente.csv")
        print("  - frequencia_consequente.csv")
        print("  - frequencia_geral.csv")
        print("  - resumo_geral.csv")
        print(f"  - {caminho_tabela_img.name} (imagem da tabela de metricas)")
        print(f"  - {caminho_boxplot_img.name} (boxplot de suporte/confianca/lift)")
        print(f"  - {caminho_recorte_img.name} (imagem do recorte das top {top_imagens} regras por {ORDENAR_RECORTE_REGRAS_POR})")
        print(f"  - {caminho_freq_ant_img.name} (imagem do top {top_imagens} de habilidades no antecedente)")
        print(f"  - {caminho_freq_con_img.name} (imagem do top {top_imagens} de habilidades no consequente)")
        print(f"  - {caminho_freq_geral_img.name} (imagem do top {top_imagens} de habilidades em geral)")


def main():
    # Sem argumentos de linha de comando (ex.: rodando em Colab/Jupyter com "Run"),
    # usa as constantes CAMINHO_CSV / SAIDA_DIR / TOP_N definidas no topo do arquivo.
    if len(sys.argv) == 1:
        gerar_relatorio(CAMINHO_CSV, SAIDA_DIR, TOP_N, DPI_IMAGENS, TOP_N_TABELAS_IMAGEM)
        return

    parser = argparse.ArgumentParser(description="Analisa um CSV de regras de associacao.")
    parser.add_argument(
        "csv",
        nargs="?",
        default=CAMINHO_CSV,
        help="Caminho para o CSV de regras (colunas: antecedents;consequents;support;confidence;lift)",
    )
    parser.add_argument(
        "--saida-dir",
        default=SAIDA_DIR,
        help="Diretorio onde salvar os CSVs/imagens de resultado (se omitido, so imprime no terminal)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=TOP_N,
        help="Quantas habilidades mostrar em cada ranking impresso (padrao: 20)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DPI_IMAGENS,
        help="Resolucao (DPI) das imagens de tabela/boxplot geradas (padrao: 300)",
    )
    parser.add_argument(
        "--top-imagens",
        type=int,
        default=TOP_N_TABELAS_IMAGEM,
        help="Quantas linhas incluir nas tabelas exportadas como imagem "
             "(recorte de regras e frequencia de habilidades; padrao: 10)",
    )
    args = parser.parse_args()
    gerar_relatorio(args.csv, args.saida_dir, args.top, args.dpi, args.top_imagens)


if __name__ == "__main__":
    main()