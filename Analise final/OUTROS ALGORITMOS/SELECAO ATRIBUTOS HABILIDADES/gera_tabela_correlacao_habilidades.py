"""Gera 4 imagens PNG (uma por área) com o ranking de correlação ponto-bisserial
das habilidades, em formato de tabela de artigo científico (estilo "booktabs":
sem linhas verticais, regras horizontais só no topo, sob o cabeçalho e na base).

Colunas: Posição | Área | Habilidade | Correlação
As 10 primeiras posições de cada área saem em negrito.
"""

import csv
import matplotlib.pyplot as plt

ENTRADA = "correlacao_habilidades_por_area.csv"
SAIDA = "tabela_5_{indice}_correlacao_{area}.png"
TOP_N_NEGRITO = 10

NOMES_AREA = {
    "CH": "Ciências Humanas",
    "CN": "Ciências da Natureza",
    "LC": "Linguagens e Códigos",
    "MT": "Matemática",
}
CABECALHO = ["Posição", "Habilidade", "Correlação"]


def carregar(caminho):
    dados = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in csv.DictReader(f, delimiter=";"):
            dados.setdefault(linha["area"], []).append(
                (linha["descritor"], float(linha["correlacao"]))
            )
    return dados


def formatar_corr(valor):
    return f"{valor:.3f}".replace(".", ",")


def montar_linhas(habilidades):
    habilidades = sorted(habilidades, key=lambda x: x[1], reverse=True)
    return [
        [str(pos), habilidade, formatar_corr(corr)]
        for pos, (habilidade, corr) in enumerate(habilidades, start=1)
    ]


def desenhar_tabela(area, linhas, indice):
    n = len(linhas)
    fig_altura = 0.32 * (n + 1) + 0.6
    fig, ax = plt.subplots(figsize=(6.4, fig_altura))
    ax.axis("off")

    tabela = ax.table(
        cellText=linhas,
        colLabels=CABECALHO,
        cellLoc="center",
        loc="center",
        colWidths=[0.09, 0.18, 0.12],
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(10)
    tabela.scale(1, 1.35)

    n_cols = len(CABECALHO)
    for (row, col), celula in tabela.get_celld().items():
        celula.set_edgecolor("white")
        celula.visible_edges = ""
        celula.set_text_props(fontfamily="serif")

        if row == 0:
            # cabeçalho: régua acima e abaixo
            celula.visible_edges = "TB"
            celula.set_edgecolor("black")
            celula.set_linewidth(1.1)
            celula.set_text_props(fontweight="bold", fontfamily="serif")
        elif row == n:
            # última linha: régua na base da tabela
            celula.visible_edges = "B"
            celula.set_edgecolor("black")
            celula.set_linewidth(1.1)

        if 1 <= row <= TOP_N_NEGRITO:
            texto = celula.get_text()
            texto.set_fontweight("bold")

    fig.tight_layout()
    caminho = SAIDA.format(indice=indice, area=area)
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return caminho


def main():
    dados = carregar(ENTRADA)
    for indice, area in enumerate(["CH", "CN", "LC", "MT"], start=1):
        linhas = montar_linhas(dados[area])
        caminho = desenhar_tabela(area, linhas, indice)
        print(f"Gerado: {caminho}")


if __name__ == "__main__":
    main()