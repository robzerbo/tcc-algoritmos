"""
Gera a Tabela "Configurações utilizadas em cada etapa do pipeline de mineração"
no mesmo estilo booktabs acadêmico das demais tabelas do capítulo 4 (fonte
serifada, régua grossa no topo/base, régua fina sob o cabeçalho, sem linhas
verticais), mas com as etapas na ORDEM REAL DE APLICAÇÃO do pipeline (Seção
4.6), e não na ordem "Etapa 1 / 3a / 3b / 2" da imagem de referência:

    Etapa 1 (mineração global) -> Etapa 2 (clusterização) ->
    Etapa 3a (mineração local por cluster) -> Etapa 3b (refinamento final)

USO:
    python tabela_configuracoes_pipeline.py [--saida caminho.png]
"""

import argparse
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
})

# ---------------------------------------------------------------------------
# CAMPO EDITÁVEL: ajuste etapas, algoritmos e parâmetros livremente. A ordem
# desta lista é a ordem de exibição na tabela (já na ordem real do pipeline).
# ---------------------------------------------------------------------------
ETAPAS = [
    {
        "etapa": "Mineração global",
        "algoritmo": "FP-Growth",
        "parametros": [
            "support = X",
            "confidence = X",
            "lift = X",
            "qt_habilidades = X",
        ],
    },
    {
        "etapa": "Clusterização",
        "algoritmo": "HDBSCAN",
        "parametros": [
            "min_cluster_size = X",
            "min_samples = X",
        ],
    },
    {
        "etapa": "Mineração local (Socioeconômico) por cluster",
        "algoritmo": "FP-Growth",
        "parametros": [
            "support = X",
            "confidence = X",
            "lift = X",
            "qt_atributos = X",
        ],
    },
    {
            "etapa": "Mineração local (Habilidades) por cluster",
            "algoritmo": "FP-Growth",
            "parametros": [
                "support = X",
                "confidence = X",
                "lift = X",
                "qt_habilidades = X",
            ],
        },
]

TITULOS = ["Etapa", "Algoritmo", "Parâmetros principais"]


def _largura_texto_polegadas(texto, fontsize, dpi=300, negrito=False, italico=False):
    """Mede a largura de um texto em polegadas, independente de eixos/dpi."""
    fig = plt.figure(dpi=dpi)
    peso = "bold" if negrito else "normal"
    estilo = "italic" if italico else "normal"
    t = fig.text(0, 0, texto, fontsize=fontsize, fontweight=peso, fontstyle=estilo)
    fig.canvas.draw()
    largura = t.get_window_extent(renderer=fig.canvas.get_renderer()).width / dpi
    plt.close(fig)
    return largura


def renderizar_tabela(caminho_saida):
    dpi = 300
    fs_header = 11.0
    fs_corpo = 10.0
    line_h = 0.205       # altura de cada linha de parâmetro (polegadas)
    row_pad_top = 0.14   # espaço entre a régua/linha anterior e o topo do texto da etapa
    row_gap = 0.16        # espaço extra abaixo do último parâmetro de cada etapa
    pad_x = 0.16
    h_header = 0.42

    # --- larguras das colunas, medidas a partir do conteúdo real ---
    larg_etapa = max(
        [_largura_texto_polegadas(TITULOS[0], fs_header, dpi, negrito=True)]
        + [_largura_texto_polegadas(e["etapa"], fs_corpo, dpi) for e in ETAPAS]
    )
    larg_algoritmo = max(
        [_largura_texto_polegadas(TITULOS[1], fs_header, dpi, negrito=True)]
        + [_largura_texto_polegadas(e["algoritmo"], fs_corpo, dpi) for e in ETAPAS]
    )
    larg_parametros = max(
        [_largura_texto_polegadas(TITULOS[2], fs_header, dpi, negrito=True)]
        + [
            _largura_texto_polegadas(p, fs_corpo, dpi, italico=True)
            for e in ETAPAS for p in e["parametros"]
        ]
    )

    larg_col1 = larg_etapa + 2 * pad_x
    larg_col2 = larg_algoritmo + 2 * pad_x
    larg_col3 = larg_parametros + 2 * pad_x
    largura_total = larg_col1 + larg_col2 + larg_col3

    x_col1 = 0.0
    x_col2 = larg_col1
    x_col3 = larg_col1 + larg_col2

    # --- alturas: cabeçalho + cada etapa (proporcional ao nº de parâmetros) ---
    alturas_linha = [
        row_pad_top + len(e["parametros"]) * line_h + row_gap for e in ETAPAS
    ]
    altura_total = h_header + sum(alturas_linha)

    fig = plt.figure(figsize=(largura_total, altura_total), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, largura_total)
    ax.set_ylim(0, altura_total)
    ax.axis("off")
    ax.invert_yaxis()  # y=0 no topo, cresce para baixo -> mais simples de desenhar de cima pra baixo

    y = 0.0

    # régua superior (grossa)
    ax.plot([0, largura_total], [y, y], color="black", linewidth=1.4, solid_capstyle="butt")

    # cabeçalho
    y_header_texto = y + h_header / 2
    ax.text(x_col1 + pad_x, y_header_texto, TITULOS[0], ha="left", va="center",
            fontsize=fs_header, fontweight="bold")
    ax.text(x_col2 + pad_x, y_header_texto, TITULOS[1], ha="left", va="center",
            fontsize=fs_header, fontweight="bold")
    ax.text(x_col3 + pad_x, y_header_texto, TITULOS[2], ha="left", va="center",
            fontsize=fs_header, fontweight="bold")
    y += h_header

    # régua fina sob o cabeçalho
    ax.plot([0, largura_total], [y, y], color="black", linewidth=0.8, solid_capstyle="butt")

    # linhas de dados
    for e, h in zip(ETAPAS, alturas_linha):
        y_topo_texto = y + row_pad_top
        ax.text(x_col1 + pad_x, y_topo_texto, e["etapa"], ha="left", va="top", fontsize=fs_corpo)
        ax.text(x_col2 + pad_x, y_topo_texto, e["algoritmo"], ha="left", va="top", fontsize=fs_corpo)
        for i, p in enumerate(e["parametros"]):
            ax.text(x_col3 + pad_x, y_topo_texto + i * line_h, p, ha="left", va="top",
                    fontsize=fs_corpo, fontstyle="italic")
        y += h

    # régua inferior (grossa)
    ax.plot([0, largura_total], [y, y], color="black", linewidth=1.4, solid_capstyle="butt")

    plt.savefig(caminho_saida, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Tabela salva em {caminho_saida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="tabela_configuracoes_pipeline.png")
    args = parser.parse_args()
    renderizar_tabela(args.saida)