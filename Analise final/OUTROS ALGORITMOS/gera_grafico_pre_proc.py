"""
Gera a Figura "Fluxo de seleção da amostra" (Seção 4.3) no estilo comum de artigos
científicos em educação (diagrama tipo CONSORT: uma cascata vertical de caixas com
o N remanescente, e uma caixa lateral por etapa mostrando quantos registros foram
excluídos e por quê).

Lê `cascata_filtros.csv` (gerado por `contagem_filtros.py`, rodado sobre os
microdados reais) se ele existir no diretório atual. Caso não exista, usa os dois
valores reais já confirmados (N inicial = 3.933.955; N após os seis critérios de
linha = 2.074.591, conforme o comentário no topo do seu próprio script) e marca as
etapas intermediárias como placeholder, apenas para servir de esqueleto visual.

USO:
    python figura_fluxo_selecao.py [--saida caminho.png]
"""

import argparse
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

# Estilo acadêmico: preto e branco, sem grade, fonte serifada.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.edgecolor": "black",
})

PLACEHOLDER_ETAPAS = [
    ("Base bruta de participantes\n(MICRODADOS_ENEM_2023.csv)", 3_933_955, None),
    ("Presença nos dois dias de aplicação\n", None, "ausência em ao menos uma prova"),
    ("Primeira aplicação e cor regular\nda prova (azul/amarela/rosa/branca/cinza)", None, "provas de acessibilidade ou 2ª aplicação"),
    ("Participante não treineiro", None, "treineiros"),
    ("Redação válida", None, "redação anulada/em branco"),
    ("Notas > 0 nas quatro provas\ne na redação", None, "nota zerada em alguma prova"),
    ("Tipo de escola respondido\n", 2_074_591, "não respondeu ao tipo de escola"),
]


def carregar_dados():
    if os.path.exists("cascata_filtros.csv"):
        df = pd.read_csv("cascata_filtros.csv")
        etapas = []
        for i, row in df.iterrows():
            motivo = None if i == 0 else "excluídos nesta etapa"
            etapas.append((row["etapa"], int(row["n_remanescente"]), motivo))
        removidos = df["n_removido_nesta_etapa"].tolist()
        return etapas, removidos, True
    # fallback: esqueleto com placeholders, só os dois números reais confirmados
    return PLACEHOLDER_ETAPAS, None, False


def formatar_n(n):
    return f"n = {n:,.0f}".replace(",", ".") if n is not None else "n = ??? (rodar contagem_filtros.py)"


def main(caminho_saida):
    etapas, removidos_reais, dados_reais = carregar_dados()

    n_etapas = len(etapas)

    # Geometria da caixa deriva do número de linhas de rótulo (1 ou 2), para que a
    # caixa embrulhe o texto de perto em vez de sobrar espaço vazio.
    max_linhas_rotulo = max(etapas[i][0].count("\n") + 1 for i in range(n_etapas))
    box_h = 0.30 + 0.19 * max_linhas_rotulo  # altura só o suficiente para rótulo + linha de N
    # O espaço entre caixas é fixo (não escala com box_h): precisa caber a seta e a
    # caixa lateral "Excluídos" (até 2 linhas de texto), senão ela invade as caixas
    # vizinhas e fica com aparência desalinhada.
    gap = 0.62
    pitch = box_h + gap

    fig_h = pitch * n_etapas + 0.5
    fig, ax = plt.subplots(figsize=(7.2, fig_h))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, pitch * n_etapas + 0.3)
    ax.axis("off")

    box_w = 6.4
    box_x = 0.3
    y_positions = [pitch * (n_etapas - i) - pitch / 2 + gap / 2 for i in range(n_etapas)]

    offset_titulo = box_h * 0.30
    offset_n = box_h * 0.30

    for i in range(n_etapas):
        rotulo, n, motivo = etapas[i]
        y = y_positions[i]

        cor_borda = "black"
        estilo_borda = "-" if (n is not None) else "--"

        caixa = mpatches.FancyBboxPatch(
            (box_x, y - box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            linewidth=1.1, edgecolor=cor_borda, facecolor="white",
            linestyle=estilo_borda, zorder=5,
        )
        ax.add_patch(caixa)
        ax.text(box_x + box_w / 2, y + offset_titulo, rotulo, ha="center", va="center", fontsize=8.8, zorder=6)
        n_texto = formatar_n(n)
        estilo_n = dict(ha="center", va="center", fontsize=9.3, fontweight="bold", zorder=6)
        if n is None:
            ax.text(box_x + box_w / 2, y - offset_n, n_texto, color="gray", **estilo_n)
        else:
            ax.text(box_x + box_w / 2, y - offset_n, n_texto, **estilo_n)

        # seta para a próxima etapa
        if i < n_etapas - 1:
            ax.annotate(
                "", xy=(box_x + box_w / 2, y - box_h / 2 - gap * 0.85),
                xytext=(box_x + box_w / 2, y - box_h / 2),
                arrowprops=dict(arrowstyle="-|>", linewidth=1.0, color="black"),
                zorder=1,
            )

            # caixa lateral de excluídos nesta transição
            _, motivo_prox = etapas[i + 1][0], etapas[i + 1][2]
            if dados_reais and removidos_reais is not None and not pd.isna(removidos_reais[i + 1]):
                n_removido = int(removidos_reais[i + 1])
                texto_excl = f"Excluídos: n = {n_removido:,.0f}".replace(",", ".")
            else:
                texto_excl = "Excluídos: n = ??? (a preencher)"
            if motivo_prox:
                texto_excl += f"\n({motivo_prox})"

            y_seta = y - box_h / 2 - gap / 2
            ax.annotate(
                texto_excl,
                xy=(box_x + box_w + 0.15, y_seta),
                ha="left", va="center", fontsize=7.6, color="dimgray",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="whitesmoke", edgecolor="lightgray"),
            )

    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Figura salva em {caminho_saida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="fluxo_selecao_amostra.png")
    args = parser.parse_args()
    main(args.saida)