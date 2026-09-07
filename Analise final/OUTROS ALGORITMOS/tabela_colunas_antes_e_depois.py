"""
Gera UM único gráfico — tabela no estilo booktabs da figura de referência
(regra grossa no topo, regra fina sob o cabeçalho, regra grossa no rodapé, sem
linhas verticais) — comparando apenas o número de colunas antes e depois da
etapa de Transformação dos Dados (Seção 4.4), com Antes/Depois lado a lado
(horizontal) e uma linha por dimensão (Socioeconômico, Habilidades), em vez de
uma lista vertical de métricas.

PREENCHA (ou confira) as duas listas BASE_ANTES/BASE_DEPOIS abaixo com os nomes
reais das colunas antes e depois da transformação (df.columns.tolist() em cada
ponto do seu notebook). O script separa sozinho as colunas de habilidade
(padrão LC_H#/CH_H#/CN_H#/MT_H#) do restante — tratado como a dimensão
socioeconômica, no mesmo sentido de COLUNAS_SOCIO/COLUNAS_HABILIDADES do seu
script de mineração local — e gera:
  - `tabela_colunas_antes_depois.png`, a figura única para o capítulo
  - por dimensão, um .txt com os nomes das colunas removidas e outro com as
    adicionadas (não entra na figura, só para consulta/texto complementar)

USO:
    python tabela_colunas_antes_depois.py
"""

import re
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ======================================================================
# PREENCHA AQUI — cole os nomes das colunas antes e depois da etapa de
# Transformação dos Dados (Seção 4.4). Pode ser o resultado direto de
# df.columns.tolist() em cada um dos dois pontos do seu notebook.
# ======================================================================

BASE_ANTES = [
    'NU_INSCRICAO', 'NU_ANO', 'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL',
    'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU',
    'TP_ESCOLA', 'TP_ENSINO', 'IN_TREINEIRO', 'CO_MUNICIPIO_ESC',
    'NO_MUNICIPIO_ESC', 'CO_UF_ESC', 'SG_UF_ESC', 'TP_DEPENDENCIA_ADM_ESC',
    'TP_LOCALIZACAO_ESC', 'TP_SIT_FUNC_ESC', 'CO_MUNICIPIO_PROVA',
    'NO_MUNICIPIO_PROVA', 'CO_UF_PROVA', 'SG_UF_PROVA', 'TP_PRESENCA_CN',
    'TP_PRESENCA_CH', 'TP_PRESENCA_LC', 'TP_PRESENCA_MT', 'CO_PROVA_CN',
    'CO_PROVA_CH', 'CO_PROVA_LC', 'CO_PROVA_MT', 'NU_NOTA_CN', 'NU_NOTA_CH',
    'NU_NOTA_LC', 'NU_NOTA_MT', 'TX_RESPOSTAS_CN', 'TX_RESPOSTAS_CH',
    'TX_RESPOSTAS_LC', 'TX_RESPOSTAS_MT', 'TP_LINGUA', 'TX_GABARITO_CN',
    'TX_GABARITO_CH', 'TX_GABARITO_LC', 'TX_GABARITO_MT', 'TP_STATUS_REDACAO',
    'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3', 'NU_NOTA_COMP4',
    'NU_NOTA_COMP5', 'NU_NOTA_REDACAO', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005',
    'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014',
    'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023',
    'Q024', 'Q025',
]

BASE_DEPOIS = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA',
    'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 'NU_NOTA_CN', 'NU_NOTA_CH',
    'NU_NOTA_LC', 'NU_NOTA_MT', 'TP_LINGUA', 'NU_NOTA_REDACAO', 'Q001', 'Q002',
    'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011',
    'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020',
    'Q021', 'Q022', 'Q023', 'Q024', 'Q025',
    'LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9',
    'LC_H10', 'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16',
    'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21', 'LC_H22', 'LC_H23',
    'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30',
    'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8',
    'CH_H9', 'CH_H10', 'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15',
    'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20', 'CH_H21', 'CH_H22',
    'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29',
    'CH_H30', 'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7',
    'CN_H8', 'CN_H9', 'CN_H10', 'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14',
    'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20', 'CN_H21',
    'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28',
    'CN_H29', 'CN_H30', 'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6',
    'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10', 'MT_H11', 'MT_H12', 'MT_H13',
    'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20',
    'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27',
    'MT_H28', 'MT_H29', 'MT_H30',
]

# Padrão que identifica uma coluna de habilidade (LC_H1, CH_H12, ...).
PADRAO_HABILIDADE = re.compile(r'^(LC|CH|CN|MT)_H\d+$')

# As seis categorias da estrutura dos microdados de participantes, exatamente
# como descritas na Seção 4.2 (12 + 7 + 4 + 21 + 7 + 25 = 76 variáveis).
CATEGORIAS_PARTICIPANTE = [
    ("Dados do participante", [
        'NU_INSCRICAO', 'NU_ANO', 'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL',
        'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU',
        'TP_ESCOLA', 'TP_ENSINO', 'IN_TREINEIRO',
    ]),
    ("Dados da escola", [
        'CO_MUNICIPIO_ESC', 'NO_MUNICIPIO_ESC', 'CO_UF_ESC', 'SG_UF_ESC',
        'TP_DEPENDENCIA_ADM_ESC', 'TP_LOCALIZACAO_ESC', 'TP_SIT_FUNC_ESC',
    ]),
    ("Dados do local de aplicação da prova", [
        'CO_MUNICIPIO_PROVA', 'NO_MUNICIPIO_PROVA', 'CO_UF_PROVA', 'SG_UF_PROVA',
    ]),
    ("Dados da prova objetiva", [
        'TP_PRESENCA_CN', 'TP_PRESENCA_CH', 'TP_PRESENCA_LC', 'TP_PRESENCA_MT',
        'CO_PROVA_CN', 'CO_PROVA_CH', 'CO_PROVA_LC', 'CO_PROVA_MT',
        'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT',
        'TX_RESPOSTAS_CN', 'TX_RESPOSTAS_CH', 'TX_RESPOSTAS_LC', 'TX_RESPOSTAS_MT',
        'TP_LINGUA', 'TX_GABARITO_CN', 'TX_GABARITO_CH', 'TX_GABARITO_LC', 'TX_GABARITO_MT',
    ]),
    ("Dados da redação", [
        'TP_STATUS_REDACAO', 'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3',
        'NU_NOTA_COMP4', 'NU_NOTA_COMP5', 'NU_NOTA_REDACAO',
    ]),
    ("Dados do questionário socioeconômico", [
        'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009',
        'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018',
        'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025',
    ]),
]

# Quantas habilidades a Matriz de Referência prevê por área (30 x 4 = 120).
# Não usado na figura atual (só Antes/Depois); mantido caso queira reintroduzir
# uma linha "habilidades não avaliadas" (120 - len(depois_hab)) mais tarde.
HABILIDADES_PREVISTAS = 120

# ======================================================================


def _largura_texto_polegadas(texto, fontsize, dpi, negrito=False):
    """Mede a largura de um texto em polegadas, sem depender de eixo/xlim
    nenhum (bbox_inches="tight" não funciona aqui: o retângulo do Axes conta
    inteiro para o corte, então a largura precisa ser calculada de antemão)."""
    fig_medicao = plt.figure(dpi=dpi)
    t = fig_medicao.text(0, 0, texto, fontsize=fontsize, fontweight="bold" if negrito else "normal")
    fig_medicao.canvas.draw()
    largura_px = t.get_window_extent(renderer=fig_medicao.canvas.get_renderer()).width
    plt.close(fig_medicao)
    return largura_px / dpi


def renderizar_tabela(titulos, linhas, caminho_saida, destacar_ultima_linha=False):
    """Desenha uma tabela de N colunas no estilo booktabs (regra grossa no topo
    e no rodapé, regra fina sob o cabeçalho, sem linhas verticais/internas):
    `titulos` é a lista de cabeçalhos e cada item de `linhas` é uma tupla com
    um valor por coluna. A primeira coluna fica alinhada à esquerda (rótulo);
    as demais ficam alinhadas à direita (valores), como numa tabela de
    comparação numérica. A figura nasce do tamanho exato do conteúdo (eixo
    preenchendo 100% da figura, 1 unidade de dado = 1 polegada) em vez de
    depender de bbox_inches="tight", que conta o retângulo do Axes inteiro e
    deixava sobra de espaço em branco."""

    plt.rcParams.update({"font.family": "serif"})
    dpi = 300
    fs_cabecalho, fs_corpo = 11.5, 10.8
    n_col = len(titulos)

    # --- Passo 1: medir, em polegadas, a célula mais larga de cada coluna ---
    # (a última linha é medida em negrito quando destacada, senão a largura
    # calculada aqui ficaria menor que o texto em negrito de fato desenhado)
    larguras_col = []
    for j in range(n_col):
        larguras = [_largura_texto_polegadas(titulos[j], fs_cabecalho, dpi, negrito=True)]
        for i, linha in enumerate(linhas):
            negrito = destacar_ultima_linha and i == len(linhas) - 1
            larguras.append(_largura_texto_polegadas(str(linha[j]), fs_corpo, dpi, negrito=negrito))
        larguras_col.append(max(larguras))

    margem_esq = 0.25
    espaco_entre_colunas = 0.55
    margem_dir = 0.25

    x_col = [margem_esq]
    for j in range(1, n_col):
        x_col.append(x_col[j - 1] + larguras_col[j - 1] + espaco_entre_colunas)
    largura_total = x_col[-1] + larguras_col[-1] + margem_dir

    # --- Passo 2: layout vertical, também em polegadas ---
    n_linhas = len(linhas)
    altura_linha = 0.42
    altura_cabecalho = 0.55
    margem_topo = 0.18
    margem_base = 0.18
    fig_h = margem_topo + altura_cabecalho + altura_linha * n_linhas + margem_base

    fig = plt.figure(figsize=(largura_total, fig_h), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])  # eixo cobre 100% da figura: sem margens ocultas
    ax.set_xlim(0, largura_total)
    ax.set_ylim(0, fig_h)
    ax.invert_yaxis()  # y cresce para baixo: mais simples de posicionar linha a linha
    ax.axis("off")

    y_cabecalho = margem_topo + altura_cabecalho / 2
    for j in range(n_col):
        ha = "left" if j == 0 else "right"
        x_texto = x_col[j] if j == 0 else x_col[j] + larguras_col[j]
        ax.text(x_texto, y_cabecalho, titulos[j], ha=ha, va="center", fontsize=fs_cabecalho, fontweight="bold")

    y0_corpo = margem_topo + altura_cabecalho
    for i, linha in enumerate(linhas):
        y = y0_corpo + altura_linha * (i + 0.5)
        eh_ultima = destacar_ultima_linha and i == n_linhas - 1
        for j in range(n_col):
            ha = "left" if j == 0 else "right"
            x_texto = x_col[j] if j == 0 else x_col[j] + larguras_col[j]
            ax.text(x_texto, y, str(linha[j]), ha=ha, va="center", fontsize=fs_corpo,
                    fontweight="bold" if eh_ultima else "normal")

    # regras horizontais no estilo booktabs (sem linhas verticais)
    def regra(y, lw):
        ax.add_line(Line2D([0, largura_total], [y, y], color="black", linewidth=lw, transform=ax.transData))

    regra(margem_topo, 1.6)                      # \toprule
    regra(margem_topo + altura_cabecalho, 0.9)   # \midrule (sob o cabeçalho)
    if destacar_ultima_linha and n_linhas > 1:
        regra(y0_corpo + altura_linha * (n_linhas - 1), 0.9)  # regra fina antes do total
    regra(fig_h - margem_base, 1.6)              # \bottomrule

    plt.savefig(caminho_saida, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Figura salva em {caminho_saida}")


def _salvar_diferencas(nome, colunas_antes, colunas_depois):
    """Salva os nomes reais das colunas removidas/adicionadas em cada
    dimensão — não entra na figura, é só para consulta/texto complementar."""
    removidas = [c for c in colunas_antes if c not in colunas_depois]
    adicionadas = [c for c in colunas_depois if c not in colunas_antes]
    with open(f"colunas_removidas_{nome}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(removidas))
    with open(f"colunas_adicionadas_{nome}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(adicionadas))


def main():
    if not BASE_ANTES or not BASE_DEPOIS:
        print(
            "Aviso: BASE_ANTES e/ou BASE_DEPOIS ainda estão vazias.\n"
            "Preencha as duas listas no topo do script com os nomes reais das\n"
            "colunas (df.columns.tolist() antes e depois da Seção 4.4) e rode de novo."
        )
        return

    antes_hab = [c for c in BASE_ANTES if PADRAO_HABILIDADE.match(c)]
    depois_hab = [c for c in BASE_DEPOIS if PADRAO_HABILIDADE.match(c)]

    # Um único gráfico, com Antes/Depois lado a lado (horizontal) em vez de
    # empilhados um sob o outro (vertical): uma linha por categoria da Seção
    # 4.2, na mesma ordem em que aparecem no texto, mais a linha de habilidades.
    titulos = ["Atributo", "Antes", "Depois"]
    linhas = []
    for nome_categoria, colunas_categoria in CATEGORIAS_PARTICIPANTE:
        antes_cat = [c for c in colunas_categoria if c in BASE_ANTES]
        depois_cat = [c for c in colunas_categoria if c in BASE_DEPOIS]
        _salvar_diferencas(nome_categoria.lower().replace(" ", "_"), antes_cat, depois_cat)
        linhas.append((nome_categoria, len(antes_cat), len(depois_cat)))

    _salvar_diferencas("habilidades", antes_hab, depois_hab)
    linhas.append(("Habilidades", len(antes_hab), len(depois_hab)))

    total_antes = sum(linha[1] for linha in linhas)
    total_depois = sum(linha[2] for linha in linhas)
    linhas.append(("Total", total_antes, total_depois))

    renderizar_tabela(titulos, linhas, "tabela_colunas_antes_depois.png", destacar_ultima_linha=True)

    for rotulo, antes, depois in linhas:
        print(f"{rotulo}: antes={antes} depois={depois}")

    # conferência: a soma das categorias de participante deve bater com 76
    soma_categorias = sum(len(cols) for _, cols in CATEGORIAS_PARTICIPANTE)
    if soma_categorias != len(BASE_ANTES):
        print(
            f"\nAviso: a soma das 6 categorias ({soma_categorias}) não bate com "
            f"BASE_ANTES ({len(BASE_ANTES)}) — confira se alguma coluna mudou."
        )


if __name__ == "__main__":
    main()