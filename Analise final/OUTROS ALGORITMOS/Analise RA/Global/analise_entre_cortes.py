"""
comparar_frequencia_lift.py

Compara a frequencia geral de habilidades (uniao antecedente + consequente)
entre varios "cortes" de regras de associacao obtidos com limiares de lift
crescentes, gerando um grafico de linhas que evidencia:

  1) se as habilidades mais frequentes nas regras de maior lift pertencem
     as mesmas areas de conhecimento (CH/LC/MT/CN) ou se estao espalhadas
     entre areas distintas;
  2) quais habilidades especificas ganham ou perdem protagonismo a medida
     que o corte fica mais restrito (lift minimo mais alto).

Entrada esperada: uma sequencia de arquivos "frequencia_geral.csv" no mesmo
formato gerado por `frequencia_habilidades()` em analisar_regras.py (colunas
habilidade,frequencia,percentual_regras) — um arquivo por corte de lift,
informados em ORDEM CRESCENTE de restricao (do corte mais amplo/lift minimo
mais baixo para o mais restrito/lift minimo mais alto).

A quantidade de habilidades exibidas no grafico NAO e uma lista fixa de
codigos: e controlada pela variavel MAX_HABILIDADES (ou --max-habilidades),
que limita quantas habilidades entram no grafico, escolhidas dinamicamente a
partir dos proprios dados a cada execucao (ver `selecionar_habilidades`).
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sem interface grafica (necessario em servidor/CLI)
import matplotlib.pyplot as plt
import pandas as pd

# ==== CONFIGURACAO (usada quando o script roda sem argumentos de linha de comando) ====
CAMINHOS_CORTES = [
    "resultados_LIFT_10/frequencia_geral.csv",           # corte 1: lift minimo mais baixo (base completa)
    "resultados_LIFT_20/frequencia_geral.csv",    # corte 2
    "resultados_LIFT_21/frequencia_geral.csv",    # corte 3
    "resultados_LIFT_22/frequencia_geral.csv",    # corte 4
    "resultados_LIFT_23/frequencia_geral.csv",    # corte 5
    "resultados_LIFT_24/frequencia_geral.csv",    # corte 6: lift minimo mais alto (mais restrito)
]
ROTULOS_CORTES = ["1.0", "2.0", "2.1", "2.2", "2.3", "2.4"]
MAX_HABILIDADES = 12  # <<< controla quantas habilidades (linhas) entram no grafico combinado — nao e uma lista fixa
MAX_HABILIDADES_POR_AREA = 15  # <<< idem, mas para cada grafico individual por area (ver GERAR_POR_AREA)
CRITERIO_SELECAO = "maximo"  # "maximo" | "primeiro_corte" | "ultimo_corte" | "variacao"
GERAR_GRAFICO_COMBINADO = True  # grafico unico com as MAX_HABILIDADES mais relevantes (todas as areas juntas)
GERAR_POR_AREA = True  # um grafico por area (CH/LC/MT/CN), mais legivel quando ha muitas habilidades
SAIDA_IMAGEM = "comparativo_frequencia_por_lift.png"
SAIDA_TABELA = "comparativo_frequencia_por_lift.csv"  # None para nao exportar a tabela larga usada no grafico
DPI_IMAGEM = 300
# =======================================================================================

# Paleta categorica por area, validada para seguranca a daltonismo (script
# validate_palette.js da skill de visualizacao de dados: 4 cores em "todos os
# pares" — worst-case CVD ΔE 9.2, normal-vision ΔE 16.3, ambas acima dos
# limiares de 8 e 15 respectivamente). Ordem fixa — nunca e re-atribuida por
# ranking ou pela ordem em que as areas aparecem nos dados. Usada no grafico
# COMBINADO, onde a cor identifica a area de cada habilidade.
CORES_POR_AREA = {
    "CH": "#2a78d6",  # azul
    "LC": "#eb6834",  # laranja
    "MT": "#1baf7a",  # verde-agua
    "CN": "#4a3aa7",  # violeta
}
ORDEM_AREAS = ["CH", "LC", "MT", "CN"]
NOMES_AREAS = {
    "CH": "Ciências Humanas",
    "LC": "Linguagens e Códigos",
    "MT": "Matemática",
    "CN": "Ciências da Natureza",
}

COR_AREA_DESCONHECIDA = "#52514e"  # cinza, para codigos fora do padrao XX_Hnn

# Paleta categorica de 8 cores (mesma familia de tons da paleta por area),
# usada nos graficos POR AREA, onde a cor passa a identificar a habilidade
# especifica (ja que a area inteira do grafico e uma so). Ordem fixa,
# validada para pares adjacentes; alem da 8a habilidade, a cor se repete
# combinada a um estilo de linha diferente (ver _cor_estilo_marcador).
PALETA_CATEGORICA = [
    "#2a78d6",  # 1 azul
    "#eb6834",  # 2 laranja
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 amarelo
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 verde
    "#4a3aa7",  # 7 violeta
    "#e34948",  # 8 vermelho
]

# Dentro de uma mesma area (grafico combinado) ou alem da 8a habilidade
# (graficos por area), a identidade de cada linha nao depende so da cor: cada
# uma tambem recebe um estilo de linha e um marcador (funciona mesmo em
# impressao P&B), alem do rotulo direto no fim da linha.
ESTILOS_LINHA = ["-", "--", ":", "-."]
MARCADORES = ["o", "s", "^", "D", "v", "P", "X", "*"]

CRITERIOS_VALIDOS = {"maximo", "primeiro_corte", "ultimo_corte", "variacao"}


def _cor_estilo_marcador(indice: int) -> tuple:
    """Mapeia um indice de linha (0, 1, 2, ...) para (cor, estilo, marcador)
    usando a paleta categorica de 8 cores. A partir da 9a linha, a cor se
    repete mas combinada a um estilo de linha diferente, para que duas linhas
    nunca fiquem identicas em cor E estilo ao mesmo tempo."""
    n_cores = len(PALETA_CATEGORICA)
    cor = PALETA_CATEGORICA[indice % n_cores]
    estilo = ESTILOS_LINHA[(indice // n_cores) % len(ESTILOS_LINHA)]
    marcador = MARCADORES[indice % len(MARCADORES)]
    return cor, estilo, marcador


def _area_da_habilidade(habilidade: str) -> str:
    """Extrai o prefixo de area (antes do "_") de um codigo de habilidade,
    ex.: "CH_H10" -> "CH". Codigos fora do padrao caem em "Outra"."""
    m = re.match(r"([A-Za-z]+)_", str(habilidade))
    return m.group(1).upper() if m else "Outra"


def carregar_cortes(caminhos: list, rotulos: list | None = None) -> tuple[pd.DataFrame, list]:
    """Le uma lista de CSVs de frequencia geral (um por corte de lift) e monta
    uma matriz larga habilidade x corte, com o percentual_regras de cada
    habilidade em cada corte (0.0 quando a habilidade nao aparece naquele
    corte — o que acontece com frequencia a medida que o lift minimo sobe).
    Retorna (tabela_larga, rotulos_dos_cortes).
    """
    if len(caminhos) < 2:
        raise ValueError("Informe pelo menos 2 cortes (arquivos) para comparar.")

    series_por_corte = []
    n_regras_por_corte = []
    for caminho in caminhos:
        p = Path(caminho)
        if not p.is_file():
            raise FileNotFoundError(f"Arquivo de corte nao encontrado: {p.resolve()}")
        df = pd.read_csv(p)
        faltando = {"habilidade", "percentual_regras"} - set(df.columns)
        if faltando:
            raise ValueError(f"Colunas ausentes em {p.name}: {faltando}")

        series_por_corte.append(df.set_index("habilidade")["percentual_regras"])

        # Numero de regras do corte, reconstituido a partir de frequencia e
        # percentual (percentual = frequencia / n_regras * 100), usado tanto
        # para o rotulo automatico quanto para o aviso de sanidade abaixo.
        if "frequencia" in df.columns and len(df) > 0:
            estimativas = df["frequencia"] / (df["percentual_regras"] / 100)
            n_regras_por_corte.append(round(estimativas.median()))
        else:
            n_regras_por_corte.append(None)

    tabela = pd.concat(series_por_corte, axis=1).fillna(0.0)
    tabela.columns = range(len(caminhos))

    if rotulos is None:
        rotulos = [
            f"n={n:,}".replace(",", ".") if n is not None else Path(c).stem
            for n, c in zip(n_regras_por_corte, caminhos)
        ]
    elif len(rotulos) != len(caminhos):
        raise ValueError("A quantidade de rotulos deve ser igual a quantidade de cortes informados.")

    # Aviso de sanidade: os cortes deveriam vir em ordem crescente de restricao,
    # ou seja, com o numero de regras caindo (ou, no minimo, nao subindo).
    validos = [n for n in n_regras_por_corte if n is not None]
    if len(validos) == len(n_regras_por_corte) and any(
        b > a for a, b in zip(validos, validos[1:])
    ):
        print(
            "Aviso: o numero de regras nao esta em ordem decrescente entre os cortes "
            f"informados ({validos}). Confira se os arquivos foram passados na ordem "
            "certa (do lift minimo mais baixo para o mais alto).",
            file=sys.stderr,
        )

    return tabela, list(rotulos)


def selecionar_habilidades(
    tabela: pd.DataFrame, max_habilidades: int, criterio: str = "maximo"
) -> list:
    """Seleciona, no maximo, `max_habilidades` habilidades para exibir no
    grafico. A selecao NUNCA e uma lista fixa de codigos: e recalculada a
    partir dos dados carregados a cada execucao, segundo `criterio`:

      - "maximo": habilidades com maior percentual em pelo menos um dos
        cortes — inclui tanto habilidades estaveis quanto as que so se
        destacam nos cortes de lift mais alto (padrao);
      - "primeiro_corte": as mais frequentes no corte mais amplo (base geral);
      - "ultimo_corte": as mais frequentes no corte mais restrito (maior lift);
      - "variacao": maior amplitude (maximo - minimo) entre os cortes —
        evidencia as habilidades que mais sobem ou descem ao longo dos cortes.
    """
    if criterio not in CRITERIOS_VALIDOS:
        raise ValueError(f"Criterio de selecao desconhecido: {criterio!r} (opcoes: {sorted(CRITERIOS_VALIDOS)})")

    if criterio == "maximo":
        pontuacao = tabela.max(axis=1)
    elif criterio == "primeiro_corte":
        pontuacao = tabela.iloc[:, 0]
    elif criterio == "ultimo_corte":
        pontuacao = tabela.iloc[:, -1]
    else:  # "variacao"
        pontuacao = tabela.max(axis=1) - tabela.min(axis=1)

    return pontuacao.sort_values(ascending=False).head(max_habilidades).index.tolist()


def _distribuir_rotulos(pontos: list, espaco_minimo: float = 4.0) -> dict:
    """Recebe uma lista de (habilidade, y_final) e devolve um dict habilidade
    -> y_ajustado com espacamento vertical minimo entre rotulos, preservando a
    ordem relativa dos valores. Evita que rotulos de linhas com valor final
    proximo (ex.: varias habilidades terminando entre 43% e 52%) se sobreponham
    no grafico."""
    ordenados = sorted(pontos, key=lambda p: p[1])
    ajustados = {}
    y_anterior = None
    for hab, y in ordenados:
        y_ajustado = y if y_anterior is None else max(y, y_anterior + espaco_minimo)
        ajustados[hab] = y_ajustado
        y_anterior = y_ajustado
    return ajustados


def _plotar_series_com_rotulos(ax, x: list, series: list) -> None:
    """Desenha uma linha por item de `series` — cada item e uma tupla
    (habilidade, y_valores, cor, estilo, marcador) — e coloca um rotulo com o
    codigo da habilidade ao final de cada linha, aplicando espacamento
    vertical minimo entre rotulos proximos (`_distribuir_rotulos`) para evitar
    sobreposicao de texto. Reaproveitada tanto pelo grafico combinado quanto
    pelos graficos por area."""
    y_rotulo_por_habilidade = _distribuir_rotulos(
        [(hab, y[-1]) for hab, y, _cor, _estilo, _marcador in series]
    )

    for hab, y, cor, estilo, marcador in series:
        ax.plot(
            x, y,
            color=cor,
            linestyle=estilo,
            marker=marcador,
            markersize=6,
            linewidth=1.8,
            label=hab,
        )
        y_rotulo = y_rotulo_por_habilidade[hab]
        # Se o rotulo precisou ser deslocado para nao sobrepor outro, uma
        # linha-guia fina conecta o fim da serie ao rotulo.
        if abs(y_rotulo - y[-1]) > 0.5:
            ax.plot(
                [x[-1], x[-1] + 0.12], [y[-1], y_rotulo],
                color=cor, linewidth=0.6, alpha=0.6, zorder=1,
            )
        ax.annotate(
            hab,
            xy=(x[-1] + 0.12, y_rotulo),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            color=cor,
            va="center",
        )


def _formatar_eixos_comuns(ax, x: list, rotulos_cortes: list) -> None:
    """Aplica aos eixos as configuracoes compartilhadas por todos os graficos
    deste script (combinado e por area), para manter a mesma escala e o mesmo
    estilo visual entre eles."""
    ax.set_xticks(x)
    ax.set_xticklabels(rotulos_cortes)
    ax.set_xlabel("Corte de lift")
    ax.set_ylabel("% das regras em que a habilidade aparece")
    ax.set_ylim(0, 100)
    ax.set_xlim(x[0] - 0.05, x[-1] + 0.55)  # espaco a direita para os rotulos das linhas
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.6, color="#c3c2b7")
    ax.set_axisbelow(True)


def gerar_grafico_comparativo(
    tabela: pd.DataFrame,
    rotulos_cortes: list,
    habilidades: list,
    caminho_saida: Path,
    dpi: int = DPI_IMAGEM,
) -> None:
    """Gera o grafico combinado (todas as areas juntas) comparando a
    frequencia (% das regras) de cada habilidade selecionada ao longo dos
    cortes de lift.

    Codificacao visual: a COR identifica a AREA de conhecimento (CH/LC/MT/CN)
    — a pergunta "as regras mais fortes vem de areas distintas ou da mesma
    area?" e respondida pela distribuicao de cores no grafico. Dentro de uma
    mesma area, o ESTILO DE LINHA/MARCADOR e um ROTULO no fim da linha
    identificam a habilidade especifica, para que a identidade de cada serie
    nunca dependa so da cor. Com muitas habilidades ao mesmo tempo, prefira os
    graficos por area (`gerar_graficos_por_area`), mais legiveis.
    """
    habilidades_por_area: dict = {}
    for hab in habilidades:
        habilidades_por_area.setdefault(_area_da_habilidade(hab), []).append(hab)

    areas_presentes = ORDEM_AREAS + [a for a in habilidades_por_area if a not in ORDEM_AREAS]
    x = list(range(len(rotulos_cortes)))

    series = []
    for area in areas_presentes:
        cor = CORES_POR_AREA.get(area, COR_AREA_DESCONHECIDA)
        for i, hab in enumerate(habilidades_por_area.get(area, [])):
            y = tabela.loc[hab, tabela.columns].tolist()
            estilo = ESTILOS_LINHA[i % len(ESTILOS_LINHA)]
            marcador = MARCADORES[i % len(MARCADORES)]
            series.append((hab, y, cor, estilo, marcador))

    with plt.rc_context({"font.family": "serif", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(9.5, 5.8))

        _plotar_series_com_rotulos(ax, x, series)
        _formatar_eixos_comuns(ax, x, rotulos_cortes)

        # Legenda por AREA (a cor e o que responde a pergunta de pesquisa);
        # a habilidade especifica de cada linha ja fica legivel no rotulo
        # colocado ao final de cada serie.
        handles_area = [
            plt.Line2D([0], [0], color=CORES_POR_AREA[a], linewidth=2.2, label=a)
            for a in ORDEM_AREAS
            if habilidades_por_area.get(a)
        ]
        ax.legend(
            handles=handles_area,
            title="Área (cor)",
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
            frameon=False,
            fontsize=9,
            title_fontsize=9,
        )

        fig.tight_layout()
        fig.savefig(caminho_saida, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def gerar_grafico_area(
    tabela_area: pd.DataFrame,
    rotulos_cortes: list,
    habilidades: list,
    area: str,
    caminho_saida: Path,
    dpi: int = DPI_IMAGEM,
) -> None:
    """Gera um grafico com as habilidades de UMA UNICA area (CH, LC, MT ou
    CN), para os casos em que o grafico combinado com todas as areas fica
    ilegivel. Como o grafico ja e de uma so area, a COR passa a identificar a
    HABILIDADE especifica (paleta categorica de 8 cores); alem da 8a
    habilidade, a cor se repete combinada a um estilo de linha diferente, e o
    rotulo direto ao final de cada linha garante que a identidade nunca
    dependa so da cor.
    """
    x = list(range(len(rotulos_cortes)))

    series = []
    for i, hab in enumerate(habilidades):
        y = tabela_area.loc[hab, tabela_area.columns].tolist()
        cor, estilo, marcador = _cor_estilo_marcador(i)
        series.append((hab, y, cor, estilo, marcador))

    with plt.rc_context({"font.family": "serif", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(8.5, 5.5))

        _plotar_series_com_rotulos(ax, x, series)
        _formatar_eixos_comuns(ax, x, rotulos_cortes)

        nome_area = NOMES_AREAS.get(area, area)
        ax.set_title(f"{nome_area} ({area})", fontsize=12, loc="left")

        fig.tight_layout()
        fig.savefig(caminho_saida, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def gerar_graficos_por_area(
    tabela: pd.DataFrame,
    rotulos_cortes: list,
    caminho_saida_base: Path,
    max_habilidades_por_area: int = MAX_HABILIDADES_POR_AREA,
    criterio_selecao: str = CRITERIO_SELECAO,
    dpi: int = DPI_IMAGEM,
) -> list:
    """Gera um grafico por area do conhecimento presente nos dados (CH, LC,
    MT, CN, ou qualquer outro prefixo encontrado), cada um com ate
    `max_habilidades_por_area` habilidades DAQUELA area (selecionadas pelo
    mesmo criterio de `selecionar_habilidades`, mas aplicado so as habilidades
    da area). Isso permite olhar todas as habilidades sem lotar um unico
    grafico. Retorna a lista de caminhos gerados."""
    areas_nos_dados = sorted(
        {_area_da_habilidade(h) for h in tabela.index},
        key=lambda a: ORDEM_AREAS.index(a) if a in ORDEM_AREAS else len(ORDEM_AREAS),
    )

    caminhos_gerados = []
    for area in areas_nos_dados:
        habilidades_area = [h for h in tabela.index if _area_da_habilidade(h) == area]
        tabela_area = tabela.loc[habilidades_area]
        selecionadas = selecionar_habilidades(tabela_area, max_habilidades_por_area, criterio_selecao)
        if not selecionadas:
            continue

        caminho = caminho_saida_base.with_name(
            f"{caminho_saida_base.stem}_{area}{caminho_saida_base.suffix}"
        )
        gerar_grafico_area(tabela_area, rotulos_cortes, selecionadas, area, caminho, dpi=dpi)
        caminhos_gerados.append(caminho)

        print(f"\n[{area}] {len(selecionadas)} de no maximo {max_habilidades_por_area} habilidades:")
        for hab in selecionadas:
            valores = " -> ".join(f"{v:.1f}%" for v in tabela_area.loc[hab, tabela_area.columns])
            print(f"    {hab}: {valores}")
        print(f"  Grafico salvo em: {caminho.resolve()}")

    return caminhos_gerados


def gerar_comparativo(
    caminhos_cortes: list,
    rotulos_cortes: list | None = None,
    max_habilidades: int = MAX_HABILIDADES,
    criterio_selecao: str = CRITERIO_SELECAO,
    saida_imagem: str = SAIDA_IMAGEM,
    saida_tabela: str | None = SAIDA_TABELA,
    dpi: int = DPI_IMAGEM,
    gerar_combinado: bool = GERAR_GRAFICO_COMBINADO,
    gerar_por_area: bool = GERAR_POR_AREA,
    max_habilidades_por_area: int = MAX_HABILIDADES_POR_AREA,
) -> None:
    tabela, rotulos = carregar_cortes(caminhos_cortes, rotulos_cortes)

    print(f"Cortes carregados: {len(caminhos_cortes)} ({', '.join(rotulos)})")
    print(f"Habilidades distintas nos cortes: {len(tabela)}")

    habilidades_combinado = []
    if gerar_combinado:
        habilidades_combinado = selecionar_habilidades(tabela, max_habilidades, criterio_selecao)
        print(
            f"\n=== Grafico combinado: {len(habilidades_combinado)} de no maximo "
            f"{max_habilidades} habilidades (criterio: {criterio_selecao}) ==="
        )
        for hab in habilidades_combinado:
            area = _area_da_habilidade(hab)
            valores = " -> ".join(f"{v:.1f}%" for v in tabela.loc[hab, tabela.columns])
            print(f"  [{area}] {hab}: {valores}")

        caminho_imagem = Path(saida_imagem)
        caminho_imagem.parent.mkdir(parents=True, exist_ok=True)
        gerar_grafico_comparativo(tabela, rotulos, habilidades_combinado, caminho_imagem, dpi=dpi)
        print(f"Grafico salvo em: {caminho_imagem.resolve()}")

    if gerar_por_area:
        print(f"\n=== Graficos por area (ate {max_habilidades_por_area} habilidades cada) ===")
        Path(saida_imagem).parent.mkdir(parents=True, exist_ok=True)
        gerar_graficos_por_area(
            tabela, rotulos, Path(saida_imagem),
            max_habilidades_por_area=max_habilidades_por_area,
            criterio_selecao=criterio_selecao,
            dpi=dpi,
        )

    if saida_tabela:
        # Exporta a tabela larga com todas as habilidades que entraram em pelo
        # menos um dos graficos gerados (combinado e/ou por area).
        habilidades_exportar = tabela.index.tolist() if gerar_por_area else habilidades_combinado
        caminho_tabela = Path(saida_tabela)
        caminho_tabela.parent.mkdir(parents=True, exist_ok=True)
        tabela_export = tabela.loc[habilidades_exportar].copy()
        tabela_export.columns = rotulos
        tabela_export.insert(0, "area", [_area_da_habilidade(h) for h in tabela_export.index])
        tabela_export.to_csv(caminho_tabela)
        print(f"\nTabela usada nos graficos salva em: {caminho_tabela.resolve()}")


def main():
    if len(sys.argv) == 1:
        gerar_comparativo(
            CAMINHOS_CORTES, ROTULOS_CORTES, MAX_HABILIDADES, CRITERIO_SELECAO,
            SAIDA_IMAGEM, SAIDA_TABELA, DPI_IMAGEM,
            GERAR_GRAFICO_COMBINADO, GERAR_POR_AREA, MAX_HABILIDADES_POR_AREA,
        )
        return

    parser = argparse.ArgumentParser(
        description="Compara a frequencia geral de habilidades entre cortes de lift crescente."
    )
    parser.add_argument(
        "cortes",
        nargs="+",
        help="Caminhos dos CSVs de frequencia geral, um por corte, em ordem crescente de lift minimo.",
    )
    parser.add_argument(
        "--rotulos",
        default=None,
        help="Rotulos dos cortes para o eixo X, separados por virgula (mesma ordem dos arquivos). "
             "Se omitido, usa 'n=<regras estimadas>' calculado a partir dos proprios CSVs.",
    )
    parser.add_argument(
        "--max-habilidades",
        type=int,
        default=MAX_HABILIDADES,
        help=f"Quantidade maxima de habilidades no grafico COMBINADO, todas as areas juntas (padrao: {MAX_HABILIDADES}).",
    )
    parser.add_argument(
        "--max-habilidades-por-area",
        type=int,
        default=MAX_HABILIDADES_POR_AREA,
        help=f"Quantidade maxima de habilidades em cada grafico POR AREA (padrao: {MAX_HABILIDADES_POR_AREA}).",
    )
    parser.add_argument(
        "--criterio",
        choices=sorted(CRITERIOS_VALIDOS),
        default=CRITERIO_SELECAO,
        help=f"Criterio de selecao das habilidades exibidas, valido para ambos os modos (padrao: {CRITERIO_SELECAO}).",
    )
    parser.add_argument(
        "--sem-combinado",
        action="store_true",
        help="Nao gera o grafico combinado (todas as areas juntas) — util quando ele fica ilegivel.",
    )
    parser.add_argument(
        "--sem-por-area",
        action="store_true",
        help="Nao gera os graficos individuais por area.",
    )
    parser.add_argument("--saida", default=SAIDA_IMAGEM, help="Caminho do PNG de saida do grafico combinado "
                                                               "(os graficos por area usam o mesmo nome com um sufixo _AREA).")
    parser.add_argument(
        "--saida-tabela",
        default=SAIDA_TABELA,
        help="Caminho do CSV com a tabela larga usada nos graficos (use '' para nao exportar).",
    )
    parser.add_argument("--dpi", type=int, default=DPI_IMAGEM, help="Resolucao (DPI) dos PNGs gerados.")
    args = parser.parse_args()

    rotulos = args.rotulos.split(",") if args.rotulos else None
    saida_tabela = args.saida_tabela or None

    gerar_comparativo(
        args.cortes, rotulos, args.max_habilidades, args.criterio,
        args.saida, saida_tabela, args.dpi,
        gerar_combinado=not args.sem_combinado,
        gerar_por_area=not args.sem_por_area,
        max_habilidades_por_area=args.max_habilidades_por_area,
    )


if __name__ == "__main__":
    main()