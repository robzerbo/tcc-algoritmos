import os
import glob
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 50)

# =============================================================================
# O que este script faz
# =============================================================================
#
# Não roda HDBSCAN de novo, não escolhe corte nem configuração "vencedora".
# Só LÊ os CSVs de grid search que você já calculou (bruto, refinado, ou
# qualquer investigação extra salva à parte) e monta TABELAS — em CSV e PNG
# — prontas pra virar tabela de artigo/TCC ou pra você recortar manualmente:
#
#   1) resumo_por_corte.csv
#      uma linha por corte de lift: quantas configurações foram testadas,
#      quantas não geraram cluster nenhum (n_clusters=0), quantas geraram só
#      2 clusters, e média/mediana/moda de % de ruído e de DBCV.
#   2) distribuicao_n_clusters_por_corte.csv
#      tabela de contingência corte × nº de clusters obtidos (contagem) — dá
#      pra ver exatamente quantas configurações caíram em cada quantidade de
#      cluster, corte a corte.
#   3) configuracoes_ordenadas_por_corte.csv
#      TODAS as configurações testadas em cada corte, ordenadas da maior pra
#      menor DBCV (as com n_clusters 0/1, onde DBCV não existe, ficam no
#      final) — a tabela "crua" pra você escolher manualmente as melhores de
#      cada corte, com % de ruído e nº de clusters ao lado pra avaliar o
#      compromisso. Configurações em CONFIGURACOES_DESTACADAS vêm marcadas.
#   4) comparacao_cortes_lift.png
#      imagem com UMA tabela comparando os recortes de lift entre si: pra
#      cada corte, ruído mínimo/máximo e DBCV mínimo/máximo observados entre
#      todas as configurações testadas naquele corte.
#   5) top_configuracoes_dbcv.png
#      imagem com UMA tabela das TOP_N_IMAGEM configurações de maior DBCV,
#      GLOBAL entre todos os cortes de lift (não é top N por corte — é o
#      ranking geral, com a coluna "Corte de lift" dizendo de onde cada
#      configuração veio), mostrando min_cluster_size, min_samples, ruído e
#      DBCV.

CORTES_LIFT = [2.0, 2.1, 2.2, 2.3, 2.4]

# Onde procurar os GS_*_LIFT_XX.csv já calculados — aceita mais de uma pasta.
PASTA_GRID = "resultado_grid_search_hdbscan_regras"

# Configurações que você já decidiu destacar (mesmas do comparar_cortes_lift.py,
# se quiser manter os dois scripts consistentes). Só usadas pra marcar uma
# coluna "destacado" na tabela ordenada — não muda nenhum cálculo.
CONFIGURACOES_DESTACADAS = [
    {"corte_lift": 2.0, "min_cluster_size": 40, "min_samples": 8},
    {"corte_lift": 2.0, "min_cluster_size": 32, "min_samples": 12},
]

# Quantas configurações entram na imagem "top configurações por DBCV"
# (top_configuracoes_dbcv.png). É um ranking GLOBAL — mistura configurações
# de cortes de lift diferentes na mesma lista, ordenadas só pelo DBCV.
TOP_N_IMAGEM = 10

# Números com vírgula decimal (0,8695) em vez de ponto (0.8695) — padrão
# de artigo/TCC em português. Troque para False se preferir ponto.
USAR_VIRGULA_DECIMAL = True

OUTPUT_DIR = "tabelas_gridsearch"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def sufixo_lift(valor_lift):
    return f"_LIFT_{int(round(valor_lift * 10)):02d}"


def arquivos_grid_do_corte(valor_lift):
    padrao = f"GS_CORR_TARGET_SUP_10{sufixo_lift(valor_lift)}.csv"
    encontrados = []
    encontrados.extend(glob.glob(os.path.join(PASTA_GRID, padrao)))
    vistos, unicos = set(), []
    for caminho in encontrados:
        caminho_abs = os.path.abspath(caminho)
        if caminho_abs not in vistos:
            vistos.add(caminho_abs)
            unicos.append(caminho)
    return unicos


def montar_tabela_grid_consolidada(cortes=CORTES_LIFT):
    partes = []
    for valor_lift in cortes:
        arquivos = arquivos_grid_do_corte(valor_lift)
        if not arquivos:
            print(f"Aviso: nenhum CSV de grid search achado pro corte {valor_lift} "
                  f"(procurei por 'GS_*{sufixo_lift(valor_lift)}*.csv' em {PASTA_GRID}).")
            continue
        for caminho in arquivos:
            df = pd.read_csv(caminho, sep=";")
            df["corte_lift"] = valor_lift
            df["arquivo_origem"] = os.path.basename(caminho)
            partes.append(df)
    if not partes:
        print("Nenhum arquivo de grid search encontrado — confira PASTA_GRID.")
        return pd.DataFrame()
    df_todos = pd.concat(partes, ignore_index=True)
    antes = len(df_todos)
    df_todos = df_todos.drop_duplicates(
        subset=["corte_lift", "min_cluster_size", "min_samples"], keep="first"
    )
    if len(df_todos) < antes:
        print(f"  ({antes - len(df_todos)} linhas duplicadas entre arquivos removidas)")
    return df_todos


def moda(serie):
    """Primeiro valor mais frequente. Com métricas contínuas e grid pequeno,
    é comum não haver repetição — nesse caso a moda não é muito informativa
    (fica igual à mediana ou a um valor qualquer entre os empatados); mantida
    porque foi pedida, mas leia ao lado de média/mediana, não isolada."""
    s = serie.dropna()
    if s.empty:
        return np.nan
    m = s.mode()
    return m.iloc[0] if not m.empty else np.nan


def resumo_por_corte(df_grid):
    linhas = []
    for c in CORTES_LIFT:
        sub = df_grid[df_grid["corte_lift"] == c]
        if sub.empty:
            continue
        ruido = sub["ruido_pct"].dropna()
        dbcv = sub["dbcv"].dropna()
        linhas.append({
            "corte_lift": c,
            "n_configuracoes": len(sub),
            "n_sem_cluster": int((sub["n_clusters"] == 0).sum()),
            "n_dois_clusters": int((sub["n_clusters"] == 2).sum()),
            "n_dbcv_validos": len(dbcv),
            "ruido_media": ruido.mean(),
            "ruido_mediana": ruido.median(),
            "ruido_moda": moda(ruido),
            "dbcv_media": dbcv.mean(),
            "dbcv_mediana": dbcv.median(),
            "dbcv_moda": moda(dbcv),
        })
    return pd.DataFrame(linhas)


def distribuicao_n_clusters(df_grid):
    """Tabela de contingência: corte de lift × nº de clusters obtidos
    (contagem de configurações). Deixa explícito quantas configurações
    zeraram (n_clusters=0), quantas pararam em 2, etc., corte a corte."""
    if df_grid.empty:
        return pd.DataFrame()
    tab = pd.crosstab(df_grid["corte_lift"], df_grid["n_clusters"])
    tab = tab.reindex(CORTES_LIFT).dropna(how="all")
    tab.index.name = "corte_lift"
    return tab


def configuracoes_ordenadas_por_corte(df_grid):
    """Todas as configurações testadas, corte a corte, da maior pra menor
    DBCV (NaN — sem cluster suficiente pra calcular — vai pro final)."""
    colunas = ["corte_lift", "min_cluster_size", "min_samples", "n_clusters",
               "ruido_pct", "dbcv", "silhouette", "destacado", "arquivo_origem"]
    partes = []
    for c in CORTES_LIFT:
        sub = df_grid[df_grid["corte_lift"] == c].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("dbcv", ascending=False, na_position="last").reset_index(drop=True)
        sub["posicao_no_corte"] = sub.index + 1
        destacadas_do_corte = [cfg for cfg in CONFIGURACOES_DESTACADAS if cfg["corte_lift"] == c]
        sub["destacado"] = sub.apply(
            lambda r: any(
                r["min_cluster_size"] == cfg["min_cluster_size"] and r["min_samples"] == cfg["min_samples"]
                for cfg in destacadas_do_corte
            ),
            axis=1,
        )
        partes.append(sub)
    if not partes:
        return pd.DataFrame(columns=["posicao_no_corte"] + colunas)
    df_final = pd.concat(partes, ignore_index=True)
    ordem = ["posicao_no_corte"] + [c for c in colunas if c in df_final.columns]
    return df_final[ordem]


def save_csv(df_out, nome_arquivo):
    caminho = os.path.join(OUTPUT_DIR, nome_arquivo)
    df_out.to_csv(caminho, index=False, float_format="%.4f")
    print(f"csv salvo: {caminho}")


# =============================================================================
# Tabelas em imagem (PNG), no estilo de artigo científico
# =============================================================================
#
# Ambas as imagens usam o mesmo helper genérico (salvar_tabela_como_imagem),
# que desenha um DataFrame como uma "tabela de três linhas" (three-line /
# booktabs table): sem cor de fundo, sem linhas verticais — só três réguas
# horizontais (topo, sob o cabeçalho, base), sem título nem nota de fonte
# dentro da imagem. Ele só cuida do desenho; quem decide o que entra em cada
# coluna e como formatar são as funções específicas de cada tabela, logo
# abaixo.


def formatar_valor_para_imagem(v, casas=None):
    if pd.isna(v):
        texto = "—"
    elif isinstance(v, (bool, np.bool_)):
        texto = "sim" if v else "não"
    elif casas is not None:
        texto = f"{v:.{casas}f}"
    elif isinstance(v, (int, np.integer)):
        texto = str(int(v))
    elif isinstance(v, (float, np.floating)):
        texto = f"{v:.4f}"
    else:
        texto = str(v)
    if USAR_VIRGULA_DECIMAL and any(ch.isdigit() for ch in texto):
        texto = texto.replace(".", ",")
    return texto


def salvar_tabela_como_imagem(df, caminho, casas_decimais=None):
    """Desenha df como uma tabela de três linhas (só réguas horizontais no
    topo, sob o cabeçalho e na base — sem linhas verticais, sem cor de
    fundo, sem título/legenda) e salva em caminho (PNG).

    casas_decimais: dict {nome_da_coluna: nº de casas} pra colunas
    numéricas; colunas fora do dict usam o formato padrão (inteiro se for
    inteiro, 4 casas se for float, '—' se for NaN).
    """
    casas_decimais = casas_decimais or {}
    n_linhas, n_colunas = df.shape
    colunas = list(df.columns)

    celulas_texto = []
    for i in range(n_linhas):
        linha = [formatar_valor_para_imagem(df[c].iat[i], casas_decimais.get(c)) for c in colunas]
        celulas_texto.append(linha)

    # Cabeçalhos longos quebram em até 2 linhas (em vez de uma linha só
    # muito larga) — deixa a coluna mais estreita e a tabela como um todo
    # mais fácil de escanear.
    largura_max_cabecalho = 14
    rotulos = []
    for c in colunas:
        texto = str(c)
        if len(texto) > largura_max_cabecalho:
            texto = "\n".join(textwrap.wrap(texto, width=largura_max_cabecalho, break_long_words=False))
        rotulos.append(texto)
    cabecalho_duas_linhas = any("\n" in r for r in rotulos)

    # Largura calculada pelo conteúdo de cada coluna (maior linha do
    # cabeçalho e maior valor) + uma folga generosa entre colunas — sem
    # essa folga o texto de uma coluna encosta no da vizinha, já que não há
    # linha vertical separando-as (e uma folga pequena demais fica do
    # tamanho de um espaço comum, ilegível como separador de coluna).
    largura_por_char = 0.115
    folga_entre_colunas = 7.0  # em "caracteres" de largura
    larguras_colunas = []
    for j in range(n_colunas):
        maior = max(len(linha) for linha in rotulos[j].split("\n"))
        for i in range(n_linhas):
            maior = max(maior, len(celulas_texto[i][j]))
        larguras_colunas.append(maior + folga_entre_colunas)
    largura_total = sum(larguras_colunas)
    fracoes_coluna = [l / largura_total for l in larguras_colunas]
    fig_largura = max(6.0, largura_total * largura_por_char + 0.8)

    # O cabeçalho ganha uma altura maior quando tem 2 linhas; as linhas de
    # dados usam sempre a altura "padrão" (peso 1).
    altura_linha = 0.42
    peso_cabecalho = 1.8 if cabecalho_duas_linhas else 1.1
    peso_total = peso_cabecalho + n_linhas
    fig_altura = altura_linha * peso_total + 0.2

    fig, ax = plt.subplots(figsize=(fig_largura, fig_altura))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    tabela = ax.table(
        cellText=celulas_texto,
        colLabels=rotulos,
        cellLoc="center",
        colWidths=fracoes_coluna,
        bbox=[0, 0, 1, 1],
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(10.5)

    frac_cabecalho = peso_cabecalho / peso_total
    frac_dado = 1.0 / peso_total

    # Sem cor de fundo, sem linhas verticais, sem zebra — só o texto e (no
    # cabeçalho) uma régua fina embaixo. As réguas grossas de topo/base são
    # desenhadas depois, como linhas do eixo, pra saírem retas de ponta a
    # ponta independente da largura de cada célula.
    for (row, col), cell in tabela.get_celld().items():
        cell.set_facecolor("white")
        cell.visible_edges = ""
        cell.set_height(frac_cabecalho if row == 0 else frac_dado)
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.visible_edges = "B"
            cell.set_edgecolor("black")
            cell.set_linewidth(0.9)

    ax.plot([0, 1], [1, 1], transform=ax.transAxes,
            color="black", linewidth=1.4, clip_on=False, solid_capstyle="butt")
    ax.plot([0, 1], [0, 0], transform=ax.transAxes,
            color="black", linewidth=1.4, clip_on=False, solid_capstyle="butt")

    fig.savefig(caminho, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"imagem salva: {caminho}")


def montar_resumo_min_max_por_corte(df_grid):
    """Uma linha por corte de lift, com ruído mínimo/máximo e DBCV
    mínimo/máximo observados entre as configurações testadas naquele corte,
    a moda do nº de clusters obtido e quantas configurações não geraram
    cluster nenhum (n_clusters=0) — tudo considerando todas as
    configurações testadas naquele corte, inclusive as que zeraram."""
    linhas = []
    for c in CORTES_LIFT:
        sub = df_grid[df_grid["corte_lift"] == c]
        if sub.empty:
            continue
        ruido = sub["ruido_pct"].dropna()
        dbcv = sub["dbcv"].dropna()
        linhas.append({
            "corte_lift": c,
            "ruido_min": ruido.min() if not ruido.empty else np.nan,
            "ruido_max": ruido.max() if not ruido.empty else np.nan,
            "dbcv_min": dbcv.min() if not dbcv.empty else np.nan,
            "dbcv_max": dbcv.max() if not dbcv.empty else np.nan,
            "n_clusters_moda": moda(sub["n_clusters"]),
            "n_sem_cluster": int((sub["n_clusters"] == 0).sum()),
        })
    return pd.DataFrame(linhas)


def gerar_imagem_comparacao_cortes(df_grid):
    """Imagem 1: compara os recortes de lift entre si — ruído min/max, DBCV
    min/max, a moda do nº de clusters e quantas configurações zeraram
    (n_clusters=0) em cada corte, lado a lado."""
    df_minmax = montar_resumo_min_max_por_corte(df_grid)
    if df_minmax.empty:
        print("Sem dados para gerar comparacao_cortes_lift.png.")
        return
    df_exibir = df_minmax.rename(columns={
        "corte_lift": "Corte de lift",
        "ruido_min": "Ruído % (mín)",
        "ruido_max": "Ruído % (máx)",
        "dbcv_min": "DBCV (mín)",
        "dbcv_max": "DBCV (máx)",
        "n_clusters_moda": "Nº clusters (moda)",
        "n_sem_cluster": "Configurações com 0 clusters",
    })
    caminho = os.path.join(OUTPUT_DIR, "comparacao_cortes_lift.png")
    salvar_tabela_como_imagem(
        df_exibir,
        caminho,
        casas_decimais={
            "Corte de lift": 1,
            "Ruído % (mín)": 1, "Ruído % (máx)": 1,
            "DBCV (mín)": 4, "DBCV (máx)": 4,
        },
    )


def top_n_configuracoes_global(df_grid, n=TOP_N_IMAGEM):
    """Top N configurações de maior DBCV, GLOBAL entre todos os cortes de
    lift (não é por corte — mistura cortes diferentes num único ranking).
    Configurações sem DBCV (n_clusters 0 ou 1) ficam de fora, já que não dá
    pra ranqueá-las por DBCV."""
    if df_grid.empty:
        return df_grid
    sub = df_grid.dropna(subset=["dbcv"]).copy()
    sub = sub.sort_values("dbcv", ascending=False).head(n).reset_index(drop=True)
    sub.insert(0, "posicao", sub.index + 1)
    return sub


def gerar_imagem_top_configuracoes(df_grid, n=TOP_N_IMAGEM):
    """Imagem 2: as N configurações de maior DBCV (ranking global, todos os
    cortes de lift juntos), mostrando min_cluster_size, min_samples, nº de
    clusters, ruído e DBCV — e de qual corte de lift cada uma veio."""
    df_top = top_n_configuracoes_global(df_grid, n)
    if df_top.empty:
        print("Sem dados para gerar top_configuracoes_dbcv.png.")
        return
    colunas = ["posicao", "corte_lift", "min_cluster_size", "min_samples",
               "n_clusters", "ruido_pct", "dbcv"]
    colunas = [c for c in colunas if c in df_top.columns]
    df_exibir = df_top[colunas].rename(columns={
        "posicao": "#",
        "corte_lift": "Corte de lift",
        "n_clusters": "Nº clusters",
        "ruido_pct": "Ruído %",
        "dbcv": "DBCV",
    })
    caminho = os.path.join(OUTPUT_DIR, "top_configuracoes_dbcv.png")
    salvar_tabela_como_imagem(
        df_exibir,
        caminho,
        casas_decimais={"Corte de lift": 1, "Ruído %": 1, "DBCV": 4},
    )


# =============================================================================
# Executa tudo
# =============================================================================
df_grid = montar_tabela_grid_consolidada()

df_resumo = resumo_por_corte(df_grid)
save_csv(df_resumo, "resumo_por_corte.csv")
print("\n=== Resumo por corte de lift ===")
print(df_resumo.to_string(index=False))

df_distribuicao = distribuicao_n_clusters(df_grid)
if not df_distribuicao.empty:
    df_distribuicao.to_csv(os.path.join(OUTPUT_DIR, "distribuicao_n_clusters_por_corte.csv"))
    print(f"\ncsv salvo: {os.path.join(OUTPUT_DIR, 'distribuicao_n_clusters_por_corte.csv')}")
    print("\n=== Distribuição de nº de clusters obtidos, por corte ===")
    print(df_distribuicao.to_string())

df_ordenado = configuracoes_ordenadas_por_corte(df_grid)
save_csv(df_ordenado, "configuracoes_ordenadas_por_corte.csv")

# --- imagens PNG ---
gerar_imagem_comparacao_cortes(df_grid)
gerar_imagem_top_configuracoes(df_grid, TOP_N_IMAGEM)

print(f"\nTudo em: {os.path.abspath(OUTPUT_DIR)}")