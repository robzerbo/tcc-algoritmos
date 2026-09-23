#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera todas as tabelas da secao de Resultados (dominio Habilidades, corte de
lift >= 1.1) como CSV e como imagens PNG, prontas para inserir na monografia.

Tabela 1: estatisticas gerais por cluster (inclui tamanho medio de
          antecedente/consequente; suporte/confianca/lift em media/min/max,
          sem mediana)
Tabela 2: participacao das areas no antecedente/consequente, pareada por area
Tabelas 3-6: consequentes mais representativos por cluster (0,1,2,3), em
          tres variacoes por cluster (arquivos "_consequentes", "_apendice"
          e "_limitefixo"), todas configuraveis via as constantes logo
          antes da secao "Tabelas 3-6" mais abaixo:
            - principal ("consequentes"): corte por cobertura (%) ou por
              numero de linhas, ordenada por n_regras ou lift, coluna de
              consequente com a descricao completa da habilidade.
            - completa/apendice ("apendice"): TODOS os consequentes do
              cluster, sem corte, coluna de consequente so com o codigo
              (Hx) -- pensada como referencia integral para o leitor.
            - limite fixo ("limitefixo"): corte por uma QUANTIDADE FIXA de
              padroes de consequente (linhas) -- o mesmo numero de linhas
              para os 4 clusters (ex.: sempre top 10, TOP_N_CONSEQUENTES_FIXO),
              ordenados por n_regras ou lift. Layout de colunas diferente:
              Consequente | Quantidade (%) [= N regras + % do cluster,
              juntos] | Suporte medio | Confianca media | Lift medio |
              Top antecedentes -- sem a coluna "% acumulado".
"""
import csv
import os
import statistics as stats
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matriz_referencia import label_habilidade

FILES = {
    0: "RA_HABILIDADES_CLUSTER_0.csv",
    1: "RA_HABILIDADES_CLUSTER_1.csv",
    2: "RA_HABILIDADES_CLUSTER_2.csv",
    3: "RA_HABILIDADES_CLUSTER_3.csv",
}
LIFT_CUT = {0: 1.1, 1: 1.1, 2: 1.1, 3: None}
CLUSTER_SIZE = {0: 247769, 1: 412047, 2: 230399, 3: 107874}

OUT_DIR = "tabelas_resultados"
os.makedirs(OUT_DIR, exist_ok=True)

AREAS = ["LC", "MT", "CH", "CN"]

# ---------------------------------------------------------------- coleta ---
cluster_data = {}

for cid, path in FILES.items():
    cut = LIFT_CUT[cid]
    n_total = n_kept = 0
    sups, confs, lifts = [], [], []
    ante_sizes, cons_sizes = [], []
    ante_domain = Counter(); cons_domain = Counter()
    groups = defaultdict(lambda: {"sup": [], "conf": [], "lift": [], "ante_counter": Counter()})

    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f, delimiter=";")
        next(r)
        for row in r:
            if len(row) < 5:
                continue
            n_total += 1
            ante_raw, cons_raw, sup_raw, conf_raw, lift_raw = row[0], row[1], row[2], row[3], row[4]
            try:
                sup = float(sup_raw); conf = float(conf_raw); lft = float(lift_raw)
            except ValueError:
                continue
            if cut is not None and lft < cut:
                continue
            n_kept += 1
            sups.append(sup); confs.append(conf); lifts.append(lft)
            ante_items = tuple(sorted(x.strip() for x in ante_raw.split(",") if x.strip()))
            cons_items = tuple(sorted(x.strip() for x in cons_raw.split(",") if x.strip()))
            ante_sizes.append(len(ante_items)); cons_sizes.append(len(cons_items))
            for it in ante_items:
                ante_domain[it[:2]] += 1
            for it in cons_items:
                cons_domain[it[:2]] += 1
            g = groups[cons_items]
            g["sup"].append(sup); g["conf"].append(conf); g["lift"].append(lft)
            for it in ante_items:
                g["ante_counter"][it] += 1

    def summ3(vals):
        return {"media": stats.fmean(vals), "minimo": min(vals), "maximo": max(vals)}

    group_list = []
    for cons_items, g in groups.items():
        n = len(g["sup"])
        group_list.append({
            "consequente_items": cons_items, "n_regras": n,
            "sup_media": stats.fmean(g["sup"]), "conf_media": stats.fmean(g["conf"]),
            "lift_media": stats.fmean(g["lift"]),
            # guarda TODOS os itens do antecedente, ja ordenados por
            # frequencia -- quantos serao exibidos e decidido na hora de
            # montar cada tabela (TOP_N_ANTE), nao aqui
            "top_ante": g["ante_counter"].most_common(),
        })
    group_list.sort(key=lambda x: -x["n_regras"])
    acumulado = 0
    for gr in group_list:
        acumulado += gr["n_regras"]
        gr["pct_do_cluster"] = 100 * gr["n_regras"] / n_kept
        gr["pct_acumulado"] = 100 * acumulado / n_kept

    ante_dom_total = sum(ante_domain.values())
    cons_dom_total = sum(cons_domain.values())

    cluster_data[cid] = {
        "n_alunos": CLUSTER_SIZE[cid], "n_regras": n_kept, "n_consequentes": len(group_list),
        "ante_size_media": stats.fmean(ante_sizes), "cons_size_media": stats.fmean(cons_sizes),
        "sup": summ3(sups), "conf": summ3(confs), "lift": summ3(lifts),
        "ante_domain_pct": {a: 100 * ante_domain.get(a, 0) / ante_dom_total for a in AREAS},
        "cons_domain_pct": {a: 100 * cons_domain.get(a, 0) / cons_dom_total for a in AREAS},
        "groups": group_list,
    }
    print(f"cluster {cid}: {n_kept} regras, {len(group_list)} consequentes coletados", flush=True)

# -------------------------------------------------------- montagem CSVs ---

def fmt(x, nd=3):
    return f"{x:.{nd}f}"

# Tabela 1
with open(f"{OUT_DIR}/tabela1_estatisticas_gerais.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Cluster", "N regras", "N consequentes", "Tam. médio antecedente", "Tam. médio consequente",
                "Suporte (méd/mín/máx)", "Confiança (méd/mín/máx)", "Lift (méd/mín/máx)"])
    for cid in [0, 1, 2, 3]:
        d = cluster_data[cid]
        w.writerow([cid, d["n_regras"], d["n_consequentes"],
                    fmt(d["ante_size_media"], 2), fmt(d["cons_size_media"], 2),
                    f"{fmt(d['sup']['media'])}/{fmt(d['sup']['minimo'])}/{fmt(d['sup']['maximo'])}",
                    f"{fmt(d['conf']['media'])}/{fmt(d['conf']['minimo'])}/{fmt(d['conf']['maximo'])}",
                    f"{fmt(d['lift']['media'])}/{fmt(d['lift']['minimo'])}/{fmt(d['lift']['maximo'])}"])

# Tabela 2 (pareada por area)
with open(f"{OUT_DIR}/tabela2_participacao_areas.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter=";")
    header = ["Cluster"]
    for a in AREAS:
        header += [f"{a} antecedente (%)", f"{a} consequente (%)"]
    w.writerow(header)
    for cid in [0, 1, 2, 3]:
        d = cluster_data[cid]
        row = [cid]
        for a in AREAS:
            row += [fmt(d["ante_domain_pct"].get(a, 0.0), 1), fmt(d["cons_domain_pct"].get(a, 0.0), 1)]
        w.writerow(row)

# Tabelas 3-6 (uma por cluster) -- configuracao -----------------------------
#
# SORT_BY               "n_regras" (padrao) ou "lift": como os grupos de
#                       consequente sao ordenados na tabela PRINCIPAL.
# TOP_N_ANTE            quantos itens do antecedente listar por grupo
#                       (antes fixo em 5; agora configuravel -- o dado bruto
#                       guarda todos os itens, entao pode aumentar sem
#                       reprocessar os CSVs de origem).
# COVERAGE_LIMIT        corte por cobertura acumulada (%) de regras, usado
#                       na tabela PRINCIPAL quando MAX_ROWS_PRINCIPAL e None.
#                       So faz sentido com SORT_BY="n_regras" (cobertura
#                       cumulativa por volume).
# MAX_ROWS_PRINCIPAL    corte direto por numero de linhas na tabela
#                       PRINCIPAL; quando definido (ex.: 10), sobrepoe
#                       COVERAGE_LIMIT. Util junto com SORT_BY="lift" (ex.:
#                       "top 10 consequentes por lift medio").
# SHOW_DESC_PRINCIPAL   True = coluna "Consequente" mostra "Hx: descricao
#                       completa da habilidade"; False = mostra so o
#                       codigo (ex.: "MT_H1").
#
# A tabela COMPLETA (apendice) e gerada sempre com TODOS os consequentes do
# cluster (sem corte de cobertura nem de linhas), controlada por
# SORT_BY_COMPLETA / SHOW_DESC_COMPLETA -- pensada como referencia integral
# para o leitor, enquanto o texto usa so a tabela principal, mais enxuta.
SORT_BY = "n_regras"
TOP_N_ANTE = 5
COVERAGE_LIMIT = {0: 80.0, 1: 65.0, 2: 90.0, 3: 100.0}
MAX_ROWS_PRINCIPAL = None
SHOW_DESC_PRINCIPAL = True

SORT_BY_COMPLETA = "n_regras"
TOP_N_ANTE_COMPLETA = 5
SHOW_DESC_COMPLETA = False

# Terceira variação: corte por uma quantidade FIXA de variações de
# consequente (linhas da tabela) -- o mesmo número de linhas para os 4
# clusters (ex.: sempre top 15), ao contrário da versão principal, cujo
# COVERAGE_LIMIT/MAX_ROWS_PRINCIPAL pode variar por cluster. Layout de
# colunas tambem diferente -- ver `montar_linhas_csv_fixo`/
# `montar_linhas_png_fixo` mais abaixo:
#   Consequente | Quantidade (%) | Suporte médio | Confiança média |
#   Lift médio | Top antecedentes
# "Quantidade (%)" junta N regras e % do cluster numa só coluna
# (ex.: "312.400 (13,5%)"); a coluna "% acumulado" sai; suporte médio e
# confiança média entram nos lugares que sobraram.
TOP_N_CONSEQUENTES_FIXO = 15  # numero fixo de padroes de consequente por cluster
SORT_BY_FIXO = "n_regras"
TOP_N_ANTE_FIXO = 5
SHOW_DESC_FIXO = True


def selecionar_grupos(cid, sort_by="n_regras", max_rows=None, coverage_limit=None,
                       max_regras_acumuladas=None):
    """Retorna a lista de grupos de consequente do cluster `cid`, ordenada
    conforme `sort_by` ("n_regras" ou "lift"), com o "% acumulado"
    recalculado na ordem de exibicao escolhida (o valor pre-calculado na
    coleta assume ordem por n_regras, entao precisa ser refeito quando se
    ordena por lift). Cada item retornado e (grupo, pct_acumulado).

    Tres formas de corte, verificadas nesta ordem de prioridade (use so
    uma por chamada -- misturar mais de uma nao faz sentido):
      - `max_rows`: mantem so as `max_rows` primeiras linhas (corte por
        QUANTIDADE DE LINHAS/consequentes).
      - `coverage_limit`: para assim que a cobertura acumulada atingir esse
        percentual (%) do total de regras do cluster -- corte relativo,
        pensado para SORT_BY="n_regras".
      - `max_regras_acumuladas`: para assim que a SOMA de regras dos grupos
        ja incluidos atingir esse numero absoluto (ex.: 100000) -- corte
        por QUANTIDADE ABSOLUTA de regras, o mesmo valor fixo para todos os
        clusters (ao contrario de `coverage_limit`, que e um % e pode variar
        por cluster). Como o total de regras difere muito entre clusters,
        esse corte cobre fracoes bem diferentes em cada um -- e esperado.
    Se nenhum dos tres for definido, retorna TODOS os grupos (tabela
    completa)."""
    d = cluster_data[cid]
    if sort_by == "lift":
        groups = sorted(d["groups"], key=lambda g: -g["lift_media"])
    else:
        groups = sorted(d["groups"], key=lambda g: -g["n_regras"])

    n_total_cluster = d["n_regras"]
    selecionados = []
    acumulado = 0
    for gr in groups:
        acumulado += gr["n_regras"]
        pct_acum = 100 * acumulado / n_total_cluster
        if max_rows is not None and len(selecionados) >= max_rows:
            break
        selecionados.append((gr, pct_acum))
        if max_rows is None and coverage_limit is not None and pct_acum >= coverage_limit:
            break
        if (max_rows is None and coverage_limit is None
                and max_regras_acumuladas is not None and acumulado >= max_regras_acumuladas):
            break
    return selecionados


def formatar_consequente(gr, show_desc, wrap_width=None):
    if show_desc:
        labels = [label_habilidade(it) for it in gr["consequente_items"]]
        if wrap_width:
            return "\n".join(wrap(lb, wrap_width) for lb in labels)
        return "; ".join(labels)
    return " + ".join(gr["consequente_items"])


def formatar_antecedentes(gr, top_n_ante, wrap_width=None):
    top_n = gr["top_ante"][:top_n_ante]
    texto = ", ".join(f"{it} ({100*c/gr['n_regras']:.1f}%)" for it, c in top_n)
    return wrap(texto, wrap_width) if wrap_width else texto


def montar_linhas_csv(cid, sort_by, top_n_ante, show_desc, max_rows=None, coverage_limit=None):
    rows = []
    for gr, pct_acum in selecionar_grupos(cid, sort_by, max_rows, coverage_limit):
        rows.append([
            formatar_consequente(gr, show_desc), gr["n_regras"], fmt(gr["pct_do_cluster"], 1),
            fmt(pct_acum, 1), fmt(gr["lift_media"], 3), formatar_antecedentes(gr, top_n_ante),
        ])
    return rows


def formatar_quantidade(gr):
    """Junta N regras e % do cluster numa unica celula: '312.400 (13.5%)'."""
    return f"{gr['n_regras']:,}".replace(",", ".") + f" ({gr['pct_do_cluster']:.1f}%)"


def montar_linhas_csv_fixo(cid, sort_by, top_n_ante, show_desc, top_n_consequentes):
    """Variante com corte por uma quantidade FIXA de padrões de consequente
    (linhas) -- o mesmo número em todos os clusters -- e layout de colunas:
    Consequente | Quantidade (%) | Suporte médio | Confiança média | Lift
    médio | Top antecedentes -- sem a coluna '% acumulado'."""
    rows = []
    for gr, _pct_acum in selecionar_grupos(cid, sort_by, max_rows=top_n_consequentes):
        rows.append([
            formatar_consequente(gr, show_desc), formatar_quantidade(gr),
            fmt(gr["sup_media"], 3), fmt(gr["conf_media"], 3), fmt(gr["lift_media"], 3),
            formatar_antecedentes(gr, top_n_ante),
        ])
    return rows


CSV_HEADER = ["Consequente (habilidade)", "N regras", "% do cluster", "% acumulado",
              "Lift médio", "Top antecedentes (% do grupo)"]
CSV_HEADER_FIXO = ["Consequente (habilidade)", "Quantidade (%)", "Suporte médio",
                    "Confiança média", "Lift médio", "Top antecedentes (% do grupo)"]

for cid in [0, 1, 2, 3]:
    rows_principal = montar_linhas_csv(cid, SORT_BY, TOP_N_ANTE, SHOW_DESC_PRINCIPAL,
                                        MAX_ROWS_PRINCIPAL, COVERAGE_LIMIT[cid])
    with open(f"{OUT_DIR}/tabela{3+cid}_consequentes_cluster{cid}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(CSV_HEADER)
        w.writerows(rows_principal)

    rows_completa = montar_linhas_csv(cid, SORT_BY_COMPLETA, TOP_N_ANTE_COMPLETA, SHOW_DESC_COMPLETA)
    with open(f"{OUT_DIR}/tabela{3+cid}_apendice_cluster{cid}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(CSV_HEADER)
        w.writerows(rows_completa)

    rows_fixo = montar_linhas_csv_fixo(cid, SORT_BY_FIXO, TOP_N_ANTE_FIXO, SHOW_DESC_FIXO, TOP_N_CONSEQUENTES_FIXO)
    with open(f"{OUT_DIR}/tabela{3+cid}_limitefixo_cluster{cid}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(CSV_HEADER_FIXO)
        w.writerows(rows_fixo)

print("CSVs das tabelas gerados em", OUT_DIR)

# ---------------------------------------------------------- imagens PNG ---

# Fonte serifada (estilo artigo cientifico / ABNT) -- Liberation Serif e um
# clone metricamente compativel com Times New Roman, a fonte convencional em
# monografias no padrao ABNT.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Liberation Serif", "Times New Roman", "DejaVu Serif"]


def render_table_png(headers, rows, out_path, title=None, col_widths=None, fontsize=9,
                      line_height_in=0.26, header_lines=1, col_align=None, source_note=None):
    """Tabela em PNG no estilo classico de artigo cientifico / ABNT: fundo
    branco, sem linhas verticais, sem zebra, apenas as 3 regras horizontais
    (topo, sob o cabecalho, base -- estilo 'booktabs'), fonte serifada,
    texto preto. Altura de linha proporcional ao numero de linhas de texto
    (quebradas com \\n) de cada celula -- evita sobreposicao em celulas com
    varias linhas (ex.: descricao completa da habilidade). 'col_align' e uma
    lista de alinhamentos por coluna ('left'/'center'/'right'); por padrao a
    1a coluna fica a esquerda e as demais centralizadas, como e comum em
    tabelas de artigos. 'source_note' adiciona uma nota de fonte abaixo da
    tabela, no padrao ABNT ('Fonte: ...')."""
    n_cols = len(headers)
    fig_w = sum(col_widths) if col_widths else 2.2 * n_cols

    if col_align is None:
        col_align = ["left"] + ["center"] * (n_cols - 1)

    # linhas de cada linha da tabela = max de '\n'+1 entre as colunas daquela linha
    row_lines = [max(str(cell).count("\n") + 1 for cell in row) for row in rows]
    total_units = header_lines + sum(row_lines)

    title_h = 0.42 if title else 0.06
    source_h = 0.32 if source_note else 0.08
    table_h = total_units * line_height_in
    fig_h = title_h + table_h + source_h
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    title_frac = title_h / fig_h
    source_frac = source_h / fig_h
    table_top = 1 - title_frac
    table_bottom = source_frac

    if title:
        ax.text(0.0, 1 - title_frac * 0.42, title, fontsize=fontsize + 2, weight="bold",
                 ha="left", va="center", transform=ax.transAxes)
    if source_note:
        ax.text(0.0, source_frac * 0.45, source_note, fontsize=fontsize - 2, style="italic",
                 ha="left", va="center", transform=ax.transAxes, color="black")

    tbl = ax.table(cellText=rows, colLabels=headers, cellLoc="left", loc="center",
                    bbox=[0, table_bottom, 1, table_top - table_bottom],
                    colWidths=[w / fig_w for w in col_widths] if col_widths else None)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)

    table_span = table_top - table_bottom

    for (r, c), cell in tbl.get_celld().items():
        cell.visible_edges = ""
        cell.set_linewidth(0)
        cell.set_facecolor("white")
        cell.PAD = 0.02
        align = col_align[c] if c < len(col_align) else "center"
        cell.get_text().set_ha(align)
        cell.get_text().set_color("black")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_height(header_lines / total_units)
        else:
            cell.set_height(row_lines[r - 1] / total_units)
        cell.set_text_props(va="center")

    # regras horizontais no estilo "booktabs": topo e base mais grossas,
    # regra sob o cabecalho mais fina -- sem nenhuma linha vertical.
    y_header_bottom = table_top - (header_lines / total_units) * table_span
    ax.plot([0, 1], [table_top, table_top], color="black", linewidth=1.4,
            transform=ax.transAxes, solid_capstyle="butt")
    ax.plot([0, 1], [y_header_bottom, y_header_bottom], color="black", linewidth=0.8,
            transform=ax.transAxes, solid_capstyle="butt")
    ax.plot([0, 1], [table_bottom, table_bottom], color="black", linewidth=1.4,
            transform=ax.transAxes, solid_capstyle="butt")

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)


def wrap(text, width):
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


# Tabela 1 PNG
headers1 = ["Cluster", "N regras", "N conseq.", "Tam. méd.\nantecedente", "Tam. méd.\nconsequente",
            "Suporte\n(méd/mín/máx)", "Confiança\n(méd/mín/máx)", "Lift\n(méd/mín/máx)"]
rows1 = []
for cid in [0, 1, 2, 3]:
    d = cluster_data[cid]
    rows1.append([str(cid), f"{d['n_regras']:,}".replace(",", "."), str(d["n_consequentes"]),
                  fmt(d["ante_size_media"], 2), fmt(d["cons_size_media"], 2),
                  f"{fmt(d['sup']['media'])}/{fmt(d['sup']['minimo'])}/{fmt(d['sup']['maximo'])}",
                  f"{fmt(d['conf']['media'])}/{fmt(d['conf']['minimo'])}/{fmt(d['conf']['maximo'])}",
                  f"{fmt(d['lift']['media'])}/{fmt(d['lift']['minimo'])}/{fmt(d['lift']['maximo'])}"])
render_table_png(headers1, rows1, f"{OUT_DIR}/tabela1_estatisticas_gerais.png",
                  title="Tabela 1 — Estatísticas gerais das regras por cluster",
                  col_widths=[1.0, 1.3, 1.1, 1.3, 1.3, 2.0, 2.0, 2.0], fontsize=10,
                  line_height_in=0.42, header_lines=2, col_align=["center"] * len(headers1),
                  source_note="Fonte: elaborado pelo autor (2026), com base nos dados da pesquisa.")

# Tabela 2 PNG
headers2 = ["Cluster", "LC ante", "LC conseq", "MT ante", "MT conseq", "CH ante", "CH conseq", "CN ante", "CN conseq"]
rows2 = []
for cid in [0, 1, 2, 3]:
    d = cluster_data[cid]
    row = [str(cid)]
    for a in AREAS:
        row += [f"{d['ante_domain_pct'].get(a,0):.1f}%", f"{d['cons_domain_pct'].get(a,0):.1f}%"]
    rows2.append(row)
render_table_png(headers2, rows2, f"{OUT_DIR}/tabela2_participacao_areas.png",
                  title="Tabela 2 — Participação das áreas (%) no antecedente e no consequente, pareada por área",
                  col_widths=[1.0] + [1.15] * 8, fontsize=10, line_height_in=0.42, header_lines=1,
                  col_align=["center"] * len(headers2),
                  source_note="Fonte: elaborado pelo autor (2026), com base nos dados da pesquisa.")

# Tabelas 3-6 PNG (versao principal, para o corpo do texto)
TITULOS = {0: "Tabela 3 — Consequentes mais representativos, cluster 0",
           1: "Tabela 4 — Consequentes mais representativos, cluster 1",
           2: "Tabela 5 — Consequentes mais representativos, cluster 2",
           3: "Tabela 6 — Todos os consequentes, cluster 3"}

# títulos da versão completa/apêndice -- reaproveita a numeração das tabelas
# principais com sufixo "A" (Tabela 3A, 4A, ...), padrão comum em apêndices
TITULOS_APENDICE = {
    0: "Tabela 3A (apêndice) — Todos os consequentes, cluster 0",
    1: "Tabela 4A (apêndice) — Todos os consequentes, cluster 1",
    2: "Tabela 5A (apêndice) — Todos os consequentes, cluster 2",
    3: "Tabela 6A (apêndice) — Todos os consequentes, cluster 3",
}

# títulos da variação com quantidade fixa de consequentes -- sufixo "B"
# (Tabela 3B, 4B, ...): sempre TOP_N_CONSEQUENTES_FIXO linhas, mesmo número
# em todos os clusters.
TITULOS_FIXO = {
    0: f"Tabela 3B — Top {TOP_N_CONSEQUENTES_FIXO} consequentes, cluster 0",
    1: f"Tabela 4B — Top {TOP_N_CONSEQUENTES_FIXO} consequentes, cluster 1",
    2: f"Tabela 5B — Top {TOP_N_CONSEQUENTES_FIXO} consequentes, cluster 2",
    3: f"Tabela 6B — Top {TOP_N_CONSEQUENTES_FIXO} consequentes, cluster 3",
}

PNG_HEADERS = ["Consequente (habilidade)", "N regras", "% cluster", "% acum.", "Lift méd.", "Top antecedentes (% do grupo)"]
PNG_COL_ALIGN = ["left", "center", "center", "center", "center", "left"]

PNG_HEADERS_FIXO = ["Consequente (habilidade)", "Quantidade (%)", "Suporte méd.", "Confiança méd.",
                     "Lift méd.", "Top antecedentes (% do grupo)"]
PNG_COL_ALIGN_FIXO = ["left", "center", "center", "center", "center", "left"]


def montar_linhas_png_fixo(cid, sort_by, top_n_ante, show_desc, top_n_consequentes,
                            desc_wrap=58, ante_wrap=34):
    rows = []
    for gr, _pct_acum in selecionar_grupos(cid, sort_by, max_rows=top_n_consequentes):
        cons_label = formatar_consequente(gr, show_desc, wrap_width=desc_wrap if show_desc else None)
        ante_label = formatar_antecedentes(gr, top_n_ante, wrap_width=ante_wrap)
        rows.append([cons_label, formatar_quantidade(gr), f"{gr['sup_media']:.3f}",
                     f"{gr['conf_media']:.3f}", f"{gr['lift_media']:.3f}", ante_label])
    return rows


def montar_linhas_png(cid, sort_by, top_n_ante, show_desc, max_rows=None, coverage_limit=None,
                       desc_wrap=58, ante_wrap=34):
    rows = []
    for gr, pct_acum in selecionar_grupos(cid, sort_by, max_rows, coverage_limit):
        cons_label = formatar_consequente(gr, show_desc, wrap_width=desc_wrap if show_desc else None)
        ante_label = formatar_antecedentes(gr, top_n_ante, wrap_width=ante_wrap)
        rows.append([cons_label, f"{gr['n_regras']:,}".replace(",", "."), f"{gr['pct_do_cluster']:.1f}%",
                     f"{pct_acum:.1f}%", f"{gr['lift_media']:.3f}", ante_label])
    return rows


for cid in [0, 1, 2, 3]:
    # --- versão principal: usa os cortes/ordenação configurados acima ---
    rows_principal = montar_linhas_png(cid, SORT_BY, TOP_N_ANTE, SHOW_DESC_PRINCIPAL,
                                        MAX_ROWS_PRINCIPAL, COVERAGE_LIMIT[cid],
                                        desc_wrap=58, ante_wrap=34)
    # coluna do consequente fica mais estreita quando so mostra o codigo
    col_widths_principal = [5.6, 1.1, 1.0, 1.0, 1.0, 3.6] if SHOW_DESC_PRINCIPAL else [2.2, 1.1, 1.0, 1.0, 1.0, 4.4]
    render_table_png(PNG_HEADERS, rows_principal, f"{OUT_DIR}/tabela{3+cid}_consequentes_cluster{cid}.png",
                      title=TITULOS[cid],
                      col_widths=col_widths_principal, fontsize=9,
                      line_height_in=0.24, header_lines=1, col_align=PNG_COL_ALIGN,
                      source_note="Fonte: elaborado pelo autor (2026), com base nos dados da pesquisa.")
    print(f"tabela cluster {cid} (principal): {len(rows_principal)} linhas -> PNG ok", flush=True)

    # --- versão completa/apêndice: TODOS os consequentes, sem descrição ---
    rows_completa = montar_linhas_png(cid, SORT_BY_COMPLETA, TOP_N_ANTE_COMPLETA, SHOW_DESC_COMPLETA,
                                       desc_wrap=None, ante_wrap=40)
    col_widths_completa = [2.2, 1.1, 1.0, 1.0, 1.0, 4.4] if not SHOW_DESC_COMPLETA else [5.6, 1.1, 1.0, 1.0, 1.0, 3.6]
    render_table_png(PNG_HEADERS, rows_completa, f"{OUT_DIR}/tabela{3+cid}_apendice_cluster{cid}.png",
                      title=TITULOS_APENDICE[cid],
                      col_widths=col_widths_completa, fontsize=9,
                      line_height_in=0.22, header_lines=1, col_align=PNG_COL_ALIGN,
                      source_note="Fonte: elaborado pelo autor (2026), com base nos dados da pesquisa. "
                                   "Tabela completa, sem corte de cobertura -- referência para o leitor.")
    print(f"tabela cluster {cid} (apêndice): {len(rows_completa)} linhas -> PNG ok", flush=True)

    # --- versão com quantidade fixa de consequentes: Quantidade (%) /
    # Suporte médio / Confiança média / Lift médio, sem "% acumulado" ---
    # coluna do consequente (e a de antecedentes) mais estreitas que na
    # versão principal, para a tabela ocupar uma largura total menor --
    # pedido do autor para caber melhor na página da monografia
    rows_fixo = montar_linhas_png_fixo(cid, SORT_BY_FIXO, TOP_N_ANTE_FIXO, SHOW_DESC_FIXO,
                                        TOP_N_CONSEQUENTES_FIXO, desc_wrap=42, ante_wrap=27)
    col_widths_fixo = [4.0, 1.3, 1.0, 1.1, 0.9, 2.5] if SHOW_DESC_FIXO else [2.0, 1.3, 1.0, 1.1, 0.9, 3.4]
    render_table_png(PNG_HEADERS_FIXO, rows_fixo, f"{OUT_DIR}/tabela{3+cid}_limitefixo_cluster{cid}.png",
                      title=TITULOS_FIXO[cid],
                      col_widths=col_widths_fixo, fontsize=9,
                      line_height_in=0.24, header_lines=1, col_align=PNG_COL_ALIGN_FIXO,
                      source_note="Fonte: elaborado pelo autor (2026), com base nos dados da pesquisa. "
                                   f"Top {TOP_N_CONSEQUENTES_FIXO} padrões de consequente por número de "
                                   "regras (mesma quantidade de linhas em todos os clusters).")
    print(f"tabela cluster {cid} (limite fixo): {len(rows_fixo)} linhas -> PNG ok", flush=True)

print("\nTodas as imagens PNG geradas em", OUT_DIR)