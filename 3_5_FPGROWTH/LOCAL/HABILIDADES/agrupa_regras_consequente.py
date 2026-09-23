#!/usr/bin/env python3
"""
Aplica o corte de lift por cluster definido pelo Roberto:
  C0: lift >= 1.1
  C1: lift >= 1.1
  C2: lift >= 1.1
  C3: sem corte (lift minimo ja e ~1.13)

Depois refaz, sobre os dados filtrados:
  - volume de regras
  - estatisticas de suporte/confianca/lift (media, mediana, minimo, maximo)
  - resumo por consequente
  - frequencia de item do antecedente por consequente
"""
import csv
import statistics as stats
from collections import Counter, defaultdict

FILES = {
    0: "RA_HABILIDADES_CLUSTER_0.csv",
    1: "RA_HABILIDADES_CLUSTER_1.csv",
    2: "RA_HABILIDADES_CLUSTER_2.csv",
    3: "RA_HABILIDADES_CLUSTER_3.csv",
}

LIFT_CUT = {0: 1.1, 1: 1.1, 2: 1.1, 3: None}

OUT_VOLUME = "1_volume_pos_corte.csv"
OUT_METRICAS = "2_metricas_pos_corte.csv"
OUT_RESUMO = "3_resumo_por_consequente_pos_corte.csv"
OUT_FREQ = "4_freq_antecedente_por_consequente_pos_corte.csv"
OUT_FILTERED = "RA_HABILIDADES_CLUSTER_{}_LIFT.csv"

volume_rows = []
metricas_rows = []
resumo_rows = []
freq_rows = []

for cid, path in FILES.items():
    cut = LIFT_CUT[cid]
    print(f"Processando cluster {cid} (corte lift >= {cut}) ...", flush=True)

    n_total = 0
    n_kept = 0
    sups, confs, lifts = [], [], []
    groups = defaultdict(lambda: {"sup": [], "conf": [], "lift": [], "ante_counter": Counter()})

    out_path = OUT_FILTERED.format(cid)
    with open(path, newline="", encoding="utf-8") as f, \
         open(out_path, "w", newline="", encoding="utf-8") as fout:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        writer = csv.writer(fout, delimiter=";")
        writer.writerow(header)

        for row in reader:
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
            writer.writerow(row)
            sups.append(sup); confs.append(conf); lifts.append(lft)

            ante_items = tuple(sorted(x.strip() for x in ante_raw.split(",") if x.strip()))
            cons_items = tuple(sorted(x.strip() for x in cons_raw.split(",") if x.strip()))
            g = groups[cons_items]
            g["sup"].append(sup); g["conf"].append(conf); g["lift"].append(lft)
            for it in ante_items:
                g["ante_counter"][it] += 1

    pct_kept = round(100 * n_kept / n_total, 2) if n_total else 0.0
    volume_rows.append({
        "cluster": cid, "corte_lift": cut if cut is not None else "sem corte",
        "n_regras_antes": n_total, "n_regras_depois": n_kept, "pct_mantido": pct_kept,
    })

    def summ4(vals):
        return {
            "media": round(stats.fmean(vals), 4),
            "mediana": round(stats.median(vals), 4),
            "minimo": round(min(vals), 4),
            "maximo": round(max(vals), 4),
        }

    if n_kept > 0:
        s = summ4(sups); c = summ4(confs); l = summ4(lifts)
        metricas_rows.append({
            "cluster": cid, "n_regras": n_kept,
            "sup_media": s["media"], "sup_mediana": s["mediana"], "sup_min": s["minimo"], "sup_max": s["maximo"],
            "conf_media": c["media"], "conf_mediana": c["mediana"], "conf_min": c["minimo"], "conf_max": c["maximo"],
            "lift_media": l["media"], "lift_mediana": l["mediana"], "lift_min": l["minimo"], "lift_max": l["maximo"],
        })

    print(f"  {n_total} -> {n_kept} regras ({pct_kept}% mantido), {len(groups)} padroes de consequente", flush=True)

    for cons_items, g in groups.items():
        n = len(g["sup"])
        cons_label = " + ".join(cons_items)
        s = summ4(g["sup"]); c = summ4(g["conf"]); l = summ4(g["lift"])
        resumo_rows.append({
            "cluster": cid, "consequente": cons_label, "n_regras": n,
            "sup_media": s["media"], "sup_mediana": s["mediana"], "sup_min": s["minimo"], "sup_max": s["maximo"],
            "conf_media": c["media"], "conf_mediana": c["mediana"], "conf_min": c["minimo"], "conf_max": c["maximo"],
            "lift_media": l["media"], "lift_mediana": l["mediana"], "lift_min": l["minimo"], "lift_max": l["maximo"],
            "n_itens_antecedente_distintos": len(g["ante_counter"]),
        })
        for item, cnt in g["ante_counter"].most_common():
            freq_rows.append({
                "cluster": cid, "consequente": cons_label, "item_antecedente": item,
                "n_regras_com_item": cnt, "pct_do_grupo": round(100 * cnt / n, 2), "n_regras_do_grupo": n,
            })

resumo_rows.sort(key=lambda r: (r["cluster"], -r["n_regras"]))
freq_rows.sort(key=lambda r: (r["cluster"], -r["n_regras_do_grupo"], -r["pct_do_grupo"]))

def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(rows)

write_csv(OUT_VOLUME, volume_rows)
write_csv(OUT_METRICAS, metricas_rows)
write_csv(OUT_RESUMO, resumo_rows)
write_csv(OUT_FREQ, freq_rows)

print("\n=== RESUMO ===")
for r in volume_rows:
    print(r)
print("\nArquivos gerados:", OUT_VOLUME, OUT_METRICAS, OUT_RESUMO, OUT_FREQ, "e os 4 CSVs filtrados por cluster")