import pandas as pd
from collections import defaultdict

# ==========================================================
# CONFIGURAÇÃO
# ==========================================================

ARQUIVO = "RA_matriz_aluno_habilidade_conjuntivo_lift_top_30.csv"

df = pd.read_csv(ARQUIVO, sep=";")

# ==========================================================
# ESTRUTURA PARA ACUMULAR MÉTRICAS
# ==========================================================

estat = defaultdict(lambda: {
    "Antecedente": 0,
    "Consequente": 0,
    "Total": 0,

    "support": [],
    "confidence": [],
    "lift": []
})

# ==========================================================
# PERCORRE AS REGRAS
# ==========================================================

for _, row in df.iterrows():

    ant = tuple(sorted(x.strip() for x in str(row["antecedents"]).split(",")))
    cons = tuple(sorted(x.strip() for x in str(row["consequents"]).split(",")))

    sup = float(row["support"])
    conf = float(row["confidence"])
    lift = float(row["lift"])

    # ---------- antecedente ----------
    estat[ant]["Antecedente"] += 1
    estat[ant]["Total"] += 1

    estat[ant]["support"].append(sup)
    estat[ant]["confidence"].append(conf)
    estat[ant]["lift"].append(lift)

    # ---------- consequente ----------
    estat[cons]["Consequente"] += 1
    estat[cons]["Total"] += 1

    estat[cons]["support"].append(sup)
    estat[cons]["confidence"].append(conf)
    estat[cons]["lift"].append(lift)

# ==========================================================
# GERA DATAFRAME
# ==========================================================

resultado = []

for itemset, info in estat.items():

    suporte = info["support"]
    confidence = info["confidence"]
    lift = info["lift"]

    resultado.append({

        "Itemset": ", ".join(itemset),
        "Tam": len(itemset),

        "Antecedente": info["Antecedente"],
        "Consequente": info["Consequente"],
        "Total": info["Total"],

        # SUPPORT
        "Support_Medio": sum(suporte)/len(suporte),
        "Support_Min": min(suporte),
        "Support_Max": max(suporte),

        # CONFIDENCE
        "Confidence_Media": sum(confidence)/len(confidence),
        "Confidence_Min": min(confidence),
        "Confidence_Max": max(confidence),

        # LIFT
        "Lift_Medio": sum(lift)/len(lift),
        "Lift_Min": min(lift),
        "Lift_Max": max(lift)

    })

resultado = pd.DataFrame(resultado)

resultado = resultado.sort_values(
    ["Total", "Lift_Medio"],
    ascending=[False, False]
)

pd.set_option("display.max_columns", None)

print(resultado.head(50))

resultado.to_csv(
    "estatisticas_itemsets_regras.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArquivo salvo: estatisticas_itemsets_regras.csv")