import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt

# ==========================================================
# LEITURA DAS REGRAS
# ==========================================================
ARQUIVO = "RA_matriz_aluno_habilidade_conjuntivo_lift_top_30.csv"
regras = pd.read_csv(ARQUIVO, sep=";")

# Ajuste estes nomes se necessário
COL_ANT = "antecedents"
COL_CON = "consequents"

# ==========================================================
# CONTADORES
# ==========================================================

contador_ant = Counter()
contador_con = Counter()

# ==========================================================
# CONTA OCORRÊNCIAS
# ==========================================================

for _, linha in regras.iterrows():

    antecedentes = str(linha[COL_ANT]).split(",")

    for hab in antecedentes:
        hab = hab.strip()
        if hab != "":
            contador_ant[hab] += 1

    consequentes = str(linha[COL_CON]).split(",")

    for hab in consequentes:
        hab = hab.strip()
        if hab != "":
            contador_con[hab] += 1

# ==========================================================
# DATAFRAMES
# ==========================================================

df_ant = (
    pd.DataFrame(
        contador_ant.items(),
        columns=["Habilidade", "Qtd_Regras_Antecedente"]
    )
    .sort_values("Qtd_Regras_Antecedente", ascending=False)
)

df_con = (
    pd.DataFrame(
        contador_con.items(),
        columns=["Habilidade", "Qtd_Regras_Consequente"]
    )
    .sort_values("Qtd_Regras_Consequente", ascending=False)
)

# ==========================================================
# JUNTA OS DOIS
# ==========================================================

comparacao = (
    df_ant.merge(
        df_con,
        on="Habilidade",
        how="outer"
    )
    .fillna(0)
)

comparacao["Qtd_Regras_Antecedente"] = comparacao["Qtd_Regras_Antecedente"].astype(int)
comparacao["Qtd_Regras_Consequente"] = comparacao["Qtd_Regras_Consequente"].astype(int)

comparacao["Diferença"] = (
    comparacao["Qtd_Regras_Antecedente"]
    - comparacao["Qtd_Regras_Consequente"]
)

comparacao["Razão_Ant/Cons"] = (
    comparacao["Qtd_Regras_Antecedente"]
    /
    comparacao["Qtd_Regras_Consequente"].replace(0, 1)
).round(2)

comparacao = comparacao.sort_values(
    "Qtd_Regras_Antecedente",
    ascending=False
)

# ==========================================================
# RESULTADOS
# ==========================================================

print("\n===== HABILIDADES NOS ANTECEDENTES =====\n")
print(df_ant.to_string(index=False))

print("\n===== HABILIDADES NOS CONSEQUENTES =====\n")
print(df_con.to_string(index=False))

print("\n===== COMPARAÇÃO =====\n")
print(comparacao.to_string(index=False))

# ==========================================================
# SALVA
# ==========================================================

# df_ant.to_csv("habilidades_antecedentes.csv", index=False)
# df_con.to_csv("habilidades_consequentes.csv", index=False)
comparacao.to_csv("comparacao_antecedente_consequente.csv", index=False)

comparacao["Polarizacao"] = (
    (comparacao["Qtd_Regras_Antecedente"] - comparacao["Qtd_Regras_Consequente"])
    /
    (comparacao["Qtd_Regras_Antecedente"] + comparacao["Qtd_Regras_Consequente"])
)

comparacao["Total"] = (
    comparacao["Qtd_Regras_Antecedente"] +
    comparacao["Qtd_Regras_Consequente"]
)

comparacao = comparacao.sort_values("Polarizacao")

print(comparacao[[
    "Habilidade",
    "Qtd_Regras_Antecedente",
    "Qtd_Regras_Consequente",
    "Polarizacao",
    "Total"
]])

# ==========================================================
# GRÁFICO
# ==========================================================

plt.figure(figsize=(10,9))

cores = []

for p in comparacao["Polarizacao"]:
    if p > 0:
        cores.append("steelblue")
    else:
        cores.append("tomato")

plt.barh(
    comparacao["Habilidade"],
    comparacao["Polarizacao"],
    color=cores
)

plt.axvline(0, color="black")

plt.xlabel("Polarização")
plt.ylabel("Habilidade")
plt.title("Polarização das habilidades\nAntecedente × Consequente")

plt.xlim(-1,1)

plt.tight_layout()

plt.show()