import pandas as pd
from itertools import combinations
from collections import Counter, defaultdict

# =====================================================
# ARQUIVO
# =====================================================
ARQUIVO = "itemsets_frequentes.csv"

# =====================================================
# LEITURA
# =====================================================
df = pd.read_csv(ARQUIVO)

# Converte string em conjunto
df["itemsets"] = df["itemsets"].apply(
    lambda x: set(i.strip() for i in x.split(","))
)

# =====================================================
# JACCARD
# =====================================================
# resultado = []

# for i, j in combinations(df.index, 2):

#     A = df.loc[i, "itemsets"]
#     B = df.loc[j, "itemsets"]

#     inter = len(A & B)
#     uniao = len(A | B)

#     jaccard = inter / uniao

#     resultado.append({
#         "Itemset_1": ", ".join(sorted(A)),
#         "Itemset_2": ", ".join(sorted(B)),
#         "Jaccard": jaccard
#     })

# resultado = pd.DataFrame(resultado)

# print(resultado["Jaccard"].describe())

# resultado.sort_values(
#     "Jaccard",
#     ascending=False
# ).to_csv(
#     "similaridade_itemsets.csv",
#     index=False
# )

# =====================================================
# FREQUENCIA
# =====================================================

contador = Counter()

for itens in df["itemsets"]:
    contador.update(itens)

resultado = (
    pd.DataFrame(
        contador.items(),
        columns=["Habilidade","Frequencia"]
    )
    .sort_values(
        "Frequencia",
        ascending=False
    )
)

resultado["% Itemsets"] = (
    resultado["Frequencia"] / len(df) * 100
).round(2)

print(resultado)

resultado.to_csv(
    "frequencia_habilidades_itemsets.csv",
    index=False
)

# =====================================================
# FREQUENCIA PONDERADA PELO SUPORTE
# =====================================================

# peso = defaultdict(float)

# for _, linha in df.iterrows():

#     suporte = linha["support"]

#     for habilidade in linha["itemsets"]:
#         peso[habilidade] += suporte

# resultado = (
#     pd.DataFrame(
#         peso.items(),
#         columns=["Habilidade","Peso_Suporte"]
#     )
#     .sort_values(
#         "Peso_Suporte",
#         ascending=False
#     )
# )

# print(resultado)

# resultado.to_csv(
#     "peso_habilidades_itemsets.csv",
#     index=False
# )

# =====================================================
# FREQUENCIA PONDERADA PELO SUPORTE
# =====================================================

# pares = Counter()

# for itens in df["itemsets"]:

#     for a, b in combinations(sorted(itens), 2):
#         pares[(a,b)] += 1

# cooc = (
#     pd.DataFrame(
#         [(a,b,c) for (a,b),c in pares.items()],
#         columns=["Hab1","Hab2","Coocorrencia"]
#     )
#     .sort_values(
#         "Coocorrencia",
#         ascending=False
#     )
# )

# cooc.to_csv(
#     "coocorrencia_itemsets.csv",
#     index=False
# )

# print(cooc.head(30))