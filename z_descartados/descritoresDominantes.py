import os
import pandas as pd
from collections import Counter

# ==========================
# Configurações
# ==========================
ARQUIVO_ENTRADA = "resultado_hdbscan.csv"

PASTA_SAIDA = "descritores_dominantes"
os.makedirs(PASTA_SAIDA, exist_ok=True)

ARQUIVO_SAIDA = os.path.join(
    PASTA_SAIDA,
    "frequencia_descritores_cluster.csv"
)

# ==========================
# Leitura
# ==========================
df = pd.read_csv(ARQUIVO_ENTRADA)

resultado = []

# ==========================
# Processa cada cluster
# ==========================
for cluster, grupo in df.groupby("CLUSTER"):

    contador = Counter()

    for _, linha in grupo.iterrows():

        descritores = []

        if pd.notna(linha["antecedents"]):
            descritores.extend(
                [x.strip() for x in linha["antecedents"].split(",")]
            )

        if pd.notna(linha["consequents"]):
            descritores.extend(
                [x.strip() for x in linha["consequents"].split(",")]
            )

        # Conta apenas uma ocorrência por regra
        contador.update(set(descritores))

    total = sum(contador.values())

    for descritor, freq in contador.most_common():
        resultado.append({
            "CLUSTER": cluster,
            "DESCRITOR": descritor,
            "FREQUENCIA": freq,
            "PERCENTUAL": round(100 * freq / total, 2)
        })

# ==========================
# Salva resultado
# ==========================
resultado = pd.DataFrame(resultado)

resultado.to_csv(
    ARQUIVO_SAIDA,
    index=False,
    encoding="utf-8-sig"
)

print(f"Arquivo salvo em: {ARQUIVO_SAIDA}")