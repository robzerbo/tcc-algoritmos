import os
import pandas as pd

# ==========================
# CONFIGURAÇÕES
# ==========================

ARQUIVO_ENTRADA = ""

# ==========================
# LEITURA DA BASE
# ==========================

df = pd.read_csv(
    ARQUIVO_ENTRADA + '.csv',
    encoding='latin1',
    sep=';'
)

metricas = ["support", "confidence", "lift"]

print("=" * 60)
print(f"Arquivo: {os.path.basename(ARQUIVO_ENTRADA + '.csv')}")
print(f"Quantidade de regras: {len(df)}")
print("=" * 60)

# ==========================
# ESTATÍSTICAS
# ==========================

estatisticas = []

for metrica in metricas:

    valores = df[metrica]

    estatisticas.append({
        "Métrica": metrica,
        "Mínimo": valores.min(),
        "Médio": valores.mean(),
        "Mediana": valores.median(),
        "Máximo": valores.max(),
        "Desvio Padrão": valores.std(),
        "1º Quartil (Q1)": valores.quantile(0.25),
        "3º Quartil (Q3)": valores.quantile(0.75)
    })

estatisticas = pd.DataFrame(estatisticas)

print("\nEstatísticas:\n")
print(estatisticas.round(4).to_string(index=False))

# ==========================
# SALVAR RESULTADO
# ==========================

saida = os.path.join(
    os.path.dirname(ARQUIVO_ENTRADA + '.csv'),
    "estatisticas_regras.csv"
)

estatisticas.round(6).to_csv(saida, index=False)

print(f"\nEstatísticas salvas em:\n{saida}")