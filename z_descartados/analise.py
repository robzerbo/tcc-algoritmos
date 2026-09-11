import pandas as pd

ARQUIVO_REGRAS = 'itemsets_frequentes_top30'

df = pd.read_csv(ARQUIVO_REGRAS+'.csv', low_memory=False) 

# df["tamanho"] = df["itemsets"].apply(len)

print(df.groupby("tamanho").agg({
    "support": ["count", "mean", "max"]
}))
