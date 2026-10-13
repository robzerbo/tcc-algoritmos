import pandas as pd

# Caminho do arquivo CSV
arquivo = "M_FTM_C_R.csv"

# Lê o CSV
df = pd.read_csv(arquivo, sep=",", encoding="latin1")

# Conta a quantidade de registros por cluster
contagem = df["CLUSTER"].value_counts(dropna=False)

# Exibe o resultado
print(contagem)