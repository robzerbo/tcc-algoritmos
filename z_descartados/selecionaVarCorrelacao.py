import pandas as pd

arquivo_entrada = "correlacoes_questoes.csv"

coluna_filtro = "Pearson"
limiar = 0.20

# Ler CSV
df = pd.read_csv(
    arquivo_entrada,
    # sep=";"
)

# Fazer o recorte
df_recorte = df[df[coluna_filtro] >= limiar].copy()

# Juntar Q1 e Q2
questoes = pd.concat([
    df_recorte["Q1"],
    df_recorte["Q2"]
])

# Remover duplicadas e valores nulos
questoes_unicas = sorted(questoes.dropna().unique())

# Criar lista no formato desejado
colunas = list(questoes_unicas)

# Print
print("Quantidade de colunas selecionadas:", len(colunas))
print(f"colunas = {colunas}")