import pandas as pd

# Lê o arquivo
df = pd.read_csv(
    "top_correlacoes_habilidades_disjuntivo.csv",
    sep=";",
    encoding="latin1"
)

df = df[df["Correlacao"] >= 0.3]

# Junta as duas colunas de habilidades
habilidades = pd.concat([df["Habilidade_1"], df["Habilidade_2"]])

# Conta as ocorrências de cada habilidade
contagem = habilidades.value_counts()

# Transforma em DataFrame
resultado = contagem.reset_index()
resultado.columns = ["Habilidade", "Ocorrencias"]

# Exibe o resultado
print("\nQuantidade de ocorrências por habilidade:\n")
print(resultado.to_string(index=True))
