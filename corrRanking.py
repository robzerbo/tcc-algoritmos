import pandas as pd

# Lê o arquivo
df = pd.read_csv(
    "correlacoes_ordenadas_conjuntivo.csv",
    # sep=";",
    encoding="latin1"
)

df = df[df["Pearson"] >= 0.2]

# Junta as duas colunas de habilidades
habilidades = pd.concat([df["H1"], df["H2"]])

# Conta as ocorrências de cada habilidade
contagem = habilidades.value_counts()

# Transforma em DataFrame
resultado = contagem.reset_index()
resultado.columns = ["Habilidade", "Ocorrencias"]

# Exibe o resultado
print("\nQuantidade de ocorrências por habilidade:\n")
print(resultado.to_string(index=True))
