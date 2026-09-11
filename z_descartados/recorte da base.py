import pandas as pd

# Arquivo original
arquivo_entrada = "matriz_aluno_habilidade_conjuntivo.csv"

# Arquivo resultante
arquivo_saida = "recorte.csv"

# Atributos que você quer manter

# Lê a base
df = pd.read_csv(
    arquivo_entrada,
    sep=";"
)

# Seleciona atributos e registros
recorte = df.loc[:5]

# Salva o resultado
recorte.to_csv(
    arquivo_saida,
    sep=";",
    index=False
)

print(f"Base original: {df.shape}")
print(f"Recorte: {recorte.shape}")
print(f"Arquivo salvo em: {arquivo_saida}")