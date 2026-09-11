import pandas as pd

arquivo = "matriz_aluno_habilidade_conjuntivo"
df = pd.read_csv(arquivo + '.csv', encoding='latin1', sep=';')

print(df["SG_UF_PROVA"].value_counts())