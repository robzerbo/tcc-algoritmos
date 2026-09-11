import pandas as pd

nome_base = 'MICRODADOS_ENEM_2023'


df = pd.read_csv(
    nome_base+'.csv',
    encoding='latin1',
    sep=';',
)

print(df.columns.tolist())

nome_base = 'matriz_aluno_habilidade_conjuntivo'

df = pd.read_csv(
    nome_base+'.csv',
    encoding='latin1',
    sep=';',
)

print(df.columns.tolist())

