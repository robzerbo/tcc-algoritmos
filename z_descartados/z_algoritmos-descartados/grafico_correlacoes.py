import pandas as pd
import numpy as np

corr = pd.read_csv('correlacoes_ordenadas.csv', sep=',')
print(corr.columns.tolist())

# Filtra só positivas acima de um limiar mínimo
limiar = 0.20
corr_filtrada = corr[corr['pearson'] >= limiar] 

# Conta quantas vezes cada questão aparece em pares acima do limiar
frequencia = pd.concat([
    corr_filtrada['questao_1'],
    corr_filtrada['questao_2']
]).value_counts()

print(frequencia.to_string())
print(f"\nTotal de questões com pelo menos 1 par acima de {limiar}: {len(frequencia)}")
print(f"Total de pares selecionados: {len(corr_filtrada)}")

FREQUENCIA_MINIMA = 10

top_questoes = frequencia[frequencia >= FREQUENCIA_MINIMA].index.tolist()
print(top_questoes)
print(f"Total selecionado: {len(top_questoes)}")
