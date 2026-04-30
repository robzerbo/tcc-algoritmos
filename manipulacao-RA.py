import pandas as pd
from collections import Counter
import os

RA = 'RA_BASE_C0_lift'

df = pd.read_csv(
    RA+'.csv',
    sep=';'
)

def frequencia_atributos(df, coluna='antecedents'):
    contador = Counter()
    total_regras = 0

    for linha in df[coluna].dropna():
        # separa os atributos
        atributos = [a.strip() for a in linha.split(',')]
        
        # conta cada atributo
        contador.update(atributos)
        total_regras += 1

    # transforma em DataFrame
    resultado = pd.DataFrame(contador.items(), columns=['atributo', 'ocorrencias'])
    
    # frequência relativa
    resultado['frequencia'] = resultado['ocorrencias'] / total_regras
    
    # ordena
    resultado = resultado.sort_values(by='ocorrencias', ascending=False).reset_index(drop=True)

    resultado.to_csv(
        RA+'_ocorrencias_'+coluna+'.csv',
        sep=';',
    )

    return resultado

# frequencia_atributos(df, coluna='antecedents')

def filtraColunasPorSuporte(df, min_support):
    print("Retirando colunas que não atinjam o suppot mínimo...")

    total_linhas = len(df)
    print("Quantidade de registros: "+ str(total_linhas))

    print("Quantidade de colunas pré retirada: "+str(df.shape[1]))

    df_name = RA+'_RpSup.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    # cálculo vetorizado (mais eficiente)
    suportes = df.sum() / total_linhas

    # filtra colunas válidas
    colunas_validas = suportes[suportes >= min_support].index

    df_filtrado = df[colunas_validas]

    # salva CSV
    df_filtrado.to_csv(
        df_name,
        sep=';',
        index=False,
        encoding='latin1'
    )

    print("Quantidade de colunas pós retirada: "+str(df_filtrado.shape[1]))
    print(f"Arquivo salvo como: {df_name}")

# filtraColunasPorSuporte(df, 0.3)