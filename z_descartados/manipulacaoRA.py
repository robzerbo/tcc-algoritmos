import pandas as pd
from collections import Counter
import os

RA = 'RA_BASE_C0_DP_CR_lift'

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


def normalizaRegra(row):
    itens = row["antecedents"] + ", " + row["consequents"]
    
    itens_lista = [i.strip() for i in itens.split(",")]
    
    itens_lista.sort()
    
    return tuple(itens_lista)

def filtraRegrasDuplicadas(df):
    df_name = RA+'_RR.csv'
    
    df["regraNormalizada"] = df.apply(normalizaRegra, axis=1)

    df_final = (
        df.sort_values("lift", ascending=False) 
        .drop_duplicates(subset="regraNormalizada", keep="first")
    )

    # df["itensSet"] = df["regraNormalizada"].apply(set)

    # df = df.sort_values(by="itensSet", key=lambda x: x.apply(len), ascending=False)

    # regras_mantidas = []
    # indices_mantidos = []

    # for idx, row in df.iterrows():
    #     conjunto_atual = row["itensSet"]
        
    #     ehSubset = any(conjunto_atual.issubset(r) for r in regras_mantidas)
        
    #     if not ehSubset:
    #         regras_mantidas.append(conjunto_atual)
    #         indices_mantidos.append(idx)

    # df_final = df.loc[indices_mantidos].copy()

    # df_final = df_final.drop(columns=["regraNormalizada", "itensSet"])

    # df_final = df_final.sort_values("lift", ascending=False)

    df_final.to_csv(
        df_name,
        sep=';',
        index=False,
        encoding='latin1'
    )

    print(df_final)

filtraRegrasDuplicadas(df)