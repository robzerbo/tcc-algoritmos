import csv
import os
import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt


nome_base = 'M_F_CR_RD'

df = pd.read_csv(
    nome_base+'.csv',
    encoding='latin1',
    sep=';',
    chunksize=600000
)

def quantidadeRegistros(df):
    registrosTotais = 0

    for i, chunk in enumerate(df, start=1):
        print(f"Quantidade de registros do chunk {i}: {len(chunk)}")
        registrosTotais += len(chunk)

    print("Total:", registrosTotais)

# quantidadeRegistros(df)

# Colunas das áreas
colNumericas = [
    'NU_NOTA_MT',
    'NU_NOTA_CN',
    'NU_NOTA_CH',
    'NU_NOTA_LC',
    'NU_NOTA_REDACAO'
]

def analisar_notas(df):

    df_model = df[colNumericas].dropna().copy()

    df_model['MEDIA_GERAL'] = df_model.mean(axis=1)

    def categorizar_serie(serie):
        media = serie.mean()
        std = serie.std()

        def categorizar(x):
            if x < media - 0.6 * std:
                return 'Baixo'
            elif x <= media + 0.6 * std:
                return 'Médio'
            else:
                return 'Alto'

        return serie.apply(categorizar)

    for col in colNumericas + ['MEDIA_GERAL']:
        df_model[col + '_CAT'] = categorizar_serie(df_model[col])

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    medias = df_model[colNumericas].mean()
    medias.plot(kind='bar')
    plt.title("Média das Notas por Área")
    plt.ylabel("Nota")

    plt.subplot(2, 2, 2)
    df_model['MEDIA_GERAL'].hist(bins=30)
    plt.title("Distribuição da Média Geral")
    plt.xlabel("Nota")

    plt.subplot(2, 2, 3)
    df_model['MEDIA_GERAL_CAT'].value_counts().reindex(
        ['Baixo', 'Médio', 'Alto']
    ).plot(kind='bar')
    plt.title("Distribuição por Desvio Padrão (Média Geral)")
    plt.xlabel("Categoria")
    plt.ylabel("Quantidade")
    plt.xticks(rotation=45)

    plt.subplot(2, 2, 4)
    df_model[colNumericas].boxplot()
    plt.title("Boxplot das Notas por Área")
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

    return df_model

# analisar_notas(df)

def contaColunasNulas(df):
    soma_nulos = None

    for i, chunk in enumerate(df, start=1):
        print(f"Quantidade de registros do chunk {i}: {len(chunk)}")

        nulos_chunk = chunk.isnull().sum()

        if soma_nulos is None:
            soma_nulos = nulos_chunk
        else:
            soma_nulos += nulos_chunk

    soma_nulos.to_csv(
        nome_base+'_Atb_Null.csv',
        sep=';'
    )

    print("Concluído")


# contaColunasNulas(df)

def contaColunasEspec(df):
    soma_nulos = None

    for i, chunk in enumerate(df, start=1):
        print(f"Quantidade de registros do chunk {i}: {len(chunk)}")

        nulos_chunk = chunk.isnull().sum()

        if soma_nulos is None:
            soma_nulos = nulos_chunk
        else:
            soma_nulos += nulos_chunk

    soma_nulos.to_csv(
        nome_base+'_Atb_Null.csv',
        sep=';'
    )

    print("Concluído")

# contaColunasEspec(df)


def extraiLinhasIniciais(nomeDaBase, qtLinhas=50):

    if os.path.exists(nomeDaBase+'_linhas_iniciais.csv'):
        os.remove(nomeDaBase+'_linhas_iniciais.csv')

    df = pd.read_csv(nomeDaBase+'.csv',
                     encoding='latin1', sep=';', nrows=qtLinhas)
    df.to_csv(nomeDaBase+'_linhas_iniciais.csv', index=False)


# extraiLinhasIniciais('M_KM3_DISC')

def categorizaOneHot(nome_base):
    
    df = pd.read_csv(
        nome_base+'.csv',
        encoding='latin1',
        sep=';'
    )
    
    total_filtrado = 0

    df_name = nome_base + '_COneHot.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    colunas_cat = df.columns.tolist()

    print("Shape da base antes da transformação:", df.shape)
    print("Total de colunas categóricas:", len(colunas_cat))
    print("Aplicando Transformação...")

    transactions = df.astype(str).apply(
        lambda row: [f"{col}={row[col]}" for col in colunas_cat],
        axis=1
    ).tolist()

    # for col in df.columns:
    #     df[col] = col + "=" + df[col].astype(str)

    # transactions = df.values.tolist()

    print("Transformação em itens concluída")

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions, sparse=True)

    df_encoded = pd.DataFrame.sparse.from_spmatrix(te_array, columns=te.columns_)

    # deixar como int apenas para quando for gerar o .csv para teste. o ideal é deixar 'bool' mesmo
    df_encoded = df_encoded.astype('int8')

    print("One-hot concluído:", df_encoded.shape)

    total_filtrado += len(df_encoded)

    df_encoded.to_csv(
        df_name,
        sep=';',
        index=False,
        encoding='latin1'
    )

    print("Total filtrado:", total_filtrado)

# categorizaOneHot(nome_base)