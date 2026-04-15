import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import os

nome_base = 'M_TESTE_KMB2'

df = pd.read_csv(
    nome_base+'.csv',
    encoding='latin1',
    sep=';'
)

def distribuicao_categoria(df, coluna):
    total_registros = 0
    contagem_total = Counter()

    df_name = nome_base+'_'+coluna+'_distribuicao.csv'

    if os.path.exists(df_name):
        os.remove(df_name)
    
    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i} com {len(chunk)} linhas")

        # Conta valores da coluna no chunk
        contagem_chunk = chunk[coluna].value_counts(dropna=False)
        total_registros += len(chunk)

        # Soma ao total
        for categoria, qtd in contagem_chunk.items():
            contagem_total[categoria] += qtd
    
    # Cria o dataFrame com a coluna de quantidade
    df_resultado = pd.DataFrame.from_dict(
        contagem_total, orient='index', columns=['quantidade']
    )

    # transforma índice em coluna
    df_resultado = df_resultado.reset_index()
    df_resultado.columns = ['categoria', 'quantidade']

    # Adiciona a coluna de percentual
    df_resultado['percentual'] = df_resultado['quantidade'] / total_registros * 100

    # ordena pelo percentual
    # df_resultado = df_resultado.sort_values(by='percentual', ascending=False)
    
    # ordena pela categoria
    df_resultado = df_resultado.sort_values(by='categoria')

    # salva em .csv
    df_resultado.to_csv(
        df_name,
        sep=';',
        encoding='latin1'
    )

    print("\nDistribuição final:")
    print(df_resultado)

    # Plot quantidade bruta
    df_resultado.plot(
        x='categoria',
        y='quantidade',
        kind='bar'
    )
    plt.title(f'Distribuição: {coluna}')
    plt.xlabel('Categorias')
    plt.ylabel('Quantidade de registros')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Plot porcentagem
    df_resultado.plot(
        x='categoria',
        y='percentual',
        kind='bar'
    )
    plt.title(f'Distribuição: {coluna}')
    plt.xlabel('Categorias')
    plt.ylabel('Porcentagem de registros')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

colunaCat = 'Q020'

# distribuicao_categoria(df, colunaCat)

def plotFreqAtributo(df, coluna):
    dist = df[coluna].value_counts(normalize=True).sort_index()

    plt.figure()
    dist.plot(kind='bar')
    plt.title(f'Distribuição de {coluna}')
    plt.xlabel('Valor')
    plt.ylabel('Frequência')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

def plotHistograma(df, coluna):
    plt.subplot(2, 2, 1)
    plt.hist(df[coluna].dropna(), bins=50)
    plt.title(f'Distribuição - {coluna}')
    plt.xlabel('Nota')
    plt.ylabel('Frequência')

def plotBoxplot(df, coluna):
    plt.subplot(2, 2, 2)
    plt.boxplot(df[coluna].dropna(), vert=False)
    plt.title(f'Boxplot - {coluna}')
    plt.xlabel('Nota')

def plotKde(df, coluna):
    plt.subplot(2, 2, 3)
    df[coluna].dropna().plot(kind='density')
    plt.title(f'Densidade - {coluna}')
    plt.xlabel('Nota')

def mostraGraficos(df, notas):    
    for col in notas:
        plt.figure(figsize=(12, 8))

        plotHistograma(df, col)
        plotBoxplot(df, col)
        plotKde(df, col)

        plt.tight_layout()
        plt.show()

notas = [
    'NU_NOTA_MT',
    'NU_NOTA_CN',
    'NU_NOTA_CH',
    'NU_NOTA_LC',
    'NU_NOTA_REDACAO'
]

# mostraGraficos(df, notas)
