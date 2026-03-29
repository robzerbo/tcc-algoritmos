import csv
import os
import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
from collections import Counter


# Total de registros sem filtro: 3.933.955
# Total de registros filtrados: 2.086.303

nome_base = 'M_FP_TESTE_DISC_CR_COneHot'

df = pd.read_csv(
    nome_base+'.csv',
    encoding='latin1',
    sep=';',
    # chunksize=600000
)

# print("Quantidade de colunas: "+str(df.shape[1]))

# for chunk in df:
#     print(chunk.columns)
#     break
# for chunk in df:
#     print(chunk['TX_RESPOSTAS_CN'].head())
#     break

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
    
    # Adiciona a coluna de percentual
    df_resultado['percentual'] = df_resultado['quantidade'] / total_registros * 100
    
    # ordena
    df_resultado = df_resultado.sort_values(by='percentual', ascending=False)

    # transforma índice em coluna
    df_resultado = df_resultado.reset_index()
    df_resultado.columns = ['categoria', 'quantidade', 'percentual']

    # salva em .csv
    df_resultado.to_csv(
        df_name,
        sep=';',
        encoding='latin1'
    )

    # Converte para DataFrame
    df_resultado = pd.DataFrame.from_dict(contagem_total, orient='index', columns=['quantidade'])
    
    df_resultado['percentual'] = df_resultado['quantidade'] / total_registros * 100

    df_resultado = df_resultado.sort_values(by='percentual', ascending=False)

    print("\nDistribuição final:")
    print(df_resultado)

    # Plot quantidade bruta
    plt.figure()
    df_resultado['quantidade'].plot(kind='bar')
    plt.title(f'Distribuição: {coluna}')
    plt.xlabel('Categorias')
    plt.ylabel('Quantidade de registros')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # Plot porcentagem
    plt.figure()
    df_resultado['percentual'].plot(kind='bar')
    plt.title(f'Distribuição: {coluna}')
    plt.xlabel('Categorias')
    plt.ylabel('Porcentagem de registros')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

colunaCat = 'Q006'

# distribuicao_categoria(df, colunaCat)

def removeColunas(df, colunas):
    primeiro_chunk = True

    df_name = nome_base+'_CR.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    for i, chunk in enumerate(df, start=1):
        print(f"Quantidade de registros do chunk {i}: {len(chunk)}")

        chunk.drop(columns=colunas, inplace=True)

        chunk.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            sep=';',
            index=False,
            encoding='latin1'
        )

        primeiro_chunk = False

    print("Concluído")


colunas = [
    # Colunas com a maioria dos dados vazia retiradas
    'TP_ENSINO', 'CO_MUNICIPIO_ESC', 'NO_MUNICIPIO_ESC', 'CO_UF_ESC', 'SG_UF_ESC', 'TP_DEPENDENCIA_ADM_ESC',
    'TP_LOCALIZACAO_ESC', 'TP_SIT_FUNC_ESC',
    # Coluna de presença nas provas filtrada e retirada
    'TP_PRESENCA_CN', 'TP_PRESENCA_CH', 'TP_PRESENCA_LC', 'TP_PRESENCA_MT',
    # Coluna de respostas, gabarito e código de prova retiradas apos mapeamento e descoberta de acertos/erros
    'TX_RESPOSTAS_CN', 'TX_RESPOSTAS_CH', 'TX_RESPOSTAS_LC', 'TX_RESPOSTAS_MT',
    'TX_GABARITO_CN', 'TX_GABARITO_CH', 'TX_GABARITO_LC', 'TX_GABARITO_MT',
    'CO_PROVA_CN', 'CO_PROVA_CH', 'CO_PROVA_LC', 'CO_PROVA_MT',
    # Coluna status redação filtrada e retirada
    'TP_STATUS_REDACAO',
    # Treineiro filtrado e retirado
    'IN_TREINEIRO',
    # Outras colunas irrelevantes para a mineração
    'NU_INSCRICAO', 'NU_ANO'
]


col = ['CO_MUNICIPIO_PROVA', 'NO_MUNICIPIO_PROVA', 'CO_UF_PROVA', 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT',
       'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3', 'NU_NOTA_COMP4', 'NU_NOTA_COMP5', 'NU_NOTA_REDACAO']
#    'NU_ANO', 'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT'

# 'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT',

# removeColunas(df, col)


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


# extraiLinhasIniciais('MICRODADOS_ENEM_2023_Filtrado_CR_DISC_CR_COneHot')


def quantidadeRegistros(df):
    registrosTotais = 0

    for i, chunk in enumerate(df, start=1):
        print(f"Quantidade de registros do chunk {i}: {len(chunk)}")
        registrosTotais += len(chunk)

    print("Total:", registrosTotais)


# quantidadeRegistros(df)

# ==============================================================================================================
# ==============================================================================================================
# FILTRO


def filtraTodosParametros(df):
    primeiro_chunk = True
    total_filtrado = 0

    CO_CN_AP1 = [1221, 1222, 1223, 1224]
    CO_CH_AP1 = [1191, 1192, 1193, 1194]
    CO_LC_AP1 = [1201, 1202, 1203, 1204]
    CO_MT_AP1 = [1211, 1212, 1213, 1214]

    df_name = nome_base+'_Filtrado.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i} com {len(chunk)} linhas")

        df_filtrado = chunk[
            # presença nos dois dias
            (chunk['TP_PRESENCA_CN'] == 1) &
            (chunk['TP_PRESENCA_CH'] == 1) &
            (chunk['TP_PRESENCA_LC'] == 1) &
            (chunk['TP_PRESENCA_MT'] == 1) &
            # primeira aplicação da prova e prova laranja e verde retirada
            (chunk['CO_PROVA_CN'].isin(CO_CN_AP1)) &
            (chunk['CO_PROVA_CH'].isin(CO_CH_AP1)) &
            (chunk['CO_PROVA_LC'].isin(CO_LC_AP1)) &
            (chunk['CO_PROVA_MT'].isin(CO_MT_AP1)) &
            # não treineiro
            (chunk['IN_TREINEIRO'] == 0) &
            # redação válida
            (chunk['TP_STATUS_REDACAO'] == 1.0)

        ]

        total_filtrado += len(df_filtrado)

        df_filtrado.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            sep=';',
            index=False, encoding='latin1'
        )

        primeiro_chunk = False

    print("Total filtrado:", total_filtrado)


# filtraTodosParametros(df)

# ==============================================================================================================
# ==============================================================================================================
# REORDENAÇÃO


def reordenarString(respostas, mapa, descolamento):

    respostas = list(respostas)

    reorganizado = [''] * len(mapa)

    for i, pos in enumerate(mapa):
        reorganizado[i] = respostas[pos-descolamento]

    return ''.join(reorganizado)


def normalizarProva(row, mapas_ingles, mapas_espanhol, colunaResposta, colunaGabarito, codigoProva, descolamento):

    prova = row[codigoProva]

    # no caso de não ser a coluna de LC, não tem diferença usar o de ingles ou espanhol
    mapa = mapas_ingles.get(prova)

    if (colunaGabarito == 'TX_GABARITO_LC'):
        if (row['TP_LINGUA'] == 0):
            mapa = mapas_ingles.get(prova)
            row[colunaGabarito] = row[colunaGabarito][:5] + \
                row[colunaGabarito][10:]
        elif (row['TP_LINGUA'] == 1):
            mapa = mapas_espanhol.get(prova)
            row[colunaGabarito] = row[colunaGabarito][5:]

    respostas = reordenarString(row[colunaResposta], mapa, descolamento)
    gabarito = reordenarString(row[colunaGabarito], mapa, descolamento)

    return respostas, gabarito


def aplicarNormalizacao(chunk, mapas_ingles, mapas_espanhol, colRespostas, colGabarito, colCodigoProva, descolamento):

    respostas_CN = []
    gabaritos_CN = []

    for _, row in chunk.iterrows():

        res_CN, gab_CN = normalizarProva(
            row,
            mapas_ingles,
            mapas_espanhol,
            colRespostas,
            colGabarito,
            colCodigoProva,
            descolamento
        )

        respostas_CN.append(res_CN)
        gabaritos_CN.append(gab_CN)

    chunk[colRespostas] = respostas_CN
    chunk[colGabarito] = gabaritos_CN

    return chunk


def mapeiaRespostasGabarito(df):
    primeiro_chunk = True
    total_mapeado = 0

    mapeamento_ingles = {
        1201: list(range(1, 46)),  # Azul_LC
        1202: [3, 2, 4, 5, 1, 43, 44, 45, 9, 10, 11, 35, 36, 33, 34, 37, 38, 39, 40, 41, 42, 6, 7, 8,
               15, 16, 17, 18, 12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 29, 30, 31, 32, 26, 27, 28],  # Amarela_LC
        1203: [3, 1, 2, 5, 4, 41, 42, 43, 38, 39, 40, 44, 45, 36, 37, 33, 34, 35, 30, 31, 32, 27, 28,
               29, 23, 24, 25, 26, 20, 21, 22, 17, 18, 19, 13, 14, 15, 16, 9, 10, 11, 12, 6, 7, 8],  # Rosa_LC
        1204: [4, 5, 1, 3, 2, 9, 10, 11, 43, 44, 45, 24, 25, 19, 20, 21, 22, 23, 12, 13, 14, 29, 30,
               31, 39, 40, 41, 42, 26, 27, 28, 6, 7, 8, 15, 16, 17, 18, 35, 36, 37, 38, 32, 33, 34],  # Branca_LC
        1191: list(range(46, 91)),  # Azul_CH
        1192: [79, 80, 81, 82, 71, 72, 73, 74, 75, 76, 77, 78, 48, 49, 50, 51, 83, 84, 85, 86, 87, 88, 89,
               90, 56, 57, 58, 52, 53, 54, 55, 67, 68, 69, 70, 59, 60, 61, 62, 63, 64, 65, 66, 46, 47],  # Amarela_CH
        1193: [87, 88, 89, 90, 80, 81, 82, 83, 84, 46, 47, 48, 57, 58, 59, 60, 72, 73, 74, 75, 65, 66, 67,
               68, 69, 70, 71, 53, 54, 55, 56, 49, 50, 51, 52, 61, 62, 63, 64, 76, 77, 78, 79, 85, 86],  # Branca_CH
        1194: [54, 55, 56, 57, 61, 62, 63, 64, 65, 58, 59, 60, 87, 88, 89, 90, 50, 51, 52, 53, 46, 47, 48,
               49, 80, 81, 82, 83, 84, 85, 86, 68, 69, 70, 71, 76, 77, 78, 79, 72, 73, 74, 75, 66, 67],  # Rosa_CH
        1221: list(range(91, 136)),  # Azul_CN
        1222: [123, 124, 125, 126, 127, 128, 103, 104, 105, 106, 107, 108, 109, 110, 111, 99, 100, 101, 102, 129, 91, 92,
               93, 130, 131, 132, 133, 96, 97, 98, 94, 95, 134, 135, 120, 121, 122, 115, 116, 117, 118, 119, 112, 113, 114],  # Amarela_CN
        1223: [130, 131, 132, 133, 134, 135, 126, 127, 128, 129, 121, 122, 123, 124, 125, 117, 118, 119, 120, 113, 114, 115,
               116, 109, 110, 111, 112, 106, 107, 108, 104, 105, 102, 103, 99, 100, 101, 91, 92, 93, 94, 98, 95, 96, 97],  # Rosa_CN
        1224: [100, 101, 102, 103, 104, 105, 119, 120, 121, 122, 131, 132, 133, 134, 135, 91, 92, 93, 94, 99, 123, 124, 125,
               95, 96, 97, 98, 126, 127, 128, 129, 130, 117, 118, 106, 107, 108, 113, 114, 115, 116, 109, 110, 111, 112],  # Cinza_CN
        1211: list(range(136, 181)),  # Azul_MT,
        1212: [164, 165, 166, 144, 145, 149, 150, 151, 146, 147, 148, 136, 137, 138, 161, 162, 163, 173, 174, 175, 176, 154, 155,
               156, 157, 170, 171, 172, 177, 178, 139, 140, 158, 159, 160, 141, 142, 143, 179, 180, 152, 153, 167, 168, 169],   # Amarela_MT
        1213: [150, 151, 152, 171, 172, 165, 166, 167, 168, 169, 170, 175, 176, 177, 153, 154, 155, 140, 141, 142, 143, 159, 160,
               161, 162, 144, 145, 146, 138, 139, 173, 174, 156, 157, 158, 178, 179, 180, 136, 137, 163, 164, 147, 148, 149],  # Rosa_MT
        1214: [166, 167, 168, 161, 162, 156, 157, 158, 147, 148, 149, 150, 151, 152, 175, 176, 177, 136, 137, 138, 139, 171, 172,
               173, 174, 140, 141, 142, 169, 170, 159, 160, 178, 179, 180, 153, 154, 155, 143, 144, 145, 146, 163, 164, 165],  # Cinza_MT
    }

    mapeamento_espanhol = {
        1201: list(range(1, 46)),  # Azul_LC
        1202: [5, 1, 4, 2, 3, 43, 44, 45, 9, 10, 11, 35, 36, 33, 34, 37, 38, 39, 40, 41, 42, 6, 7, 8,
               15, 16, 17, 18, 12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 29, 30, 31, 32, 26, 27, 28],  # Amarela_LC
        1203: [2, 4, 5, 1, 3, 41, 42, 43, 38, 39, 40, 44, 45, 36, 37, 33, 34, 35, 30, 31, 32, 27, 28,
               29, 23, 24, 25, 26, 20, 21, 22, 17, 18, 19, 13, 14, 15, 16, 9, 10, 11, 12, 6, 7, 8],  # Rosa_LC
        1204: [4, 5, 2, 3, 1, 9, 10, 11, 43, 44, 45, 24, 25, 19, 20, 21, 22, 23, 12, 13, 14, 29, 30,
               31, 39, 40, 41, 42, 26, 27, 28, 6, 7, 8, 15, 16, 17, 18, 35, 36, 37, 38, 32, 33, 34],  # Branca_LC
        1191: list(range(46, 91)),  # Azul_CH
        1192: [79, 80, 81, 82, 71, 72, 73, 74, 75, 76, 77, 78, 48, 49, 50, 51, 83, 84, 85, 86, 87, 88, 89,
               90, 56, 57, 58, 52, 53, 54, 55, 67, 68, 69, 70, 59, 60, 61, 62, 63, 64, 65, 66, 46, 47],  # Amarela_CH
        1193: [87, 88, 89, 90, 80, 81, 82, 83, 84, 46, 47, 48, 57, 58, 59, 60, 72, 73, 74, 75, 65, 66, 67,
               68, 69, 70, 71, 53, 54, 55, 56, 49, 50, 51, 52, 61, 62, 63, 64, 76, 77, 78, 79, 85, 86],  # Branca_CH
        1194: [54, 55, 56, 57, 61, 62, 63, 64, 65, 58, 59, 60, 87, 88, 89, 90, 50, 51, 52, 53, 46, 47, 48,
               49, 80, 81, 82, 83, 84, 85, 86, 68, 69, 70, 71, 76, 77, 78, 79, 72, 73, 74, 75, 66, 67],  # Rosa_CH
        1221: list(range(91, 136)),  # Azul_CN
        1222: [123, 124, 125, 126, 127, 128, 103, 104, 105, 106, 107, 108, 109, 110, 111, 99, 100, 101, 102, 129, 91, 92,
               93, 130, 131, 132, 133, 96, 97, 98, 94, 95, 134, 135, 120, 121, 122, 115, 116, 117, 118, 119, 112, 113, 114],  # Amarela_CN
        1223: [130, 131, 132, 133, 134, 135, 126, 127, 128, 129, 121, 122, 123, 124, 125, 117, 118, 119, 120, 113, 114, 115,
               116, 109, 110, 111, 112, 106, 107, 108, 104, 105, 102, 103, 99, 100, 101, 91, 92, 93, 94, 98, 95, 96, 97],  # Rosa_CN
        1224: [100, 101, 102, 103, 104, 105, 119, 120, 121, 122, 131, 132, 133, 134, 135, 91, 92, 93, 94, 99, 123, 124, 125,
               95, 96, 97, 98, 126, 127, 128, 129, 130, 117, 118, 106, 107, 108, 113, 114, 115, 116, 109, 110, 111, 112],  # Cinza_CN
        1211: list(range(136, 181)),  # Azul_MT,
        1212: [164, 165, 166, 144, 145, 149, 150, 151, 146, 147, 148, 136, 137, 138, 161, 162, 163, 173, 174, 175, 176, 154, 155,
               156, 157, 170, 171, 172, 177, 178, 139, 140, 158, 159, 160, 141, 142, 143, 179, 180, 152, 153, 167, 168, 169],   # Amarela_MT
        1213: [150, 151, 152, 171, 172, 165, 166, 167, 168, 169, 170, 175, 176, 177, 153, 154, 155, 140, 141, 142, 143, 159, 160,
               161, 162, 144, 145, 146, 138, 139, 173, 174, 156, 157, 158, 178, 179, 180, 136, 137, 163, 164, 147, 148, 149],  # Rosa_MT
        1214: [166, 167, 168, 161, 162, 156, 157, 158, 147, 148, 149, 150, 151, 152, 175, 176, 177, 136, 137, 138, 139, 171, 172,
               173, 174, 140, 141, 142, 169, 170, 159, 160, 178, 179, 180, 153, 154, 155, 143, 144, 145, 146, 163, 164, 165],  # Cinza_MT
    }

    df_name = nome_base+'_Mapeado.csv'

    if os.path.exists(df_name):
        os.remove(
            df_name)

    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i} com {len(chunk)} linhas")

        chunk = aplicarNormalizacao(
            chunk, mapeamento_ingles, mapeamento_espanhol, 'TX_RESPOSTAS_LC', 'TX_GABARITO_LC', 'CO_PROVA_LC', 1)

        chunk = aplicarNormalizacao(
            chunk, mapeamento_ingles, mapeamento_espanhol, 'TX_RESPOSTAS_CH', 'TX_GABARITO_CH', 'CO_PROVA_CH', 46)

        chunk = aplicarNormalizacao(
            chunk, mapeamento_ingles, mapeamento_espanhol, 'TX_RESPOSTAS_CN', 'TX_GABARITO_CN', 'CO_PROVA_CN', 91)

        chunk = aplicarNormalizacao(
            chunk, mapeamento_ingles, mapeamento_espanhol, 'TX_RESPOSTAS_MT', 'TX_GABARITO_MT', 'CO_PROVA_MT', 136)

        total_mapeado += len(chunk)

        chunk.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            index=False,
            sep=';',
            encoding='latin1'
        )

        primeiro_chunk = False

    print("Mapeamento concluído!")
    print("Total Mapeado:", total_mapeado)


# mapeiaRespostasGabarito(df)

# ==============================================================================================================
# ==============================================================================================================
# CALCULA ACERTO/ERROS E SOMA TUDO NO FINAL PARA CADA ÁREA


def resultadoDeACertosPorArea(df):

    primeiro_chunk = True
    total_processado = 0

    df_name = nome_base+'_Acertos.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    areas = ['LC', 'CH', 'CN', 'MT']

    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i} com {len(chunk)} linhas")

        novas_colunas = {}

        for area in areas:

            resp_col = f'TX_RESPOSTAS_{area}'
            gab_col = f'TX_GABARITO_{area}'

            respostas = chunk[resp_col].astype(str).str.strip()
            gabaritos = chunk[gab_col].astype(str).str.strip()

            if area == 'LC':
                inicio = 1
                fim = 46

            elif area == 'CH':
                inicio = 46
                fim = 91

            elif area == 'CN':
                inicio = 91
                fim = 136

            elif area == 'MT':
                inicio = 136
                fim = 181

            tamanho = fim - inicio

            resp_array = np.array(respostas.tolist(), dtype=f"<U{tamanho}")
            gab_array = np.array(gabaritos.tolist(), dtype=f"<U{tamanho}")

            resp_matrix = resp_array.view("U1").reshape(-1, tamanho)
            gab_matrix = gab_array.view("U1").reshape(-1, tamanho)

            acertos = (resp_matrix == gab_matrix).astype("int8")

            for j in range(tamanho):
                novas_colunas[f"RESULT_{area}_Q{inicio+j}"] = acertos[:, j]

            novas_colunas[f"RESULT_{area}"] = acertos.sum(axis=1)

        novas_colunas = pd.DataFrame(novas_colunas, index=chunk.index)
        chunk = pd.concat([chunk, novas_colunas], axis=1)

        total_processado += len(chunk)

        chunk.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            sep=';',
            index=False,
            encoding='latin1'
        )

        primeiro_chunk = False

    print("Total processado: ", total_processado)


# resultadoDeACertosPorArea(df)


# 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3', 'NU_NOTA_COMP4', 'NU_NOTA_COMP5', 'NU_NOTA_REDACAO'
# 'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT',


def categorizaNota(df):
    primeiro_chunk = True
    total_filtrado = 0

    df_name = nome_base + '_DISC.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i} com {len(chunk)} linhas")

        colunas_notas = [
            'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'NU_NOTA_REDACAO'
        ]

        for col in colunas_notas:
            if col in chunk.columns:
                chunk[col + '_CAT'] = pd.cut(
                    chunk[col].clip(0, 1000),
                    bins=[0, 200, 400, 600, 800, 1000],
                    labels=['E', 'D', 'C', 'B', 'A'],
                    include_lowest=True
                )

        # colunas_resultado = [
        #     'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT'
        # ]

        # for col in colunas_resultado:
        #     if col in chunk.columns:
        #         chunk[col + '_CAT'] = pd.cut(
        #             chunk[col].clip(0, 45),
        #             bins=[0, 9, 18, 27, 36, 45],
        #             labels=['E', 'D', 'C', 'B', 'A'],
        #             include_lowest=True
        #         )

        total_filtrado += len(chunk)

        chunk.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            sep=';',
            index=False,
            encoding='latin1'
        )

        primeiro_chunk = False

    print("Total filtrado:", total_filtrado)


# categorizaNota(df)


def categorizaErrado(df):
    primeiro_chunk = True
    total_filtrado = 0

    df_name = nome_base + '_CATE.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i}...")

        colunas_cat = chunk.columns.tolist()

        print("Total de colunas categóricas:", len(colunas_cat))

        for col in colunas_cat:
            chunk[col] = col + "=" + chunk[col].astype(str)

        print("Transformação em itens concluída")

        total_filtrado += len(chunk)

        chunk.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            sep=';',
            index=False,
            encoding='latin1'
        )

        primeiro_chunk = False

    print("Total filtrado:", total_filtrado)


# categorizaErrado(df)


def categorizaOneHot(df):
    primeiro_chunk = True
    total_filtrado = 0

    df_name = nome_base + '_COneHot.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i}...")

        colunas_cat = chunk.columns.tolist()

        print("Total de colunas categóricas:", len(colunas_cat))

        transactions = chunk.astype(str).apply(
            lambda row: [f"{col}={row[col]}" for col in colunas_cat],
            axis=1
        ).tolist()

        print("Transformação em itens concluída")

        te = TransactionEncoder()
        te_array = te.fit(transactions).transform(transactions)

        chunk = pd.DataFrame(te_array, columns=te.columns_)

        chunk = chunk.astype('bool')

        print("One-hot concluído:", chunk.shape)

        total_filtrado += len(chunk)

        chunk.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            sep=';',
            index=False,
            encoding='latin1'
        )

        primeiro_chunk = False

    print("Total filtrado:", total_filtrado)

# categorizaOneHot(df)

def filtrar_colunas_por_suporte(df, min_support):
    print("Retirando colunas que não atinjam o suppot mínimo...")

    total_linhas = len(df)
    print("Quantidade de registros: "+ str(total_linhas))

    print("Quantidade de colunas pré retirada: "+str(df.shape[1]))

    df_name = nome_base+'_RpSup.csv'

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

filtrar_colunas_por_suporte(df, 0.3)