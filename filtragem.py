import os
import pandas as pd
import numpy as np
    
def renomeiaValoresAtributos(df):
    primeiro_chunk = True
    total_registros = 0

    df_name = nome_base + '_RENOM.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    mapTP_FAIXA_ETARIA = {
        1:'16-',
        2:'17',
        3:'18',
        4:'19',
        5:'20',
        6:'21-23',
        7:'24-30',
        8:'31+'
    }

    mapTP_SEXO = {
        'M':'Masculino',
        'F':'Feminino'
    }

    mapTP_ESTADO_CIVIL = {
        0:'Não Informado',
        1:'Solteiro(a)',
        2:'Casado(a)/Mora com companheiro(a)',
        3:'Divorciado(a)/Desquitado(a)/Separado(a)',
        4:'Viuvo(a)'
    }
    
    mapTP_COR_RACA = {
        0:'Não declarado',
        1:'Branca',
        2:'Preta',
        3:'Parda',
        4:'Amarela',
        5:'Indígena',
        6:'Não dispõe da informação'
    }
    
    mapTP_NACIONALIDADE = {
        0:'Não informado',
        1:'Brasileiro(a)',
        2:'Brasileiro(a) Naturalizado(a)',
        3:'Estrangeiro(a)',
        4:'Brasileiro(a) Nato(a), nascido(a) no exterior'
    }
    
    mapTP_ESCOLA = {
        1:'Não Respondeu',
        2:'Pública',
        3:'Privada'
    }
    
    mapSG_UF_PROVA = {
        'S': 'Sul',
        'SD': 'Sudeste',
        'CO': 'Centro-Oeste',
        'N': 'Norte',
        'ND': 'Nordeste'
    }
    
    mapTP_LINGUA = {
        0:'Inglês',
        1:'Espanhol'
    }
    
    mapMEDIA_GERAL_CAT = {
        'A':'1_Alto',
        'B':'2_Médio',
        'C':'3_Baixo'
    }

    mapQ001_002 ={
        'A':'0_Nunca Estudou',
        'B':'1_Não completou a 4ª série/5º ano do Ensino Fundamental',
        'C':'2_Completou a 4ª série/5º ano, mas não completou a 8ª série/9º ano do Ensino Fundamental',
        'D':'3_Completou a 8ª série/9º ano do Ensino Fundamental, mas não completou o Ensino Médio',
        'E':'4_Completou o Ensino Médio, mas não completou a Faculdade',
        'F':'5_Completou a Faculdade, mas não completou a Pós-graduação',
        'G':'6_Completou a Pós-graduação',
        'H':'7_Não sei'
    }

    mapQ003_004 = {
        'A':'Grupo 1',
        'B':'Grupo 2',
        'C':'Grupo 3',
        'D':'Grupo 4',
        'E':'Grupo 5',
        'F':'Não sei',
    }

    mapQ005 = {
        'A':'1',
        'B':'2-3',
        'C':'4-5',
        'D':'6-7',
        'E':'8+'
    }

    mapQ006 = {
        0:'0_Até 1 Salários Mínimos',
        1:'1_1 a 3 Salários Mínimos',
        2:'2_3 a 5 Salários Mínimos',
        3:'3_5 a 15 Salários Mínimos',
        4:'4_15+ Salários Mínimos'
    }

    mapQ007 = {
        'A':'Não',
        'B':'Sim, 1 ou 2 dias por semana',
        'C':'Sim, 3 ou 4 dias por semana',
        'D':'Sim, pelo menos 5 dias por semana'
    }

    mapQ008_a_017_Q019_Q022_Q024 = {
        'A':'0',
        'B':'1',
        'C':'2',
        'D':'3',
        'E':'4+'
    }

    mapQ020_021_023_025 = {
        'A':'Não',
        'B':'Sim'
    }

    
    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i} com {len(chunk)} linhas")

        # 'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA',
        # 'TP_NACIONALIDADE',
        # 'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA', 'MEDIA_GERAL_CAT', 
        # 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 
        # 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016',  
        # 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 
        # 'Q025'
        
        chunk['TP_FAIXA_ETARIA'] = chunk['TP_FAIXA_ETARIA'].map(mapTP_FAIXA_ETARIA)
        chunk['TP_SEXO'] = chunk['TP_SEXO'].map(mapTP_SEXO)
        # chunk['TP_ESTADO_CIVIL'] = chunk['TP_ESTADO_CIVIL'].map(mapTP_ESTADO_CIVIL)
        chunk['TP_COR_RACA'] = chunk['TP_COR_RACA'].map(mapTP_COR_RACA)
        # chunk['TP_NACIONALIDADE'] = chunk['TP_NACIONALIDADE'].map(mapTP_NACIONALIDADE)
        chunk['TP_ESCOLA'] = chunk['TP_ESCOLA'].map(mapTP_ESCOLA)
        chunk['SG_UF_PROVA'] = chunk['SG_UF_PROVA'].map(mapSG_UF_PROVA)
        chunk['TP_LINGUA'] = chunk['TP_LINGUA'].map(mapTP_LINGUA)
        chunk['MEDIA_GERAL_CAT'] = chunk['MEDIA_GERAL_CAT'].map(mapMEDIA_GERAL_CAT)
        chunk['Q001'] = chunk['Q001'].map(mapQ001_002)
        chunk['Q002'] = chunk['Q002'].map(mapQ001_002)
        chunk['Q003'] = chunk['Q003'].map(mapQ003_004)
        chunk['Q004'] = chunk['Q004'].map(mapQ003_004)
        chunk['Q005'] = chunk['Q005'].map(mapQ005)
        chunk['Q006'] = chunk['Q006'].map(mapQ006)
        chunk['Q007'] = chunk['Q007'].map(mapQ007)
        chunk['Q008'] = chunk['Q008'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q009'] = chunk['Q009'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q010'] = chunk['Q010'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q011'] = chunk['Q011'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q012'] = chunk['Q012'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q013'] = chunk['Q013'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q014'] = chunk['Q014'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q015'] = chunk['Q015'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q016'] = chunk['Q016'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q017'] = chunk['Q017'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q018'] = chunk['Q018'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q019'] = chunk['Q019'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q020'] = chunk['Q020'].map(mapQ020_021_023_025)
        chunk['Q021'] = chunk['Q021'].map(mapQ020_021_023_025)
        chunk['Q022'] = chunk['Q022'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q023'] = chunk['Q023'].map(mapQ020_021_023_025)
        chunk['Q024'] = chunk['Q024'].map(mapQ008_a_017_Q019_Q022_Q024)
        chunk['Q025'] = chunk['Q025'].map(mapQ020_021_023_025)


        total_registros += len(chunk)

        chunk.to_csv(
            df_name,
            mode='a',
            header=primeiro_chunk,
            sep=';',
            index=False,
            encoding='latin1'
        )

        primeiro_chunk = False

    print("Total de registros renomeados:", total_registros)

def reonomeiaColunas(df):

    df.rename(
        columns={
            'Q001':'EscoPai', 
            'Q002':'EscoMae', 
            'Q003':'OcupPai', 
            'Q004':'OcupMae', 
            'Q005':'QtMorad', 
            'Q006':'Renda', 
            'Q007':'EmpDom', 
            'Q008':'Banheiro', 
            'Q009':'Quartos', 
            'Q010':'Carro', 
            'Q011':'Moto', 
            'Q012':'Geladeira', 
            'Q013':'Freezer', 
            'Q014':'MaqLavRoupa', 
            'Q015':'MaqSecRoupa', 
            'Q016':'MicroOndas', 
            'Q017':'MaqLavLouca', 
            'Q018':'AspPo', 
            'Q019':'TVCor', 
            'Q020':'DVD', 
            'Q021':'TVAssin', 
            'Q022':'TelCelular', 
            'Q023':'TelFixo', 
            'Q024':'Computador', 
            'Q025':'Internet'
        },
        inplace=True
    )

    df.to_csv(
        nome_base + '_RENOMEADO.csv',
        index=False,
        encoding='latin1',
        sep=';'
    )

def reduzDimencionalidade(df):

    print("Iniciando Redução de dimensionalidade...")
    
    df = df.copy()
    
    # TP_FAIXA_ETARIA
    # mapTP_FAIXA_ETARIA = {
    #     1 : 1,
    #     2 : 2,
    #     3 : 3,
    #     4 : 4,
    #     5 : 5,
    #     6 : 6,
    #     7 : 6,
    #     8 : 6,
    #     9 : 7,
    #     10 : 7,
    #     11 : 7,
    #     12 : 8,
    #     13 : 8,
    #     14 : 8,
    #     15 : 8,
    #     16 : 8,
    #     17 : 8,
    #     18 : 8,
    #     19 : 8,
    #     20 : 8
    # }
    
    # df['TP_FAIXA_ETARIA'] = df['TP_FAIXA_ETARIA'].map(mapTP_FAIXA_ETARIA)
    
    # Q005: Quantidade de moradores da residência
    # mapQ005 = {
    #     1 : 'A',
    #     2 : 'B',
    #     3 : 'B',
    #     4 : 'C',
    #     5 : 'C',
    #     6 : 'D',
    #     7 : 'D',
    #     8 : 'E',
    #     9 : 'E',
    #     10 : 'E',
    #     11 : 'E',
    #     12 : 'E',
    #     13 : 'E',
    #     14 : 'E',
    #     15 : 'E',
    #     16 : 'E',
    #     17 : 'E',
    #     18 : 'E',
    #     19 : 'E',
    #     20 : 'E'
    # }
    
    # df['Q005'] = df['Q005'].map(mapQ005)
    
    # Q006: Renda familiar (Mudei pra ficar de acordo com o IBGE)
    mapQ006 = {
        'A' : 0,
        'B' : 0,
        'C' : 0,
        'D' : 0,
        'E' : 1,
        'F' : 1,
        'G' : 1,
        'H' : 2,
        'I' : 2,
        'J' : 2,
        'K' : 2,
        'L' : 2,
        'M' : 2,
        'N' : 3,
        'O' : 3,
        'P' : 3,
        'Q' : 4
    }
    
    df['Q006'] = df['Q006'].map(mapQ006)

    # SG_UF_PROVA: estado -> região
    # mapSG_UF_PROVA = {
    #     'AC': 'N',
    #     'AP': 'N',
    #     'AM': 'N',
    #     'PA': 'N',
    #     'RO': 'N',
    #     'RR': 'N',
    #     'TO': 'N',
    #     'AL': 'ND',
    #     'BA': 'ND',
    #     'CE': 'ND',
    #     'MA': 'ND',
    #     'PB': 'ND',
    #     'PE': 'ND',
    #     'PI': 'ND',
    #     'RN': 'ND',
    #     'SE': 'ND',
    #     'DF': 'CO',
    #     'GO': 'CO',
    #     'MT': 'CO',
    #     'MS': 'CO',
    #     'ES': 'SD',
    #     'MG': 'SD',
    #     'RJ': 'SD',
    #     'SP': 'SD',
    #     'PR': 'S',
    #     'RS': 'S',
    #     'SC': 'S'
    # }

    # df['SG_UF_PROVA'] = df['SG_UF_PROVA'].map(mapSG_UF_PROVA)

    print("Redução de Dimensionalidade concluída!")
    
    return df

def removeColunas(df, colunas):

    print("Iniciando Remoção de colunas...")

    df_reduzido = df.drop(columns=colunas)

    print("Remoção de colunas concluída!")

    return df_reduzido

def filtraTodosParametros(df):

    CO_CN_AP1 = [1221, 1222, 1223, 1224]
    CO_CH_AP1 = [1191, 1192, 1193, 1194]
    CO_LC_AP1 = [1201, 1202, 1203, 1204]
    CO_MT_AP1 = [1211, 1212, 1213, 1214]

    print("Iniciando Filtragem...")
    
    df_filtrado = df[
        # presença nos dois dias
        (df['TP_PRESENCA_CN'] == 1) &
        (df['TP_PRESENCA_CH'] == 1) &
        (df['TP_PRESENCA_LC'] == 1) &
        (df['TP_PRESENCA_MT'] == 1) &
        # primeira aplicação da prova e prova laranja e verde retirada
        (df['CO_PROVA_CN'].isin(CO_CN_AP1)) &
        (df['CO_PROVA_CH'].isin(CO_CH_AP1)) &
        (df['CO_PROVA_LC'].isin(CO_LC_AP1)) &
        (df['CO_PROVA_MT'].isin(CO_MT_AP1)) &
        # não treineiro
        (df['IN_TREINEIRO'] == 0) &
        # redação válida
        (df['TP_STATUS_REDACAO'] == 1.0) &
        # nota > 0
        (df['NU_NOTA_CN'] > 0.0) &
        (df['NU_NOTA_CH'] > 0.0) &
        (df['NU_NOTA_LC'] > 0.0) &
        (df['NU_NOTA_MT'] > 0.0) &
        (df['NU_NOTA_REDACAO'] > 0.0) &
        (df['TP_ESCOLA'] > 1)
    ]

    print("Filtragem concluída!")

    return df_filtrado

