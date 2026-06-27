import os
import pandas as pd
import numpy as np

# Total de registros sem filtro: 3.933.955
# Total de registros filtrados: 2.074.591 // 999.280

    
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


def reduzDimencionalidadeChunk(df):
    primeiro_chunk = True
    total_registros = 0

    df_name = nome_base + '_RD.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    for i, chunk in enumerate(df, start=1):
        print(f"Processando chunk {i} com {len(chunk)} linhas")

        # TP_FAIXA_ETARIA
        mapTP_FAIXA_ETARIA = {
            1 : 1,
            2 : 2,
            3 : 3,
            4 : 4,
            5 : 5,
            6 : 6,
            7 : 6,
            8 : 6,
            9 : 7,
            10 : 7,
            11 : 7,
            12 : 8,
            13 : 8,
            14 : 8,
            15 : 8,
            16 : 8,
            17 : 8,
            18 : 8,
            19 : 8,
            20 : 8
        }
        
        chunk['TP_FAIXA_ETARIA'] = chunk['TP_FAIXA_ETARIA'].map(mapTP_FAIXA_ETARIA)
        
        # Q005: Quantidade de moradores da residência
        mapQ005 = {
            1 : 'A',
            2 : 'B',
            3 : 'B',
            4 : 'C',
            5 : 'C',
            6 : 'D',
            7 : 'D',
            8 : 'E',
            9 : 'E',
            10 : 'E',
            11 : 'E',
            12 : 'E',
            13 : 'E',
            14 : 'E',
            15 : 'E',
            16 : 'E',
            17 : 'E',
            18 : 'E',
            19 : 'E',
            20 : 'E'
        }
        
        chunk['Q005'] = chunk['Q005'].map(mapQ005)
        
        # Q006: Renda familiar (Mudei pra ficar de acordo com o IBGE)
        mapQ006 = {
            'A' : 0,
            'B' : 0,
            'C' : 1,
            'D' : 1,
            'E' : 1,
            'F' : 1,
            'G' : 2,
            'H' : 2,
            'I' : 3,
            'J' : 3,
            'K' : 3,
            'L' : 3,
            'M' : 3,
            'N' : 3,
            'O' : 3,
            'P' : 4,
            'Q' : 4
        }
        
        chunk['Q006'] = chunk['Q006'].map(mapQ006)

        # SG_UF_PROVA: estado -> região
        mapSG_UF_PROVA = {
            'AC': 'N',
            'AP': 'N',
            'AM': 'N',
            'PA': 'N',
            'RO': 'N',
            'RR': 'N',
            'TO': 'N',
            'AL': 'ND',
            'BA': 'ND',
            'CE': 'ND',
            'MA': 'ND',
            'PB': 'ND',
            'PE': 'ND',
            'PI': 'ND',
            'RN': 'ND',
            'SE': 'ND',
            'DF': 'CO',
            'GO': 'CO',
            'MT': 'CO',
            'MS': 'CO',
            'ES': 'SD',
            'MG': 'SD',
            'RJ': 'SD',
            'SP': 'SD',
            'PR': 'S',
            'RS': 'S',
            'SC': 'S'
        }

        mapSG_UF_PROVA2 = {
            'N' : 0,
            'ND' : 1, 
            'CO' : 2,
            'SD' : 3,
            'S' : 4
        }

        chunk['SG_UF_PROVA'] = chunk['SG_UF_PROVA'].map(mapSG_UF_PROVA)
        
        # mapTP_SEXO = {
        #     'M' : 0,
        #     'F' : 1
        # }
        
        # chunk['TP_SEXO'] = chunk['TP_SEXO'].map(mapTP_SEXO)

        # def letras_para_numeros(valor):
        #     if pd.isna(valor):
        #         return valor
        #     if isinstance(valor, str) and len(valor) == 1 and valor.isalpha():
        #         return ord(valor.upper()) - ord('A')
        #     return valor
                
        # for col in chunk.columns:
        #     if col.startswith('Q') or col in ['TP_FAIXA_ETARIA']:
        #         chunk[col] = chunk[col].apply(letras_para_numeros)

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

    print("Total de registros transformados:", total_registros)

def reduzDimencionalidade(df):

    print("Iniciando Redução de dimensionalidade...")
    
    df = df.copy()
    
    # TP_FAIXA_ETARIA
    mapTP_FAIXA_ETARIA = {
        1 : 1,
        2 : 2,
        3 : 3,
        4 : 4,
        5 : 5,
        6 : 6,
        7 : 6,
        8 : 6,
        9 : 7,
        10 : 7,
        11 : 7,
        12 : 8,
        13 : 8,
        14 : 8,
        15 : 8,
        16 : 8,
        17 : 8,
        18 : 8,
        19 : 8,
        20 : 8
    }
    
    df['TP_FAIXA_ETARIA'] = df['TP_FAIXA_ETARIA'].map(mapTP_FAIXA_ETARIA)
    
    # Q005: Quantidade de moradores da residência
    mapQ005 = {
        1 : 'A',
        2 : 'B',
        3 : 'B',
        4 : 'C',
        5 : 'C',
        6 : 'D',
        7 : 'D',
        8 : 'E',
        9 : 'E',
        10 : 'E',
        11 : 'E',
        12 : 'E',
        13 : 'E',
        14 : 'E',
        15 : 'E',
        16 : 'E',
        17 : 'E',
        18 : 'E',
        19 : 'E',
        20 : 'E'
    }
    
    df['Q005'] = df['Q005'].map(mapQ005)
    
    # Q006: Renda familiar (Mudei pra ficar de acordo com o IBGE)
    mapQ006 = {
        'A' : 0,
        'B' : 0,
        'C' : 1,
        'D' : 1,
        'E' : 1,
        'F' : 1,
        'G' : 2,
        'H' : 2,
        'I' : 3,
        'J' : 3,
        'K' : 3,
        'L' : 3,
        'M' : 3,
        'N' : 3,
        'O' : 3,
        'P' : 4,
        'Q' : 4
    }
    
    df['Q006'] = df['Q006'].map(mapQ006)

    # SG_UF_PROVA: estado -> região
    mapSG_UF_PROVA = {
        'AC': 'N',
        'AP': 'N',
        'AM': 'N',
        'PA': 'N',
        'RO': 'N',
        'RR': 'N',
        'TO': 'N',
        'AL': 'ND',
        'BA': 'ND',
        'CE': 'ND',
        'MA': 'ND',
        'PB': 'ND',
        'PE': 'ND',
        'PI': 'ND',
        'RN': 'ND',
        'SE': 'ND',
        'DF': 'CO',
        'GO': 'CO',
        'MT': 'CO',
        'MS': 'CO',
        'ES': 'SD',
        'MG': 'SD',
        'RJ': 'SD',
        'SP': 'SD',
        'PR': 'S',
        'RS': 'S',
        'SC': 'S'
    }

    df['SG_UF_PROVA'] = df['SG_UF_PROVA'].map(mapSG_UF_PROVA)

    print("Redução de Dimensionalidade concluída!")
    
    return df


def removeColunasChunk(df, colunas):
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

def removeColunas(df, colunas):

    print("Iniciando Remoção de colunas...")

    df_reduzido = df.drop(columns=colunas)

    print("Remoção de colunas concluída!")

    return df_reduzido


col = ['CO_MUNICIPIO_PROVA', 'NO_MUNICIPIO_PROVA', 'CO_UF_PROVA', 
    #    'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'NU_NOTA_REDACAO', 
       'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3', 'NU_NOTA_COMP4', 'NU_NOTA_COMP5', 
       'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT', 
    #    'RESULT_CN_CAT','RESULT_CH_CAT','RESULT_LC_CAT','RESULT_MT_CAT',
       'RESULT_LC_Q1', 'RESULT_LC_Q2', 'RESULT_LC_Q3', 'RESULT_LC_Q4', 'RESULT_LC_Q5', 'RESULT_LC_Q6', 'RESULT_LC_Q7', 'RESULT_LC_Q8', 
       'RESULT_LC_Q9', 'RESULT_LC_Q10', 'RESULT_LC_Q11', 'RESULT_LC_Q12', 'RESULT_LC_Q13', 'RESULT_LC_Q14', 'RESULT_LC_Q15', 
       'RESULT_LC_Q16', 'RESULT_LC_Q17', 'RESULT_LC_Q18', 'RESULT_LC_Q19', 'RESULT_LC_Q20', 'RESULT_LC_Q21', 'RESULT_LC_Q22', 
       'RESULT_LC_Q23', 'RESULT_LC_Q24', 'RESULT_LC_Q25', 'RESULT_LC_Q26', 'RESULT_LC_Q27', 'RESULT_LC_Q28', 'RESULT_LC_Q29', 
       'RESULT_LC_Q30', 'RESULT_LC_Q31', 'RESULT_LC_Q32', 'RESULT_LC_Q33', 'RESULT_LC_Q34', 'RESULT_LC_Q35', 'RESULT_LC_Q36', 
       'RESULT_LC_Q37', 'RESULT_LC_Q38', 'RESULT_LC_Q39', 'RESULT_LC_Q40', 'RESULT_LC_Q41', 'RESULT_LC_Q42', 'RESULT_LC_Q43', 
       'RESULT_LC_Q44', 'RESULT_LC_Q45', 'RESULT_CH_Q46', 'RESULT_CH_Q47', 'RESULT_CH_Q48', 'RESULT_CH_Q49', 
       'RESULT_CH_Q50', 'RESULT_CH_Q51', 'RESULT_CH_Q52', 'RESULT_CH_Q53', 'RESULT_CH_Q54', 'RESULT_CH_Q55', 'RESULT_CH_Q56', 
       'RESULT_CH_Q57', 'RESULT_CH_Q58', 'RESULT_CH_Q59', 'RESULT_CH_Q60', 'RESULT_CH_Q61', 'RESULT_CH_Q62', 'RESULT_CH_Q63', 
       'RESULT_CH_Q64', 'RESULT_CH_Q65', 'RESULT_CH_Q66', 'RESULT_CH_Q67', 'RESULT_CH_Q68', 'RESULT_CH_Q69', 'RESULT_CH_Q70', 
       'RESULT_CH_Q71', 'RESULT_CH_Q72', 'RESULT_CH_Q73', 'RESULT_CH_Q74', 'RESULT_CH_Q75', 'RESULT_CH_Q76', 'RESULT_CH_Q77', 
       'RESULT_CH_Q78', 'RESULT_CH_Q79', 'RESULT_CH_Q80', 'RESULT_CH_Q81', 'RESULT_CH_Q82', 'RESULT_CH_Q83', 'RESULT_CH_Q84', 
       'RESULT_CH_Q85', 'RESULT_CH_Q86', 'RESULT_CH_Q87', 'RESULT_CH_Q88', 'RESULT_CH_Q89', 'RESULT_CH_Q90', 'RESULT_CN_Q91', 
       'RESULT_CN_Q92', 'RESULT_CN_Q93', 'RESULT_CN_Q94', 'RESULT_CN_Q95', 'RESULT_CN_Q96', 'RESULT_CN_Q97', 'RESULT_CN_Q98', 
       'RESULT_CN_Q99', 'RESULT_CN_Q100', 'RESULT_CN_Q101', 'RESULT_CN_Q102', 'RESULT_CN_Q103', 'RESULT_CN_Q104', 'RESULT_CN_Q105', 
       'RESULT_CN_Q106', 'RESULT_CN_Q107', 'RESULT_CN_Q108', 'RESULT_CN_Q109', 'RESULT_CN_Q110', 'RESULT_CN_Q111', 'RESULT_CN_Q112', 
       'RESULT_CN_Q113', 'RESULT_CN_Q114', 'RESULT_CN_Q115', 'RESULT_CN_Q116', 'RESULT_CN_Q117', 'RESULT_CN_Q118', 'RESULT_CN_Q119', 
       'RESULT_CN_Q120', 'RESULT_CN_Q121', 'RESULT_CN_Q122', 'RESULT_CN_Q123', 'RESULT_CN_Q124', 'RESULT_CN_Q125', 'RESULT_CN_Q126', ''
       'RESULT_CN_Q127', 'RESULT_CN_Q128', 'RESULT_CN_Q129', 'RESULT_CN_Q130', 'RESULT_CN_Q131', 'RESULT_CN_Q132', 'RESULT_CN_Q133', 
       'RESULT_CN_Q134', 'RESULT_CN_Q135', 'RESULT_MT_Q136', 'RESULT_MT_Q137', 'RESULT_MT_Q138', 'RESULT_MT_Q139', 
       'RESULT_MT_Q140', 'RESULT_MT_Q141', 'RESULT_MT_Q142', 'RESULT_MT_Q143', 'RESULT_MT_Q144', 'RESULT_MT_Q145', 'RESULT_MT_Q146', 
       'RESULT_MT_Q147', 'RESULT_MT_Q148', 'RESULT_MT_Q149', 'RESULT_MT_Q150', 'RESULT_MT_Q151', 'RESULT_MT_Q152', 'RESULT_MT_Q153', 
       'RESULT_MT_Q154', 'RESULT_MT_Q155', 'RESULT_MT_Q156', 'RESULT_MT_Q157', 'RESULT_MT_Q158', 'RESULT_MT_Q159', 'RESULT_MT_Q160', 
       'RESULT_MT_Q161', 'RESULT_MT_Q162', 'RESULT_MT_Q163', 'RESULT_MT_Q164', 'RESULT_MT_Q165', 'RESULT_MT_Q166', 'RESULT_MT_Q167', 
       'RESULT_MT_Q168', 'RESULT_MT_Q169', 'RESULT_MT_Q170', 'RESULT_MT_Q171', 'RESULT_MT_Q172', 'RESULT_MT_Q173', 'RESULT_MT_Q174', 
       'RESULT_MT_Q175', 'RESULT_MT_Q176', 'RESULT_MT_Q177', 'RESULT_MT_Q178', 'RESULT_MT_Q179', 'RESULT_MT_Q180'

]

colMat = [
        'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT', 
        # 'RESULT_CN_CAT','RESULT_CH_CAT','RESULT_LC_CAT','RESULT_MT_CAT',
        'RESULT_LC_Q1', 'RESULT_LC_Q2', 'RESULT_LC_Q3', 'RESULT_LC_Q4', 'RESULT_LC_Q5', 'RESULT_LC_Q6', 'RESULT_LC_Q7', 'RESULT_LC_Q8', 
        'RESULT_LC_Q9', 'RESULT_LC_Q10', 'RESULT_LC_Q11', 'RESULT_LC_Q12', 'RESULT_LC_Q13', 'RESULT_LC_Q14', 'RESULT_LC_Q15', 
        'RESULT_LC_Q16', 'RESULT_LC_Q17', 'RESULT_LC_Q18', 'RESULT_LC_Q19', 'RESULT_LC_Q20', 'RESULT_LC_Q21', 'RESULT_LC_Q22', 
        'RESULT_LC_Q23', 'RESULT_LC_Q24', 'RESULT_LC_Q25', 'RESULT_LC_Q26', 'RESULT_LC_Q27', 'RESULT_LC_Q28', 'RESULT_LC_Q29', 
        'RESULT_LC_Q30', 'RESULT_LC_Q31', 'RESULT_LC_Q32', 'RESULT_LC_Q33', 'RESULT_LC_Q34', 'RESULT_LC_Q35', 'RESULT_LC_Q36', 
        'RESULT_LC_Q37', 'RESULT_LC_Q38', 'RESULT_LC_Q39', 'RESULT_LC_Q40', 'RESULT_LC_Q41', 'RESULT_LC_Q42', 'RESULT_LC_Q43', 
        'RESULT_LC_Q44', 'RESULT_LC_Q45', 'RESULT_CH_Q46', 'RESULT_CH_Q47', 'RESULT_CH_Q48', 'RESULT_CH_Q49', 
        'RESULT_CH_Q50', 'RESULT_CH_Q51', 'RESULT_CH_Q52', 'RESULT_CH_Q53', 'RESULT_CH_Q54', 'RESULT_CH_Q55', 'RESULT_CH_Q56', 
        'RESULT_CH_Q57', 'RESULT_CH_Q58', 'RESULT_CH_Q59', 'RESULT_CH_Q60', 'RESULT_CH_Q61', 'RESULT_CH_Q62', 'RESULT_CH_Q63', 
        'RESULT_CH_Q64', 'RESULT_CH_Q65', 'RESULT_CH_Q66', 'RESULT_CH_Q67', 'RESULT_CH_Q68', 'RESULT_CH_Q69', 'RESULT_CH_Q70', 
        'RESULT_CH_Q71', 'RESULT_CH_Q72', 'RESULT_CH_Q73', 'RESULT_CH_Q74', 'RESULT_CH_Q75', 'RESULT_CH_Q76', 'RESULT_CH_Q77', 
        'RESULT_CH_Q78', 'RESULT_CH_Q79', 'RESULT_CH_Q80', 'RESULT_CH_Q81', 'RESULT_CH_Q82', 'RESULT_CH_Q83', 'RESULT_CH_Q84', 
        'RESULT_CH_Q85', 'RESULT_CH_Q86', 'RESULT_CH_Q87', 'RESULT_CH_Q88', 'RESULT_CH_Q89', 'RESULT_CH_Q90', 'RESULT_CN_Q91', 
        'RESULT_CN_Q92', 'RESULT_CN_Q93', 'RESULT_CN_Q94', 'RESULT_CN_Q95', 'RESULT_CN_Q96', 'RESULT_CN_Q97', 'RESULT_CN_Q98', 
        'RESULT_CN_Q99', 'RESULT_CN_Q100', 'RESULT_CN_Q101', 'RESULT_CN_Q102', 'RESULT_CN_Q103', 'RESULT_CN_Q104', 'RESULT_CN_Q105', 
        'RESULT_CN_Q106', 'RESULT_CN_Q107', 'RESULT_CN_Q108', 'RESULT_CN_Q109', 'RESULT_CN_Q110', 'RESULT_CN_Q111', 'RESULT_CN_Q112', 
        'RESULT_CN_Q113', 'RESULT_CN_Q114', 'RESULT_CN_Q115', 'RESULT_CN_Q116', 'RESULT_CN_Q117', 'RESULT_CN_Q118', 'RESULT_CN_Q119', 
        'RESULT_CN_Q120', 'RESULT_CN_Q121', 'RESULT_CN_Q122', 'RESULT_CN_Q123', 'RESULT_CN_Q124', 'RESULT_CN_Q125', 'RESULT_CN_Q126',
        'RESULT_CN_Q127', 'RESULT_CN_Q128', 'RESULT_CN_Q129', 'RESULT_CN_Q130', 'RESULT_CN_Q131', 'RESULT_CN_Q132', 'RESULT_CN_Q133', 
        'RESULT_CN_Q134', 'RESULT_CN_Q135'
]

# 'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU',
    #    'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA', 'Q001','Q002','Q003','Q004','Q005','Q006','Q007','Q008','Q009','Q010','Q011',
    #    'Q012','Q013','Q014','Q015','Q016','Q017','Q018','Q019','Q020','Q021','Q022','Q023','Q024','Q025', 'RESULT_CN_CAT', 'RESULT_CH_CAT', 'RESULT_LC_CAT', 'RESULT_MT_CAT',
#    'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT'

colApenasMat = [
    'RESULT_MT_Q136', 'RESULT_MT_Q137', 'RESULT_MT_Q138',
       'RESULT_MT_Q139', 'RESULT_MT_Q140', 'RESULT_MT_Q141', 'RESULT_MT_Q142',
       'RESULT_MT_Q143', 'RESULT_MT_Q144', 'RESULT_MT_Q145', 'RESULT_MT_Q146',
       'RESULT_MT_Q147', 'RESULT_MT_Q148', 'RESULT_MT_Q149', 'RESULT_MT_Q150',
       'RESULT_MT_Q151', 'RESULT_MT_Q152', 'RESULT_MT_Q153', 'RESULT_MT_Q154',
       'RESULT_MT_Q155', 'RESULT_MT_Q156', 'RESULT_MT_Q157', 'RESULT_MT_Q158',
       'RESULT_MT_Q159', 'RESULT_MT_Q160', 'RESULT_MT_Q161', 'RESULT_MT_Q162',
       'RESULT_MT_Q163', 'RESULT_MT_Q164', 'RESULT_MT_Q165', 'RESULT_MT_Q166',
       'RESULT_MT_Q167', 'RESULT_MT_Q168', 'RESULT_MT_Q169', 'RESULT_MT_Q170',
       'RESULT_MT_Q171', 'RESULT_MT_Q172', 'RESULT_MT_Q173', 'RESULT_MT_Q174',
       'RESULT_MT_Q175', 'RESULT_MT_Q176', 'RESULT_MT_Q177', 'RESULT_MT_Q178',
       'RESULT_MT_Q179', 'RESULT_MT_Q180', 'TP_ST_CONCLUSAO', 'TP_NACIONALIDADE'
]

colNotas = ['NU_NOTA_MT', 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_REDACAO']
colNotasCAT = ['NU_NOTA_MT_CAT', 'NU_NOTA_CN_CAT', 'NU_NOTA_CH_CAT', 'NU_NOTA_LC_CAT', 'NU_NOTA_REDACAO_CAT']

c = ['Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025']

c2 = ['TP_NACIONALIDADE', 'TP_ESTADO_CIVIL', 'Q007', 'Q008', 'Q012', 'Q015', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q023']

colMicro = ['TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU', 
            'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA', 'Q001', 
            'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 
            'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025', 'RESULT_LC', 'RESULT_CN', 'RESULT_CH', 'RESULT_MT']
# ==============================================================================================================
# ==============================================================================================================
# FILTRO


def filtraTodosParametrosChunk(df):
    primeiro_chunk = True
    total_filtrado = 0

    CO_CN_AP1 = [1221, 1222, 1223, 1224]
    CO_CH_AP1 = [1191, 1192, 1193, 1194]
    CO_LC_AP1 = [1201, 1202, 1203, 1204]
    CO_MT_AP1 = [1211, 1212, 1213, 1214]

    df_name = nome_base+'_F.csv'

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
            (chunk['TP_STATUS_REDACAO'] == 1.0) &
            # nota > 0
            (chunk['NU_NOTA_CN'] > 0.0) &
            (chunk['NU_NOTA_CH'] > 0.0) &
            (chunk['NU_NOTA_LC'] > 0.0) &
            (chunk['NU_NOTA_MT'] > 0.0) &
            (chunk['NU_NOTA_REDACAO'] > 0.0) &
            (chunk['TP_ESCOLA'] > 1)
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


# ==============================================================================================================
# ==============================================================================================================
# MAPEAMENTO/REORDENAÇÃO DAS CORES DAS PROVAS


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


def mapeiaRespostasGabaritoChunk(df):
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

    df_name = nome_base+'_MAP.csv'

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

def mapeiaRespostasGabarito(df):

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


    print("Iniciando Mapeamento...")

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_LC', 'TX_GABARITO_LC', 'CO_PROVA_LC', 1
    )

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_CH', 'TX_GABARITO_CH', 'CO_PROVA_CH', 46
    )

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_CN', 'TX_GABARITO_CN', 'CO_PROVA_CN', 91
    )

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_MT', 'TX_GABARITO_MT', 'CO_PROVA_MT', 136
    )

    print("Mapeamento concluído!")
    print("Total Mapeado:", len(df))

    return df

# ==============================================================================================================
# ==============================================================================================================
# CALCULA ACERTO/ERROS E SOMA TUDO NO FINAL PARA CADA ÁREA


def resultadoDeACertosPorAreaChunk(df):

    primeiro_chunk = True
    total_processado = 0

    df_name = nome_base+'_A.csv'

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
                novas_colunas[f"P_Q{inicio+j}_{area}"] = acertos[:, j]

            # novas_colunas[f"RESULT_{area}"] = acertos.sum(axis=1)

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

def resultadoDeACertosPorArea(df):

    print('Iniciando Calculo de acerto por questão...')

    areas = ['LC', 'CH', 'CN', 'MT']
    novas_colunas = {}

    for area in areas:

        resp_col = f'TX_RESPOSTAS_{area}'
        gab_col = f'TX_GABARITO_{area}'

        respostas = df[resp_col].astype(str).str.strip()
        gabaritos = df[gab_col].astype(str).str.strip()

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
            novas_colunas[f"P_Q{inicio+j}_{area}"] = acertos[:, j]

    novas_colunas = pd.DataFrame(novas_colunas, index=df.index)
    df = pd.concat([df, novas_colunas], axis=1)

    print('Calculo de acerto por questão concluído!')

    return df


# ==============================================================================================================
# ==============================================================================================================
# CATEGORIZA NOTAS DAS PROVAS E DA REDAÇÃO

# 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3', 'NU_NOTA_COMP4', 'NU_NOTA_COMP5', 'NU_NOTA_REDACAO'
# 'RESULT_CN', 'RESULT_CH', 'RESULT_LC', 'RESULT_MT',

def categorizaNota1(df, notas):

    categorias, limites = pd.qcut(
        (
            df[notas]
            .mean(axis=1)
            .clip(0, 1000)
            .round(1)
        ),
        # q=3,
        # labels=["C", "B", "A"],
        q=2,
        labels=["BAIXO", "ALTO"],
        duplicates="drop",
        retbins=True
    )

    print("Limites dos quantis:")
    print(limites)

    df["DESEMPENHO"] = categorias

    df = df.drop(columns=notas)

    return df


def categorizaNota2(df):
    df_name = nome_base + '_CAT.csv'

    if os.path.exists(df_name):
        os.remove(df_name)

    colunas_notas = [
        'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'NU_NOTA_REDACAO'
    ]

    categorias, limites = pd.qcut(
        (
            df[colunas_notas]
            .mean(axis=1)
            .clip(0, 1000)
            .round(1)
        ),
        q=3,
        labels=["C", "B", "A"],
        duplicates="drop",
        retbins=True
    )

    print("Limites dos quantis:")
    print(limites)

    df["MEDIA_GERAL_CAT"] = categorias

    df = df.drop(columns=colunas_notas)

    df.to_csv(
        df_name,
        index=False,
        sep=';',
        encoding='latin1'
    )


# ==============================================================================================================

# Colunas para serem retiradas para a anláse

colunasApenasQuestoes = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_COR_RACA', 'TP_ESCOLA', 'SG_UF_PROVA', 'NU_NOTA_CN', 
    'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'TP_LINGUA', 'NU_NOTA_REDACAO', 'Q001', 'Q002', 
    'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 
    'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025']

# Colunas para serem retiradas no processo
colunasIrrelevantes = [
    # Colunas com a maioria dos dados vazia retiradas
    'TP_ENSINO', 'CO_MUNICIPIO_ESC', 'NO_MUNICIPIO_ESC', 'CO_UF_ESC', 'SG_UF_ESC', 'TP_DEPENDENCIA_ADM_ESC',
    'TP_LOCALIZACAO_ESC', 'TP_SIT_FUNC_ESC',
    # Coluna de presença nas provas filtrada e retirada
    'TP_PRESENCA_CN', 'TP_PRESENCA_CH', 'TP_PRESENCA_LC', 'TP_PRESENCA_MT',
    # Coluna status redação filtrada e retirada
    'TP_STATUS_REDACAO',
    # Colunas de notas nas competências da redação
    'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3', 'NU_NOTA_COMP4', 'NU_NOTA_COMP5',
    # Treineiro filtrado e retirado
    'IN_TREINEIRO',
    # Outras colunas irrelevantes para a mineração
    'NU_INSCRICAO', 'NU_ANO', 'CO_MUNICIPIO_PROVA', 'NO_MUNICIPIO_PROVA', 'CO_UF_PROVA',
]

colunasMapeamento = [
    # Coluna de respostas, gabarito e código de prova retiradas apos mapeamento e descoberta de acertos/erros
    'TX_RESPOSTAS_CN', 'TX_RESPOSTAS_CH', 'TX_RESPOSTAS_LC', 'TX_RESPOSTAS_MT',
    'TX_GABARITO_CN', 'TX_GABARITO_CH', 'TX_GABARITO_LC', 'TX_GABARITO_MT',
    'CO_PROVA_CN', 'CO_PROVA_CH', 'CO_PROVA_LC', 'CO_PROVA_MT',
]

# ==============================================================================================================
# Abertura da base
nome_base = 'base_clusterizada_RENOMEADA'

df = pd.read_csv(
    nome_base+'.csv',
    encoding='latin1',
    sep=';',
    # chunksize=600000
)

# print(df.columns.to_list())
# ==============================================================================================================
# ETAPAS DA PREPARAÇÃO DA BASE PARA CLUSTERIZAÇÃO E MINERAÇÃO DE REGRAS DE ASSOCIAÇÃO
# OBS: A CADA ETAPA, ALTERE O NOME DA BASE CARREGADA DE ACORDO COM A NOVA BASE SALVA
# ==============================================================================================================
# 1 - Filtrar a base retirando registros e atributos que não serão úteis

# 1.1 - Retirar registros irrelevantes
# filtraTodosParametrosChunk(df)

# 1.2 - Retirar atributos irrelevantes
# removeColunasChunk(df, colunasIrrelevantes)

# 2 - Reduzir a dimensionalidade de algumas questões
# reduzDimencionalidadeChunk(df)

# 3 - Mapear as provas para a prova azul
# mapeiaRespostasGabaritoChunk(df)

# 4.1 - Derivar acerto por questao e área
# resultadoDeACertosPorAreaChunk(df)

# 4.2 - Remove as colunas usadas no mapeamento
# removeColunasChunk(df, colunasMapeamento)

# ==============================================================================================================

# 5 - Categoriza notas para usar no fp-growth e remove as notas das 5 areas (usar sem chunk)
# categorizaNota2(df)

# opcional -> renomear valores de atributos para mostrar nos graficos da clusterização

# renomeiaValoresAtributos(df)

colEntropia = [
    # 'Q017', 'Q012', 'Q015', 'Q007', 'Q025', 'Q011', 'Q014', 'Q016', 'Q023'
    'MaqLavLouca', 'Geladeira', 'MaqSecRoupa', 'EmpDom', 'Internet', 'Moto', 'MaqLavRoupa', 'MicroOndas', 'TelFixo'
]

colEntropiaCramerC0 = [
    # entropia < 0.5
    'Q017', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL', 'Q012', 'Q007', 'Q015', 'Q025', 'Q011', 'Q014', 'Q023', 'Q016', 'TP_FAIXA_ETARIA',
]

colFreq = [
    'Q007', 'Q012', 'Q017', 'Q023', 'Q025', 'TP_ESTADO_CIVIL', 'TP_NACIONALIDADE'
    # 'Q017', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL', 'Q012', 'Q007', 'Q025', 'Q023', 'Q020', 'Q015', 'TP_ESCOLA', 'MEDIA_GERAL_CAT', 'Q021', 'Q011', 'Q018'

]

colInteressante = [
    'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025', 'TP_NACIONALIDADE', 'TP_ESTADO_CIVIL',
]

# removeColunasChunk(df, colFreq)

# reonomeiaColunas(df)

categorizaNota2(df)