import pandas as pd

# =========================
# 1. LEITURA
# =========================

def renomeiaBase(nomeBase):

    df = pd.read_csv(
        nomeBase+".csv",
        sep=';',
        encoding='latin1',
        dtype=str,
        low_memory=False
    )

    # =========================
    # 2. RENOMEAR COLUNAS
    # =========================

    mapa_colunas = {
        'TP_FAIXA_ETARIA': 'FAIXA_ETARIA', 
        'TP_SEXO': 'SEXO', 
        'TP_ESTADO_CIVIL': 'ESTADO_CIVIL', 
        'TP_COR_RACA': 'COR_RACA', 
        'TP_NACIONALIDADE': 'NACIONALIDADE', 
        'TP_ESCOLA': 'ESCOLA', 
        'SG_UF_PROVA': 'REG_PROVA', 
        'TP_LINGUA': 'LINGUA',
        'Q001': 'ESC_PAI',
        'Q002': 'ESC_MAE',
        'Q003': 'OCUP_PAI',
        'Q004': 'OCUP_MAE',
        'Q005': 'QT_MORAD',
        'Q006': 'RENDA',
        'Q007': 'EMPREG_DOM',
        'Q008': 'BANHEIRO',
        'Q009': 'QUARTO',
        'Q010': 'CARRO',
        'Q011': 'MOTO',
        'Q012': 'GELADEIRA',
        'Q013': 'FREEZER',
        'Q014': 'MAQ_LAV_ROUPA',
        'Q015': 'MAQ_SEC_ROUPA',
        'Q016': 'MICRO_ONDAS',
        'Q017': 'MAQ_LAV_LOUCA',
        'Q018': 'ASP_PO',
        'Q019': 'TV_CORES',
        'Q020': 'AP_DVD',
        'Q021': 'TV_ASSIN',
        'Q022': 'CELULAR',
        'Q023': 'TEL_FIXO',
        'Q024': 'COMPUTADOR',
        'Q025': 'INTERNET'
    }

    df.rename(columns=mapa_colunas, inplace=True)

    # =========================
    # 3. RENOMEAR ATRIBUTOS
    # =========================

    df['ESC_PAI'] = df['ESC_PAI'].replace({
        'A': 'NAO_E',
        'B': 'NAO_COMP_4_EF', 
        'C': 'NAO_COMP_8_EF', 
        'D': 'NAO_COMP_EM', 
        'E': 'NAO_COMP_FACUL', 
        'F': 'NAO_COMP_POS', 
        'G': 'COMP_POS', 
        'H': 'NS', 
    })

    df['ESC_MAE'] = df['ESC_MAE'].replace({
        'A': 'NAO_E',
        'B': 'NAO_COMP_4_EF', 
        'C': 'NAO_COMP_8_EF', 
        'D': 'NAO_COMP_EM', 
        'E': 'NAO_COMP_FACUL', 
        'F': 'NAO_COMP_POS', 
        'G': 'COMP_POS', 
        'H': 'NS', 
    })

    df['OCUP_PAI'] = df['OCUP_PAI'].replace({
        'A': 'G1',
        'B': 'G2', 
        'C': 'G3', 
        'D': 'G4', 
        'E': 'G5'
    })

    df['OCUP_MAE'] = df['OCUP_MAE'].replace({
        'A': 'G1',
        'B': 'G2', 
        'C': 'G3', 
        'D': 'G4', 
        'E': 'G5'
    })

    df['FAIXA_ETARIA'] = df['FAIXA_ETARIA'].replace({
        '1': 'MENOR_17',
        '2': '17',
        '3': '18',
        '4': '19',
        '5': '20',
        '6': '21_23',
        '7': '24_30',
        '8': 'MAIOR_31',
    })

    df['ESTADO_CIVIL'] = df['ESTADO_CIVIL'].replace({
        '0': 'NI',
        '1': 'Solteiro',
        '2': 'Casado',
        '3': 'Divorciado',
        '4': 'Viuvo'
    })

    df['NACIONALIDADE'] = df['NACIONALIDADE'].replace({
        '0': 'NI',
        '1': 'Brasileiro',
        '2': 'BR_Naturalizado',
        '3': 'Estrangeiro',
        '4': 'BR_Nato'
    })

    df['COR_RACA'] = df['COR_RACA'].replace({
        '0': 'ND',
        '1': 'Branca',
        '2': 'Preta',
        '3': 'Parda',
        '4': 'Amarela',
        '5': 'Indigena',
        '6': 'ND'
    })

    df['ESCOLA'] = df['ESCOLA'].replace({
        '2': 'Publica',
        '3': 'Privada'
    })

    df['LINGUA'] = df['LINGUA'].replace({
        '0': 'Ingles',
        '1': 'Espanhol'
    })

    df['QT_MORAD'] = df['QT_MORAD'].replace({
        'A': '1',
        'B': '2_3', 
        'C': '4_5', 
        'D': '6_7', 
        'E': '8_OU_MAIS', 
    })

    df['RENDA'] = df['RENDA'].replace({
        '0': '0_1_SM',
        '1': '1_3_SM',
        '2': '3_5_SM',
        '3': '5_15_SM',
        '4': '15_OU_MAIS_SM'
    })

    df['EMPREG_DOM'] = df['EMPREG_DOM'].replace({
        'A': 'NAO',
        'B': 'SIM_1_2',
        'C': 'SIM_3_4',
        'D': 'SIM_5_OU_MAIS'
    })

    df['BANHEIRO'] = df['BANHEIRO'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['QUARTO'] = df['QUARTO'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['CARRO'] = df['CARRO'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['MOTO'] = df['MOTO'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['GELADEIRA'] = df['GELADEIRA'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['FREEZER'] = df['FREEZER'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['MAQ_LAV_ROUPA'] = df['MAQ_LAV_ROUPA'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['MAQ_SEC_ROUPA'] = df['MAQ_SEC_ROUPA'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['MICRO_ONDAS'] = df['MICRO_ONDAS'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['MAQ_LAV_LOUCA'] = df['MAQ_LAV_LOUCA'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['ASP_PO'] = df['ASP_PO'].replace({
        'A': 'NAO',
        'B': 'SIM'
    })

    df['TV_CORES'] = df['TV_CORES'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['AP_DVD'] = df['AP_DVD'].replace({
        'A': 'NAO',
        'B': 'SIM'
    })

    df['TV_ASSIN'] = df['TV_ASSIN'].replace({
        'A': 'NAO',
        'B': 'SIM'
    })

    df['CELULAR'] = df['CELULAR'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['TEL_FIXO'] = df['TEL_FIXO'].replace({
        'A': 'NAO',
        'B': 'SIM'
    })

    df['COMPUTADOR'] = df['COMPUTADOR'].replace({
        'A': '0',
        'B': '1',
        'C': '2',
        'D': '3',
        'E': '4_OU_MAIS'
    })

    df['INTERNET'] = df['INTERNET'].replace({
        'A': 'NAO',
        'B': 'SIM'
    })

    # =========================
    # 4. SALVAR NOVO CSV
    # =========================

    df.to_csv(
        nomeBase+"_RENOMEADA.csv",
        sep=';',
        index=False,
        encoding='utf-8'
    )

    print("Arquivo salvo com sucesso!")