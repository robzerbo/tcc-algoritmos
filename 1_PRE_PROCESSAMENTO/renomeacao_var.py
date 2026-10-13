"""
Remapeamento das variáveis do ENEM 2023 usadas no FP-Growth.

Renomeia as colunas e traduz os códigos das respostas para rótulos curtos,
sem acento e sem espaço, de modo que um item de regra fique legível sem
consultar o dicionário. Ex.: 'Q006=0' -> 'Renda=0-2SM'.

Convenções:
- SM = salário mínimo. Renda (Q006) já recodificada em 5 faixas (0-4).
- Escolaridade dos pais: Inc = incompleto, Comp = completo.
- Ocupação dos pais: G1..G5 = grupos ordenados do questionário.
- Itens de posse (Q008-Q024): quantidade no domicílio ('0', '1', ..., '4+').
"""

import pandas as pd

# --------------------------------------------------------------------------
# Arquivos
# --------------------------------------------------------------------------
CAMINHO_ENTRADA = 'M_FTM_C.csv'
CAMINHO_SAIDA = 'M_FTM_C_R.csv'
SEP = ','
ENCODING = 'latin-1'

# --------------------------------------------------------------------------
# Nomes das colunas
# --------------------------------------------------------------------------
NOMES_COLUNAS = {
    'TP_FAIXA_ETARIA':  'Idade',
    'TP_SEXO':          'Sexo',
    'TP_ESTADO_CIVIL':  'EstCivil',
    'TP_COR_RACA':      'CorRaca',
    'TP_NACIONALIDADE': 'Nacio',
    'TP_ESCOLA':        'Escola',
    'SG_UF_PROVA':      'UF',
    'TP_LINGUA':        'LingEstr',
    'Q001': 'EscPai',
    'Q002': 'EscMae',
    'Q003': 'OcupPai',
    'Q004': 'OcupMae',
    'Q005': 'QtMorCasa',
    'Q006': 'Renda',
    'Q007': 'EmpregDomest',
    'Q008': 'Banheiros',
    'Q009': 'Quartos',
    'Q010': 'Carros',
    'Q011': 'Motos',
    'Q012': 'Geladeiras',
    'Q013': 'Freezers',
    'Q014': 'MaqLavarRoupa',
    'Q015': 'MaqSecarRoupa',
    'Q016': 'Microondas',
    'Q017': 'LavaLouca',
    'Q018': 'Aspirador',
    'Q019': 'TVs',
    'Q020': 'DVD',
    'Q021': 'TVAssin',
    'Q022': 'Celulares',
    'Q023': 'TelFixo',
    'Q024': 'Computadores',
    'Q025': 'Internet',
}

# --------------------------------------------------------------------------
# Respostas (chaves = códigos originais do dicionário)
# --------------------------------------------------------------------------
_ESCOLARIDADE = {
    'A': 'Nunca',
    'B': 'FundInc',
    'C': 'FundComp',
    'D': 'MedioInc',
    'E': 'MedioComp',
    'F': 'SupComp',
    'G': 'PosComp',
    'H': 'NaoSei',
}

_OCUPACAO = {
    'A': 'G1Rural',          # lavrador, agricultor, pescador...
    'B': 'G2ServBasicos',    # doméstico, porteiro, vendedor, caixa...
    'C': 'G3Operario',       # pedreiro, eletricista, motorista, operário...
    'D': 'G4TecProfPeqEmp',  # professor, técnico, policial, pequeno empresário...
    'E': 'G5NivelSup',       # médico, engenheiro, advogado, diretor...
    'F': 'NaoSei',
}

_QTD_5 = {'A': '0', 'B': '1', 'C': '2', 'D': '3', 'E': '4+'}
_SIM_NAO = {'A': 'N', 'B': 'S'}

MAPA_RESPOSTAS = {
    'TP_FAIXA_ETARIA': {
        1: 'Menos17', 2: '17', 3: '18', 4: '19', 5: '20', 6: '21', 7: '22',
        8: '23', 9: '24', 10: '25', 11: '26-30', 12: '31-35', 13: '36-40',
        14: '41-45', 15: '46-50', 16: '51-55', 17: '56-60', 18: '61-65',
        19: '66-70', 20: 'Mais70',
    },
    'TP_SEXO': {'M': 'Masc', 'F': 'Fem'},
    'TP_ESTADO_CIVIL': {
        0: 'NaoInf', 1: 'Solteiro', 2: 'Casado', 3: 'Separado', 4: 'Viuvo',
    },
    'TP_COR_RACA': {
        0: 'NaoDecl', 1: 'Branca', 2: 'Preta', 3: 'Parda',
        4: 'Amarela', 5: 'Indigena', 6: 'SemInfo',
    },
    'TP_NACIONALIDADE': {
        0: 'NaoInf', 1: 'Brasileiro', 2: 'BrasNaturaliz',
        3: 'Estrangeiro', 4: 'BrasNascExterior',
    },
    'TP_ESCOLA': {1: 'NaoResp', 2: 'Publica', 3: 'Privada'},
    'SG_UF_PROVA': None,  # a sigla da UF já é autoexplicativa; mantém o valor
    'TP_LINGUA': {0: 'Ing', 1: 'Esp'},
    'Q001': _ESCOLARIDADE,
    'Q002': _ESCOLARIDADE,
    'Q003': _OCUPACAO,
    'Q004': _OCUPACAO,
    'Q005': {i: str(i) for i in range(1, 21)},  # nº de moradores (1 = mora sozinho)
    'Q006': {
        '0': '0-2SM',
        '1': '2-4SM',
        '2': '4-10SM',
        '3': '10-20SM',
        '4': '20+SM'
    },
    'Q007': {'A': 'Nao', 'B': '1-2D', 'C': '3-4D', 'D': '5+D'},
    'Q008': _QTD_5, 'Q009': _QTD_5, 'Q010': _QTD_5, 'Q011': _QTD_5,
    'Q012': _QTD_5, 'Q013': _QTD_5, 'Q014': _QTD_5, 'Q015': _QTD_5,
    'Q016': _QTD_5, 'Q017': _QTD_5,
    'Q018': _SIM_NAO,
    'Q019': _QTD_5,
    'Q020': _SIM_NAO,
    'Q021': _SIM_NAO,
    'Q022': _QTD_5,
    'Q023': _SIM_NAO,
    'Q024': _QTD_5,
    'Q025': _SIM_NAO,
}


def _normalizar_codigos(serie, chaves):
    """Deixa os códigos da coluna no mesmo tipo das chaves do mapa
    (int para códigos numéricos, str para letras), tolerando leituras
    como 2.0 ou '2'."""
    chaves = list(chaves)
    if isinstance(chaves[0], int):
        return pd.to_numeric(serie, errors='coerce').astype('Int64')
    if all(c.isdigit() for c in chaves):  # ex.: Q006 recodificada em '0'..'4'
        return pd.to_numeric(serie, errors='coerce').astype('Int64').astype('string')
    return serie.astype('string').str.strip()


def remapear_enem(df):
    """Remapeia respostas e renomeia as colunas presentes em NOMES_COLUNAS.

    Colunas convertidas para 'category' (economiza memória: cada rótulo é
    guardado uma única vez). Códigos fora do dicionário viram NaN.
    """
    df = df.copy()
    for col, mapa in MAPA_RESPOSTAS.items():
        if col not in df.columns:
            continue
        if mapa is None:
            df[col] = df[col].astype('category')
            continue
        codigos = _normalizar_codigos(df[col], mapa.keys())
        # mantém a ordem do dicionário nas categorias (útil para variáveis ordinais)
        df[col] = pd.Categorical(codigos.map(mapa),
                                 categories=list(dict.fromkeys(mapa.values())))
    return df.rename(columns=NOMES_COLUNAS)


if __name__ == '__main__':
    df = pd.read_csv(CAMINHO_ENTRADA, sep=SEP, encoding=ENCODING)
    # remove espaços, aspas e BOM que impedem o nome da coluna de bater
    df.columns = (df.columns.str.replace('\ufeff', '').str.replace('ï»¿', '')
                  .str.strip().str.strip('"'))

    encontradas = [c for c in MAPA_RESPOSTAS if c in df.columns]
    if not encontradas:
        raise ValueError(
            'Nenhuma variável do mapeamento foi encontrada na base. '
            f'Colunas lidas: {list(df.columns)[:10]}')
    print(f'Separador: {SEP!r} | variáveis remapeadas: {len(encontradas)}')

    df = remapear_enem(df)
    df.to_csv(CAMINHO_SAIDA, sep=SEP, encoding=ENCODING, index=False)
    print(f'Base remapeada salva em {CAMINHO_SAIDA} ({len(df)} registros)')