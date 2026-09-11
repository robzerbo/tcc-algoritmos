import pandas as pd
from filtragem import filtraTodosParametros, removeColunas, reduzDimencionalidade, removeColunas
from mapeamento import mapeiaRespostasGabarito, resultadoDeACertosPorArea, mapeiaPerguntaParaHabilidade


BASE = 'M'

def abreBase(nomeBase):
    df = pd.read_csv(
        nomeBase+'.csv',
        encoding='latin1',
        sep=';',
    )
    
    return df

df = abreBase(BASE)


def aplicarFiltragem(df):
    # ==============================================================================================================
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
        # Foram retiradas pois após analise da filtragem, pois percebeu-se que existem apenas alunos que concluirão o Ensino médio em 2023.
        'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU'
    ]

    colunasMapeamento = [
        # Coluna de respostas, gabarito e código de prova retiradas apos mapeamento e descoberta de acertos/erros
        'TX_RESPOSTAS_CN', 'TX_RESPOSTAS_CH', 'TX_RESPOSTAS_LC', 'TX_RESPOSTAS_MT',
        'TX_GABARITO_CN', 'TX_GABARITO_CH', 'TX_GABARITO_LC', 'TX_GABARITO_MT',
        'CO_PROVA_CN', 'CO_PROVA_CH', 'CO_PROVA_LC', 'CO_PROVA_MT'
    ]

    questoesAnuladas = [
        # Questões anuladas
        'P_Q161_MT', 'P_Q164_MT'
    ]

    # 1 - Filtrar a base retirando registros e atributos que não serão úteis

    # 1.1 - Retirar participantes irregulares
    df = filtraTodosParametros(df)

    # 1.2 - Retirar atributos irrelevantes
    df = removeColunas(df, colunasIrrelevantes)

    # 2 - Reduzir a dimensionalidade de algumas questões
    df = reduzDimencionalidade(df)

    # 3 - Mapear as provas para a prova azul
    df = mapeiaRespostasGabarito(df)

    # 4.1 - Derivar acerto por questao e área
    df = resultadoDeACertosPorArea(df)

    # 4.2 - Remover as colunas anuladas
    df = removeColunas(df, questoesAnuladas)

    # 4.2 - Mapear as questões para habilidades, incluindo as questões de língua estrangeira do LC
    df = mapeiaPerguntaParaHabilidade(df)

    # 4.3 - Remover as colunas usadas no mapeamento
    df = removeColunas(df, colunasMapeamento)

    df.to_csv(
        BASE+'_FTM.csv',
        sep=';',
        encoding='latin1'
    )

    return df

df = aplicarFiltragem(df)