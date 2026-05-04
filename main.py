import pandas as pd
import filtragem
import kMeans
import distribuicaoPorCluster

BASE = 'M'

df = pd.read_csv(
    BASE+'.csv',
    encoding='latin1',
    sep=';',
)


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
        # Foram retiradas pois após analise da filtragem, percebeu-se que existem apenas alunos que concluirão o Ensino médio em 2023.
        'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU'
    ]

    colunasMapeamento = [
        # Coluna de respostas, gabarito e código de prova retiradas apos mapeamento e descoberta de acertos/erros
        'TX_RESPOSTAS_CN', 'TX_RESPOSTAS_CH', 'TX_RESPOSTAS_LC', 'TX_RESPOSTAS_MT',
        'TX_GABARITO_CN', 'TX_GABARITO_CH', 'TX_GABARITO_LC', 'TX_GABARITO_MT',
        'CO_PROVA_CN', 'CO_PROVA_CH', 'CO_PROVA_LC', 'CO_PROVA_MT',
    ]

    # 1 - Filtrar a base retirando registros e atributos que não serão úteis

    # 1.1 - Retirar registros irrelevantes
    df = filtragem.filtraTodosParametros(df)

    # 1.2 - Retirar atributos irrelevantes
    df = filtragem.removeColunas(df, colunasIrrelevantes)

    # 2 - Reduzir a dimensionalidade de algumas questões
    df = filtragem.reduzDimencionalidade(df)

    # 3 - Mapear as provas para a prova azul
    df = filtragem.mapeiaRespostasGabarito(df)

    # 4.1 - Derivar acerto por questao e área
    df = filtragem.resultadoDeACertosPorArea(df)

    # 4.2 - Remove as colunas usadas no mapeamento
    df = filtragem.removeColunas(df, colunasMapeamento)

    df.to_csv(
        BASE+'_FILTRADO.csv',
        sep=';',
        encoding='latin1'
    )

    return df


def aplicarAgrupamento(df):
    # ==============================================================================================================
    # 5. Aplicação do algoritmo K-means com as notas das 5 avaliações
    colNumericas = [
        'NU_NOTA_MT', 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_REDACAO'
    ]

    df = kMeans.kMeans(df, 3, colNumericas)

    df = filtragem.categorizaNota1(df, colNumericas)

    # ==============================================================================================================

    # 6. Separa cada cluster em uma base para análise individual
    distribuicaoPorCluster.separaClusters(df)

    # 7. Separação de cada base em dados do participante (BASE_DP) e dados das questoes (BASE_Q)

    def gera_colunas():
        return (
            [f'P_Q{i}_LC' for i in range(1, 46)] +
            [f'P_Q{i}_CH' for i in range(46, 91)] +
            [f'P_Q{i}_CN' for i in range(91, 136)] +
            [f'P_Q{i}_MT' for i in range(136, 181)]
        )

    colunasB2 = gera_colunas()

    colunasB1 = [
        'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ESCOLA', 
        'SG_UF_PROVA', 'TP_LINGUA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 
        'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 
        'Q022', 'Q023', 'Q024', 'Q025', 'MEDIA_GERAL_CAT'
    ]

    df0 = pd.read_csv(
        'BASE_C0.csv',
        encoding='latin1',
        sep=';',
    )

    df1 = pd.read_csv(
        'BASE_C1.csv',
        encoding='latin1',
        sep=';',
    )

    df2 = pd.read_csv(
        'BASE_C2.csv',
        encoding='latin1',
        sep=';',
    )

    distribuicaoPorCluster.divideBase(df0, 'BASE_C0', colunasB1, colunasB2)
    distribuicaoPorCluster.divideBase(df1, 'BASE_C1', colunasB1, colunasB2)
    distribuicaoPorCluster.divideBase(df2, 'BASE_C2', colunasB1, colunasB2)



df = aplicarFiltragem(df)
aplicarAgrupamento(df)