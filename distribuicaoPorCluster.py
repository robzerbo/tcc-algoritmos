import pandas as pd
import os


BASE = 'M_FILTRADO_KMB3'
COLUNA_CLUSTER = 'CLUSTER'

df = pd.read_csv(
    BASE+".csv", 
    sep=";", 
    encoding="latin1"
)

def separaClusters(df):

    clusters = df[COLUNA_CLUSTER].unique()

    for cluster in sorted(clusters):
        df_cluster = df[df[COLUNA_CLUSTER] == cluster].drop(columns=[COLUNA_CLUSTER])

        nome_arquivo = f"BASE_C{cluster}.csv"
        
        df_cluster.to_csv(
            nome_arquivo,
            index=False,
            sep=";", 
            encoding="latin1"
        )

        print(f"Cluster {cluster}: {len(df_cluster)} registros salvos em {nome_arquivo}")

    print("\nSeparação concluída com sucesso.")

separaClusters(df)

def divideBase(df, dfName, colunasB1, colunasB2):

    df_base1 = df[colunasB1].copy()
    df_base2 = df[colunasB2].copy()

    df_base1.to_csv(dfName+"_DP.csv", index=False, sep=";", encoding="latin1")
    df_base2.to_csv(dfName+"_Q.csv", index=False, sep=";", encoding="latin1")

    print("Bases criadas com sucesso!")
    print(f"- {dfName}_DP")
    print(f"- {dfName}_Q")

colunasB1 = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU', 
    'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 
    'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025', 'MEDIA_GERAL_CAT'
]

colunasB2 = [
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

# divideBase(df, colunasB1, colunasB2)


def contar_frequencia_todas_colunas(df):

    resultado = []

    # Percorre todas as colunas
    for coluna in df.columns:
        print(f"Processando coluna: {coluna}")

        frequencia = (
            df[coluna]
            .value_counts(dropna=False)
            .reset_index()
        )

        # Renomeia colunas
        frequencia.columns = [
            "valor_atributo",
            "frequencia"
        ]

        # Adiciona nome da coluna
        frequencia["atributo"] = coluna

        # Calcula percentual
        frequencia["percentual"] = (
            frequencia["frequencia"] / len(df) * 100
        ).round(2)

        # Reorganiza colunas
        frequencia = frequencia[
            [
                "atributo",
                "valor_atributo",
                "frequencia",
                "percentual"
            ]
        ]

        resultado.append(frequencia)

    # Junta tudo em um único DataFrame
    df_final = pd.concat(resultado, ignore_index=True)

    # Salva CSV
    df_final.to_csv(
        BASE+'_F.csv',
        index=False,
        sep=';',
        encoding="latin1"
    )

    print(f"\nArquivo salvo com sucesso em: {BASE}_F.csv")


# contar_frequencia_todas_colunas(df)

