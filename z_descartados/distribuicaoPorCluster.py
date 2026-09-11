import pandas as pd
import os


BASE = 'M_FILTRADO_KMB2'
COLUNA_CLUSTER = 'CLUSTER'

# df = pd.read_csv(
#     BASE+".csv", 
#     sep=";", 
#     encoding="latin1"
# )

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

# separaClusters(df)

def divideBase(df, dfName, colunasB1, colunasB2):

    df_base1 = df[colunasB1].copy()
    df_base2 = df[colunasB2].copy()

    df_base1.to_csv(dfName+"_DP.csv", index=False, sep=";", encoding="latin1")
    df_base2.to_csv(dfName+"_Q.csv", index=False, sep=";", encoding="latin1")

    print("Bases criadas com sucesso!")
    print(f"- {dfName}_DP")
    print(f"- {dfName}_Q")

colunasB1 = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 
    'TP_LINGUA', 'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 
    'Q014', 'Q015', 'Q016', 'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025', 'MEDIA_GERAL_CAT', 'CLUSTER'
]

def gera_colunas():
    return (
        [f'P_Q{i}_LC' for i in range(1, 46)] +
        [f'P_Q{i}_CH' for i in range(46, 91)] +
        [f'P_Q{i}_CN' for i in range(91, 136)] +
        [f'P_Q{i}_MT' for i in range(136, 181)]
    )

colunasB2 = gera_colunas()

# divideBase(df,'M_FILTRADO_KMB3_CAT', colunasB1, colunasB2)


def geraFrequenciaAtributos(df, nomeBase):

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
        nomeBase+'_F.csv',
        index=False,
        sep=';',
        encoding="latin1"
    )

    print(f"\nArquivo salvo com sucesso em: {nomeBase}_F.csv")


# geraFrequenciaAtributos(df, BASE)

# def verificar_atributos_baixa_variabilidade(df, threshold=0.10):
#     """
#     Para cada atributo, ordena categorias por frequência crescente e verifica
#     se a soma acumulada das menores categorias é <= threshold.
#     Se sim, sugere retirar o atributo.
#     """
#     atributos = df['atributo'].unique()
    
#     atributos_remover = []
    
#     for atributo in atributos:
#         df_atrib = df[df['atributo'] == atributo].copy()
#         df_atrib = df_atrib.sort_values('percentual', ascending=True)
        
#         total = df_atrib['percentual'].sum()
        
#         soma_menores = 0
        
#         for _, row in df_atrib.iterrows():
#             if row['percentual'] >= threshold * 100:
#                 soma_menores = row['percentual']
#                 break
#             if soma_menores + row['percentual'] <= threshold * 100:
#                 soma_menores += row['percentual']
#             else:
#                 break
        
#         proporcao_menores = soma_menores / total
        
#         if proporcao_menores <= threshold:
#             atributos_remover.append(atributo)
#             print(f"Atributo '{atributo}' deve ser retirado — "
#                   f"categorias menores somam {soma_menores:.2f}% do total ({proporcao_menores*100:.1f}% do atributo)")
    
#     print(f"\nTotal de atributos a remover: {len(atributos_remover)}")

# verificar_atributos_baixa_variabilidade(df, threshold=0.10)