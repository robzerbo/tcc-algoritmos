import pandas as pd
import os


BASE = 'M_F_MAP_A_CR_KMB3_CR'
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
        BASE+'_frequencias.csv',
        index=False,
        sep=';',
        encoding="latin1"
    )

    print(f"\nArquivo salvo com sucesso em: {BASE}_frequencias.csv")


# contar_frequencia_todas_colunas(df)

