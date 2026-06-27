import pandas as pd

def gera_colunas():
    return (
        [f'P_Q{i}_LC' for i in range(1, 46)] +
        [f'P_Q{i}_CH' for i in range(46, 91)] +
        [f'P_Q{i}_CN' for i in range(91, 136)] +
        [f'P_Q{i}_MT' for i in range(136, 181)]
    )

colunasB2 = gera_colunas()

dfName = "M_FILTRADO"

df = pd.read_csv(
    dfName+'.csv',
    encoding='latin1',
    sep=';',
)

df_2 = df[colunasB2].copy()

df_2.to_csv(dfName+"_QUESTOES.csv", index=False, sep=";", encoding="latin1")