import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

def cramers_v(x, y):
    tabela = pd.crosstab(x, y)
    chi2 = chi2_contingency(tabela)[0]
    n = tabela.sum().sum()
    r, k = tabela.shape
    return np.sqrt((chi2 / n) / (min(k - 1, r - 1))) 

def heatmap_categorico(df):
    colunas = df.columns
    matriz = pd.DataFrame(index=colunas, columns=colunas)

    for col1 in colunas:
        for col2 in colunas:
            matriz.loc[col1, col2] = cramers_v(df[col1], df[col2])

    matriz = matriz.astype(float)

    plt.figure(figsize=(10, 8))
    sns.heatmap(matriz, annot=True, cmap="viridis")
    plt.title("Heatmap de Associação (Cramér's V)")
    plt.show()

df = pd.read_csv("BASE_C0_DP.csv", sep=";", encoding="latin1")

df["TP_FAIXA_ETARIA"] = df["TP_FAIXA_ETARIA"].map({
    1: "A",
    2: "B", 
    3: "C", 
    4: "D", 
    5: "E", 
    6: "F", 
    7: "G", 
    8: "H" 
})

df["TP_ESTADO_CIVIL"] = df["TP_ESTADO_CIVIL"].map({
    0: "A",
    1: "B", 
    2: "C", 
    3: "D"
})

df["TP_COR_RACA"] = df["TP_COR_RACA"].map({
    0: "A",
    1: "B", 
    2: "C", 
    3: "D",
    4: "E", 
    5: "F"
})

df["TP_NACIONALIDADE"] = df["TP_NACIONALIDADE"].map({
    0: "A",
    1: "B", 
    2: "C", 
    3: "D",
    4: "E"
})

df["TP_ESCOLA"] = df["TP_ESCOLA"].map({
    2: "A",
    3: "B"
})

df["TP_LINGUA"] = df["TP_LINGUA"].map({
    0: "A",
    1: "B"
})

df["Q006"] = df["Q006"].map({
    1: "A",
    2: "B", 
    3: "C", 
    4: "D",
    5: "E"
})

df_cat = df.select_dtypes(exclude="number")

heatmap_categorico(df_cat)