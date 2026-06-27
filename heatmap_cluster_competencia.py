import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

BASE = 'dados_clusterizados'
PASTA_SAIDA = "boxplot_competencias"

df = pd.read_csv(
    BASE+".csv", 
    sep=";", 
    encoding="latin1"
)

col = [
    "LC_C1","LC_C2","LC_C3","LC_C4","LC_C5","LC_C6","LC_C7","LC_C8","LC_C9",
    "CH_C1","CH_C2","CH_C3","CH_C4","CH_C5","CH_C6",
    "CN_C1","CN_C2","CN_C3","CN_C4","CN_C5","CN_C6","CN_C7","CN_C8",
    "MT_C1","MT_C2","MT_C3","MT_C4","MT_C5","MT_C6","MT_C7", "CLUSTER"
]

df_competencias = df[col]

PASTA_BOXPLOTS = os.path.join(
    PASTA_SAIDA,
    "boxplots_competencias"
)

os.makedirs(PASTA_BOXPLOTS, exist_ok=True)

# Todas as competências
competencias = [
    c for c in df_competencias.columns
    if c != "CLUSTER"
]

for comp in competencias:

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        data=df_competencias,
        x="CLUSTER",
        y=comp
    )

    plt.title(
        f"Distribuição da Competência {comp} por Cluster"
    )

    plt.xlabel("Cluster")
    plt.ylabel("Média de Acertos")

    plt.ylim(0, 1)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PASTA_BOXPLOTS,
            f"{comp}.png"
        ),
        dpi=300
    )

    plt.close()

print(
    f"{len(competencias)} boxplots gerados."
)