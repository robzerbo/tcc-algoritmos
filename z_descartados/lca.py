import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from stepmix.stepmix import StepMix


# ==========================================================
# FUNÇÃO PARA PLOTAR GRÁFICOS
# ==========================================================

def plotGrafico(
    valores,
    best_k,
    k_range,
    titulo,
    xlabel,
    ylabel,
    nomeArquivo
):

    plt.figure(figsize=(8, 5))

    plt.plot(list(k_range), valores, marker='o')

    plt.axvline(
        x=best_k,
        linestyle='--',
        label=f'Melhor K = {best_k}'
    )

    plt.title(titulo)

    plt.xlabel(xlabel)

    plt.ylabel(ylabel)

    plt.legend()

    plt.grid(True)

    plt.savefig(f"grafico_{nomeArquivo}.png")

    plt.show()


# ==========================================================
# ENTROPIA DO LCA
# ==========================================================

def calcularEntropia(probabilidades):

    """
    Calcula a entropia média do modelo LCA.

    Quanto MAIS PRÓXIMO de 1:
        melhor separação entre as classes.

    Quanto MAIS PRÓXIMO de 0:
        maior incerteza.
    """

    n, k = probabilidades.shape

    epsilon = 1e-12

    entropia = -np.sum(
        probabilidades * np.log(probabilidades + epsilon)
    )

    entropia = 1 - (
        entropia / (n * np.log(k))
    )

    return entropia


# ==========================================================
# LCA COM MÉTRICAS ADEQUADAS
# ==========================================================

def lcaTestMetrics(df, colunasQ):

    # ------------------------------------------------------
    # PREPARAÇÃO DOS DADOS
    # ------------------------------------------------------

    df_sample = df.sample(
        n=10000,
        random_state=42
    )

    df_sample = df_sample.dropna(
        subset=colunasQ
    )

    X = df_sample[colunasQ].astype(int).values

    # ------------------------------------------------------
    # LISTAS DE MÉTRICAS
    # ------------------------------------------------------

    aic_values = []

    bic_values = []

    entropy_values = []

    loglik_values = []

    maxClasses = 11

    KRange = range(2, maxClasses)

    # ------------------------------------------------------
    # LOOP DE TREINAMENTO
    # ------------------------------------------------------

    for k in KRange:

        print("=" * 60)
        print(f"LCA COM {k} CLASSES")
        print("=" * 60)

        model = StepMix(
            n_components=k,
            measurement="binary",
            random_state=42,
            n_init=10,
            max_iter=1000,
            verbose=1
        )

        model.fit(X)

        # --------------------------------------------------
        # MÉTRICAS CLÁSSICAS DO LCA
        # --------------------------------------------------

        aic = model.aic(X)

        bic = model.bic(X)

        loglik = model.score(X) * len(X)

        probabilities = model.predict_proba(X)

        entropy = calcularEntropia(probabilities)

        # --------------------------------------------------
        # PRINTS
        # --------------------------------------------------

        print(f"K={k}")

        print(f"AIC: {aic}")

        print(f"BIC: {bic}")

        print(f"Log-Likelihood: {loglik}")

        print(f"Entropia: {entropy}")

        # --------------------------------------------------
        # SALVANDO MÉTRICAS
        # --------------------------------------------------

        aic_values.append(aic)

        bic_values.append(bic)

        loglik_values.append(loglik)

        entropy_values.append(entropy)

    # ------------------------------------------------------
    # MELHORES Ks
    # ------------------------------------------------------

    best_k_bic = KRange[
        bic_values.index(min(bic_values))
    ]

    best_k_aic = KRange[
        aic_values.index(min(aic_values))
    ]

    best_k_entropy = KRange[
        entropy_values.index(max(entropy_values))
    ]

    # ------------------------------------------------------
    # GRÁFICOS
    # ------------------------------------------------------

    plotGrafico(
        aic_values,
        best_k_aic,
        KRange,
        "AIC - Latent Class Analysis",
        "Número de Classes",
        "AIC",
        "LCA_AIC"
    )

    plotGrafico(
        bic_values,
        best_k_bic,
        KRange,
        "BIC - Latent Class Analysis",
        "Número de Classes",
        "BIC",
        "LCA_BIC"
    )

    plotGrafico(
        loglik_values,
        best_k_bic,
        KRange,
        "Log-Likelihood - Latent Class Analysis",
        "Número de Classes",
        "Log-Likelihood",
        "LCA_LogLikelihood"
    )

    plotGrafico(
        entropy_values,
        best_k_entropy,
        KRange,
        "Entropia - Latent Class Analysis",
        "Número de Classes",
        "Entropia",
        "LCA_Entropy"
    )

    # ------------------------------------------------------
    # RESULTADOS FINAIS
    # ------------------------------------------------------

    print("\n" + "=" * 60)
    print("RESULTADOS FINAIS")
    print("=" * 60)

    print(f"Melhor K pelo BIC: {best_k_bic}")

    print(f"Melhor K pelo AIC: {best_k_aic}")

    print(f"Melhor K pela Entropia: {best_k_entropy}")

    # ------------------------------------------------------
    # MODELO FINAL
    # ------------------------------------------------------

    final_model = StepMix(
        n_components=best_k_bic,
        measurement="binary",
        random_state=42,
        n_init=20,
        max_iter=2000
    )

    final_model.fit(X)

    labels = final_model.predict(X)

    probabilities = final_model.predict_proba(X)

    return {
        "model": final_model,
        "labels": labels,
        "probabilities": probabilities,
        "best_k_bic": best_k_bic,
        "best_k_entropy": best_k_entropy
    }


# ==========================================================
# EXECUÇÃO
# ==========================================================

BASE = 'M_FILTRADO'

df = pd.read_csv(
    BASE+".csv", 
    sep=";", 
    encoding="latin1"
)

def gera_colunas():
        return (
            [f'P_Q{i}_LC' for i in range(1, 46)] +
            [f'P_Q{i}_CH' for i in range(46, 91)] +
            [f'P_Q{i}_CN' for i in range(91, 136)] +
            [f'P_Q{i}_MT' for i in range(136, 181)]
        )

colunasQ = gera_colunas()


resultado_lca = lcaTestMetrics(df, colunasQ)