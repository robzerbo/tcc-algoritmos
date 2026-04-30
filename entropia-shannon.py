import pandas as pd
import numpy as np

# ==========================================
# CONFIGURAÇÃO
# ==========================================

BASE = "M_F_CR_RD_KMB3_CAT_RENOMEADO_frequencias"

# ==========================================
# LEITURA DOS DADOS
# ==========================================

df = pd.read_csv(
    BASE+'.csv',
    sep=";",
    encoding='latin1'
)

print("Dados carregados com sucesso.\n")
print(df.head())

# Esperado:
# atributo | valor_atributo | frequencia | percentual

# ==========================================
# FUNÇÃO DE ENTROPIA DE SHANNON
# ==========================================

def calculaEntropiaShannon(grupo):
    """
    Calcula a entropia de Shannon de um atributo.
    Usa a coluna percentual para obter as probabilidades.
    """

    # transforma percentual em probabilidade
    probabilidades = grupo["percentual"] / 100

    # remove zeros para evitar log(0)
    probabilidades = probabilidades[probabilidades > 0]

    # fórmula da entropia:
    # H(X) = -Σ p(x) * log2(p(x))
    entropia = -np.sum(
        probabilidades * np.log2(probabilidades)
    )

    return round(entropia, 6)


# ==========================================
# CÁLCULO DA ENTROPIA POR ATRIBUTO
# ==========================================

resultado = []

for atributo, grupo in df.groupby("atributo"):
    entropia = calculaEntropiaShannon(grupo)

    maior_percentual = grupo["percentual"].max()

    resultado.append({
        "atributo": atributo,
        "entropia_shannon": entropia,
        "maior_percentual": round(maior_percentual, 2),
        "n_categorias": len(grupo)
    })

resultado_df = pd.DataFrame(resultado)

# Ordena por menor entropia (mais problemáticos primeiro)
resultado_df = resultado_df.sort_values(
    by="entropia_shannon",
    ascending=True
)# ==========================================
# FUNÇÃO DE ENTROPIA DE SHANNON
# ==========================================

def calculaEntropiaShannon(grupo):
    """
    Calcula a entropia de Shannon:
    H(X) = -Σ p(x) * log2(p(x))
    """

    probabilidades = grupo["percentual"] / 100

    # evita log(0)
    probabilidades = probabilidades[probabilidades > 0]

    entropia = -np.sum(
        probabilidades * np.log2(probabilidades)
    )

    return entropia


def calculaEntropiaMaxima(n_categorias):
    """
    Entropia máxima possível:
    H_max = log2(k)

    onde:
    k = número de categorias
    """

    # se houver apenas 1 categoria, entropia máxima = 0
    if n_categorias <= 1:
        return 0

    return np.log2(n_categorias)


def calculaEntropiaNormalizada(entropia, entropia_maxima):
    """
    Entropia normalizada:
    H_norm = H(X) / H_max

    varia entre 0 e 1
    """

    if entropia_maxima == 0:
        return 0

    return entropia / entropia_maxima


# ==========================================
# CÁLCULO POR ATRIBUTO
# ==========================================

resultado = []

for atributo, grupo in df.groupby("atributo"):

    n_categorias = len(grupo)

    entropia = calculaEntropiaShannon(grupo)

    entropia_max = calculaEntropiaMaxima(n_categorias)

    entropia_norm = calculaEntropiaNormalizada(
        entropia,
        entropia_max
    )

    maior_percentual = grupo["percentual"].max()

    resultado.append({
        "atributo": atributo,
        "entropia_shannon": round(entropia, 6),
        "entropia_normalizada": round(entropia_norm, 6),
        "maior_percentual": round(maior_percentual, 2),
        "n_categorias": n_categorias
    })

resultado_df = pd.DataFrame(resultado)

# Ordena pelos mais problemáticos primeiro
resultado_df = resultado_df.sort_values(
    by=[
        "entropia_normalizada",
        "maior_percentual"
    ],
    ascending=[True, False]
)


# ==========================================
# SALVAR CSV
# ==========================================

resultado_df.to_csv(
    BASE+'_shannon.csv',
    index=False,
    sep=";",
    encoding='latin1'
)

# ==========================================
# EXIBIÇÃO
# ==========================================

print("\nEntropia calculada com sucesso!\n")
print(resultado_df)

print(f"\nArquivo salvo em: {BASE+'_shannon.csv'}")