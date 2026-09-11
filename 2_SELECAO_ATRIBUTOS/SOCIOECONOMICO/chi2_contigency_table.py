"""
Seleção de atributos via teste qui-quadrado de independência (tabela de
contingência) entre variáveis socioeconômicas e desempenho binarizado.

Diferente da versão anterior (OrdinalEncoder + sklearn.feature_selection.chi2),
aqui o teste é aplicado diretamente sobre as categorias originais via tabela de
contingência (scipy.stats.chi2_contingency) — SEM nenhum encoding numérico das
variáveis categóricas. O teste clássico de independência opera sobre contagens
de categorias, não sobre números atribuídos a elas, então funciona igual para
nominais (TP_SEXO, TP_COR_RACA, SG_UF_PROVA...) e ordinais (Q001-Q025,
TP_FAIXA_ETARIA...) sem distinção nenhuma nessa etapa.

A força da associação é medida separadamente pelo V de Cramér, que normaliza o
qui-quadrado pelo tamanho da amostra e pelo número de categorias — resolve o
segundo problema do script original, que é a incomparabilidade do qui-quadrado
bruto entre variáveis com números de categorias diferentes (ex.: SG_UF_PROVA
com várias categorias vs. TP_LINGUA com só 2).

Alvo: Alto/Baixo Desempenho pelo quartil superior da média das 4 notas
OBJETIVAS (LC, CH, CN, MT — sem redação).

Ajuste os itens marcados "AJUSTAR" para o seu dataset real.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# ---------------------------------------------------------------
# 1. Carregar os dados
# ---------------------------------------------------------------
CAMINHO_DADOS = "M_FILTRADO.csv"  # AJUSTAR

df = pd.read_csv(CAMINHO_DADOS, sep=";", encoding="latin1")

COLUNAS_SOCIO = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA',
    'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA',
    'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008',
    'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016',
    'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025',
]

# AJUSTAR: nomes reais das 4 colunas de nota objetiva (sem redação)
colunas_notas_objetivas = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT"]

df = df.dropna(subset=colunas_notas_objetivas + COLUNAS_SOCIO)

# ---------------------------------------------------------------
# 2. Construir o alvo binário: quartil superior da média das 4 notas
# ---------------------------------------------------------------
df["NOTA_MEDIA_OBJ"] = df[colunas_notas_objetivas].mean(axis=1)
quartil_superior = df["NOTA_MEDIA_OBJ"].quantile(0.75)
df["ALTO_DESEMPENHO"] = (df["NOTA_MEDIA_OBJ"] > quartil_superior).astype(int)

print(f"Limiar do quartil superior (Q3): {quartil_superior:.2f}")
print(df["ALTO_DESEMPENHO"].value_counts(normalize=True).rename("proporcao"))

# ---------------------------------------------------------------
# 3. Qui-quadrado de independência + V de Cramér, por variável
#    (direto sobre as categorias originais — nenhum encoding aqui)
# ---------------------------------------------------------------
def cramers_v(chi2_stat, n, tabela_shape):
    """V de Cramér: normaliza o qui-quadrado para o intervalo [0, 1].

    Como ALTO_DESEMPENHO é binário (2 colunas na tabela), min(r-1, k-1)
    sempre vale 1 aqui, então V se reduz a sqrt(chi2 / n) para todas as
    variáveis socioeconômicas — mas a fórmula geral é mantida abaixo para
    ficar correta mesmo se o alvo deixar de ser binário no futuro.
    """
    r, k = tabela_shape
    return np.sqrt(chi2_stat / (n * min(r - 1, k - 1)))


resultados = []
for var in COLUNAS_SOCIO:
    tabela = pd.crosstab(df[var], df["ALTO_DESEMPENHO"])
    chi2_stat, p_valor, gl, _esperado = chi2_contingency(tabela)
    v = cramers_v(chi2_stat, tabela.values.sum(), tabela.shape)
    resultados.append({
        "variavel": var,
        "n_categorias": tabela.shape[0],
        "chi2": chi2_stat,
        "gl": gl,
        "p_valor": p_valor,
        "cramers_v": v,
    })

resultado = (
    pd.DataFrame(resultados)
    .sort_values("cramers_v", ascending=False)
    .reset_index(drop=True)
)

print("\nRanking das variáveis socioeconômicas por V de Cramér:")
print(resultado.to_string(index=False))

# ---------------------------------------------------------------
# 4. Seleção direta dos k melhores atributos pelo ranking de V de Cramér
# ---------------------------------------------------------------
for k in (10, 15, 20):
    selecionadas = resultado.head(k)["variavel"].tolist()
    print(f"\nTop {k} variáveis socioeconômicas selecionadas (V de Cramér):")
    print(selecionadas)

# ---------------------------------------------------------------
# 5. Salvar o ranking completo
# ---------------------------------------------------------------
resultado.to_csv("selecao_chi2_cramersv_socioeconomicas.csv", index=False)
print("\nRanking completo salvo em: selecao_chi2_cramersv_socioeconomicas.csv")