"""
Seleção de atributos via Chi-Square (variáveis socioeconômicas vs.
desempenho binarizado) — replicando o método do Vinicius: label/ordinal
encoding das categóricas + sklearn.feature_selection.chi2, sem tabela
de contingência real nem V de Cramér.

Alvo: Alto/Baixo Desempenho pelo quartil superior da média das 4 notas
OBJETIVAS (LC, CH, CN, MT — sem redação).

Ajuste os itens marcados "AJUSTAR" para o seu dataset real.
"""

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.feature_selection import chi2, SelectKBest

# ---------------------------------------------------------------
# 1. Carregar os dados
# ---------------------------------------------------------------
CAMINHO_DADOS = "matriz_aluno_habilidade_conjuntivo.csv"  # AJUSTAR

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
# 3. Codificar as variáveis categóricas (label/ordinal encoding)
# ---------------------------------------------------------------
X = OrdinalEncoder().fit_transform(df[COLUNAS_SOCIO])
X = pd.DataFrame(X, columns=COLUNAS_SOCIO, index=df.index)

y = df["ALTO_DESEMPENHO"]

# ---------------------------------------------------------------
# 4. Chi-Square entre cada variável socioeconômica e o alvo binarizado
# ---------------------------------------------------------------
chi2_scores, p_valores = chi2(X, y)

resultado = (
    pd.DataFrame({
        "variavel": COLUNAS_SOCIO,
        "chi2": chi2_scores,
        "p_valor": p_valores,
    })
    .sort_values("chi2", ascending=False)
    .reset_index(drop=True)
)

print("\nRanking das variáveis socioeconômicas por Chi-Square:")
print(resultado.to_string(index=False))

# ---------------------------------------------------------------
# 5. Seleção direta dos k melhores atributos
# ---------------------------------------------------------------
K1 = 10  
K2 = 15  
K3 = 20  

seletor1 = SelectKBest(score_func=chi2, k=K1)
seletor1.fit(X, y)

variaveis_selecionadas = list(X.columns[seletor1.get_support()])
print(f"\nTop {K1} variáveis socioeconômicas selecionadas pelo Chi-Square:")
print(variaveis_selecionadas)

seletor2 = SelectKBest(score_func=chi2, k=K2)
seletor2.fit(X, y)

variaveis_selecionadas = list(X.columns[seletor2.get_support()])
print(f"\nTop {K2} variáveis socioeconômicas selecionadas pelo Chi-Square:")
print(variaveis_selecionadas)

seletor3 = SelectKBest(score_func=chi2, k=K3)
seletor3.fit(X, y)

variaveis_selecionadas = list(X.columns[seletor3.get_support()])
print(f"\nTop {K3} variáveis socioeconômicas selecionadas pelo Chi-Square:")
print(variaveis_selecionadas)

# ---------------------------------------------------------------
# 6. Salvar o ranking completo
# ---------------------------------------------------------------
resultado.to_csv("selecao_chi2_socioeconomicas.csv", index=False)
print("\nRanking completo salvo em: selecao_chi2_socioeconomicas.csv")