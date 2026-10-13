"""
Seleção de atributos via teste qui-quadrado de independência (tabela de
contingência) entre variáveis socioeconômicas e a variável MEDIA_GERAL_CAT.

Diferente da versão anterior (alvo binário ALTO_DESEMPENHO pelo quartil
superior das 4 notas objetivas), aqui o alvo é a variável MEDIA_GERAL_CAT:
a média aritmética simples das notas das provas objetivas,
discretizada em 3 faixas de desempenho de frequência aproximadamente igual
(Desempenho Baixo, Desempenho Médio, Desempenho Alto).

A discretização usa o QuantileTransformer da biblioteca Scikit-learn
(PEDREGOSA et al., 2011), que transforma os valores do atributo de forma
que cada quantil resultante contenha uma proporção equivalente de
registros, reduzindo o impacto de valores extremos na definição dos
intervalos. O parâmetro n_quantiles foi mantido em seu valor padrão, já
que o objetivo aqui é exclusivamente discretizar a variável em três
faixas (e não gerar um número fixo de quantis como em Silva (2021), que
usou n_quantiles=5).

O teste qui-quadrado continua aplicado diretamente sobre as categorias
originais via tabela de contingência (scipy.stats.chi2_contingency) — SEM
nenhum encoding numérico das variáveis categóricas socioeconômicas. Isso
não muda com o alvo passando de binário para 3 categorias: o teste de
independência opera sobre contagens de categorias (linhas x colunas),
não sobre números atribuídos a elas.

A força da associação continua medida pelo V de Cramér, que normaliza o
qui-quadrado pelo tamanho da amostra e pelo número de categorias. Note
que, com o alvo agora tendo 3 categorias em vez de 2, min(r-1, k-1) na
fórmula do V de Cramér nem sempre vale 1 — ou seja, o V deixa de se
reduzir a sqrt(chi2 / n) para variáveis socioeconômicas com apenas 2
categorias (ex.: TP_SEXO, TP_LINGUA), mas a fórmula geral abaixo já
trata esse caso corretamente.

Ajuste os itens marcados "AJUSTAR" para o seu dataset real.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.preprocessing import QuantileTransformer

# ---------------------------------------------------------------
# 1. Carregar os dados
# ---------------------------------------------------------------
CAMINHO_DADOS = "M_FTM_C_R.csv"  # AJUSTAR

df = pd.read_csv(CAMINHO_DADOS, sep=",", encoding="latin1", dtype=str)

COLUNAS_SOCIO = [
    'Idade', 'Sexo', 'EstCivil', 'CorRaca',
    'Nacio', 'Escola', 'UF', 'LingEstr',
    'EscPai', 'EscMae', 'OcupPai', 'OcupMae', 'QtMorCasa', 'Renda', 'EmpregDomest', 'Banheiros',
    'Quartos', 'Carros', 'Motos', 'Geladeiras', 'Freezers', 'MaqLavarRoupa', 'MaqSecarRoupa', 'Microondas',
    'LavaLouca', 'Aspirador', 'TVs', 'DVD', 'TVAssin', 'Celulares', 'TelFixo', 'Computadores', 'Internet',
]

# COLUNAS_SOCIO = [
#     'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA',
#     'TP_NACIONALIDADE', 'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA',
#     'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008',
#     'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016',
#     'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 'Q025',
# ]

# AJUSTAR: nomes reais das 4 colunas de nota objetiva + a coluna de redação
colunas_notas = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT"]

for coluna in colunas_notas:
    df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

df = df.dropna(subset=colunas_notas + COLUNAS_SOCIO)

# ---------------------------------------------------------------
# 2. Construir MEDIA_GERAL_CAT: média geral discretizada em 3 faixas
#    de frequência aproximadamente igual via QuantileTransformer
# ---------------------------------------------------------------
df["NOTA"] = df[colunas_notas].mean(axis=1)

# output_distribution="uniform": mapeia a NOTA para [0, 1] de forma
# que cada quantil contenha uma proporção equivalente de registros. Com o
# resultado em escala uniforme, cortar em 3 faixas de largura igual (0-1/3,
# 1/3-2/3, 2/3-1) equivale a cortar a variável original em 3 faixas de
# frequência (quantidade de valores) aproximadamente igual.
qt = QuantileTransformer(output_distribution="uniform", random_state=42)
notas_uniformes = qt.fit_transform(df[["NOTA"]]).ravel()

ROTULOS_DESEMPENHO = ["B", "M", "A"]
df["MEDIA_GERAL_CAT"] = pd.cut(
    notas_uniformes,
    bins=[0.0, 1 / 3, 2 / 3, 1.0],
    labels=ROTULOS_DESEMPENHO,
    include_lowest=True,
)

print("Distribuição de MEDIA_GERAL_CAT:")
print(df["MEDIA_GERAL_CAT"].value_counts(normalize=True).rename("proporcao"))

# ---------------------------------------------------------------
# 3. Qui-quadrado de independência + V de Cramér, por variável
#    (direto sobre as categorias originais — nenhum encoding aqui)
# ---------------------------------------------------------------
def cramers_v(chi2_stat, n, tabela_shape):
    """V de Cramér: normaliza o qui-quadrado para o intervalo [0, 1].

    Fórmula geral, válida tanto para alvo binário quanto para alvo com
    3 (ou mais) categorias, como é o caso de MEDIA_GERAL_CAT aqui.
    """
    r, k = tabela_shape
    return np.sqrt(chi2_stat / (n * min(r - 1, k - 1)))


resultados = []
for var in COLUNAS_SOCIO:
    tabela = pd.crosstab(df[var], df["MEDIA_GERAL_CAT"])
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
resultado.to_csv("selecao_chi2_cramersv_media_geral_cat.csv", index=False)
print("\nRanking completo salvo em: selecao_chi2_cramersv_media_geral_cat.csv")