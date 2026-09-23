"""
Grafico de barras: variaveis socioeconomicas ordenadas pela estatistica
Chi-Square (qui-quadrado) em relacao ao desempenho binarizado
(Alto/Baixo Desempenho pelo quartil superior da media das 4 notas
objetivas). O p-valor do CSV nao entra no grafico, so o chi2.

Escala logaritmica no eixo Y por padrao: os valores de chi2 cobrem
varias ordens de grandeza (de ~1.3 a ~180 mil) -- em escala linear a
maioria das barras ficaria visualmente achatada perto de zero, e so
Q006/Q024/TP_ESCOLA apareceriam. Se preferir reproduzir o estilo do
grafico do Vinicius (linear), troque ESCALA_LOG para False.
"""

import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# 1. Carregar os dados
# ---------------------------------------------------------------
CAMINHO_CSV = "selecao_chi2_cramersv_media_geral_cat.csv"  # AJUSTAR
ESCALA_LOG = False  # troque para False para escala linear

df = pd.read_csv(CAMINHO_CSV)
df = df.sort_values("chi2", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------
# 2. Estilo (paleta academica: cor unica sequencial, tinta neutra)
# ---------------------------------------------------------------
COR_BARRA = "#2a78d6"
COR_TEXTO_PRIMARIO = "#0b0b0b"
COR_TEXTO_MUTED = "#898781"
COR_GRADE = "#e1e0d9"
COR_EIXO = "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": COR_EIXO,
    "text.color": COR_TEXTO_PRIMARIO,
    "axes.labelcolor": COR_TEXTO_PRIMARIO,
    "xtick.color": COR_TEXTO_MUTED,
    "ytick.color": COR_TEXTO_MUTED,
})

# ---------------------------------------------------------------
# 3. Grafico
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))

ax.bar(df["variavel"], df["chi2"], color=COR_BARRA, width=0.65, zorder=3)

if ESCALA_LOG:
    ax.set_yscale("log")
    ax.set_ylabel("Estatistica Chi-Square ($\\chi^2$, escala log)")
else:
    ax.set_ylabel("Estatistica Chi-Square ($\\chi^2$)")

ax.set_xlabel("Variável socioeconômica")
ax.set_title(
    "Associação entre variáveis socioeconomicas e desempenho\n"
    "(quartil superior da média das 4 notas objetivas)",
    fontsize=12,
)

# Rotulos do eixo X rotacionados (32 categorias)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)

# Grade horizontal discreta, atras das barras
ax.yaxis.grid(True, color=COR_GRADE, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

# Remove molduras desnecessarias
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color(COR_EIXO)
ax.spines["bottom"].set_color(COR_EIXO)

plt.tight_layout()

# ---------------------------------------------------------------
# 4. Salvar
# ---------------------------------------------------------------
fig.savefig("chi2_variaveis_socioeconomicas.png", dpi=300, bbox_inches="tight")
# fig.savefig("chi2_variaveis_socioeconomicas.pdf", bbox_inches="tight")  # vetor p/ LaTeX
print("Grafico salvo em chi2_variaveis_socioeconomicas.png / .pdf")

plt.show()