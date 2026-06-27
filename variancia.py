import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# PASTA DE SAÍDA
# =====================================================

PASTA_SAIDA = "analise_variancia_questoes"

os.makedirs(PASTA_SAIDA, exist_ok=True)

# =====================================================
# QUESTÕES
# =====================================================

def gera_colunas():
    return (
        [f'P_Q{i}_LC' for i in range(1, 46)] +
        [f'P_Q{i}_CH' for i in range(46, 91)] +
        [f'P_Q{i}_CN' for i in range(91, 136)] +
        [f'P_Q{i}_MT' for i in range(136, 181) if i not in [161, 164]]
    )

colunas_q = gera_colunas()

arquivo = "M_FILTRADO"

df = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';'
    )

df = df.dropna(subset=colunas_q)

# =====================================================
# CÁLCULO DAS VARIÂNCIAS
# =====================================================

variancias = []

for q in colunas_q:

    variancia = df[q].var()

    media = df[q].mean()

    variancias.append({
        'questao': q,
        'variancia': variancia,
        'taxa_acerto': media,
        'taxa_erro': 1 - media
    })

variancias_df = pd.DataFrame(variancias)

# =====================================================
# ORDENAR
# =====================================================

variancias_df = variancias_df.sort_values(
    by='variancia',
    ascending=False
)

# =====================================================
# CSV PRINCIPAL
# =====================================================

variancias_df.to_csv(
    os.path.join(
        PASTA_SAIDA,
        'variancias_questoes.csv'
    ),
    index=False,
    encoding='utf-8-sig'
)

# =====================================================
# TOP 50
# =====================================================

variancias_df.head(50).to_csv(
    os.path.join(
        PASTA_SAIDA,
        'top50_variancias.csv'
    ),
    index=False,
    encoding='utf-8-sig'
)

# =====================================================
# HISTOGRAMA
# =====================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    variancias_df['variancia'],
    bins=30
)

plt.title('Distribuição das Variâncias das Questões')
plt.xlabel('Variância')
plt.ylabel('Quantidade de Questões')

plt.tight_layout()

plt.savefig(
    os.path.join(
        PASTA_SAIDA,
        'histograma_variancias.png'
    ),
    dpi=300
)

plt.close()

# =====================================================
# TOP 30 QUESTÕES MAIS DISCRIMINATIVAS
# =====================================================

top30 = variancias_df.head(30)

plt.figure(figsize=(12, 8))

sns.barplot(
    data=top30,
    x='variancia',
    y='questao'
)

plt.title(
    '30 Questões com Maior Variância'
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        PASTA_SAIDA,
        'top30_variancias.png'
    ),
    dpi=300
)

plt.close()

# =====================================================
# ESTATÍSTICAS GERAIS
# =====================================================

estatisticas = pd.DataFrame({
    'quantidade_questoes': [len(variancias_df)],
    'variancia_media': [variancias_df['variancia'].mean()],
    'variancia_maxima': [variancias_df['variancia'].max()],
    'variancia_minima': [variancias_df['variancia'].min()]
})

estatisticas.to_csv(
    os.path.join(
        PASTA_SAIDA,
        'estatisticas_variancia.csv'
    ),
    index=False,
    encoding='utf-8-sig'
)

print("\nTop 10 questões com maior variância:")
print(
    variancias_df[
        ['questao', 'variancia', 'taxa_acerto']
    ].head(10)
)