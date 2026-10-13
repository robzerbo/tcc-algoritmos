"""
Taxa de acerto de cada habilidade no Cluster 1, calculada direto da base.

Usa a mesma base e a mesma binarização da mineração (coluna '1' = acerto na
habilidade). Se existir o CSV de estatísticas por habilidade gerado por
analise_mineracao_conjunta.py, compara as duas taxas lado a lado.
"""

import os
import pandas as pd

ARQUIVO = "M_FTM_C_R.csv"
ENCODING = 'latin1'
COLUNA_CLUSTER = "CLUSTER"
CLUSTER_ID = '1'
AREAS = ['CN', 'MT', 'LC', 'CH']
SAIDA = "taxa_acerto_habilidades_cluster1.csv"
ARQ_ANALISE = os.path.join("analise_conjunta", "2_habilidades_completo.csv")

# lê só o cabeçalho para descobrir as colunas de habilidades
colunas = pd.read_csv(ARQUIVO, encoding=ENCODING, nrows=0).columns
cols_hab = [c for c in colunas if c[:3] in tuple(f"{a}_" for a in AREAS) and '_H' in c]

df = pd.read_csv(ARQUIVO, encoding=ENCODING, dtype=str,
                 usecols=[COLUNA_CLUSTER] + cols_hab, low_memory=False)
df = df[df[COLUNA_CLUSTER] == CLUSTER_ID]
print(f"Cluster {CLUSTER_ID}: {len(df)} participantes | {len(cols_hab)} habilidades")

taxa = pd.DataFrame({
    'habilidade': cols_hab,
    'area': [c[:2] for c in cols_hab],
    'acerto_cluster_pct': [df[c].eq('1').mean() * 100 for c in cols_hab],
})
taxa['num'] = taxa.habilidade.str.split('_H').str[1].astype(int)
taxa = taxa.sort_values(['area', 'num']).drop(columns='num')

if os.path.exists(ARQ_ANALISE):
    analise = pd.read_csv(ARQ_ANALISE, sep=';', decimal=',')[['habilidade', 'acerto_cluster_pct']]
    taxa = taxa.merge(analise.rename(columns={'acerto_cluster_pct': 'acerto_pelas_regras_pct'}),
                      on='habilidade', how='left')
    taxa['diferenca'] = taxa.acerto_cluster_pct - taxa.acerto_pelas_regras_pct
    print(f"Maior diferença absoluta entre base e regras: {taxa.diferenca.abs().max():.6f}")

print(taxa.round(2).to_string(index=False))
taxa.to_csv(SAIDA, sep=';', decimal=',', index=False)
print(f"Arquivo salvo: {SAIDA}")