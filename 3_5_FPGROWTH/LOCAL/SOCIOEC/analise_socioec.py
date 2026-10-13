"""
Resumo das regras socioeconômicas por cluster e recorte das regras com NOTA.

1) Para cada arquivo: nº de regras, suporte médio, confiança média,
   lift médio e lift máximo.
2) Para cada arquivo: seleciona as regras em que a variável NOTA aparece
   (no antecedente ou no consequente) e salva em um novo CSV.
"""

import pandas as pd

# --------------------------------------------------------------------------
# Arquivos
# --------------------------------------------------------------------------
ARQUIVOS = {
    0: 'RA_SOCIOEC_CLUSTER_0.csv',
    1: 'RA_SOCIOEC_CLUSTER_1.csv',
    2: 'RA_SOCIOEC_CLUSTER_2.csv',
    3: 'RA_SOCIOEC_CLUSTER_3.csv',
}
SUFIXO_SAIDA = '_NOTA'   # RA_SOCIOEC_CLUSTER_0.csv -> RA_SOCIOEC_CLUSTER_0_NOTA.csv
SEP = ';'
VARIAVEL = 'NOTA'


def tem_variavel(itens, variavel):
    """True se algum item do lado da regra ('Var=valor, Var=valor') é da variável."""
    return any(item.strip().split('=')[0] == variavel
               for item in str(itens).split(','))


resumo = []
for cluster, caminho in ARQUIVOS.items():
    regras = pd.read_csv(caminho, sep=SEP)

    # 1) estatísticas do arquivo
    resumo.append({
        'cluster': cluster,
        'n_regras': len(regras),
        'suporte_medio': regras['support'].mean(),
        'confianca_media': regras['confidence'].mean(),
        'lift_medio': regras['lift'].mean(),
        'lift_max': regras['lift'].max(),
    })

    # 2) recorte das regras com NOTA
    com_nota = (regras['antecedents'].apply(tem_variavel, variavel=VARIAVEL)
                | regras['consequents'].apply(tem_variavel, variavel=VARIAVEL))
    regras_nota = regras[com_nota]
    saida = caminho.replace('.csv', f'{SUFIXO_SAIDA}.csv')
    regras_nota.to_csv(saida, sep=SEP, index=False)
    print(f'Cluster {cluster}: {len(regras_nota)} regras com {VARIAVEL} -> {saida}')

resumo = pd.DataFrame(resumo)
print()
print(resumo.to_string(index=False, float_format=lambda x: f'{x:.4f}'))