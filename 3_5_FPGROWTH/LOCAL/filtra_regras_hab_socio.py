"""
Recorte das regras socio -> hab e hab -> socio.

Para cada área, lê RA_SOCIO_HAB_{area}_CLUSTER_1.csv e mantém apenas as
regras com antecedente só socioeconômico e consequente só habilidades, ou
o inverso. Salva em RA_SOCIO_HAB_{area}_CLUSTER_1_RECORTE.csv.
"""

import os
import pandas as pd

PASTA = "resultados_fpgrowth"
AREAS = ['CN', 'MT', 'LC', 'CH']
CLUSTER_ID = '1'
SEP = ';'


def eh_item_socio(item):
    # Itens categóricos têm "=" (ex.: Renda=0-2SM); habilidades não (ex.: CH_H7).
    return '=' in item


def tipo_lado(texto):
    itens = [i.strip() for i in texto.split(',')]
    n_socio = sum(eh_item_socio(i) for i in itens)
    if n_socio == len(itens):
        return 'SOCIO'
    if n_socio == 0:
        return 'HAB'
    return 'MISTO'


for area in AREAS:
    caminho = os.path.join(PASTA, f"RA_SOCIO_HAB_{area}_CLUSTER_{CLUSTER_ID}.csv")
    if not os.path.exists(caminho):
        print(f"{area}: arquivo não encontrado ({caminho}), pulando.")
        continue

    regras = pd.read_csv(caminho, sep=SEP)
    tipo_ant = regras['antecedents'].apply(tipo_lado)
    tipo_cons = regras['consequents'].apply(tipo_lado)

    socio_hab = (tipo_ant == 'SOCIO') & (tipo_cons == 'HAB')
    hab_socio = (tipo_ant == 'HAB') & (tipo_cons == 'SOCIO')
    recorte = regras[socio_hab | hab_socio].sort_values('lift', ascending=False)

    saida = caminho.replace('.csv', '_RECORTE.csv')
    recorte.to_csv(saida, sep=SEP, index=False)
    print(f"{area}: {len(regras)} regras -> {len(recorte)} no recorte "
          f"(socio -> hab: {socio_hab.sum()} | hab -> socio: {hab_socio.sum()}) -> {saida}")