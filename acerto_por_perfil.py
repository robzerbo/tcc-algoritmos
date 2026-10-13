"""
Taxa de acerto em todas as habilidades para todas as combinações de
atributos socioeconômicos do Cluster 1.

Um "perfil" é uma combinação de valores de 1 ou mais atributos, no mesmo
formato do antecedente das regras (ex.: 'EscPai=PosComp, OcupMae=G5NivelSup').
Para cada perfil, calcula a proporção de participantes que acertaram cada
uma das habilidades.

O número de combinações possíveis passa de 1,5 milhão, a maioria com
pouquíssimos participantes. Por isso, assim como no FP-Growth, só são
mantidos os perfis com suporte mínimo (SUPORTE_MIN), e as combinações são
geradas por níveis, estendendo apenas os perfis que já atingiram esse
suporte (um perfil com mais atributos nunca tem mais participantes que
os perfis contidos nele).

Saída (CSV, separador ';'): uma linha por perfil, com
  perfil, n_atributos, participantes, suporte e uma coluna por habilidade.
A primeira linha ('Cluster 1') traz a taxa de acerto do cluster inteiro.
"""
import re
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- configuração
ARQUIVO = "M_FTM_C_R.csv"
SEP = ","
ENCODING = "latin-1"
COL_CLUSTER = "CLUSTER"
CLUSTER = 1
SUPORTE_MIN = 0.03          # mesmo suporte da mineração conjunta
MAX_ATRIBUTOS = None        # None = sem limite; ex.: 4 para perfis de até 4 atributos
SAIDA = "acerto_por_perfil_cluster1.csv"

AREAS = ["CN", "CH", "LC", "MT"]
ATRIBUTOS = ["Escola", "LingEstr", "CorRaca", "Renda",
             "EscPai", "EscMae", "OcupPai", "OcupMae"]


def colunas_habilidades(colunas, area):
    padrao = re.compile(rf"^{area}_H(\d+)$")
    cols = [c for c in colunas if padrao.match(c)]
    return sorted(cols, key=lambda c: int(padrao.match(c).group(1)))


if __name__ == "__main__":
    cabecalho = pd.read_csv(ARQUIVO, sep=SEP, encoding=ENCODING, nrows=0).columns
    cols_hab = [c for a in AREAS for c in colunas_habilidades(cabecalho, a)]
    df = pd.read_csv(ARQUIVO, sep=SEP, encoding=ENCODING,
                     usecols=[COL_CLUSTER, *ATRIBUTOS, *cols_hab])
    df = df[df[COL_CLUSTER] == CLUSTER]

    # agrega os participantes por combinação completa dos 8 atributos;
    # todo perfil é a soma de algumas dessas combinações
    grupos = df.groupby(ATRIBUTOS, dropna=False)
    n = grupos.size().to_numpy()
    acertos = grupos[cols_hab].sum().to_numpy(dtype=np.int64)
    valores = grupos.size().index.to_frame(index=False)

    total = len(df)
    n_min = SUPORTE_MIN * total
    print(f"participantes no cluster: {total:,} | suporte mínimo: {n_min:,.0f} participantes")

    # máscara de cada item 'atributo=valor'
    itens = []  # (índice do atributo, rótulo do item, máscara)
    for i, atr in enumerate(ATRIBUTOS):
        for v in valores[atr].dropna().unique():
            itens.append((i, f"{atr}={v}", (valores[atr] == v).to_numpy()))

    linhas = [("Cluster 1", 0, total, acertos.sum(axis=0))]

    # nível 1
    nivel = []
    for i, rotulo, mascara in itens:
        n_p = n[mascara].sum()
        if n_p >= n_min:
            nivel.append((i, [rotulo], mascara))
            linhas.append((rotulo, 1, n_p, acertos[mascara].sum(axis=0)))

    # níveis seguintes: estende cada perfil só com atributos posteriores ao último usado
    k = 1
    while nivel and (MAX_ATRIBUTOS is None or k < MAX_ATRIBUTOS):
        k += 1
        proximo = []
        for ultimo, rotulos, mascara in nivel:
            for i, rotulo, mascara_item in itens:
                if i <= ultimo:
                    continue
                m = mascara & mascara_item
                n_p = n[m].sum()
                if n_p >= n_min:
                    proximo.append((i, rotulos + [rotulo], m))
                    linhas.append((", ".join(rotulos + [rotulo]), k, n_p, acertos[m].sum(axis=0)))
        print(f"perfis com {k} atributos: {len(proximo):,}")
        nivel = proximo

    perfis = pd.DataFrame([l[:3] for l in linhas], columns=["perfil", "n_atributos", "participantes"])
    perfis["suporte"] = perfis["participantes"] / total
    taxas = np.vstack([l[3] for l in linhas]) / perfis["participantes"].to_numpy()[:, None]
    saida = pd.concat([perfis, pd.DataFrame(taxas, columns=cols_hab)], axis=1).round(4)

    saida.to_csv(SAIDA, sep=";", index=False, encoding="utf-8-sig")
    print(f"perfis gerados: {len(saida) - 1:,} | arquivo: {SAIDA}")