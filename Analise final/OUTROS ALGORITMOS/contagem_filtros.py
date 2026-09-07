"""
Script de instrumentação da etapa de limpeza e pré-processamento (Seção 4.3).

Adaptado de `filtraTodosParametros` / `filtraTodosParametrosChunk`. A função original
aplica todos os critérios de exclusão de uma só vez, em uma única máscara booleana —
por isso não é possível, a partir dela, saber quantos registros cada critério
individualmente elimina. Este script decompõe a mesma lógica na mesma ordem em que
os critérios aparecem no arquivo original de filtragem (presença -> primeira
aplicação/cor regular -> não treineiro -> redação válida -> notas > 0 -> tipo de
escola respondido), mas aplicando-os de forma progressiva: cada critério só é
avaliado sobre quem já passou pelos critérios anteriores (a base vai efetivamente
encolhendo a cada etapa, em vez de cada máscara ser calculada sobre a base inteira
e combinada no final).

USO:
    python contagem_filtros.py MICRODADOS_ENEM_2023.csv

Saída:
    - impressão no console de uma tabela em cascata (waterfall)
    - um arquivo `cascata_filtros.csv` com colunas: etapa, n_remanescente, n_removido_nesta_etapa
      pronto para alimentar `figura_fluxo_selecao.py`

Observação: mantém leitura em chunks (mesmo padrão das funções *_Chunk do script
original) porque o arquivo bruto de microdados nacionais tem ~4 milhões de linhas.
"""

import sys
import pandas as pd

CHUNKSIZE = 300_000

# Códigos de prova da primeira aplicação, por área (mesmos códigos usados em
# filtraTodosParametros: cobrem juntos as cores azul, amarela, rosa, branca e cinza).
CO_CN_AP1 = [1221, 1222, 1223, 1224]
CO_CH_AP1 = [1191, 1192, 1193, 1194]
CO_LC_AP1 = [1201, 1202, 1203, 1204]
CO_MT_AP1 = [1211, 1212, 1213, 1214]

COLUNAS_NECESSARIAS = [
    "TP_PRESENCA_CN", "TP_PRESENCA_CH", "TP_PRESENCA_LC", "TP_PRESENCA_MT",
    "CO_PROVA_CN", "CO_PROVA_CH", "CO_PROVA_LC", "CO_PROVA_MT",
    "IN_TREINEIRO", "TP_STATUS_REDACAO",
    "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO",
    "TP_ESCOLA",
]

# Cada etapa é (rótulo, função que recebe o chunk e devolve a máscara booleana
# **apenas daquele critério**, aplicada apenas sobre quem já sobreviveu às etapas
# anteriores). A ordem segue a Seção 4.3: presença -> primeira aplicação/cor
# regular -> treineiro -> redação válida -> notas > 0 -> tipo de escola respondido.
ETAPAS = [
    ("Base bruta (sem filtro)", lambda c: pd.Series(True, index=c.index)),
    ("Presença nos dois dias (4 áreas)", lambda c: (
        (c["TP_PRESENCA_CN"] == 1) & (c["TP_PRESENCA_CH"] == 1) &
        (c["TP_PRESENCA_LC"] == 1) & (c["TP_PRESENCA_MT"] == 1)
    )),
    ("Primeira aplicação / cor regular da prova", lambda c: (
        c["CO_PROVA_CN"].isin(CO_CN_AP1) & c["CO_PROVA_CH"].isin(CO_CH_AP1) &
        c["CO_PROVA_LC"].isin(CO_LC_AP1) & c["CO_PROVA_MT"].isin(CO_MT_AP1)
    )),
    ("Não treineiro", lambda c: c["IN_TREINEIRO"] == 0),
    ("Redação válida (TP_STATUS_REDACAO == 1)", lambda c: c["TP_STATUS_REDACAO"] == 1.0),
    ("Notas > 0 em todas as provas e na redação", lambda c: (
        (c["NU_NOTA_CN"] > 0.0) & (c["NU_NOTA_CH"] > 0.0) &
        (c["NU_NOTA_LC"] > 0.0) & (c["NU_NOTA_MT"] > 0.0) &
        (c["NU_NOTA_REDACAO"] > 0.0)
    )),
    ("Tipo de escola respondido (TP_ESCOLA > 1)", lambda c: c["TP_ESCOLA"] > 1),
]


def main(caminho_csv):
    contagens = [0] * len(ETAPAS)

    leitor = pd.read_csv(
        caminho_csv,
        encoding="latin1",
        sep=";",
        usecols=lambda col: col in COLUNAS_NECESSARIAS,
        chunksize=CHUNKSIZE,
    )

    for i, chunk in enumerate(leitor, start=1):
        print(f"Processando chunk {i}...", file=sys.stderr)
        chunk_atual = chunk
        for idx, (rotulo, funcao_criterio) in enumerate(ETAPAS):
            if idx > 0:
                # Cada critério é avaliado apenas sobre quem sobreviveu aos
                # anteriores — filtro progressivo, e não uma máscara combinada
                # calculada de uma vez sobre a base inteira.
                chunk_atual = chunk_atual[funcao_criterio(chunk_atual)]
            contagens[idx] += len(chunk_atual)

    linhas = []
    anterior = None
    print("\n" + "=" * 78)
    print(f"{'Etapa':52s} {'N remanescente':>15s} {'N removido':>10s}")
    print("=" * 78)
    for (rotulo, _), n in zip(ETAPAS, contagens):
        removido = "-" if anterior is None else anterior - n
        print(f"{rotulo:52s} {n:15,d} {removido if removido == '-' else f'{removido:,d}':>10s}")
        linhas.append({
            "etapa": rotulo,
            "n_remanescente": n,
            "n_removido_nesta_etapa": None if anterior is None else anterior - n,
        })
        anterior = n
    print("=" * 78)

    pd.DataFrame(linhas).to_csv("cascata_filtros.csv", index=False)
    print("\nSalvo em cascata_filtros.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python contagem_filtros.py MICRODADOS_ENEM_2023.csv")
        sys.exit(1)
    main(sys.argv[1])