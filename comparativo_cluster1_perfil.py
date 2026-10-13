"""
Acerto por habilidade no Cluster 1 e no perfil EscPai=PosComp, OcupMae=G5NivelSup,
e a diferença entre os dois (em pontos percentuais), calculados a partir da base completa.

Passos:
  1. lê a base remapeada (M_FTM_C_R.csv);
  2. filtra os participantes do Cluster 1 e calcula a média de acerto de cada habilidade;
  3. filtra, dentro do Cluster 1, os participantes do perfil e calcula a média de acerto;
  4. calcula a diferença perfil - cluster.
"""
import re
import pandas as pd

# ---------------------------------------------------------------- configuração
ARQUIVO = "M_FTM_C_R.csv"
SEP = ","
ENCODING = "latin-1"
COL_CLUSTER = "CLUSTER"
CLUSTER = 1
PERFIL = {"EscPai": "PosComp", "OcupMae": "G5NivelSup"}
SAIDA = "diferenca_cluster1_perfil_pais.csv"
AREAS = ["CN", "CH", "LC", "MT"]


def ordem(col):
    area, num = re.match(r"^([A-Z]+)_H(\d+)$", col).groups()
    return AREAS.index(area), int(num)


if __name__ == "__main__":
    # 1. leitura (só as colunas necessárias)
    cabecalho = pd.read_csv(ARQUIVO, sep=SEP, encoding=ENCODING, nrows=0).columns.str.strip()
    habilidades = sorted([c for c in cabecalho
                          if re.match(r"^[A-Z]+_H\d+$", c) and c.split("_")[0] in AREAS], key=ordem)
    faltando = [c for c in [COL_CLUSTER, *PERFIL] if c not in cabecalho]
    if faltando or not habilidades:
        raise ValueError(f"Colunas não encontradas: {faltando or 'habilidades'}. "
                         f"Colunas lidas: {list(cabecalho)[:15]}")

    df = pd.read_csv(ARQUIVO, sep=SEP, encoding=ENCODING,
                     usecols=lambda c: c.strip() in [COL_CLUSTER, *PERFIL, *habilidades])
    df.columns = df.columns.str.strip()

    # 2. Cluster 1
    cluster = df[pd.to_numeric(df[COL_CLUSTER], errors="coerce") == CLUSTER]
    acerto_cluster = cluster[habilidades].mean() * 100

    # 3. perfil dentro do Cluster 1
    mascara = pd.Series(True, index=cluster.index)
    for coluna, valor in PERFIL.items():
        mascara &= cluster[coluna].astype(str).str.strip() == valor
    perfil = cluster[mascara]
    acerto_perfil = perfil[habilidades].mean() * 100

    # 4. diferença
    saida = pd.DataFrame({
        "habilidade": habilidades,
        "acerto_cluster1": acerto_cluster.values,
        "acerto_perfil": acerto_perfil.values,
        "diferenca_pp": (acerto_perfil - acerto_cluster).values,
    }).round(2)

    saida.to_csv(SAIDA, sep=";", index=False, encoding="utf-8-sig")
    print(f"participantes no Cluster 1: {len(cluster):,} | no perfil: {len(perfil):,} "
          f"({len(perfil) / len(cluster):.2%})")
    print(f"{len(saida)} habilidades | arquivo: {SAIDA}")