"""
Prepara a base do Cluster 1 para o painel interativo no Power BI.

Usa a base já remapeada (colunas renomeadas e respostas com rótulos curtos,
ex.: Escola=Privada, EscPai=PosComp, Renda=0-2SM).

Gera três CSVs:
  perfis.csv       -> uma linha por combinação dos 8 atributos socioeconômicos, com o nº de participantes
  acertos.csv      -> nº de participantes que acertaram cada habilidade, por combinação
  habilidades.csv  -> dimensão das habilidades (área, número, ordem para o eixo X)

A base é agregada por combinação de atributos, de modo que o Power BI recebe
algumas dezenas de milhares de perfis em vez de ~412 mil participantes.
"""
import re
import pandas as pd

# ---------------------------------------------------------------- configuração
ARQUIVO = "M_FTM_C_R.csv"
SEP = ","
ENCODING = "latin-1"
COL_CLUSTER = "CLUSTER"
CLUSTER = 1
AREAS = ["CN", "CH", "LC", "MT"]
NOMES_AREAS = {"CN": "Ciências da Natureza", "CH": "Ciências Humanas",
               "LC": "Linguagens e Códigos", "MT": "Matemática"}

# os 8 atributos da mineração conjunta, já com os nomes do remapeamento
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
    df = df[df[COL_CLUSTER] == CLUSTER].drop(columns=COL_CLUSTER)

    # agregação por combinação de atributos
    grupos = df.groupby(ATRIBUTOS, dropna=False)
    agg = pd.concat([grupos.size().rename("n"), grupos[cols_hab].sum()], axis=1)
    agg = pd.concat([agg.index.to_frame(index=False), agg.reset_index(drop=True)], axis=1)
    agg = pd.concat([pd.Series(range(1, len(agg) + 1), name="perfil_id"), agg], axis=1)

    agg[["perfil_id", *ATRIBUTOS, "n"]].to_csv("perfis.csv", index=False, encoding="utf-8-sig")

    acertos = agg.melt(id_vars="perfil_id", value_vars=cols_hab,
                       var_name="habilidade", value_name="acertos")
    acertos = acertos[acertos["acertos"] > 0]
    acertos.to_csv("acertos.csv", index=False, encoding="utf-8-sig")

    dim = pd.DataFrame({"habilidade": cols_hab})
    dim["area"] = dim["habilidade"].str.split("_").str[0].map(NOMES_AREAS)
    dim["sigla_area"] = dim["habilidade"].str.split("_").str[0]
    dim["rotulo"] = dim["habilidade"].str.split("_").str[1]
    dim["numero"] = dim["rotulo"].str[1:].astype(int)
    dim.to_csv("habilidades.csv", index=False, encoding="utf-8-sig")

    print(f"participantes: {len(df):,} | perfis: {len(agg):,} | linhas em acertos: {len(acertos):,}")