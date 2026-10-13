"""
Análise das regras da mineração conjunta (habilidades + socioeconômico) do Cluster 1.

Reproduz todos os números e tabelas da seção de mineração conjunta:
  1) resumo por área e direção (Tabela conj_resumo)
  2) estatísticas por habilidade nas regras perfil -> habilidade
     (Tabelas conj_hab e conj_hab_completa), com a taxa de acerto no cluster
  3) correlação de Spearman entre taxa de acerto e lift médio
  4) consequente único x composto (mediana do lift e verificação de que
     toda habilidade de consequente composto também aparece como único)
  5) lift das regras com um único fator no antecedente (Tabela conj_fatores)
  6) melhor regra (maior lift) de cada habilidade
  7) regras habilidade -> perfil (Tabela conj_hab_perfil) e habilidades
     isoladas que mais indicam cada item
  8) comparação entre confiança mínima de 50% e 70% (Tabela conj_confianca)

Entrada: os recortes RA_SOCIO_HAB_{area}_CLUSTER_1_RECORTE.csv (regras
socio -> hab e hab -> socio) e, só para o total de regras, os arquivos
completos RA_SOCIO_HAB_{area}_CLUSTER_1.csv.
Saída: um CSV por análise na pasta PASTA_SAIDA.

A taxa de acerto de cada habilidade no cluster é obtida das próprias regras:
nas regras perfil -> habilidade, confiança / lift = suporte do consequente,
que é a proporção de participantes do cluster que acertaram a habilidade.
"""

import os
import pandas as pd
from scipy.stats import spearmanr

PASTA = "resultados_fpgrowth"
PASTA_SAIDA = "analise_conjunta"
AREAS = ['CN', 'MT', 'LC', 'CH']
CLUSTER_ID = '1'
SEP = ';'

CONF_LIMIARES = [0.5, 0.7]
MIN_REGRAS_TABELA = 10   # mínimo de regras para a habilidade entrar na tabela de extremos
N_TOPO, N_BASE = 3, 2    # habilidades de maior e menor lift médio por área

FATORES = ['Renda=10-20SM', 'Renda=4-10SM', 'OcupMae=G5NivelSup', 'OcupPai=G5NivelSup',
           'EscMae=PosComp', 'EscPai=PosComp', 'Escola=Privada', 'CorRaca=Branca', 'LingEstr=Ing']
ITENS_PERFIL = ['Escola=Privada', 'CorRaca=Branca', 'LingEstr=Ing']

os.makedirs(PASTA_SAIDA, exist_ok=True)


def salvar(df, nome):
    caminho = os.path.join(PASTA_SAIDA, nome)
    df.to_csv(caminho, sep=SEP, index=False, decimal=',')
    print(f"  -> {caminho}")


def contar_regras(caminho):
    """Nº de regras do arquivo completo (linhas menos o cabeçalho), sem carregar na memória."""
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding='utf-8', errors='ignore') as f:
        return sum(1 for _ in f) - 1


# =========================
# LEITURA
# =========================
regras = {}
totais = {}
for area in AREAS:
    base = os.path.join(PASTA, f"RA_SOCIO_HAB_{area}_CLUSTER_{CLUSTER_ID}")
    d = pd.read_csv(base + "_RECORTE.csv", sep=SEP)
    d['socio_para_hab'] = d['antecedents'].str.contains('=')   # no recorte, antecedente com "=" é perfil
    d['n_ant'] = d['antecedents'].str.count(',') + 1
    d['n_cons'] = d['consequents'].str.count(',') + 1
    regras[area] = d
    totais[area] = contar_regras(base + ".csv")
    print(f"{area}: {len(d)} regras no recorte | total do arquivo completo: {totais[area]}")

# =========================
# 1) RESUMO POR ÁREA E DIREÇÃO
# =========================
print("\n1) Resumo por área e direção")
linhas = []
for area, d in regras.items():
    for direcao, x in [('perfil -> habilidade', d[d.socio_para_hab]),
                       ('habilidade -> perfil', d[~d.socio_para_hab])]:
        linhas.append({'area': area, 'direcao': direcao, 'total_regras_area': totais[area],
                       'n_regras': len(x), 'sup_medio': x.support.mean(),
                       'conf_media': x.confidence.mean(), 'lift_medio': x.lift.mean(),
                       'lift_maximo': x.lift.max()})
resumo = pd.DataFrame(linhas)
print(resumo.round(2).to_string(index=False))
salvar(resumo, "1_resumo_area_direcao.csv")

# =========================
# 2) ESTATÍSTICAS POR HABILIDADE (perfil -> habilidade, consequente único)
# =========================
print("\n2) Estatísticas por habilidade (consequente único)")
linhas = []
for area, d in regras.items():
    s1 = d[d.socio_para_hab & (d.n_cons == 1)].copy()
    s1['acerto'] = s1.confidence / s1.lift          # = suporte da habilidade no cluster
    for hab, g in s1.groupby('consequents'):
        linhas.append({'area': area, 'habilidade': hab, 'acerto_cluster_pct': g.acerto.mean() * 100,
                       'n_regras': len(g), 'conf_media': g.confidence.mean(),
                       'lift_medio': g.lift.mean(), 'lift_maximo': g.lift.max()})
hab = pd.DataFrame(linhas).sort_values(['area', 'lift_medio'], ascending=[True, False])
print(hab.round(2).to_string(index=False))
salvar(hab, "2_habilidades_completo.csv")

extremos = []
for area in AREAS:
    g = hab[(hab.area == area) & (hab.n_regras >= MIN_REGRAS_TABELA)].sort_values('lift_medio', ascending=False)
    n_base = min(N_BASE, max(len(g) - N_TOPO, 0))
    extremos.append(pd.concat([g.head(N_TOPO).assign(grupo='maior lift'),
                               g.tail(n_base).assign(grupo='menor lift')]))
extremos = pd.concat(extremos)
salvar(extremos, "2_habilidades_extremos.csv")

# =========================
# 3) CORRELAÇÃO ACERTO x LIFT MÉDIO
# =========================
print("\n3) Correlação de Spearman (taxa de acerto x lift médio)")
linhas = []
rho, p = spearmanr(hab.acerto_cluster_pct, hab.lift_medio)
linhas.append({'area': 'todas', 'n_habilidades': len(hab), 'spearman': rho, 'p_valor': p})
for area in AREAS:
    g = hab[hab.area == area]
    rho, p = spearmanr(g.acerto_cluster_pct, g.lift_medio)
    linhas.append({'area': area, 'n_habilidades': len(g), 'spearman': rho, 'p_valor': p})
corr = pd.DataFrame(linhas)
print(corr.round(3).to_string(index=False))
salvar(corr, "3_correlacao_acerto_lift.csv")

# =========================
# 4) CONSEQUENTE ÚNICO x COMPOSTO
# =========================
print("\n4) Consequente único x composto (perfil -> habilidade)")
linhas = []
for area, d in regras.items():
    sh = d[d.socio_para_hab]
    unicos = set(sh[sh.n_cons == 1].consequents)
    todas = {i.strip() for c in sh.consequents for i in c.split(',')}
    linhas.append({'area': area, 'n_cons_unico': (sh.n_cons == 1).sum(), 'n_cons_composto': (sh.n_cons > 1).sum(),
                   'lift_mediana_unico': sh[sh.n_cons == 1].lift.median(),
                   'lift_mediana_composto': sh[sh.n_cons > 1].lift.median(),
                   'hab_so_em_composto': ', '.join(sorted(todas - unicos)) or 'nenhuma'})
comp = pd.DataFrame(linhas)
print(comp.round(2).to_string(index=False))
salvar(comp, "4_unico_x_composto.csv")

# =========================
# 5) LIFT POR FATOR (um único fator no antecedente)
# =========================
print("\n5) Lift das regras com um único fator no antecedente")
um_fator = pd.concat([d[d.socio_para_hab & (d.n_cons == 1) & (d.n_ant == 1)].assign(area=a)
                      for a, d in regras.items()])
fatores = (um_fator.pivot_table(index=['area', 'consequents'], columns='antecedents', values='lift')
           .reindex(columns=[f for f in FATORES if f in um_fator.antecedents.unique()])
           .reset_index().rename(columns={'consequents': 'habilidade'}))
print(fatores.round(2).to_string(index=False))
salvar(fatores, "5_lift_por_fator.csv")

# =========================
# 6) MELHOR REGRA DE CADA HABILIDADE
# =========================
print("\n6) Regra de maior lift de cada habilidade")
melhores = []
for area, d in regras.items():
    s1 = d[d.socio_para_hab & (d.n_cons == 1)]
    melhores.append(s1.sort_values('lift', ascending=False).groupby('consequents').head(1).assign(area=area))
melhores = pd.concat(melhores)[['area', 'consequents', 'antecedents', 'support', 'confidence', 'lift']]
print(melhores.round(3).to_string(index=False))
salvar(melhores, "6_melhor_regra_por_habilidade.csv")

# =========================
# 7) HABILIDADE -> PERFIL
# =========================
print("\n7) Regras habilidade -> perfil (um item socioeconômico no consequente)")
linhas, isoladas = [], []
for area, d in regras.items():
    h1 = d[~d.socio_para_hab & (d.n_cons == 1)]
    for item in ITENS_PERFIL:
        g = h1[h1.consequents == item]
        linhas.append({'area': area, 'consequente': item,
                       'proporcao_no_cluster_pct': (g.confidence / g.lift).mean() * 100 if len(g) else None,
                       'n_regras': len(g), 'conf_media': g.confidence.mean(),
                       'lift_medio': g.lift.mean(), 'lift_maximo': g.lift.max()})
        isoladas.append(g[g.n_ant == 1].sort_values('lift', ascending=False).head(5)
                        .assign(area=area)[['area', 'antecedents', 'consequents', 'support', 'confidence', 'lift']])
hp = pd.DataFrame(linhas)
print(hp.round(2).to_string(index=False))
salvar(hp, "7_habilidade_para_perfil.csv")
iso = pd.concat(isoladas)
print(iso.round(3).to_string(index=False))
salvar(iso, "7_habilidades_isoladas_para_perfil.csv")

# =========================
# 8) CONFIANÇA 50% x 70%
# =========================
print("\n8) Comparação de limiares de confiança")
linhas, perdidas = [], []
for area, d in regras.items():
    for lim in CONF_LIMIARES:
        x = d[d.confidence >= lim]
        xs, xh = x[x.socio_para_hab], x[~x.socio_para_hab]
        linhas.append({'area': area, 'conf_minima': lim, 'regras_perfil_hab': len(xs),
                       'habilidades_consequentes': xs[xs.n_cons == 1].consequents.nunique(),
                       'lift_medio_perfil_hab': xs.lift.mean(), 'regras_hab_perfil': len(xh),
                       'regras_hab_escola_privada': xh.consequents.str.contains('Escola=Privada').sum()})
    s1 = d[d.socio_para_hab & (d.n_cons == 1)]
    min_lim = min(CONF_LIMIARES)
    max_lim = max(CONF_LIMIARES)
    perdem = set(s1[s1.confidence >= min_lim].consequents) - set(s1[s1.confidence >= max_lim].consequents)
    perdidas.append({'area': area, f'habilidades_que_somem_com_{int(max_lim*100)}': ', '.join(sorted(perdem))})
conf = pd.DataFrame(linhas)
print(conf.round(2).to_string(index=False))
salvar(conf, "8_comparacao_confianca.csv")
print(pd.DataFrame(perdidas).to_string(index=False))
salvar(pd.DataFrame(perdidas), "8_habilidades_perdidas_confianca.csv")

print("\nAnálise concluída.")