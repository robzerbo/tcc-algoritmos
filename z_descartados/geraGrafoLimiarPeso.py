import pandas as pd
import networkx as nx
from itertools import combinations

# =====================================================
# CONFIGURAÇÕES
# =====================================================

ARQUIVO = "itemsets_frequentes.csv"

# limiares mínimos de peso da aresta
LIMIARES = [1, 5, 10, 20, 50, 100]

# =====================================================
# LEITURA
# =====================================================

df = pd.read_csv(ARQUIVO)

df["itemsets"] = df["itemsets"].apply(
    lambda x: [i.strip() for i in x.split(",")]
)

# =====================================================
# GRAFO COMPLETO
# =====================================================

G = nx.Graph()

for itens in df["itemsets"]:

    for item in itens:
        G.add_node(item)

    for a, b in combinations(sorted(itens), 2):

        if G.has_edge(a, b):
            G[a][b]["weight"] += 1
        else:
            G.add_edge(a, b, weight=1)

print("===================================")
print("GRAFO ORIGINAL")
print("===================================")
print(f"Nós     : {G.number_of_nodes()}")
print(f"Arestas : {G.number_of_edges()}")

# =====================================================
# ANÁLISE PARA CADA LIMIAR
# =====================================================

estatisticas = []

for limite in LIMIARES:

    G2 = nx.Graph()

    G2.add_nodes_from(G.nodes())

    for u, v, d in G.edges(data=True):

        if d["weight"] >= limite:
            G2.add_edge(u, v, weight=d["weight"])

    # remove nós isolados
    isolados = list(nx.isolates(G2))
    G2.remove_nodes_from(isolados)

    componentes = list(nx.connected_components(G2))

    maior = max(componentes, key=len) if componentes else []

    print("\n===================================")
    print(f"LIMIAR >= {limite}")
    print("===================================")

    print(f"Nós...............: {G2.number_of_nodes()}")
    print(f"Arestas...........: {G2.number_of_edges()}")
    print(f"Componentes.......: {len(componentes)}")
    print(f"Maior componente..: {len(maior)}")

    densidade = nx.density(G2)

    print(f"Densidade.........: {densidade:.3f}")

    estatisticas.append({
        "Limiar": limite,
        "Nos": G2.number_of_nodes(),
        "Arestas": G2.number_of_edges(),
        "Componentes": len(componentes),
        "Maior_Componente": len(maior),
        "Densidade": densidade
    })

    # exporta para Gephi
    nx.write_graphml(
        G2,
        f"grafo_limiar_{limite}.graphml"
    )

    arestas = []

    for u, v, d in G2.edges(data=True):

        arestas.append({
            "Origem": u,
            "Destino": v,
            "Peso": d["weight"]
        })

    pd.DataFrame(arestas).to_csv(
        f"arestas_limiar_{limite}.csv",
        index=False
    )

# =====================================================
# RESUMO
# =====================================================

estatisticas = pd.DataFrame(estatisticas)

print("\n\n====================")
print("RESUMO")
print("====================")

print(estatisticas)

estatisticas.to_csv(
    "estatisticas_grafos.csv",
    index=False
)

from networkx.algorithms.community import louvain_communities

comunidades = louvain_communities(
    G2,
    weight="weight",
    seed=42
)

print(f"Comunidades.......: {len(comunidades)}")

for i, comunidade in enumerate(comunidades, start=1):
    print(f"\nComunidade {i} ({len(comunidade)} nós)")
    print(sorted(comunidade))