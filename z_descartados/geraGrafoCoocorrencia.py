import pandas as pd
import networkx as nx
from itertools import combinations

# =====================================================
# ARQUIVO
# =====================================================
ARQUIVO = "itemsets_frequentes.csv"

# =====================================================
# LEITURA
# =====================================================
df = pd.read_csv(ARQUIVO)

# Converte string para lista
df["itemsets"] = df["itemsets"].apply(
    lambda x: [i.strip() for i in x.split(",")]
)

# =====================================================
# GRAFO
# =====================================================
G = nx.Graph()

for itens in df["itemsets"]:

    # adiciona nós
    for item in itens:
        G.add_node(item)

    # adiciona arestas
    for a, b in combinations(sorted(itens), 2):

        if G.has_edge(a, b):
            G[a][b]["weight"] += 1
        else:
            G.add_edge(a, b, weight=1)

print(f"Nós: {G.number_of_nodes()}")
print(f"Arestas: {G.number_of_edges()}")


arestas = []

for u, v, d in G.edges(data=True):
    arestas.append({
        "Origem": u,
        "Destino": v,
        "Peso": d["weight"]
    })

arestas = (
    pd.DataFrame(arestas)
      .sort_values("Peso", ascending=False)
)

arestas.to_csv(
    "grafo_coocorrencia.csv",
    index=False
)

print(arestas.head(20))

nx.write_graphml(
    G,
    "grafo_coocorrencia.graphml"
)

# Grau ponderado
grau = dict(G.degree(weight="weight"))

# Grau simples
grau_simples = dict(G.degree())

resultado = pd.DataFrame({
    "Habilidade": list(grau.keys()),
    "Grau": [grau_simples[i] for i in grau],
    "Peso_Total": [grau[i] for i in grau]
})

resultado = resultado.sort_values(
    "Peso_Total",
    ascending=False
)

print(resultado)

resultado.to_csv(
    "metricas_grafo.csv",
    index=False
)

centralidade = nx.betweenness_centrality(
    G,
    weight="weight"
)

resultado = pd.DataFrame({
    "Habilidade": list(centralidade.keys()),
    "Betweenness": list(centralidade.values())
})

resultado = resultado.sort_values(
    "Betweenness",
    ascending=False
)

print(resultado)

resultado.to_csv(
    "betweenness.csv",
    index=False
)