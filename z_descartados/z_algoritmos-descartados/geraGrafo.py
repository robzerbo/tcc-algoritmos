import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import ast

BASE = 'regras_associacao_NU_NOTA'

df = pd.read_csv(
    BASE+".csv", 
    sep=";"
)

def plotar_grafo_bonito(G):
    plt.figure(figsize=(16, 12))

    # -------------------------
    # 📍 Layout (melhor)
    # -------------------------
    pos = nx.spring_layout(G, k=5.0, iterations=100, seed=42)

    # -------------------------
    # 🎨 Cores por área
    # -------------------------
    def cor_no(no):
        if no.startswith("CH"):
            return "#1f77b4"  # azul
        elif no.startswith("LC"):
            return "#ff7f0e"  # laranja
        elif no.startswith("CN"):
            return "#2ca02c"  # verde
        else:
            return "#c90d0d"  # vermelho

    node_colors = [cor_no(n) for n in G.nodes()]

    # -------------------------
    # 📏 Tamanho dos nós (importância)
    # -------------------------
    # degrees = dict(G.degree())
    # node_sizes = [degrees[n] * 200 for n in G.nodes()]

    # -------------------------
    # 🔗 Arestas (peso = lift)
    # -------------------------
    edges = G.edges(data=True)
    weights = [d['weight'] for (_, _, d) in edges]

    max_w = max(weights) if weights else 1
    widths = [w / max_w * 4 for w in weights]

    # -------------------------
    # 🎨 Desenho
    # -------------------------
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=800,
        alpha=0.9
    )

    nx.draw_networkx_edges(
        G, pos,
        width=widths,
        alpha=0.4
    )

    nx.draw_networkx_labels(
        G, pos,
        font_size=8,
        font_family="sans-serif"
    )

    # -------------------------
    # 🧾 Legenda manual
    # -------------------------
    from matplotlib.lines import Line2D

    legenda = [
        Line2D([0], [0], marker='o', color='w', label='CH (Humanas)', markerfacecolor='#1f77b4', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='LC (Linguagens)', markerfacecolor='#ff7f0e', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='CN (Natureza)', markerfacecolor='#2ca02c', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='MT (Matemática)', markerfacecolor='#c90d0d', markersize=10),
    ]

    plt.legend(handles=legenda, loc='upper right')

    plt.title("Grafo de Regras de Associação por Questão", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def gerar_grafo_regras(
    df,
    min_support=0.5,
    min_confidence=0.7,
    min_lift=1.08
):

    def parse_itens(texto):
        if pd.isna(texto):
            return []
        
        itens = [item.strip() for item in texto.split(",")]
        itens = itens = [item.replace("RESULT_", "") for item in itens]

        return itens
    
    # Converter string → set (caso venha como texto)
    df['antecedents'] = df['antecedents'].apply(parse_itens)
    df['consequents'] = df['consequents'].apply(parse_itens)

    df_filtrado = df[
        (df['support'] >= min_support) &
        (df['confidence'] >= min_confidence) &
        (df['lift'] >= min_lift)
    ]

    print(f"Regras antes: {len(df)}")
    print(f"Regras após filtro: {len(df_filtrado)}")

    G = nx.Graph()

    for _, row in df_filtrado.iterrows():
        antecedents = list(row['antecedents'])
        consequents = list(row['consequents'])

        # Peso da aresta
        peso = row['lift']

        for a in antecedents:
            for b in consequents:
                if G.has_edge(a, b):
                    # soma pesos (opcional)
                    G[a][b]['weight'] += peso
                else:
                    G.add_edge(a, b, weight=peso)

    plotar_grafo_bonito(G)
    
    # plt.figure(figsize=(16, 12))

    # pos = nx.spring_layout(G, k=5.0, seed=42)

    # # Pesos das arestas
    # edges = G.edges(data=True)
    # weights = [d['weight'] for (_, _, d) in edges]

    # # Normalizar pesos (para espessura)
    # max_w = max(weights) if weights else 1
    # widths = [w / max_w * 5 for w in weights]

    # nx.draw_networkx_nodes(G, pos, node_size=800)
    # nx.draw_networkx_edges(G, pos, width=widths)
    # nx.draw_networkx_labels(G, pos, font_size=8)

    # plt.title("Grafo de Regras de Associação")
    # plt.axis('off')
    # plt.show()


gerar_grafo_regras(df)
