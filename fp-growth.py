import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import gc

# =========================
# CONFIGURAÇÕES
# =========================
ARQUIVO = "M_apenas_questoes.csv"
SUPPORT = 0.6
CONFIDENCE = 0.6
LIFT = 1.0

# =========================
# 1. LEITURA
# =========================
df = pd.read_csv(ARQUIVO, sep=';', encoding='latin1', nrows=300000)

print("Dados carregados:", df.shape)
print("---")

# =========================
# 2. SELECIONAR COLUNAS CATEGÓRICAS
# =========================


# if 'cluster' in df.columns:
    # clusters = {}

    # for c in sorted(df['cluster'].dropna().unique()):
    #     df_cluster = df[df['cluster'] == c].copy()
    #     df_cluster.drop(columns=['cluster'], inplace=True)
        
    #     clusters[c] = df_cluster
        
    #     print(f"Cluster {c}: {len(df_cluster)} registros")

#     df_cluster_0 = df[df['cluster'] == 0].copy()
#     df_cluster_0.drop(columns=['cluster'], inplace=True)

#     del df
#     gc.collect()

# print("Trabalhando com apenas o Cluster 0...")
# print(f"Cluster 0: {len(df_cluster_0)} registros")

colunas_cat = df.columns.tolist()

print("Total de colunas categóricas:", len(colunas_cat))
# =========================
# 3. TRANSFORMAR EM ITENS (col=valor)
# =========================

transactions = df.astype(str).apply(
    lambda row: [f"{col}={row[col]}" for col in colunas_cat],
    axis=1
).tolist()

print("Transformação em itens concluída")
print("---")

# =========================
# 4.1 ONE-HOT ENCODING
# =========================

te = TransactionEncoder()

# te_array = te.fit(transactions).transform(transactions)
# df_encoded = pd.DataFrame(te_array, columns=te.columns_)
te_array = te.fit(transactions).transform(transactions, sparse=True)
df_encoded = pd.DataFrame.sparse.from_spmatrix(te_array, columns=te.columns_)

# reduzir memória
df_encoded = df_encoded.astype('bool')

del transactions
del te_array
gc.collect()

print("One-hot concluído:", df_encoded.shape)
print("---")

# =========================
# 4.2 RETIRADA DE COLUNAS ABAIXO DO SUPORTE MÍNIMO
# =========================

print("Retirando colunas que não atinjam o support mínimo...")

total_linhas = len(df_encoded)
print("Quantidade de registros: "+ str(total_linhas))

print("Quantidade de colunas pré retirada: "+str(df_encoded.shape[1]))

# cálculo vetorizado (mais eficiente)
suportes = df_encoded.sum() / total_linhas

# filtra colunas válidas
colunas_validas = suportes[suportes >= SUPPORT].index

df_filtrado = df_encoded[colunas_validas]

print("Quantidade de colunas pós retirada: "+str(df_filtrado.shape[1]))
print("Redução:", df_encoded.shape[1] - df_filtrado.shape[1])
print("---")

del df_encoded
gc.collect()

# =========================
# 5. FP-GROWTH
# =========================
print("Rodando FP-Growth...")

frequent_items = fpgrowth(
    df_filtrado,
    min_support=SUPPORT,   
    use_colnames=True
)

print("Itemsets encontrados:", len(frequent_items))
print("---")

del df_filtrado
gc.collect()

# =========================
# 6. GERAR REGRAS
# =========================
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=CONFIDENCE
)

print("Regras geradas:", len(rules))

# =========================
# 7. FILTRAR MELHORES REGRAS
# =========================
rules = rules[
    (rules['lift'] > LIFT) &
    (rules['confidence'] > CONFIDENCE)
]

rules = rules.sort_values(by='lift', ascending=False)

print("Regras filtradas:", len(rules))
print("---")

rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))

rules_notas = rules[
    rules['consequents'].str.contains('NU_NOTA')
]

# =========================
# 8. SALVAR RESULTADO
# =========================
rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(
    "regras_associacao.csv",
    index=False,
    sep=';'
)

print("Arquivo salvo: regras_associacao.csv")

rules_notas[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(
    "regras_associacao_NU_NOTA.csv",
    index=False,
    sep=';'
)

print("Arquivo salvo: regras_associacao_NU_NOTA.csv")

# =========================
# 9. MOSTRAR TOP REGRAS
# =========================
# print("\nTop 10 regras:")
# print(rules[['antecedents', 'consequents',
#       'support', 'confidence', 'lift']].head(10))
