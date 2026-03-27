import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# =========================
# CONFIGURAÇÕES
# =========================
ARQUIVO = "M_FP_TESTE_DISC_CR.csv"

# =========================
# 1. LEITURA
# =========================
df = pd.read_csv(ARQUIVO, sep=';', encoding='latin1', nrows=1000000)

print("Dados carregados:", df.shape)

# =========================
# 2. SELECIONAR COLUNAS CATEGÓRICAS
# =========================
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

# =========================
# 4. ONE-HOT ENCODING
# =========================

te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)

df_encoded = pd.DataFrame(te_array, columns=te.columns_)

# reduzir memória
df_encoded = df_encoded.astype('bool')

print("One-hot concluído:", df_encoded.shape)

# =========================
# 5. FP-GROWTH
# =========================
print("Rodando FP-Growth...")

frequent_items = fpgrowth(
    df,
    min_support=0.3,   
    use_colnames=True
)

print("Itemsets encontrados:", len(frequent_items))

# =========================
# 6. GERAR REGRAS
# =========================
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.7
)

print("Regras geradas:", len(rules))

# =========================
# 7. FILTRAR MELHORES REGRAS
# =========================
rules = rules[
    (rules['lift'] > 1.5) &
    (rules['confidence'] > 0.7)
]

rules = rules.sort_values(by='lift', ascending=False)

print("Regras filtradas:", len(rules))

# =========================
# 8. SALVAR RESULTADO
# =========================
rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(
    "regras_associacao.csv",
    index=False,
    sep=';'
)

print("Arquivo salvo: regras_associacao2.csv")

# =========================
# 9. MOSTRAR TOP REGRAS
# =========================
print("\nTop 10 regras:")
print(rules[['antecedents', 'consequents',
      'support', 'confidence', 'lift']].head(10))
