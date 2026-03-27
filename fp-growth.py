import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules

# =========================
# CONFIGURAÇÕES
# =========================
ARQUIVO = "MICRODADOS_PF_TESTE_DISCRETIZADO_ColunasRemovidas.csv"

# =========================
# 1. LEITURA (use amostra primeiro!)
# =========================
df = pd.read_csv(ARQUIVO, sep=';', encoding='latin1')

# ⚠️ TESTE COM AMOSTRA (remova depois)
df = df.sample(200000, random_state=42)

print("Dados carregados:", df.shape)

# =========================
# 2. SELECIONAR COLUNAS CATEGÓRICAS
# =========================
colunas_cat = df.columns.tolist()

print("Total de colunas categóricas:", len(colunas_cat))

# =========================
# 3. TRANSFORMAR EM ITENS (col=valor)
# =========================
# for col in colunas_cat:
#     df[col] = col + "=" + df[col].astype(str)

# print("Transformação em itens concluída")

# =========================
# 4. ONE-HOT ENCODING
# =========================
# df_encoded = pd.get_dummies(df[colunas_cat])

# reduzir memória
df_encoded = df_encoded.astype('bool')

print("One-hot concluído:", df_encoded.shape)

# =========================
# 5. FP-GROWTH
# =========================
print("Rodando FP-Growth...")

frequent_items = fpgrowth(
    df_encoded,
    min_support=0.1,   # 🔥 ajuste depois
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

print("Arquivo salvo: regras_associacao.csv")

# =========================
# 9. MOSTRAR TOP REGRAS
# =========================
print("\nTop 10 regras:")
print(rules[['antecedents', 'consequents',
      'support', 'confidence', 'lift']].head(10))
