import pandas as pd 
from mlxtend.frequent_patterns import fpgrowth, association_rules 
from mlxtend.preprocessing import TransactionEncoder 
import gc 

# ========================= 
# CONFIGURAÇÕES 
# ========================= 

ARQUIVO = "BASE_C0_DP_CR" 
SUPPORT = 0.7
CONFIDENCE = 0.7 
LIFT = 1.2
CROSS_SUPPORT_THRESHOLD = 0.4

# ========================= 
# 1. LEITURA 
# ========================= 

df = pd.read_csv(ARQUIVO+'.csv', sep=';', encoding='latin1') 

print("Dados carregados:", df.shape) 
print("---") 

# =========================
# 2. SELECIONAR COLUNAS CATEGÓRICAS 
# ========================= 


colunas_cat = df.columns.tolist() 

print("Total de colunas categóricas:", len(colunas_cat)) 

# ========================= 
# 3. TRANSFORMAR EM ITENS (col=valor) 
# ========================= 

transactions = df.astype(str).apply( lambda row: [f"{col}={row[col]}" for col in colunas_cat], axis=1 ).tolist() 


# for col in df_items.columns:
#     df_items[col] = col + "=" + df_items[col].astype(str)

# transactions = df_items.values.tolist()

print("Transformação em itens concluída") 
print("---") 
del df 
gc.collect() 

# ========================= 
# 4.1 ONE-HOT ENCODING 
# ========================= 

te = TransactionEncoder() 

# te_array = te.fit(transactions).transform(transactions) 
# df_encoded = pd.DataFrame(te_array, columns=te.columns_)

te_array = te.fit(transactions).transform(transactions, sparse=True) 
df_encoded = pd.DataFrame.sparse.from_spmatrix(te_array, columns=te.columns_) 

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

suportes = df_encoded.sum() / total_linhas 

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

frequent_items = fpgrowth( df_filtrado, min_support=SUPPORT, use_colnames=True, max_len=3) 

print("Itemsets encontrados:", len(frequent_items)) 
print("---") 

del df_filtrado 
gc.collect() 


# def filter_closed_fast(frequent_items):
#     itemsets = frequent_items['itemsets'].tolist()
#     supports = frequent_items['support'].tolist()
    
#     closed_mask = []
#     for i, (iset, sup) in enumerate(zip(itemsets, supports)):
#         is_closed = True
#         for j, (other_iset, other_sup) in enumerate(zip(itemsets, supports)):
#             if i != j and iset < other_iset and abs(sup - other_sup) < 1e-4:
#                 is_closed = False
#                 break  
#         closed_mask.append(is_closed)
    
#     return frequent_items[closed_mask].reset_index(drop=True)

# frequent_items = filter_closed_fast(frequent_items)

# print("Itemsets filtrados:", len(frequent_items)) 
# print("---") 

# ========================= 
# 6. GERAR REGRAS 
# ========================= 

rules = association_rules( frequent_items, metric="confidence", min_threshold=CONFIDENCE ) 
print("Regras geradas:", len(rules)) 

# ========================= 
# 7. RETIRAR REGRAS COM RISCO DE PADRÃO CROSS-SUPPORT 
# ========================= 

def cross_support_ratio(row, suportes):
    itens = list(row['antecedents']) + list(row['consequents'])
    
    valores = [suportes.get(item, 0) for item in itens]
    
    if len(valores) == 0:
        return 0
    
    return min(valores) / max(valores)

rules['cross_support'] = rules.apply(lambda row: cross_support_ratio(row, suportes), axis=1)

# ========================= 
# 8. FILTRAR MELHORES REGRAS 
# ========================= 

rules = rules[ 
    (rules['lift'] > LIFT) &
    (rules['confidence'] > CONFIDENCE) 
    # &
    # (rules['cross_support'] >= CROSS_SUPPORT_THRESHOLD)
] 

print("Regras filtradas:", len(rules)) 
print("---") 

rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x))) 
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x))) 

# ========================= 
# 9. DEDUPLICAÇÃO: ANTECEDENTE E CONSEQUENTE
# ========================= 

def normalizaRegra(row):
    itens = row["antecedents"] + ", " + row["consequents"]
    
    itens_lista = [i.strip() for i in itens.split(",")]
    
    itens_lista.sort()
    
    return tuple(itens_lista)

rules["regraNormalizada"] = rules.apply(normalizaRegra, axis=1)

rules = (
    rules.sort_values("lift", ascending=False) 
    .drop_duplicates(subset="regraNormalizada", keep="first")
)

print("Quantidade de regras após remoção das que tem conjunto de antecedentes e consequentes iguais:", len(rules)) 
print("---") 

# =========================
# 10. DEDUPLICAÇÃO: MESMO ANTECEDENTE
# =========================

rules['ant_set'] = rules['antecedents'].apply(lambda x: frozenset(x.split(', ')))
rules['con_set'] = rules['consequents'].apply(lambda x: frozenset(x.split(', ')))

rules = (
    rules.sort_values('lift', ascending=False)
    .drop_duplicates(subset=['antecedents'], keep='first')
    .reset_index(drop=True)
)

print("Regras após deduplicação por antecedente:", len(rules))
print("---")

# =========================
# 11. DEDUPLICAÇÃO: MESMO CONSEQUENTE 
# =========================

rules = (
    rules.sort_values('lift', ascending=False)
    .drop_duplicates(subset=['consequents'], keep='first')
    .reset_index(drop=True)
)

print("Regras após deduplicação por consequente:", len(rules))
print("---")

# rules_notas = rules[ rules['consequents'].str.contains('NU_NOTA') ] 
# rulesNotasMat = rules[ rules['consequents'].str.contains('RESULT_MT_Q') ] 

def sortAndSaveRules(rules, sortBy, saveName = 'RA'): 
    rules = rules.sort_values(by=sortBy, ascending=False) 
    rules[['antecedents', 'consequents', 'support', 'confidence', 'lift', 'leverage', 'conviction', 'cross_support']].to_csv( saveName+"_"+sortBy+".csv", index=False, sep=';' ) 
    print("Arquivo salvo: "+saveName+"_"+sortBy+".csv") 

sortAndSaveRules(rules, 'lift', saveName='RA_'+ARQUIVO) 
# sortAndSaveRules(rules, 'support') 
# sortAndSaveRules(rules, 'confidence') 
# sortAndSaveRules(rulesNotasMat, 'lift', 'RA_RESULT_MT_Q') 
# sortAndSaveRules(rulesNotasMat, 'support', 'RA_RESULT_MT_Q') 
# sortAndSaveRules(rulesNotasMat, 'confidence', 'RA_RESULT_MT_Q') 

# rules = rules.sort_values(by='lift', ascending=False) 
# rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(  "RA_lift.csv",  index=False,  sep=';') 
# print("Arquivo salvo: RA_lift.csv") 
# rules_notas = rules_notas.sort_values(by='lift', ascending=False) 
# rules_notas[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv( "RA_RESULT_MT_lift.csv", index=False, sep=';') 
# print("Arquivo salvo: RA_RESULT_MT_lift.csv") 
# rules_notas[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv( "RA_NU_NOTA.csv", index=False, sep=';')