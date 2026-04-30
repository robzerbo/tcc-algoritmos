import pandas as pd 
from mlxtend.frequent_patterns import fpgrowth, association_rules 
from mlxtend.preprocessing import TransactionEncoder 
import gc 

# ========================= # CONFIGURAÇÕES # ========================= 

ARQUIVO = "BASE_180Q_C0" 
SUPPORT = 0.6
CONFIDENCE = 0.7 
LIFT = 1.0

# ========================= # 1. LEITURA # ========================= 

df = pd.read_csv(ARQUIVO+'.csv', sep=';', encoding='latin1') 
# df = pd.read_parquet(ARQUIVO) 

print("Dados carregados:", df.shape) 
print("---") 

# ========================= # 2. SELECIONAR COLUNAS CATEGÓRICAS # ========================= 

# def getClusterData(df, nCluster): 
#     if 'cluster' in df.columns: 
#         df_cluster = df[df['cluster'] == nCluster].copy() 
#         df_cluster.drop(columns=['cluster'], inplace=True) 
#         print(f"Trabalhando com apenas o Cluster {nCluster}...") 
#         print(f"Cluster {nCluster}: {len(df_cluster)} registros") 
#         return df_cluster 

# df_cluster = getClusterData(df, 0) 

# del df 
# gc.collect() 

colunas_cat = df.columns.tolist() 

print("Total de colunas categóricas:", len(colunas_cat)) 

# ========================= # 3. TRANSFORMAR EM ITENS (col=valor) # ========================= 

transactions = df.astype(str).apply( lambda row: [f"{col}={row[col]}" for col in colunas_cat], axis=1 ).tolist() 

# df_items = df_cluster

# for col in df_items.columns:
#     df_items[col] = col + "=" + df_items[col].astype(str)

# transactions = df_items.values.tolist()

print("Transformação em itens concluída") 
print("---") 
del df 
# del df_items
gc.collect() 

# ========================= # 4.1 ONE-HOT ENCODING # ========================= 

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
# ========================= # 4.2 RETIRADA DE COLUNAS ABAIXO DO SUPORTE MÍNIMO # ========================= 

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

# ========================= # 5. FP-GROWTH # ========================= 

print("Rodando FP-Growth...") 

frequent_items = fpgrowth( df_filtrado, min_support=SUPPORT, use_colnames=True , max_len=2) 

print("Itemsets encontrados:", len(frequent_items)) 
print("---") 

del df_filtrado 
gc.collect() 

# ========================= # 6. GERAR REGRAS # ========================= 

rules = association_rules( frequent_items, metric="confidence", min_threshold=CONFIDENCE ) 
print("Regras geradas:", len(rules)) 

# ========================= # 7. FILTRAR MELHORES REGRAS # ========================= 

rules = rules[ (rules['lift'] > LIFT) & (rules['confidence'] > CONFIDENCE) ] 

print("Regras filtradas:", len(rules)) 
print("---") 

rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x))) 
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x))) 

rules_notas = rules[ rules['consequents'].str.contains('NU_NOTA') ] 

rulesNotasMat = rules[ rules['consequents'].str.contains('RESULT_MT_Q') ] 

def sortAndSaveRules(rules, sortBy, saveName = 'RA'): 
    rules = rules.sort_values(by=sortBy, ascending=False) 
    rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv( saveName+"_"+sortBy+".csv", index=False, sep=';' ) 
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