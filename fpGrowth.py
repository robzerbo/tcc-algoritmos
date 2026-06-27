import pandas as pd 
from mlxtend.frequent_patterns import fpgrowth, association_rules 
from mlxtend.preprocessing import TransactionEncoder 
import gc 

# ========================= 
# CONFIGURAÇÕES 
# ========================= 

ARQUIVO = "M_FILTRADO" 
SUPPORT = 0.2
CONFIDENCE = 0.7 
LIFT = 1.0
CROSS_SUPPORT_THRESHOLD = 0.01
MAX_FREQ = 0.80

# ========================= 
# 1. LEITURA 
# ========================= 

df = pd.read_csv(ARQUIVO+'.csv', sep=';', encoding='latin1', dtype=str, low_memory=False) 

colunasQ = ['P_Q62_CH', 'P_Q65_CH', 'P_Q86_CH', 'P_Q63_CH', 'P_Q76_CH', 'P_Q130_CN', 'P_Q162_MT', 'P_Q180_MT', 'P_Q89_CH', 'P_Q61_CH', 'P_Q6_LC', 'P_Q68_CH', 'P_Q137_MT', 'P_Q149_MT', 'P_Q82_CH', 'P_Q30_LC', 'P_Q179_MT', 'P_Q166_MT', 'P_Q156_MT', 'P_Q151_MT', 'P_Q22_LC', 'P_Q141_MT', 'P_Q174_MT', 'P_Q10_LC', 'P_Q93_CN', 'P_Q106_CN', 'P_Q17_LC', 'P_Q169_MT', 'P_Q176_MT', 'P_Q56_CH', 'P_Q157_MT', 'P_Q16_LC', 'P_Q143_MT', 'P_Q58_CH']
# 'P_Q5_LC' -> retirada por envolver ingles/espanhol

df = df[colunasQ].copy()

# df = df.drop(columns=[
#     'Unnamed: 0',
#     'FAIXA_ETARIA', 
#     'SEXO', 
#     'ESTADO_CIVIL', 
#     'COR_RACA', 
#     'NACIONALIDADE', 
#     'ESCOLA', 
#     'REG_PROVA', 
#     'LINGUA',
#     'ESC_PAI',
#     'ESC_MAE',
#     'OCUP_PAI',
#     'OCUP_MAE',
#     'QT_MORAD',
#     'RENDA',
#     'EMPREG_DOM',
#     'BANHEIRO',
#     'QUARTO',
#     'CARRO',
#     'MOTO',
#     'GELADEIRA',
#     'FREEZER',
#     'MAQ_LAV_ROUPA',
#     'MAQ_SEC_ROUPA',
#     'MICRO_ONDAS',
#     'MAQ_LAV_LOUCA',
#     'ASP_PO',
#     'TV_CORES',
#     'AP_DVD',
#     'TV_ASSIN',
#     'CELULAR',
#     'TEL_FIXO',
#     'COMPUTADOR',
#     'INTERNET'
#     # 'NU_NOTA_CN',
#     # 'NU_NOTA_CH',
#     # 'NU_NOTA_LC',
#     # 'NU_NOTA_MT',
#     # 'NU_NOTA_REDACAO'
# ])

# df = df[~df['CLUSTER'].isin(['-1', '0'])].copy()

print("Dados carregados:", df.shape) 
print("---") 

# =========================
# 2. FILTRAGEM DE VARIÁVEIS (BAIXA VARIÂNCIA / ALTA FREQUÊNCIA)
# ========================= 

['P_Q62_CH', 'P_Q65_CH', 'P_Q86_CH', 'P_Q63_CH', 'P_Q76_CH', 'P_Q130_CN', 'P_Q162_MT', 'P_Q180_MT', 'P_Q89_CH', 'P_Q61_CH', 'P_Q6_LC', 'P_Q68_CH', 'P_Q137_MT', 'P_Q149_MT', 'P_Q82_CH', 'P_Q30_LC', 'P_Q179_MT', 'P_Q166_MT', 'P_Q156_MT', 'P_Q151_MT', 'P_Q22_LC', 'P_Q141_MT', 'P_Q174_MT', 'P_Q10_LC', 'P_Q93_CN', 'P_Q106_CN', 'P_Q17_LC', 'P_Q169_MT', 'P_Q176_MT', 'P_Q56_CH']

# print(f"Filtrando colunas com valores acima de {MAX_FREQ*100}% de frequência...")

# colunas_antes = df.columns.tolist()
# colunas_para_remover = []

# for col in df.columns:
#     maior_frequencia_relativa = df[col].value_counts(normalize=True).max()
    
#     if maior_frequencia_relativa > MAX_FREQ:
#         colunas_para_remover.append(col)

# df = df.drop(columns=colunas_para_remover)

# print(f"Colunas removidas: {colunas_para_remover}")
# print(f"Total removidas: {len(colunas_para_remover)}")
print(f"Colunas restantes: {df.shape[1]}")
print("---")

# =========================
# 2. SELECIONAR COLUNAS CATEGÓRICAS 
# ========================= 

colunas_cat = df.columns.tolist() 

print("Total de colunas categóricas:", len(colunas_cat)) 
print("---")

# ========================= 
# 3. TRANSFORMAR EM ITENS (col=valor) 
# ========================= 

print("Transformando atributos em itens na forma (col=valor) ")

# transactions = df.astype(str).apply( lambda row: [f"{col}={row[col]}" for col in colunas_cat], axis=1 ).tolist() 

# separar questões e atributos
colunas_questoes = [
    col for col in colunas_cat
    if col.startswith('P_Q')
]

colunas_atributos = [
    col for col in colunas_cat
    if not col.startswith('P_Q')
]


transactions = []

for _, row in df.iterrows():

    itens = []

    # Questões: somente acertos
    for col in colunas_questoes:
        if row[col] == '1':
            itens.append(col)

    # Demais atributos: mantém valor
    for col in colunas_atributos:
        itens.append(f"{col}={row[col]}")

    transactions.append(itens)


todos_itens = set()

for transacao in transactions:
    todos_itens.update(transacao)

print(todos_itens)
print("Quantidade de itens:", len(todos_itens))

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

frequent_items = fpgrowth( df_filtrado, min_support=SUPPORT, use_colnames=True) 

print("Itemsets encontrados:", len(frequent_items)) 
print("---") 

del df_filtrado 
gc.collect() 

# ========================= 
# 6. GERAR REGRAS 
# ========================= 

rules = association_rules( frequent_items, metric="confidence", min_threshold=CONFIDENCE ) 
print("Regras geradas:", len(rules)) 

# ========================= 
# 7. RETIRAR REGRAS COM RISCO DE PADRÃO CROSS-SUPPORT 
# ========================= 

# def cross_support_ratio(row, suportes):
#     itens = list(row['antecedents']) + list(row['consequents'])
    
#     valores = [suportes.get(item, 0) for item in itens]
    
#     if len(valores) == 0:
#         return 0
    
#     return min(valores) / max(valores)

# rules['cross_support'] = rules.apply(lambda row: cross_support_ratio(row, suportes), axis=1)

# ========================= 
# 8. FILTRAR MELHORES REGRAS 
# ========================= 

rules = rules[ 
    (rules['lift'] > LIFT) &
    (rules['confidence'] > CONFIDENCE) 
    # &
    # (rules['cross_support'] >= CROSS_SUPPORT_THRESHOLD)
] 

# print(f"Regras filtradas por Lift > {LIFT} // Confiança > {CONFIDENCE} // Cross-support > {CROSS_SUPPORT_THRESHOLD}:", len(rules)) 
print(f"Regras filtradas por Lift > {LIFT} // Confiança > {CONFIDENCE}", len(rules)) 
print("---") 

rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x))) 
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x))) 

# ========================= 
# 9. DEDUPLICAÇÃO: ANTECEDENTE E CONSEQUENTE
# ========================= 

# def normalizaRegra(row):
#     itens = row["antecedents"] + ", " + row["consequents"]
    
#     itens_lista = [i.strip() for i in itens.split(",")]
    
#     itens_lista.sort()
    
#     return tuple(itens_lista)

# rules["regraNormalizada"] = rules.apply(normalizaRegra, axis=1)

# rules = (
#     rules.sort_values("lift", ascending=False) 
#     .drop_duplicates(subset="regraNormalizada", keep="first")
# )

# print("Quantidade de regras após remoção das que tem conjunto de antecedentes e consequentes iguais:", len(rules)) 
# print("---") 

# =========================
# 10. DEDUPLICAÇÃO: MESMO ANTECEDENTE
# =========================

# rules['ant_set'] = rules['antecedents'].apply(lambda x: frozenset(x.split(', ')))
# rules['con_set'] = rules['consequents'].apply(lambda x: frozenset(x.split(', ')))

# rules = (
#     rules.sort_values('lift', ascending=False)
#     .drop_duplicates(subset=['antecedents'], keep='first')
#     .reset_index(drop=True)
# )

# print("Regras após deduplicação por antecedente:", len(rules))
# print("---")

# =========================
# 11. DEDUPLICAÇÃO: MESMO CONSEQUENTE 
# =========================

# rules = (
#     rules.sort_values('lift', ascending=False)
#     .drop_duplicates(subset=['consequents'], keep='first')
#     .reset_index(drop=True)
# )

# print("Regras após deduplicação por consequente:", len(rules))
# print("---")

# rules_notas = rules[ rules['consequents'].str.contains('NU_NOTA') ] 
# rulesNotasMat = rules[ rules['consequents'].str.contains('RESULT_MT_Q') ] 

def sortAndSaveRules(rules, sortBy, saveName = 'RA'): 
    rules = rules.sort_values(by=sortBy, ascending=False) 
    # rules[['antecedents', 'consequents', 'support', 'confidence', 'lift', 'cross_support']].to_csv( saveName+"_"+sortBy+".csv", index=False, sep=';' ) 
    rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv( saveName+"_"+sortBy+".csv", index=False, sep=';' ) 
    print("Arquivo salvo: "+saveName+"_"+sortBy+".csv") 

sortAndSaveRules(rules, 'lift', saveName='RA_'+ARQUIVO) 
