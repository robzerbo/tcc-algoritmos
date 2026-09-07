import pandas as pd 
from mlxtend.frequent_patterns import fpgrowth, association_rules 
from mlxtend.preprocessing import TransactionEncoder 
import gc 

# ========================= 
# CONFIGURAÇÕES 
# ========================= 

ARQUIVO = "matriz_aluno_habilidade_conjuntivo" 
SUPPORT = 0.1
CONFIDENCE = 0.7 
LIFT = 1.5
# CROSS_SUPPORT_THRESHOLD = 0.01
# MAX_FREQ = 0.80

# ========================= 
# 1. LEITURA 
# ========================= 

df = pd.read_csv(ARQUIVO+'.csv', sep=';', encoding='latin1', dtype=str, low_memory=False) 

# df = df.sample(frac=0.5, random_state=42)

# colunasQ = ['P_Q62_CH', 'P_Q65_CH', 'P_Q86_CH', 'P_Q63_CH', 'P_Q76_CH', 'P_Q130_CN', 'P_Q162_MT', 'P_Q180_MT', 'P_Q89_CH', 'P_Q61_CH', 'P_Q6_LC', 'P_Q68_CH', 'P_Q137_MT', 'P_Q149_MT', 'P_Q82_CH', 'P_Q30_LC', 'P_Q179_MT', 'P_Q166_MT', 'P_Q156_MT', 'P_Q151_MT', 'P_Q22_LC', 'P_Q141_MT', 'P_Q174_MT', 'P_Q10_LC', 'P_Q93_CN', 'P_Q106_CN', 'P_Q17_LC', 'P_Q169_MT', 'P_Q176_MT', 'P_Q56_CH', 'P_Q157_MT', 'P_Q16_LC', 'P_Q143_MT', 'P_Q58_CH']
# 'P_Q5_LC' -> retirada por envolver ingles/espanhol

# print(df.columns.tolist())

# TODAS AS HABILIDADES
# colunasQ = ['LC_H1', 'LC_H3', 'LC_H4', 'LC_H5', 'LC_H6', 'LC_H7', 'LC_H8', 'LC_H9', 'LC_H10', 'LC_H11', 'LC_H12', 'LC_H13', 'LC_H14', 'LC_H15', 'LC_H16', 'LC_H17', 'LC_H18', 'LC_H19', 'LC_H20', 'LC_H21', 'LC_H22', 'LC_H23', 'LC_H24', 'LC_H25', 'LC_H26', 'LC_H27', 'LC_H28', 'LC_H29', 'LC_H30', 'CH_H1', 'CH_H2', 'CH_H3', 'CH_H4', 'CH_H5', 'CH_H6', 'CH_H7', 'CH_H8', 'CH_H9', 'CH_H10', 'CH_H11', 'CH_H12', 'CH_H13', 'CH_H14', 'CH_H15', 'CH_H16', 'CH_H17', 'CH_H18', 'CH_H19', 'CH_H20', 'CH_H21', 'CH_H22', 'CH_H23', 'CH_H24', 'CH_H25', 'CH_H26', 'CH_H27', 'CH_H28', 'CH_H29', 'CH_H30', 'CN_H1', 'CN_H2', 'CN_H3', 'CN_H4', 'CN_H5', 'CN_H6', 'CN_H7', 'CN_H8', 'CN_H9', 'CN_H10', 'CN_H11', 'CN_H12', 'CN_H13', 'CN_H14', 'CN_H15', 'CN_H16', 'CN_H17', 'CN_H18', 'CN_H19', 'CN_H20', 'CN_H21', 'CN_H22', 'CN_H23', 'CN_H24', 'CN_H25', 'CN_H26', 'CN_H27', 'CN_H28', 'CN_H29', 'CN_H30', 'MT_H1', 'MT_H2', 'MT_H3', 'MT_H4', 'MT_H5', 'MT_H6', 'MT_H7', 'MT_H8', 'MT_H9', 'MT_H10', 'MT_H11', 'MT_H12', 'MT_H13', 'MT_H14', 'MT_H15', 'MT_H16', 'MT_H17', 'MT_H18', 'MT_H19', 'MT_H20', 'MT_H21', 'MT_H22', 'MT_H23', 'MT_H24', 'MT_H25', 'MT_H26', 'MT_H27', 'MT_H28', 'MT_H29', 'MT_H30']

# COLUNAS SELECIONADAS VIA ARVORE DE DECISAO
# colunasQ = ["LC_H27", "LC_H20", "LC_H26", "LC_H6", "LC_H8", "LC_H10", "LC_H25", "LC_H11", "LC_H9", "CH_H7", "CH_H16", "CH_H25", "CH_H13", "CH_H26", "CH_H15", "CH_H6", "CH_H17", "CN_H12", "CN_H11", "CN_H2", "CN_H4", "CN_H20", "CN_H8", "MT_H19", "MT_H20", "MT_H11", "MT_H25", "MT_H26", "MT_H2", "MT_H3"]

# COLUNAS SELECIONADAS VIA CORRELACAO DE PEARSON >= 0,3 // 15
# colunasQ = ["CH_H16", "CH_H7", "MT_H20", "MT_H19", "CH_H25", "CH_H13", "MT_H2", "CH_H15", "LC_H6", "LC_H7", "CH_H30", "CH_H6", "MT_H11", "CN_H12", "MT_H26"]

# COLUNAS SELECIONADAS VIA CORRELACAO DE PEARSON >= 0,2 // 54
# colunasQ = ["CH_H7", "CH_H16", "CN_H12", "CH_H13", "CH_H25", "MT_H19", "MT_H20", "CH_H6", "CH_H26", "CH_H30", "LC_H27", "MT_H11", "CH_H15", "LC_H9", "MT_H2", "LC_H20", "MT_H26", "CN_H11", "LC_H6", "LC_H7", "LC_H26", "MT_H1", "CH_H24", "CH_H5", "LC_H11", "MT_H25", "CH_H9", "CH_H23", "CH_H2", "LC_H10", "MT_H27", "CH_H27", "CH_H17", "CN_H20", "CH_H21", "MT_H17", "CH_H10", "MT_H7", "MT_H23", "LC_H25", "MT_H4", "CN_H2", "CH_H28", "MT_H3", "CH_H8", "LC_H29", "CN_H3", "CN_H4", "CH_H29", "CH_H14", "LC_H5", "LC_H8","MT_H12", "MT_H6"]

# COLUNAS SELECIONADAS VIA CORRELACAO DE PEARSON >= 0,1 // 100
# colunasQ = [
#     "CH_H7", "CH_H25", "CH_H16", "CN_H12", "MT_H19", "CH_H13",
#     "CH_H26", "MT_H20", "CH_H6", "MT_H11", "LC_H27", "CH_H15",
#     "MT_H2", "CH_H30", "CN_H11", "CH_H5", "LC_H9", "CN_H20",
#     "LC_H26", "MT_H26", "MT_H27", "LC_H7", "MT_H25", "LC_H20",
#     "LC_H6", "MT_H1", "CH_H24", "CH_H27", "CN_H2", "CH_H9",
#     "LC_H11", "CH_H23", "MT_H7", "CN_H3", "CN_H4", "CH_H17",
#     "LC_H29", "LC_H25", "LC_H8", "MT_H12", "LC_H10", "MT_H4",
#     "CH_H21", "MT_H17", "MT_H28", "CH_H2", "MT_H23", "MT_H3",
#     "CH_H29", "CH_H14", "LC_H12", "MT_H6", "CH_H10", "LC_H13",
#     "CH_H11", "CH_H8", "MT_H5", "MT_H24", "CH_H28", "MT_H8",
#     "LC_H4", "LC_H16", "MT_H30", "LC_H14", "LC_H23", "LC_H18",
#     "MT_H16", "CN_H8", "LC_H3", "LC_H5", "MT_H18", "LC_H21",
#     "CN_H18", "CH_H3", "MT_H21", "MT_H9", "LC_H22", "CN_H28",
#     "LC_H15", "LC_H30", "CH_H18", "CN_H24", "CN_H21", "LC_H1",
#     "CN_H26", "LC_H19", "LC_H24", "CH_H22", "CN_H25", "CN_H10",
#     "CH_H19", "MT_H22", "CH_H1", "CH_H12", "CN_H6", "CH_H20",
#     "MT_H29", "CH_H4", "MT_H15", "MT_H14"
# ]

# COLUNAS SELECIONADAS VIA CORRELACAO DE PEARSON >= 0,2 // 68
# colunasQ = ['P_Q106_CN', 'P_Q10_LC', 'P_Q128_CN', 'P_Q130_CN', 'P_Q137_MT', 'P_Q141_MT', 'P_Q143_MT', 
#             'P_Q146_MT', 'P_Q149_MT', 'P_Q151_MT', 'P_Q153_MT', 'P_Q154_MT', 'P_Q155_MT', 'P_Q156_MT', 
#             'P_Q157_MT', 'P_Q162_MT', 'P_Q166_MT', 'P_Q169_MT', 'P_Q16_LC', 'P_Q171_MT', 'P_Q174_MT', 
#             'P_Q176_MT', 'P_Q179_MT', 'P_Q17_LC', 'P_Q180_MT', 'P_Q1_LC', 'P_Q22_LC', 'P_Q30_LC', 
#             'P_Q32_LC', 'P_Q35_LC', 'P_Q38_LC', 'P_Q3_LC', 'P_Q41_LC', 'P_Q42_LC', 'P_Q44_LC', 
#             'P_Q47_CH', 'P_Q48_CH', 'P_Q49_CH', 'P_Q4_LC', 'P_Q50_CH', 'P_Q55_CH', 'P_Q56_CH', 
#             'P_Q57_CH', 'P_Q58_CH', 'P_Q59_CH', 'P_Q5_LC', 'P_Q60_CH', 'P_Q61_CH', 'P_Q62_CH' ]
            # 'P_Q63_CH', 'P_Q64_CH', 'P_Q65_CH', 'P_Q66_CH', 'P_Q67_CH', 'P_Q68_CH', 'P_Q69_CH', 
            # 'P_Q6_LC', 'P_Q70_CH', 'P_Q74_CH', 'P_Q75_CH', 'P_Q76_CH', 'P_Q82_CH', 'P_Q86_CH', 
            # 'P_Q87_CH', 'P_Q89_CH', 'P_Q8_LC', 'P_Q91_CN', 'P_Q93_CN']

# TOP 30 HABILIDADES MAIS CORRELACIONADAS - LÓGICA CONJUNTIVA
# colunasQ = ["CH_H7", "CN_H12", "MT_H19", "CH_H25", "CH_H6", "MT_H20", "CH_H26", "LC_H27",
#             "CH_H15", "MT_H11", "LC_H9", "MT_H2", "LC_H20", "CN_H11", "MT_H26",
#             "LC_H26", "MT_H1", "CH_H24", "CH_H5", "LC_H11", "CH_H9", "MT_H25", "CH_H23", "CH_H2", "LC_H10"
# ]
# corr >= 0.2 (conjuntiva) restringi para 30
# colunasQ = ["CH_H7", "CH_H16", "CN_H12", "CH_H13", "MT_H19", "CH_H25", "CH_H6", "MT_H20", "CH_H26", "LC_H27",
#             "CH_H30", "CH_H15", "MT_H11", "LC_H9", "MT_H2", "LC_H20", "LC_H6", "CN_H11", "MT_H26", "LC_H7",
#             "LC_H26", "MT_H1", "CH_H24", "CH_H5", "LC_H11", "CH_H9", "MT_H25", "CH_H23", "CH_H2", "LC_H10"
# ]

# corr >= 0.3 (conjuntiva) deu apenas 15
# ['CH_H7', 'CH_H25', 'CH_H16', 'LC_H6', 'LC_H7', 'MT_H19', 'MT_H20', 'CH_H13', 'CH_H30', 'MT_H2', 'CH_H15', 'CH_H6', 'MT_H11', 'CN_H12', 'MT_H26']

# TOP 30 HABILIDADES MAIS CORRELACIONADAS - LÓGICA DISJUNTIVA 
# colunasQ = [
#     "CH_H13", "CH_H25", "CN_H12", "MT_H1", "MT_H11", "LC_H9", "MT_H26", "LC_H20", "LC_H8", "MT_H2",
#     "CH_H16", "MT_H27", "CH_H7", "LC_H7", "MT_H20", "LC_H27", "CH_H26", "MT_H19", "MT_H6", "CN_H11", 
#     "LC_H26", "CH_H24", "MT_H30", "MT_H25", "CH_H6", "CH_H30", "CH_H5", "MT_H17", "LC_H29", "CH_H11"
# ]

# ARVORE DE SELECAO
# colunasQ = (["LC_H27", "LC_H20", "LC_H26", "LC_H6", "LC_H8", "LC_H10", "LC_H25", "LC_H11", "LC_H9", "CH_H7", "CH_H16", "CH_H25", "CH_H13", "CH_H26", "CH_H15", "CH_H6", "CH_H17", "CN_H12", "CN_H11", "CN_H2", "CN_H4", "CN_H20", "CN_H8", "MT_H19", "MT_H20", "MT_H11", "MT_H25", "MT_H26", "MT_H2", "MT_H3"])

# RANDOM FOREST
# colunasQ = ["LC_H27", "LC_H26", "LC_H20", "LC_H9", "LC_H11", "LC_H6", "LC_H8", "LC_H25", "LC_H7", "LC_H10", "LC_H29", "LC_H12",
#             "CH_H7", "CH_H16", "CH_H25", "CH_H13", "CH_H15", "CH_H26", "CH_H6", "CH_H17", "CH_H5", "CH_H2", "CH_H30", "CH_H9", "CH_H27",
#             "CN_H12", "CN_H11", "CN_H2", "CN_H4", "CN_H20", "CN_H3", "CN_H8", 
#             "MT_H20", "MT_H19", "MT_H11", "MT_H2", "MT_H26", "MT_H25", "MT_H3", "MT_H1", "MT_H23", "MT_H27", "MT_H7"
# ]

# CORR PEARSON COM TARGET POR AREA. FIXADO EM 10 DE CADA AREA. TARGET BINARIZADO - RUIM
# colunasQ = ["CH_H5", "CH_H6", "CH_H7", "CH_H9", "CH_H13", "CH_H15", "CH_H16", "CH_H25", "CH_H26", "CH_H30",
#             "CN_H2", "CN_H3", "CN_H4", "CN_H8", "CN_H11", "CN_H12", "CN_H18", "CN_H20", "CN_H25", "CN_H28",
#             "LC_H6", "LC_H7", "LC_H9", "LC_H10", "LC_H11", "LC_H20", "LC_H25", "LC_H26", "LC_H27", "LC_H29",
#             "MT_H1", "MT_H2", "MT_H3", "MT_H11", "MT_H19", "MT_H20", "MT_H23", "MT_H25", "MT_H26", "MT_H27"]

# CORR PEARSON COM TARGET POR AREA. FIXADO EM 10 DE CADA AREA. USANDO A NOTA CONTINUA
colunasQ = ["CH_H2", "CH_H6", "CH_H7", "CH_H10", "CH_H13", "CH_H15", "CH_H16", "CH_H25", "CH_H26", "CH_H30",
            "CN_H2", "CN_H3", "CN_H4", "CN_H8", "CN_H11", "CN_H12", "CN_H18", "CN_H20", "CN_H21", "CN_H28",
            "LC_H6", "LC_H7", "LC_H9", "LC_H10", "LC_H11", "LC_H20", "LC_H23", "LC_H25", "LC_H26", "LC_H27",
            "MT_H1", "MT_H2", "MT_H11", "MT_H17", "MT_H19", "MT_H20", "MT_H23", "MT_H25", "MT_H26", "MT_H27"]



# colunasQ = ['CH_H7', 'CH_H16', 'CN_H12', 'CH_H13', 'MT_H19', 'CH_H6', 'MT_H20', 'CH_H26', 'LC_H27']

# df = df[df["SG_UF_PROVA"] == "SD"]

# corr >= 0.2 (conjuntiva)
colunasQ = ['P_Q106_CN', 'P_Q10_LC', 'P_Q128_CN', 'P_Q130_CN', 'P_Q137_MT', 'P_Q141_MT', 'P_Q143_MT', 'P_Q146_MT', 'P_Q149_MT', 'P_Q151_MT', 'P_Q153_MT', 'P_Q154_MT', 'P_Q155_MT', 'P_Q156_MT', 'P_Q157_MT', 'P_Q162_MT', 'P_Q166_MT', 'P_Q169_MT', 'P_Q16_LC', 'P_Q171_MT', 'P_Q174_MT', 'P_Q176_MT', 'P_Q179_MT', 'P_Q17_LC', 'P_Q180_MT', 'P_Q1_LC', 'P_Q22_LC', 'P_Q30_LC', 'P_Q32_LC', 'P_Q35_LC', 'P_Q38_LC', 'P_Q3_LC', 'P_Q41_LC', 'P_Q42_LC', 'P_Q44_LC', 'P_Q47_CH', 'P_Q48_CH', 'P_Q49_CH', 'P_Q4_LC', 'P_Q50_CH', 'P_Q55_CH', 'P_Q56_CH', 'P_Q57_CH', 'P_Q58_CH', 'P_Q59_CH', 'P_Q5_LC', 'P_Q60_CH', 'P_Q61_CH', 'P_Q62_CH', 'P_Q63_CH', 'P_Q64_CH', 'P_Q65_CH', 'P_Q66_CH', 'P_Q67_CH', 'P_Q68_CH', 'P_Q69_CH', 'P_Q6_LC', 'P_Q70_CH', 'P_Q74_CH', 'P_Q75_CH', 'P_Q76_CH', 'P_Q82_CH', 'P_Q86_CH', 'P_Q87_CH', 'P_Q89_CH', 'P_Q8_LC', 'P_Q91_CN', 'P_Q93_CN']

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

# ['P_Q62_CH', 'P_Q65_CH', 'P_Q86_CH', 'P_Q63_CH', 'P_Q76_CH', 'P_Q130_CN', 'P_Q162_MT', 'P_Q180_MT', 'P_Q89_CH', 'P_Q61_CH', 'P_Q6_LC', 'P_Q68_CH', 'P_Q137_MT', 'P_Q149_MT', 'P_Q82_CH', 'P_Q30_LC', 'P_Q179_MT', 'P_Q166_MT', 'P_Q156_MT', 'P_Q151_MT', 'P_Q22_LC', 'P_Q141_MT', 'P_Q174_MT', 'P_Q10_LC', 'P_Q93_CN', 'P_Q106_CN', 'P_Q17_LC', 'P_Q169_MT', 'P_Q176_MT', 'P_Q56_CH']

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
    # if col.startswith('P_Q')
]

# colunas_atributos = [
#     col for col in colunas_cat
#     if not col.startswith('P_Q')
# ]


transactions = []

for _, row in df.iterrows():

    itens = []

    # Questões: somente acertos
    for col in colunas_questoes:
        if row[col] == '1':
            itens.append(col)

    # Demais atributos: mantém valor
    # for col in colunas_atributos:
    #     itens.append(f"{col}={row[col]}")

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

print("Colunas removidas:", suportes[suportes < SUPPORT].index )

print("Colunas válidas:", colunas_validas )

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

# itemsets = frequent_items.sort_values(
#     by="support",
#     ascending=False
# )
# itemsets["tamanho"] = itemsets["itemsets"].apply(len)
# itemsets["itemsets"] = itemsets["itemsets"].apply(
#     lambda x: ", ".join(sorted(list(x)))
# )
# itemsets.to_csv(
#     "itemsets_frequentes.csv",
#     index=False
# )
# print("ENCERRAR")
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
print(f"Regras filtradas por Lift > {LIFT} // Confiança > {CONFIDENCE}:", len(rules)) 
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
    rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv( saveName+"_"+sortBy+"_SD_top_37.csv", index=False, sep=';' ) 
    print("Arquivo salvo: "+saveName+"_"+sortBy+"_SD.csv") 

sortAndSaveRules(rules, 'lift', saveName='RA_'+ARQUIVO) 
