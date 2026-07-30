from pyspark.sql import SparkSession
from pyspark.sql.functions import col, concat, lit, array, concat_ws, expr
from pyspark.ml.fpm import FPGrowth


# =========================
# CONFIGURAÇÕES
# =========================
BASE = "M_F_MAP_A_CR_DISC_CR_apenas_questoes"
SUPPORT = 0.6
CONFIDENCE = 0.6
LIFT = 1.0

# =========================
# 1. LEITURA
# =========================
spark = SparkSession.builder \
    .appName("FP-Growth") \
    .config("spark.driver.memory", "10g") \
    .config("spark.executor.memory", "10g") \
    .getOrCreate()

df = spark.read.csv(
    BASE+'.csv',
    header=True,
    sep=";",
    encoding='iso-8859-1',
).sample(fraction=0.05)

print("Dados carregados:", (df.count(), len(df.columns)))

# =========================
# 2. SELECIONAR COLUNAS CATEGÓRICAS
# =========================
colunas_cat = df.columns

print("Total de colunas categóricas:", len(colunas_cat))

# =========================
# 3. TRANSFORMAR EM ITENS (col=valor)
# =========================
df_items = df.select(
    array(*[
        concat(lit(c + "="), col(c).cast("string"))
        for c in colunas_cat
    ]).alias("items")
)

print("Transformação em itens concluída")

# =========================
# 4. RETIRADA DE ITNS NULOS (EM TEORIA ELE JÁ CHEGA AQUI SEM ITEM NULO...)
# =========================
df_items = df_items.select(
    expr("filter(items, x -> x is not null)")
    .alias("items")
)

# =========================
# 5. APLICAÇÃO DO FP-GROWTH
# =========================
fp = FPGrowth(
    itemsCol="items",
    minSupport=SUPPORT,
    minConfidence=CONFIDENCE
)

model = fp.fit(df_items)

frequent_items = model.freqItemsets

print("Itemsets encontrados:", frequent_items.count())

# =========================
# 6. CRIAÇÃO DAS REGRAS DE ASSOCIAÇÃO
# =========================
rules = model.associationRules

print("Regras geradas:", rules.count())

rules_filtered = rules.filter(
    (col("lift") > LIFT) &
    (col("confidence") > CONFIDENCE)
)

print("Regras filtradas:", rules_filtered.count())

rules_notas = rules_filtered.filter(
    expr("exists(consequent, x -> x like '%NU_NOTA%')")
)

rules_final = rules_filtered.select(
    concat_ws(", ", col("antecedent")).alias("antecedents"),
    concat_ws(", ", col("consequent")).alias("consequents"),
    "support",
    "confidence",
    "lift"
)

rules_notas_final = rules_notas.select(
    concat_ws(", ", col("antecedent")).alias("antecedents"),
    concat_ws(", ", col("consequent")).alias("consequents"),
    "support",
    "confidence",
    "lift"
)

rules_final = rules_final.orderBy(col("lift").desc())
rules_notas_final = rules_notas_final.orderBy(col("lift").desc())

rules_final.write.csv(
    "regras_associacao_SPARK",
    header=True,
    sep=';'
)

rules_notas_final.write.csv(
    "regras_associacao_NU_NOTA_SPARK",
    header=True,
    sep=';'
)

print("Arquivos salvos")