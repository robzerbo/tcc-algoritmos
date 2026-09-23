import os
import pandas as pd

# ==========================
# CONFIGURAÇÕES
# ==========================

ARQUIVO_ENTRADA = "RA_HABILIDADES_CLUSTER_2"
PASTA_SAIDA = "resultado_recorte_regras"
LIMIAR_LIFT = 1.2

# ==========================
# CRIA PASTA DE SAÍDA
# ==========================

os.makedirs(PASTA_SAIDA, exist_ok=True)

# ==========================
# LEITURA DA BASE
# ==========================

print("Lendo base de regras...")

regras= pd.read_csv(
    ARQUIVO_ENTRADA + '.csv',
    encoding='latin1',
    sep=';'
)

print(f"Total de regras: {len(regras):,}")

# ==========================
# FILTRAGEM
# ==========================

regras_filtradas = regras[regras["lift"] >= LIMIAR_LIFT].copy()

print(f"Regras após filtro (lift >= {LIMIAR_LIFT}): {len(regras_filtradas):,}")

# ==========================
# SALVANDO
# ==========================

arquivo_saida = os.path.join(
    PASTA_SAIDA,
    f"{ARQUIVO_ENTRADA}_LIFT_{str(LIMIAR_LIFT).replace('.', '')}.csv"
)

regras_filtradas.to_csv(
    arquivo_saida, 
    index=False,  
    encoding='latin1',
    sep=';'
)

print(f"\nArquivo salvo em:")
print(arquivo_saida)