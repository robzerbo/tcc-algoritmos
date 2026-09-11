import pandas as pd
from collections import Counter

# =====================================================
# ARQUIVOS
# =====================================================
ARQUIVO_REGRAS = "RA_matriz_aluno_habilidade_conjuntivo_lift_top_30"
ARQUIVO_SAIDA = "frequencia_habilidades_regras"

# =====================================================
# LEITURA
# =====================================================
df = pd.read_csv(ARQUIVO_REGRAS+'.csv', sep=';', encoding='latin1', low_memory=False) 

# =====================================================
# CONTAGEM
# =====================================================
contador = Counter()

for _, regra in df.iterrows():

    antecedentes = [
        x.strip()
        for x in str(regra["antecedents"]).split(",")
        if x.strip()
    ]

    consequentes = [
        x.strip()
        for x in str(regra["consequents"]).split(",")
        if x.strip()
    ]

    # União para evitar contar duas vezes caso uma habilidade
    # apareça tanto no antecedente quanto no consequente
    itens = set(antecedentes + consequentes)

    contador.update(itens)

# =====================================================
# RESULTADO
# =====================================================
resultado = (
    pd.DataFrame(
        contador.items(),
        columns=["Habilidade", "Frequencia"]
    )
    .sort_values("Frequencia", ascending=False)
    .reset_index(drop=True)
)

resultado["% Regras"] = (
    resultado["Frequencia"] / len(df) * 100
).round(2)

# =====================================================
# SALVAR
# =====================================================
resultado.to_csv(ARQUIVO_SAIDA+'.csv', index=False)

print(f"Total de regras: {len(df)}")
print("\nTop 20 habilidades mais frequentes:\n")
print(resultado.head(20))

print(f"\nArquivo salvo em: {ARQUIVO_SAIDA}")