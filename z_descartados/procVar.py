import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer

# 1. CRIANDO OS DICIONÁRIOS DE MAPEAMENTO (DE LETRAS PARA NÚMEROS ORDINAIS)

# Escolaridade (Q001 e Q002): A (Não estudou) até G (Pós-graduação). H é 'Não sei'.
# Tratamos 'H' como NaN ou como 0 (aqui usaremos NaN para não enviesar a média/máximo)
map_escolaridade = {
    'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6, 'H': 7
}

# Ocupação (Q003 e Q004): A (Grupo 1) até F (Grupo 5). G é 'Não sei'.
map_ocupacao = {
    'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6
}

map_A_E = {
    'A': 0, 'B': 1, 'C': 1, 'D': 1, 'E': 1
}

map_aspPo = {
    'A': 0, 'B': 1
}

colNumericas = [
    'NU_NOTA_MT',
    'NU_NOTA_CN',
    'NU_NOTA_CH',
    'NU_NOTA_LC',
    'NU_NOTA_REDACAO'
]

def preprocessamento_enem(df_original):
    # Criando uma cópia para evitar SettingWithCopyWarning
    df = df_original.copy()
    
    # 2. APLICANDO O MAPEAMENTO NAS COLUNAS ORIGINAIS
    df['Q001_NUM'] = df['Q001'].map(map_escolaridade)
    df['Q002_NUM'] = df['Q002'].map(map_escolaridade)
    
    df['Q003_NUM'] = df['Q003'].map(map_ocupacao)
    df['Q004_NUM'] = df['Q004'].map(map_ocupacao)
    
    df['ESCOLA'] = df['TP_ESCOLA']
    
    df['Q006_NUM'] = df['Q006']

    df['ASP_PO'] = df['Q018'].map(map_aspPo)
    df['TV_ASSIN'] = df['Q021'].map(map_aspPo)

    df['COR'] = df['TP_COR_RACA']

    df['EMP_DOM'] = df['Q007'].map(map_A_E)
    df['QUARTO'] = df['Q009'].map(map_A_E)
    df['TV_COR'] = df['Q019'].map(map_A_E)
    df['CEL'] = df['Q022'].map(map_A_E)
    df['COMPUT'] = df['Q024'].map(map_A_E)
    df['INT'] = df['Q025'].map(map_A_E)
    
    # Garantindo que Q005 (Número de pessoas na casa) seja numérico
    df['Q005'] = pd.to_numeric(df['Q005'], errors='coerce')

    # 3. ENGENHARIA DE ATRIBUTOS (FEATURE ENGINEERING)

    # MAX_ESC: Máximo nível de escolaridade entre os responsáveis (ignora NaNs se houver um valor válido)
    df['MAX_ESC'] = df[['Q001_NUM', 'Q002_NUM']].max(axis=1)
    
    # MAX_OCUP: Máximo grupo de ocupação profissional entre os responsáveis
    df['MAX_OCUP'] = df[['Q003_NUM', 'Q004_NUM']].max(axis=1)
    
    # RENDA_PERCAP: Renda dividida pelo número de pessoas (Q005)
    # Nota: Como Q006 representa "faixas", a divisão cria um indicador ponderado de bem-estar financeiro
    df['RENDA_PERCAP'] = df['Q006_NUM'] / df['Q005']
    
    # Tratamento de valores nulos que possam ter surgido do 'Não sei' (H ou G)
    # Substituindo pela mediana para não quebrar o algoritmo de clusterização posterior
    df['MAX_ESC'] = df['MAX_ESC'].fillna(df['MAX_ESC'].median())
    df['MAX_OCUP'] = df['MAX_OCUP'].fillna(df['MAX_OCUP'].median())
    df['RENDA_PERCAP'] = df['RENDA_PERCAP'].fillna(df['RENDA_PERCAP'].median())

    df['NOTA_MEDIA'] = df[colNumericas].fillna(0).mean(axis=1)

    # 4. REESCALONAMENTO DA RENDA PER CAPITA para [0,1]
    # O artigo cita "RENDA_PERCAP_TRANS". Usaremos o MinMaxScaler para este passo.
    scaler_socio = MinMaxScaler()
    df[['MAX_ESC', 'MAX_OCUP', 'RENDA_PERCAP_TRANS', 'ASP_PO', 'ESCOLA', 'TV_ASSIN', 'COR', 'EMP_DOM', 'QUARTO', 'TV_COR', 'CEL', 'COMPUT', 'INT']] = scaler_socio.fit_transform(
        df[['MAX_ESC', 'MAX_OCUP', 'RENDA_PERCAP', 'ASP_PO', 'ESCOLA', 'TV_ASSIN', 'COR', 'EMP_DOM', 'QUARTO', 'TV_COR', 'CEL', 'COMPUT', 'INT']]
    )
    
    # B) Aplica o QuantileTransformer na Média das Notas (Distribuição Uniforme)
    quantile_notas = QuantileTransformer(output_distribution='uniform', random_state=42)
    df['NOTA_TRANS'] = quantile_notas.fit_transform(df[['NOTA_MEDIA']])

    # 7. Retorno das colunas estruturadas para o K-Means do seu TCC
    colunas_finais = ['NOTA_TRANS', 'MAX_ESC', 'MAX_OCUP', 'RENDA_PERCAP_TRANS', 'ASP_PO', 'ESCOLA', 'TV_ASSIN', 'COR', 'EMP_DOM', 'QUARTO', 'TV_COR', 'CEL', 'COMPUT', 'INT']
    
    # Retorna o dataframe apenas com as novas colunas geradas
    return df[colunas_finais]

# --- EXEMPLO DE USO ---
if __name__ == "__main__":
    nome_base = 'M_FILTRADO'

    df = pd.read_csv(
        nome_base+'.csv',
        encoding='latin1',
        sep=';',
    )
        
    df_tratado = preprocessamento_enem(df)
    
    # 3. Define o nome do novo arquivo
    nome_saida = nome_base + '_TRATADO.csv'
    
    # 4. Salva em CSV
    df_tratado.to_csv(
        nome_saida, 
        sep=';',           
        index=False,       
        encoding='latin1'  
    )
    
    print(f"Arquivo salvo com sucesso: {nome_saida}")
    print(df_tratado.head())