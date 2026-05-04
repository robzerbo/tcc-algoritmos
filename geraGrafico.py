import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# CONFIGURAÇÃO VISUAL
# ==========================================

plt.style.use("default")
sns.set(font_scale=1.1)

# ==========================================
# LEITURA
# ==========================================

BASE = 'M_FILTRADO_KMB2_CAT'

df = pd.read_csv(
    BASE + ".csv",
    sep=";",
    encoding="latin1"
)

atributos = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_COR_RACA',
    'TP_ESTADO_CIVIL', 'TP_NACIONALIDADE',
    'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA', 'MEDIA_GERAL_CAT', 
    'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 
    'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016',  
    'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 
    'Q025'
]

mapAtributos = {
    'TP_FAIXA_ETARIA' : 'Faixa Etária',
    'TP_SEXO' : 'Sexo',
    'TP_ESTADO_CIVIL': 'Estado Civil',
    'TP_COR_RACA': 'Cor/raça',
    'TP_NACIONALIDADE': 'Nacionalidade', 
    'TP_ST_CONCLUSAO': 'Situação de conclusão do Ensino Médio',
    'TP_ANO_CONCLUIU': 'Ano de conclusão do Ensino Médio',
    'TP_ESCOLA': 'Tipo de Escola do Ensino Médio',
    'SG_UF_PROVA': 'Estado que foi aplicado a prova',
    'TP_LINGUA': 'Língua Estrangeira', 
    'MEDIA_GERAL_CAT': 'Média das cinco avaliações',
    'Q001': 'Escolaridade do pai ou homem responsável',
    'Q002': 'Escolaridade da mãe ou mulher responsável',
    'Q003': 'Ocupação do pai ou homem responsável',
    'Q004': 'Ocupação da mãe ou mulher responsável',
    'Q005': 'Quantidade de moradores na residência',
    'Q006': 'Renda mensal da família',
    'Q007': 'Presença de empregado(a) doméstico(a) na esidência',
    'Q008': 'Presença de Banheiro na residência',
    'Q009': 'Presença de quartos na residência',
    'Q010': 'Presença de carro na residência',
    'Q011': 'Presença de motocicleta na residência',
    'Q012': 'Presença de geladeira na residência',
    'Q013': 'Presença de freezer na residência',
    'Q014': 'Presença de máquina de lavar roupa na residência',
    'Q015': 'Presença de máquina de secar roupa na residência',
    'Q016': 'Presença de forno micro-ondas na residência',
    'Q017': 'Presença de máquina de lavar louça na residência',
    'Q018': 'Presença de aspirador de pó na residência',
    'Q019': 'Presença de televisão em cores na residência',
    'Q020': 'Presença de aparelho DVD na residência',
    'Q021': 'Presença de TV por assinatura na residência',
    'Q022': 'Presença de telefone celular na residência',
    'Q023': 'Presença de telefone fixo na residência',
    'Q024': 'Presença de computador na residência',
    'Q025': 'Acesso à Internet na residência'
}


# ==========================================
# HEATMAP POR ATRIBUTO
# ==========================================

def heatmapAtributosPorCluster(df, atributos, mapAtributos): 
    for atributo in atributos:

        # tabela percentual dentro de cada cluster
        tabela = pd.crosstab(
            df[atributo],
            df["CLUSTER"],
            normalize="columns"
        ) * 100

        # ordena categorias para melhor visualização
        tabela = tabela.sort_index(axis=1)

        # cria nova figura
        plt.figure(figsize=(10, 6))

        sns.heatmap(
            tabela,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            linewidths=0.5,
            cbar_kws={"label": "Percentual (%)"}
        )

        plt.title(f"{atributo} - {mapAtributos[atributo]} por Cluster")
        plt.ylabel("Categoria")
        plt.xlabel("Cluster")

        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

heatmapAtributosPorCluster(df, atributos, mapAtributos)

def frequenciaAtributosBaseCompleta(df, atributos):
    tabelas = []
    
    for atributo in atributos:

        tabela = pd.crosstab(
            df[atributo],
            columns="Total",
            normalize="columns"
        ) * 100

        tabela["ATRIBUTO"] = atributo
        tabela = tabela.reset_index()  

        tabela = tabela.rename(columns={atributo: "CATEGORIA"})  
        tabelas.append(tabela)
    
    resultado = pd.concat(tabelas)

    resultado = resultado[["ATRIBUTO", "CATEGORIA", "Total"]]
    
    resultado.to_csv(
        BASE+"_tabela_percentual.csv",
        sep=";",          
        encoding="latin1"
    )

# frequenciaAtributosBaseCompleta(df, atributos)