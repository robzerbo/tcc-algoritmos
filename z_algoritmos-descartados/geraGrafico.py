import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================================
# CONFIGURAÇÃO VISUAL
# ==========================================

plt.style.use("default")
sns.set(font_scale=1.1)

# ==========================================
# LEITURA
# ==========================================

BASE = 'base_clusterizada_RENOMEADA_CAT'

df = pd.read_csv(
    BASE + ".csv",
    sep=";",
    encoding="latin1",
    low_memory=False
)

df = df[df['CLUSTER'] != -1].copy()

# atributos = [
#     'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_COR_RACA',
#     'TP_ESCOLA', 'SG_UF_PROVA', 'TP_LINGUA', 'MEDIA_GERAL_CAT', 
#     'Q001', 'Q002', 'Q003', 'Q004', 'Q005', 'Q006', 'Q007', 'Q008', 
#     'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016',  
#     'Q017', 'Q018', 'Q019', 'Q020', 'Q021', 'Q022', 'Q023', 'Q024', 
#     'Q025'
# ]

# mapAtributos = {
#     'TP_FAIXA_ETARIA' : 'Faixa Etária',
#     'TP_SEXO' : 'Sexo',
#     'TP_ESTADO_CIVIL': 'Estado Civil',
#     'TP_COR_RACA': 'Cor/raça',
#     'TP_NACIONALIDADE': 'Nacionalidade', 
#     'TP_ST_CONCLUSAO': 'Situação de conclusão do Ensino Médio',
#     'TP_ANO_CONCLUIU': 'Ano de conclusão do Ensino Médio',
#     'TP_ESCOLA': 'Tipo de Escola do Ensino Médio',
#     'SG_UF_PROVA': 'Estado que foi aplicado a prova',
#     'TP_LINGUA': 'Língua Estrangeira', 
#     'MEDIA_GERAL_CAT': 'Média das cinco avaliações',
#     'Q001': 'Escolaridade do pai ou homem responsável',
#     'Q002': 'Escolaridade da mãe ou mulher responsável',
#     'Q003': 'Ocupação do pai ou homem responsável',
#     'Q004': 'Ocupação da mãe ou mulher responsável',
#     'Q005': 'Quantidade de moradores na residência',
#     'Q006': 'Renda mensal da família',
#     'Q007': 'Presença de empregado(a) doméstico(a) na esidência',
#     'Q008': 'Presença de Banheiro na residência',
#     'Q009': 'Presença de quartos na residência',
#     'Q010': 'Presença de carro na residência',
#     'Q011': 'Presença de motocicleta na residência',
#     'Q012': 'Presença de geladeira na residência',
#     'Q013': 'Presença de freezer na residência',
#     'Q014': 'Presença de máquina de lavar roupa na residência',
#     'Q015': 'Presença de máquina de secar roupa na residência',
#     'Q016': 'Presença de forno micro-ondas na residência',
#     'Q017': 'Presença de máquina de lavar louça na residência',
#     'Q018': 'Presença de aspirador de pó na residência',
#     'Q019': 'Presença de televisão em cores na residência',
#     'Q020': 'Presença de aparelho DVD na residência',
#     'Q021': 'Presença de TV por assinatura na residência',
#     'Q022': 'Presença de telefone celular na residência',
#     'Q023': 'Presença de telefone fixo na residência',
#     'Q024': 'Presença de computador na residência',
#     'Q025': 'Acesso à Internet na residência'
# }

atributos = [
    'FAIXA_ETARIA', 
    'SEXO', 
    'ESTADO_CIVIL', 
    'COR_RACA', 
    'NACIONALIDADE', 
    'ESCOLA', 
    'REG_PROVA', 
    'LINGUA',
    'MEDIA_GERAL_CAT',
    'ESC_PAI',
    'ESC_MAE',
    'OCUP_PAI',
    'OCUP_MAE',
    'QT_MORAD',
    'RENDA',
    'EMPREG_DOM',
    'BANHEIRO',
    'QUARTO',
    'CARRO',
    'MOTO',
    'GELADEIRA',
    'FREEZER',
    'MAQ_LAV_ROUPA',
    'MAQ_SEC_ROUPA',
    'MICRO_ONDAS',
    'MAQ_LAV_LOUCA',
    'ASP_PO',
    'TV_CORES',
    'AP_DVD',
    'TV_ASSIN',
    'CELULAR',
    'TEL_FIXO',
    'COMPUTADOR',
    'INTERNET'
]

mapAtributos = {
    'FAIXA_ETARIA' : 'Faixa Etária',
    'SEXO' : 'Sexo',
    'ESTADO_CIVIL': 'Estado Civil',
    'COR_RACA': 'Cor/raça',
    'NACIONALIDADE': 'Nacionalidade', 
    'ESCOLA': 'Tipo de Escola do Ensino Médio',
    'REG_PROVA': 'Estado que foi aplicado a prova',
    'LINGUA': 'Língua Estrangeira', 
    'MEDIA_GERAL_CAT': 'Média das cinco avaliações',
    'ESC_PAI': 'Escolaridade do pai ou homem responsável',
    'ESC_MAE': 'Escolaridade da mãe ou mulher responsável',
    'OCUP_PAI': 'Ocupação do pai ou homem responsável',
    'OCUP_MAE': 'Ocupação da mãe ou mulher responsável',
    'QT_MORAD': 'Quantidade de moradores na residência',
    'RENDA': 'Renda mensal da família',
    'EMPREG_DOM': 'Presença de empregado(a) doméstico(a) na esidência',
    'BANHEIRO': 'Presença de Banheiro na residência',
    'QUARTO': 'Presença de quartos na residência',
    'CARRO': 'Presença de carro na residência',
    'MOTO': 'Presença de motocicleta na residência',
    'GELADEIRA': 'Presença de geladeira na residência',
    'FREEZER': 'Presença de freezer na residência',
    'MAQ_LAV_ROUPA': 'Presença de máquina de lavar roupa na residência',
    'MAQ_SEC_ROUPA': 'Presença de máquina de secar roupa na residência',
    'MICRO_ONDAS': 'Presença de forno micro-ondas na residência',
    'MAQ_LAV_LOUCA': 'Presença de máquina de lavar louça na residência',
    'ASP_PO': 'Presença de aspirador de pó na residência',
    'TV_CORES': 'Presença de televisão em cores na residência',
    'AP_DVD': 'Presença de aparelho DVD na residência',
    'TV_ASSIN': 'Presença de TV por assinatura na residência',
    'CELULAR': 'Presença de telefone celular na residência',
    'TEL_FIXO': 'Presença de telefone fixo na residência',
    'COMPUTADOR': 'Presença de computador na residência',
    'INTERNET': 'Acesso à Internet na residência'
}


# ==========================================
# HEATMAP POR ATRIBUTO
# ==========================================

def heatmapAtributosPorCluster(df, atributos, mapAtributos): 
    
    sns.set_theme(style="white", font_scale=1.1)
    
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
        plt.figure(figsize=(12, min(len(tabela) * 0.8, 10)))

        ax = sns.heatmap(
            tabela,
            annot=True, 
            fmt=".1f", 
            cmap="mako_r",
            linewidths=1.5,
            linecolor='white',
            cbar_kws={"label": "Percentual (%)", "shrink": .8}, 
            annot_kws={"weight": "bold", "size": 10} 
        )

        titulo_formatado = f"{mapAtributos[atributo]} por Cluster"
        plt.title(titulo_formatado, fontsize=16, fontweight='bold', pad=20, loc='left', color='#2c3e50')
        
        plt.ylabel(f"Categorias de {atributo}", fontsize=12, fontweight='semibold')
        plt.xlabel("Clusters", fontsize=12, fontweight='semibold')

        plt.yticks(rotation=0)
        plt.xticks(rotation=0)

        sns.despine(left=True, bottom=True)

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

def stackedBarAtributosPorCluster(df, atributos, mapAtributos):

    for atributo in atributos:

        # ============================================
        # TABELA PERCENTUAL
        # ============================================

        tabela = pd.crosstab(
            df["CLUSTER"],
            df[atributo],
            normalize="index"
        ) * 100

        # ordena categorias
        tabela = tabela.sort_index(axis=1)

        # ============================================
        # CRIA FIGURA
        # ============================================

        fig, ax = plt.subplots(figsize=(12, 6))

        y = np.arange(len(tabela.index))

        left = np.zeros(len(tabela.index))

        # ============================================
        # BARRAS EMPILHADAS
        # ============================================

        for categoria in tabela.columns:

            valores = tabela[categoria].values

            ax.barh(
                y,
                valores,
                left=left,
                label=str(categoria)
            )

            left += valores

        # ============================================
        # AJUSTES VISUAIS
        # ============================================

        ax.set_yticks(y)
        ax.set_yticklabels(tabela.index)

        ax.set_xlim(0, 100)

        ax.set_xlabel("Percentual (%)")
        ax.set_ylabel("Cluster")

        ax.set_title(
            f"{atributo} - {mapAtributos[atributo]} por Cluster"
        )

        # eixo percentual
        xticks = np.arange(0, 101, 10)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{x}%" for x in xticks])

        ax.legend(
            title="Categorias",
            bbox_to_anchor=(1.05, 1),
            loc="upper left"
        )

        plt.tight_layout()
        plt.show()

# stackedBarAtributosPorCluster(df, atributos, mapAtributos)

def radarAtributosPorCluster(df, atributos, mapAtributos):

    for atributo in atributos:

        # ============================================
        # TABELA PERCENTUAL
        # ============================================

        tabela = pd.crosstab(
            df["CLUSTER"],
            df[atributo],
            normalize="index"
        ) * 100

        # ============================================
        # CONFIGURAÇÃO DO RADAR
        # ============================================

        categorias = tabela.columns.tolist()

        N = len(categorias)

        angulos = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()

        # fecha o círculo
        angulos += angulos[:1]

        # ============================================
        # CRIA FIGURA
        # ============================================

        fig, ax = plt.subplots(
            figsize=(8, 8),
            subplot_kw=dict(polar=True)
        )

        # ============================================
        # PLOTA CADA CLUSTER
        # ============================================

        for cluster in tabela.index:

            valores = tabela.loc[cluster].tolist()

            # fecha o círculo
            valores += valores[:1]

            ax.plot(
                angulos,
                valores,
                linewidth=2,
                label=f"Cluster {cluster}"
            )

            ax.fill(
                angulos,
                valores,
                alpha=0.1
            )

        # ============================================
        # AJUSTES VISUAIS
        # ============================================

        ax.set_xticks(angulos[:-1])
        ax.set_xticklabels(categorias)

        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"])

        ax.set_title(
            f"{atributo} - {mapAtributos[atributo]} por Cluster",
            pad=20
        )

        ax.legend(
            loc='upper right',
            bbox_to_anchor=(1.3, 1.1)
        )

        plt.tight_layout()
        plt.show()

# radarAtributosPorCluster(df, atributos, mapAtributos)

def radarMediasAreasPorCluster(df):

    # ============================================
    # COLUNAS DAS ÁREAS
    # Ajuste conforme os nomes do seu dataset
    # ============================================

    areas = {
        'CN': 'NU_NOTA_CN',
        'CH': 'NU_NOTA_CH',
        'LC': 'NU_NOTA_LC',
        'MT': 'NU_NOTA_MT',
        'RED': 'NU_NOTA_REDACAO'
    }

    # ============================================
    # CALCULA MÉDIA POR CLUSTER
    # ============================================

    medias = df.groupby("CLUSTER")[
        list(areas.values())
    ].mean()

    # renomeia colunas para nomes curtos
    medias.columns = areas.keys()

    # ============================================
    # CONFIGURAÇÃO DO RADAR
    # ============================================

    categorias = list(medias.columns)

    N = len(categorias)

    angulos = np.linspace(
        0,
        2 * np.pi,
        N,
        endpoint=False
    ).tolist()

    # fecha o círculo
    angulos += angulos[:1]

    # ============================================
    # CRIA FIGURA
    # ============================================

    fig, ax = plt.subplots(
        figsize=(8, 8),
        subplot_kw=dict(polar=True)
    )

    # ============================================
    # PLOTA CADA CLUSTER
    # ============================================

    for cluster in medias.index:

        valores = medias.loc[cluster].tolist()

        # fecha o círculo
        valores += valores[:1]

        ax.plot(
            angulos,
            valores,
            linewidth=2,
            label=f"Cluster {cluster}"
        )

        ax.fill(
            angulos,
            valores,
            alpha=0.1
        )

    # ============================================
    # AJUSTES VISUAIS
    # ============================================

    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(categorias)

    ax.set_title(
        "Média das Áreas do ENEM por Cluster",
        pad=20
    )

    ax.legend(
        loc='upper right',
        bbox_to_anchor=(1.3, 1.1)
    )

    plt.tight_layout()
    plt.show()

# radarMediasAreasPorCluster(df)

def boxplotMediaClusters(df):

    # ============================================
    # COLUNAS DAS NOTAS
    # Ajuste conforme seu dataset
    # ============================================

    colunas_notas = [
        'NU_NOTA_CN',
        'NU_NOTA_CH',
        'NU_NOTA_LC',
        'NU_NOTA_MT',
        'NU_NOTA_REDACAO'
    ]

    # ============================================
    # CALCULA MÉDIA GERAL DO ALUNO
    # ============================================

    df = df.copy()

    df["MEDIA_GERAL"] = df[colunas_notas].mean(axis=1)

    # ============================================
    # CRIA DADOS PARA O BOXPLOT
    # ============================================

    clusters = sorted(df["CLUSTER"].unique())

    dados_boxplot = [
        df[df["CLUSTER"] == cluster]["MEDIA_GERAL"]
        for cluster in clusters
    ]

    # ============================================
    # CRIA FIGURA
    # ============================================

    fig, ax = plt.subplots(figsize=(10, 7))

    box = ax.boxplot(
        dados_boxplot,
        labels=[f"Cluster {c}" for c in clusters],
        patch_artist=True,
        showmeans=True
    )

    cores = [
        '#1f77b4',
        '#d62728',
        '#2ca02c'
    ]

    for patch, cor in zip(box['boxes'], cores):

        patch.set_facecolor(cor)

        patch.set_alpha(0.6)
    

    for media in box['means']:

        media.set_marker('o')

        media.set_markerfacecolor('red')

        media.set_markeredgecolor('black')
    
    for mediana in box['medians']:
        mediana.set_color('black')


    # ============================================
    # ADICIONA RÓTULOS
    # ============================================

    for i, dados in enumerate(dados_boxplot, start=1):

        minimo = np.min(dados)
        q1 = np.percentile(dados, 25)
        mediana = np.median(dados)
        q3 = np.percentile(dados, 75)
        maximo = np.max(dados)
        media = np.mean(dados)

        # mínimo
        ax.text(
            i + 0.18,
            minimo,
            f'Min: {minimo:.1f}',
            fontsize=8,
            bbox=dict(
                facecolor=cores[i-1],
                alpha=0.6,
                edgecolor='black',
                boxstyle='round'
            )
        )

        # Q1
        ax.text(
            i + 0.18,
            q1,
            f'Q1: {q1:.1f}',
            fontsize=8,
            bbox=dict(
                facecolor=cores[i-1],
                alpha=0.6,
                edgecolor='black',
                boxstyle='round'
            )
        )

        # mediana
        ax.text(
            i + 0.18,
            mediana,
            f'Mediana: {mediana:.1f}',
            fontsize=8,
            bbox=dict(
                facecolor=cores[i-1],
                alpha=0.6,
                edgecolor='black',
                boxstyle='round'
            )
        )

        # Q3
        ax.text(
            i + 0.18,
            q3,
            f'Q3: {q3:.1f}',
            fontsize=8,
            bbox=dict(
                facecolor=cores[i-1],
                alpha=0.6,
                edgecolor='black',
                boxstyle='round'
            )
        )

        # máximo
        ax.text(
            i + 0.18,
            maximo,
            f'Máx: {maximo:.1f}',
            fontsize=8,
            bbox=dict(
                facecolor=cores[i-1],
                alpha=0.6,
                edgecolor='black',
                boxstyle='round'
            )
        )

        # média
        ax.text(
            i - 0.4,
            media,
            f'Média: {media:.1f}',
            fontsize=8,
            bbox=dict(
                facecolor=cores[i-1],
                alpha=0.6,
                edgecolor='black',
                boxstyle='round'
            )
        )

    # ============================================
    # AJUSTES VISUAIS
    # ============================================

    ax.set_title(
        "Distribuição da Média Geral por Cluster"
    )

    ax.set_ylabel("Média Geral")

    ax.grid(
        axis='y',
        linestyle='--',
        alpha=0.5
    )

    plt.tight_layout()
    plt.show()


# boxplotMediaClusters(df)