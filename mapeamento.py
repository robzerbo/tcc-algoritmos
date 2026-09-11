from collections import defaultdict
import pandas as pd
import numpy as np

# ==============================================================================================================
# ==============================================================================================================
# MAPEAMENTO/REORDENAÇÃO DAS CORES DAS PROVAS

def reordenarString(respostas, mapa, descolamento):

    respostas = list(respostas)

    reorganizado = [''] * len(mapa)

    for i, pos in enumerate(mapa):
        reorganizado[i] = respostas[pos-descolamento]

    return ''.join(reorganizado)

def normalizarProva(row, mapas_ingles, mapas_espanhol, colunaResposta, colunaGabarito, codigoProva, descolamento):

    prova = row[codigoProva]

    # no caso de não ser a coluna de LC, não tem diferença usar o de ingles ou espanhol
    mapa = mapas_ingles.get(prova)

    if (colunaGabarito == 'TX_GABARITO_LC'):
        if (row['TP_LINGUA'] == 0):
            mapa = mapas_ingles.get(prova)
            row[colunaGabarito] = row[colunaGabarito][:5] + \
                row[colunaGabarito][10:]
        elif (row['TP_LINGUA'] == 1):
            mapa = mapas_espanhol.get(prova)
            row[colunaGabarito] = row[colunaGabarito][5:]

    respostas = reordenarString(row[colunaResposta], mapa, descolamento)
    gabarito = reordenarString(row[colunaGabarito], mapa, descolamento)

    return respostas, gabarito

def aplicarNormalizacao(chunk, mapas_ingles, mapas_espanhol, colRespostas, colGabarito, colCodigoProva, descolamento):

    respostas_CN = []
    gabaritos_CN = []

    for _, row in chunk.iterrows():

        res_CN, gab_CN = normalizarProva(
            row,
            mapas_ingles,
            mapas_espanhol,
            colRespostas,
            colGabarito,
            colCodigoProva,
            descolamento
        )

        respostas_CN.append(res_CN)
        gabaritos_CN.append(gab_CN)

    chunk[colRespostas] = respostas_CN
    chunk[colGabarito] = gabaritos_CN

    return chunk

def mapeiaRespostasGabarito(df):

    mapeamento_ingles = {
        1201: list(range(1, 46)),  # Azul_LC
        1202: [3, 2, 4, 5, 1, 43, 44, 45, 9, 10, 11, 35, 36, 33, 34, 37, 38, 39, 40, 41, 42, 6, 7, 8,
               15, 16, 17, 18, 12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 29, 30, 31, 32, 26, 27, 28],  # Amarela_LC
        1203: [3, 1, 2, 5, 4, 41, 42, 43, 38, 39, 40, 44, 45, 36, 37, 33, 34, 35, 30, 31, 32, 27, 28,
               29, 23, 24, 25, 26, 20, 21, 22, 17, 18, 19, 13, 14, 15, 16, 9, 10, 11, 12, 6, 7, 8],  # Rosa_LC
        1204: [4, 5, 1, 3, 2, 9, 10, 11, 43, 44, 45, 24, 25, 19, 20, 21, 22, 23, 12, 13, 14, 29, 30,
               31, 39, 40, 41, 42, 26, 27, 28, 6, 7, 8, 15, 16, 17, 18, 35, 36, 37, 38, 32, 33, 34],  # Branca_LC
        1191: list(range(46, 91)),  # Azul_CH
        1192: [79, 80, 81, 82, 71, 72, 73, 74, 75, 76, 77, 78, 48, 49, 50, 51, 83, 84, 85, 86, 87, 88, 89,
               90, 56, 57, 58, 52, 53, 54, 55, 67, 68, 69, 70, 59, 60, 61, 62, 63, 64, 65, 66, 46, 47],  # Amarela_CH
        1193: [87, 88, 89, 90, 80, 81, 82, 83, 84, 46, 47, 48, 57, 58, 59, 60, 72, 73, 74, 75, 65, 66, 67,
               68, 69, 70, 71, 53, 54, 55, 56, 49, 50, 51, 52, 61, 62, 63, 64, 76, 77, 78, 79, 85, 86],  # Branca_CH
        1194: [54, 55, 56, 57, 61, 62, 63, 64, 65, 58, 59, 60, 87, 88, 89, 90, 50, 51, 52, 53, 46, 47, 48,
               49, 80, 81, 82, 83, 84, 85, 86, 68, 69, 70, 71, 76, 77, 78, 79, 72, 73, 74, 75, 66, 67],  # Rosa_CH
        1221: list(range(91, 136)),  # Azul_CN
        1222: [123, 124, 125, 126, 127, 128, 103, 104, 105, 106, 107, 108, 109, 110, 111, 99, 100, 101, 102, 129, 91, 92,
               93, 130, 131, 132, 133, 96, 97, 98, 94, 95, 134, 135, 120, 121, 122, 115, 116, 117, 118, 119, 112, 113, 114],  # Amarela_CN
        1223: [130, 131, 132, 133, 134, 135, 126, 127, 128, 129, 121, 122, 123, 124, 125, 117, 118, 119, 120, 113, 114, 115,
               116, 109, 110, 111, 112, 106, 107, 108, 104, 105, 102, 103, 99, 100, 101, 91, 92, 93, 94, 98, 95, 96, 97],  # Rosa_CN
        1224: [100, 101, 102, 103, 104, 105, 119, 120, 121, 122, 131, 132, 133, 134, 135, 91, 92, 93, 94, 99, 123, 124, 125,
               95, 96, 97, 98, 126, 127, 128, 129, 130, 117, 118, 106, 107, 108, 113, 114, 115, 116, 109, 110, 111, 112],  # Cinza_CN
        1211: list(range(136, 181)),  # Azul_MT,
        1212: [164, 165, 166, 144, 145, 149, 150, 151, 146, 147, 148, 136, 137, 138, 161, 162, 163, 173, 174, 175, 176, 154, 155,
               156, 157, 170, 171, 172, 177, 178, 139, 140, 158, 159, 160, 141, 142, 143, 179, 180, 152, 153, 167, 168, 169],   # Amarela_MT
        1213: [150, 151, 152, 171, 172, 165, 166, 167, 168, 169, 170, 175, 176, 177, 153, 154, 155, 140, 141, 142, 143, 159, 160,
               161, 162, 144, 145, 146, 138, 139, 173, 174, 156, 157, 158, 178, 179, 180, 136, 137, 163, 164, 147, 148, 149],  # Rosa_MT
        1214: [166, 167, 168, 161, 162, 156, 157, 158, 147, 148, 149, 150, 151, 152, 175, 176, 177, 136, 137, 138, 139, 171, 172,
               173, 174, 140, 141, 142, 169, 170, 159, 160, 178, 179, 180, 153, 154, 155, 143, 144, 145, 146, 163, 164, 165],  # Cinza_MT
    }

    mapeamento_espanhol = {
        1201: list(range(1, 46)),  # Azul_LC
        1202: [5, 1, 4, 2, 3, 43, 44, 45, 9, 10, 11, 35, 36, 33, 34, 37, 38, 39, 40, 41, 42, 6, 7, 8,
               15, 16, 17, 18, 12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 29, 30, 31, 32, 26, 27, 28],  # Amarela_LC
        1203: [2, 4, 5, 1, 3, 41, 42, 43, 38, 39, 40, 44, 45, 36, 37, 33, 34, 35, 30, 31, 32, 27, 28,
               29, 23, 24, 25, 26, 20, 21, 22, 17, 18, 19, 13, 14, 15, 16, 9, 10, 11, 12, 6, 7, 8],  # Rosa_LC
        1204: [4, 5, 2, 3, 1, 9, 10, 11, 43, 44, 45, 24, 25, 19, 20, 21, 22, 23, 12, 13, 14, 29, 30,
               31, 39, 40, 41, 42, 26, 27, 28, 6, 7, 8, 15, 16, 17, 18, 35, 36, 37, 38, 32, 33, 34],  # Branca_LC
        1191: list(range(46, 91)),  # Azul_CH
        1192: [79, 80, 81, 82, 71, 72, 73, 74, 75, 76, 77, 78, 48, 49, 50, 51, 83, 84, 85, 86, 87, 88, 89,
               90, 56, 57, 58, 52, 53, 54, 55, 67, 68, 69, 70, 59, 60, 61, 62, 63, 64, 65, 66, 46, 47],  # Amarela_CH
        1193: [87, 88, 89, 90, 80, 81, 82, 83, 84, 46, 47, 48, 57, 58, 59, 60, 72, 73, 74, 75, 65, 66, 67,
               68, 69, 70, 71, 53, 54, 55, 56, 49, 50, 51, 52, 61, 62, 63, 64, 76, 77, 78, 79, 85, 86],  # Branca_CH
        1194: [54, 55, 56, 57, 61, 62, 63, 64, 65, 58, 59, 60, 87, 88, 89, 90, 50, 51, 52, 53, 46, 47, 48,
               49, 80, 81, 82, 83, 84, 85, 86, 68, 69, 70, 71, 76, 77, 78, 79, 72, 73, 74, 75, 66, 67],  # Rosa_CH
        1221: list(range(91, 136)),  # Azul_CN
        1222: [123, 124, 125, 126, 127, 128, 103, 104, 105, 106, 107, 108, 109, 110, 111, 99, 100, 101, 102, 129, 91, 92,
               93, 130, 131, 132, 133, 96, 97, 98, 94, 95, 134, 135, 120, 121, 122, 115, 116, 117, 118, 119, 112, 113, 114],  # Amarela_CN
        1223: [130, 131, 132, 133, 134, 135, 126, 127, 128, 129, 121, 122, 123, 124, 125, 117, 118, 119, 120, 113, 114, 115,
               116, 109, 110, 111, 112, 106, 107, 108, 104, 105, 102, 103, 99, 100, 101, 91, 92, 93, 94, 98, 95, 96, 97],  # Rosa_CN
        1224: [100, 101, 102, 103, 104, 105, 119, 120, 121, 122, 131, 132, 133, 134, 135, 91, 92, 93, 94, 99, 123, 124, 125,
               95, 96, 97, 98, 126, 127, 128, 129, 130, 117, 118, 106, 107, 108, 113, 114, 115, 116, 109, 110, 111, 112],  # Cinza_CN
        1211: list(range(136, 181)),  # Azul_MT,
        1212: [164, 165, 166, 144, 145, 149, 150, 151, 146, 147, 148, 136, 137, 138, 161, 162, 163, 173, 174, 175, 176, 154, 155,
               156, 157, 170, 171, 172, 177, 178, 139, 140, 158, 159, 160, 141, 142, 143, 179, 180, 152, 153, 167, 168, 169],   # Amarela_MT
        1213: [150, 151, 152, 171, 172, 165, 166, 167, 168, 169, 170, 175, 176, 177, 153, 154, 155, 140, 141, 142, 143, 159, 160,
               161, 162, 144, 145, 146, 138, 139, 173, 174, 156, 157, 158, 178, 179, 180, 136, 137, 163, 164, 147, 148, 149],  # Rosa_MT
        1214: [166, 167, 168, 161, 162, 156, 157, 158, 147, 148, 149, 150, 151, 152, 175, 176, 177, 136, 137, 138, 139, 171, 172,
               173, 174, 140, 141, 142, 169, 170, 159, 160, 178, 179, 180, 153, 154, 155, 143, 144, 145, 146, 163, 164, 165],  # Cinza_MT
    }


    print("Iniciando Mapeamento...")

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_LC', 'TX_GABARITO_LC', 'CO_PROVA_LC', 1
    )

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_CH', 'TX_GABARITO_CH', 'CO_PROVA_CH', 46
    )

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_CN', 'TX_GABARITO_CN', 'CO_PROVA_CN', 91
    )

    df = aplicarNormalizacao(
        df, mapeamento_ingles, mapeamento_espanhol,
        'TX_RESPOSTAS_MT', 'TX_GABARITO_MT', 'CO_PROVA_MT', 136
    )

    print("Mapeamento concluído!")
    print("Total Mapeado:", len(df))

    return df

# ==============================================================================================================
# ==============================================================================================================
# CALCULA ACERTO/ERROS E SOMA TUDO NO FINAL PARA CADA ÁREA

def resultadoDeACertosPorArea(df):

    print('Iniciando Calculo de acerto por questão...')

    areas = ['LC', 'CH', 'CN', 'MT']
    novas_colunas = {}

    for area in areas:

        resp_col = f'TX_RESPOSTAS_{area}'
        gab_col = f'TX_GABARITO_{area}'

        respostas = df[resp_col].astype(str).str.strip()
        gabaritos = df[gab_col].astype(str).str.strip()

        if area == 'LC':
            inicio = 1
            fim = 46

        elif area == 'CH':
            inicio = 46
            fim = 91

        elif area == 'CN':
            inicio = 91
            fim = 136

        elif area == 'MT':
            inicio = 136
            fim = 181

        tamanho = fim - inicio

        resp_array = np.array(respostas.tolist(), dtype=f"<U{tamanho}")
        gab_array = np.array(gabaritos.tolist(), dtype=f"<U{tamanho}")

        resp_matrix = resp_array.view("U1").reshape(-1, tamanho)
        gab_matrix = gab_array.view("U1").reshape(-1, tamanho)

        acertos = (resp_matrix == gab_matrix).astype("int8")

        for j in range(tamanho):
            novas_colunas[f"P_Q{inicio+j}_{area}"] = acertos[:, j]

    novas_colunas = pd.DataFrame(novas_colunas, index=df.index)
    df = pd.concat([df, novas_colunas], axis=1)

    print('Calculo de acerto por questão concluído!')

    return df


# ==============================================================================================================
# ==============================================================================================================
# MAPEIA AS QUESTÕES PARA HABILIDADES

PROVAS_AZUIS = {
    "LC": 1201,
    "CH": 1191,
    "MT": 1211,
    "CN": 1221,
}

AREAS = ["LC", "CH", "CN", "MT"]


def mapeiaPerguntaParaHabilidade(
    df_resp,
    caminho_itens="ITENS_PROVA_2023.csv",
    verbose=False,
):
    """
    Recebe o dataframe já filtrado (df_resp) vindo do pipeline principal (a base
    completa até aquele ponto) e mapeia cada questão para a habilidade correspondente
    do ENEM. Retorna praticamente a mesma base recebida, só que as colunas de questão
    (P_Q<n>_<AREA>) são substituídas pelas colunas de habilidade (<AREA>_H<n>) — todas
    as demais colunas da base (notas, questionário socioeconômico, TX_RESPOSTAS,
    TX_GABARITO, CO_PROVA etc.) são mantidas como vieram.

    Parâmetros
    ----------
    df_resp : pd.DataFrame
        Dataframe já filtrado vindo do pipeline principal (main). NÃO é lido de
        arquivo aqui: quem chama a função é responsável por fornecê-lo.
    caminho_itens : str
        Caminho para o CSV com os itens da prova (ex.: "ITENS_PROVA_2023.csv"),
        usado apenas para o mapeamento questão -> habilidade (é uma tabela de
        referência, não faz parte da base do pipeline).
    verbose : bool
        Se True, imprime os mesmos logs do script original.

    Retorna
    -------
    pd.DataFrame
        A base recebida com as colunas de questão trocadas pelas colunas de habilidade.
    """
    print("Iniciando mapeamento de questões para habilidades...")

    # Trabalha em cópia para não alterar o dataframe do chamador
    df_resp = df_resp.copy()

    # ==========================================================
    # 1. CARREGAR ITENS DA PROVA
    # ==========================================================
    df_itens = pd.read_csv(
        caminho_itens,
        sep=";",
        encoding="latin1",
    )

    if verbose:
        print(df_resp.columns.tolist())

    # ==========================================================
    # 2. REMOVER ITENS ABANDONADOS
    # ==========================================================
    df_itens = df_itens[
        df_itens["CO_PROVA"] == df_itens["SG_AREA"].map(PROVAS_AZUIS)
    ].copy()

    if verbose:
        for area in AREAS:
            qtd = len(df_itens[df_itens["SG_AREA"] == area])
            print(area, qtd)

    # ==========================================================
    # 3. CRIAR MAPEAMENTO QUESTÃO -> HABILIDADE
    # ==========================================================

    # mapeamento "normal": coluna -> habilidade (não depende de idioma)
    habilidade_por_questao = {}

    # mapeamento das 5 questões de língua estrangeira do LC:
    # coluna -> {0: habilidade_ingles, 1: habilidade_espanhol}
    habilidade_lingua_por_questao = {}

    for area in AREAS:
        itens_area = (
            df_itens[df_itens["SG_AREA"] == area]
            .sort_values(["CO_POSICAO", "TP_LINGUA"])
            .reset_index(drop=True)
        )
        for _, row in itens_area.iterrows():
            numero_questao = int(row["CO_POSICAO"])
            coluna_resposta = f"P_Q{numero_questao}_{area}"
            habilidade = f"{area}_H{int(row['CO_HABILIDADE'])}"

            if area == "LC" and numero_questao <= 5:
                tp = int(row["TP_LINGUA"])  # 0 = inglês, 1 = espanhol
                habilidade_lingua_por_questao.setdefault(coluna_resposta, {})[tp] = habilidade
            else:
                habilidade_por_questao[coluna_resposta] = habilidade

    if verbose:
        print("Questões (idioma único) mapeadas:", len(habilidade_por_questao))
        print("Questões de língua estrangeira mapeadas:", len(habilidade_lingua_por_questao))

    # ==========================================================
    # 4. AGRUPAR QUESTÕES POR HABILIDADE
    # ==========================================================
    COL_IDIOMA = "TP_LINGUA"

    questoes_por_habilidade = defaultdict(list)

    # Colunas de questão originais que serão "consumidas" pelo mapeamento e
    # substituídas pelas colunas de habilidade na base final.
    colunas_questoes_originais = []
    # Colunas virtuais (auxiliares) criadas apenas para o split por idioma do LC;
    # não devem sobrar na base final.
    colunas_virtuais = []

    # 4.1 colunas normais (mapeamento fixo)
    for questao, habilidade in habilidade_por_questao.items():
        if questao in df_resp.columns:
            questoes_por_habilidade[habilidade].append(questao)
            colunas_questoes_originais.append(questao)

    # 4.2 colunas de língua estrangeira: colunas "virtuais" por habilidade,
    # preenchidas só para quem fez aquele idioma (NaN para o resto, ignorado depois)
    for coluna, mapa_idioma in habilidade_lingua_por_questao.items():
        if coluna not in df_resp.columns:
            continue
        colunas_questoes_originais.append(coluna)
        for tp, habilidade in mapa_idioma.items():
            nome_col_virtual = f"{coluna}_tp{tp}"
            df_resp[nome_col_virtual] = df_resp[coluna].where(df_resp[COL_IDIOMA] == tp)
            questoes_por_habilidade[habilidade].append(nome_col_virtual)
            colunas_virtuais.append(nome_col_virtual)

    if verbose:
        print("Quantidade de habilidades (total):", len(questoes_por_habilidade))

    # ==========================================================
    # 5. CONSTRUIR MATRIZ ALUNO x HABILIDADE
    # ==========================================================
    dados_habilidades = {}

    for habilidade, questoes in questoes_por_habilidade.items():
        # Conjuntiva: 'mean == 1' // Disjuntiva: 'mean > 0'
        dados_habilidades[habilidade] = (df_resp[questoes].mean(axis=1) == 1).astype(int)

    df_habilidades = pd.DataFrame(dados_habilidades)

    ordem_habilidades = [
        f"{area}_H{i}"
        for area in AREAS
        for i in range(1, 31)
    ]

    # Retirado pois não está presente em questão da área de LC
    if "LC_H2" in ordem_habilidades:
        ordem_habilidades.remove("LC_H2")

    # Mantém apenas habilidades que de fato existem na matriz construída
    ordem_habilidades = [h for h in ordem_habilidades if h in df_habilidades.columns]

    df_habilidades = df_habilidades[ordem_habilidades]

    if verbose:
        print()
        print("Número de habilidades encontradas:", len(df_habilidades.columns))
        print(df_habilidades.shape)

    # ==========================================================
    # 5.1 MONTAR MATRIZ FINAL (base recebida - colunas de questão + habilidades)
    # ==========================================================
    colunas_para_remover = set(colunas_questoes_originais) | set(colunas_virtuais)
    df_base_sem_questoes = df_resp.drop(
        columns=[c for c in colunas_para_remover if c in df_resp.columns]
    )

    df_habilidades_export = pd.concat(
        [
            df_base_sem_questoes.reset_index(drop=True),
            df_habilidades.reset_index(drop=True),
        ],
        axis=1,
    )

    print("Mapeamento de questões para habilidades concluído!")

    return df_habilidades_export