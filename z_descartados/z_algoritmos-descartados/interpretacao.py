import ast
import pandas as pd

arquivo = "RA_M_FILTRADO_lift_clusterizado"

ra = pd.read_csv(
        arquivo+'.csv',
        encoding='latin1',
        sep=';'
    )


# =====================================================
# MAPA DE HABILIDADES POR ÁREA
# =====================================================
habilidades = {
    'LC': {
        9: 'H9 - Reconhecer manifestações corporais de movimento como originárias de necessidades cotidianas',
        10: 'H10 - Reconhecer necessidade de transformação de hábitos corporais em função de necessidades cinestésicas',
        11: 'H11 - Reconhecer linguagem corporal como meio de interação social',
        12: 'H12 - Reconhecer diferentes funções da arte e do trabalho dos artistas',
        13: 'H13 - Analisar produções artísticas como meio de explicar diferentes culturas',
        14: 'H14 - Reconhecer valor da diversidade artística e inter-relações de elementos de grupos sociais',
        15: 'H15 - Estabelecer relações entre texto literário e momento de sua produção',
        16: 'H16 - Relacionar informações sobre concepções artísticas e construção do texto literário',
        17: 'H17 - Reconhecer valores sociais e humanos no patrimônio literário nacional',
        18: 'H18 - Identificar elementos de progressão temática e organização de textos',
        19: 'H19 - Analisar função da linguagem predominante nos textos',
        20: 'H20 - Reconhecer importância do patrimônio linguístico para preservação da memória nacional',
        21: 'H21 - Reconhecer recursos verbais e não-verbais para criar e mudar comportamentos',
        22: 'H22 - Relacionar opiniões, temas, assuntos e recursos linguísticos em textos',
        23: 'H23 - Inferir objetivos do produtor e público-alvo pela análise dos procedimentos argumentativos',
        24: 'H24 - Reconhecer estratégias argumentativas para convencimento do público',
        25: 'H25 - Identificar marcas linguísticas que singularizam variedades linguísticas sociais e regionais',
        26: 'H26 - Relacionar variedades linguísticas a situações específicas de uso social',
        27: 'H27 - Reconhecer usos da norma padrão da língua portuguesa',
        28: 'H28 - Reconhecer função e impacto social das tecnologias da comunicação',
        29: 'H29 - Identificar tecnologias da comunicação pela análise de suas linguagens',
        30: 'H30 - Relacionar tecnologias de comunicação ao desenvolvimento das sociedades',
    },
    'CH': {
        1: 'H1 - Interpretar historicamente/geograficamente fontes documentais sobre aspectos da cultura',
        2: 'H2 - Analisar produção da memória pelas sociedades humanas',
        3: 'H3 - Associar manifestações culturais do presente a seus processos históricos',
        4: 'H4 - Comparar pontos de vista em diferentes fontes sobre determinado aspecto da cultura',
        5: 'H5 - Identificar manifestações da diversidade do patrimônio cultural e artístico',
        6: 'H6 - Interpretar representações gráficas e cartográficas dos espaços geográficos',
        7: 'H7 - Identificar significados histórico-geográficos das relações de poder entre nações',
        8: 'H8 - Analisar ação dos estados nacionais na dinâmica dos fluxos populacionais',
        9: 'H9 - Comparar significado histórico-geográfico das organizações políticas e socioeconômicas',
        10: 'H10 - Reconhecer dinâmica dos movimentos sociais e importância da participação coletiva',
        11: 'H11 - Identificar registros de práticas de grupos sociais no tempo e no espaço',
        12: 'H12 - Analisar o papel da justiça como instituição na organização das sociedades',
        13: 'H13 - Analisar atuação dos movimentos sociais em processos de disputa pelo poder',
        14: 'H14 - Comparar diferentes pontos de vista sobre situações histórico-geográficas',
        15: 'H15 - Avaliar criticamente conflitos culturais, sociais, políticos e econômicos',
        16: 'H16 - Identificar registros sobre papel das técnicas e tecnologias na organização do trabalho',
        17: 'H17 - Analisar fatores que explicam impacto das novas tecnologias no processo produtivo',
        18: 'H18 - Analisar processos de produção ou circulação de riquezas e implicações sócio-espaciais',
        19: 'H19 - Reconhecer transformações técnicas e tecnológicas nas formas de uso dos espaços',
        20: 'H20 - Selecionar argumentos sobre modificações impostas pelas tecnologias à vida social',
        21: 'H21 - Identificar papel dos meios de comunicação na construção da vida social',
        22: 'H22 - Analisar lutas sociais e conquistas em mudanças nas legislações ou políticas públicas',
        23: 'H23 - Analisar importância dos valores éticos na estruturação política das sociedades',
        24: 'H24 - Relacionar cidadania e democracia na organização das sociedades',
        25: 'H25 - Identificar estratégias que promovam formas de inclusão social',
        26: 'H26 - Identificar processo de ocupação dos meios físicos e relações da vida humana com a paisagem',
        27: 'H27 - Analisar criticamente interações da sociedade com o meio físico',
        28: 'H28 - Relacionar uso das tecnologias com impactos sócio-ambientais',
        29: 'H29 - Reconhecer função dos recursos naturais na produção do espaço geográfico',
        30: 'H30 - Avaliar relações entre preservação e degradação da vida no planeta',
    },
    'CN': {
        1: 'H1 - Reconhecer características de fenômenos ondulatórios ou oscilatórios',
        2: 'H2 - Associar solução de problemas ao desenvolvimento científico e tecnológico',
        3: 'H3 - Confrontar interpretações científicas com interpretações baseadas no senso comum',
        4: 'H4 - Avaliar propostas de intervenção no ambiente considerando qualidade de vida',
        5: 'H5 - Dimensionar circuitos ou dispositivos elétricos de uso cotidiano',
        6: 'H6 - Relacionar informações para compreender manuais de aparelhos tecnológicos',
        7: 'H7 - Selecionar testes de controle para comparação de materiais e produtos',
        8: 'H8 - Identificar etapas em processos de obtenção e transformação de recursos naturais',
        9: 'H9 - Compreender importância dos ciclos biogeoquímicos ou do fluxo de energia para a vida',
        10: 'H10 - Analisar perturbações ambientais identificando fontes e destino dos poluentes',
        11: 'H11 - Reconhecer benefícios, limitações e aspectos éticos da biotecnologia',
        12: 'H12 - Avaliar impactos em ambientes naturais decorrentes de atividades sociais ou econômicas',
        13: 'H13 - Reconhecer mecanismos de transmissão da vida e manifestação de características dos seres vivos',
        14: 'H14 - Identificar padrões em fenômenos e processos vitais dos organismos',
        15: 'H15 - Interpretar modelos e experimentos para explicar fenômenos biológicos',
        16: 'H16 - Compreender papel da evolução na produção de padrões e processos biológicos',
        17: 'H17 - Relacionar informações em diferentes formas de linguagem usadas nas ciências',
        18: 'H18 - Relacionar propriedades físicas, químicas ou biológicas de produtos a suas finalidades',
        19: 'H19 - Avaliar métodos das ciências naturais que contribuam para solucionar problemas sociais',
        20: 'H20 - Caracterizar causas ou efeitos dos movimentos de partículas, substâncias ou objetos',
        21: 'H21 - Utilizar leis físicas e químicas para interpretar processos naturais ou tecnológicos',
        22: 'H22 - Compreender fenômenos decorrentes da interação entre radiação e matéria',
        23: 'H23 - Avaliar possibilidades de geração, uso ou transformação de energia',
        24: 'H24 - Utilizar códigos e nomenclatura da química para caracterizar substâncias',
        25: 'H25 - Caracterizar materiais ou substâncias identificando implicações de sua obtenção',
        26: 'H26 - Avaliar implicações sociais e ambientais na produção de recursos energéticos',
        27: 'H27 - Avaliar propostas de intervenção no meio ambiente aplicando conhecimentos químicos',
        28: 'H28 - Associar características adaptativas dos organismos com seu modo de vida',
        29: 'H29 - Interpretar experimentos que utilizam seres vivos analisando implicações ambientais',
        30: 'H30 - Avaliar propostas identificando aquelas que visam à preservação da saúde e do ambiente',
    },
    'MT': {
        1: 'H1 - Reconhecer diferentes significados e representações dos números no contexto social',
        2: 'H2 - Identificar padrões numéricos ou princípios de contagem',
        3: 'H3 - Resolver situação-problema envolvendo conhecimentos numéricos',
        4: 'H4 - Avaliar razoabilidade de resultado numérico na construção de argumentos',
        5: 'H5 - Avaliar propostas de intervenção na realidade utilizando conhecimentos numéricos',
        6: 'H6 - Interpretar localização e movimentação de pessoas/objetos no espaço',
        7: 'H7 - Identificar características de figuras planas ou espaciais',
        8: 'H8 - Resolver situação-problema com conhecimentos geométricos de espaço e forma',
        9: 'H9 - Utilizar conhecimentos geométricos na seleção de argumentos para problemas cotidianos',
        10: 'H10 - Identificar relações entre grandezas e unidades de medida',
        11: 'H11 - Utilizar noção de escalas na leitura de representação de situação do cotidiano',
        12: 'H12 - Resolver situação-problema que envolva medidas de grandezas',
        13: 'H13 - Avaliar resultado de uma medição na construção de argumento consistente',
        14: 'H14 - Avaliar proposta de intervenção na realidade usando conhecimentos de grandezas e medidas',
        15: 'H15 - Identificar relação de dependência entre grandezas',
        16: 'H16 - Resolver situação-problema envolvendo variação de grandezas proporcionais',
        17: 'H17 - Analisar informações envolvendo variação de grandezas como recurso argumentativo',
        18: 'H18 - Avaliar propostas de intervenção na realidade envolvendo variação de grandezas',
        19: 'H19 - Identificar representações algébricas que expressem relação entre grandezas',
        20: 'H20 - Interpretar gráfico cartesiano que represente relações entre grandezas',
        21: 'H21 - Resolver situação-problema cuja modelagem envolva conhecimentos algébricos',
        22: 'H22 - Utilizar conhecimentos algébricos/geométricos como recurso argumentativo',
        23: 'H23 - Avaliar propostas de intervenção na realidade utilizando conhecimentos algébricos',
        24: 'H24 - Utilizar informações expressas em gráficos ou tabelas para fazer inferências',
        25: 'H25 - Resolver problema com dados apresentados em tabelas ou gráficos',
        26: 'H26 - Analisar informações em gráficos ou tabelas como recurso argumentativo',
        27: 'H27 - Calcular medidas de tendência central ou de dispersão de dados',
        28: 'H28 - Resolver situação-problema com conhecimentos de estatística e probabilidade',
        29: 'H29 - Utilizar conhecimentos de estatística e probabilidade como recurso argumentativo',
        30: 'H30 - Avaliar propostas de intervenção utilizando conhecimentos de estatística e probabilidade',
    }
}

# =====================================================
# MAPA DE POSIÇÃO -> (ÁREA, HABILIDADE)
# =====================================================
itens_raw = """6	LC	9
7	LC	17
8	LC	27
9	LC	30
10	LC	29
11	LC	23
12	LC	15
13	LC	16
14	LC	29
15	LC	30
16	LC	26
17	LC	27
18	LC	28
19	LC	23
20	LC	24
21	LC	25
22	LC	20
23	LC	22
24	LC	21
25	LC	16
26	LC	17
27	LC	18
28	LC	19
29	LC	15
30	LC	15
31	LC	16
32	LC	14
33	LC	13
34	LC	14
35	LC	11
36	LC	12
37	LC	12
38	LC	13
39	LC	4
40	LC	11
41	LC	10
42	LC	10
43	LC	1
44	LC	22
45	LC	3
46	CH	6
47	CH	9
48	CH	17
49	CH	8
50	CH	5
51	CH	1
52	CH	23
53	CH	26
54	CH	1
55	CH	21
56	CH	24
57	CH	23
58	CH	2
59	CH	3
60	CH	22
61	CH	16
62	CH	7
63	CH	11
64	CH	27
65	CH	13
66	CH	15
67	CH	30
68	CH	26
69	CH	12
70	CH	15
71	CH	19
72	CH	20
73	CH	29
74	CH	9
75	CH	10
76	CH	6
77	CH	8
78	CH	27
79	CH	11
80	CH	22
81	CH	12
82	CH	16
83	CH	28
84	CH	3
85	CH	14
86	CH	25
87	CH	7
88	CH	18
89	CH	30
90	CH	4
91	CN	4
92	CN	3
93	CN	12
94	CN	7
95	CN	28
96	CN	26
97	CN	3
98	CN	28
99	CN	30
100	CN	20
101	CN	14
102	CN	24
103	CN	16
104	CN	25
105	CN	8
106	CN	11
107	CN	29
108	CN	6
109	CN	7
110	CN	17
111	CN	1
112	CN	1
113	CN	23
114	CN	17
115	CN	10
116	CN	9
117	CN	22
118	CN	18
119	CN	21
120	CN	5
121	CN	4
122	CN	6
123	CN	24
124	CN	20
125	CN	13
126	CN	2
127	CN	15
128	CN	2
129	CN	10
130	CN	12
131	CN	18
132	CN	21
133	CN	27
134	CN	29
135	CN	19
136	MT	8
137	MT	27
138	MT	30
139	MT	24
140	MT	27
141	MT	28
142	MT	14
143	MT	5
144	MT	12
145	MT	9
146	MT	4
147	MT	16
148	MT	9
149	MT	11
150	MT	19
151	MT	20
152	MT	22
153	MT	17
154	MT	7
155	MT	12
156	MT	20
157	MT	25
158	MT	5
159	MT	23
160	MT	29
162	MT	19
163	MT	6
165	MT	8
166	MT	26
167	MT	18
168	MT	28
169	MT	2
170	MT	22
171	MT	3
172	MT	13
173	MT	10
174	MT	6
175	MT	21
176	MT	2
177	MT	15
178	MT	15
179	MT	1
180	MT	30"""

# Constrói mapa posicao -> (area, habilidade)
mapa_posicao = {}
for linha in itens_raw.strip().split('\n'):
    partes = linha.strip().split('\t')
    posicao = int(partes[0])
    area = partes[1]
    hab = int(partes[2])
    mapa_posicao[posicao] = (area, hab)

# Constrói mapa codigo_coluna -> descricao_habilidade
# ex: 'P_Q62_CH' -> posicao 62 -> CH H7
def codigo_para_habilidade(codigo):
    # extrai número da questão: P_Q62_CH -> 62
    try:
        num = int(codigo.split('_Q')[1].split('_')[0])
        if num in mapa_posicao:
            area, hab = mapa_posicao[num]
            return f"{area} H{hab}: {habilidades[area][hab]}"
    except:
        pass
    return codigo  # fallback

# =====================================================
# ANÁLISE DOS CLUSTERS COM HABILIDADES
# =====================================================
for cluster_id in sorted(ra['CLUSTER'].unique()):
    if cluster_id == -1:
        continue
    subset = ra[ra['CLUSTER'] == cluster_id]
    itens_cluster = []
    for _, row in subset.iterrows():
        try:
            antecedentes = ast.literal_eval(row['antecedents'])
            consequentes = ast.literal_eval(row['consequents'])
        except:
            antecedentes = [x.strip().strip("'{}") for x in str(row['antecedents']).split(',')]
            consequentes = [x.strip().strip("'{}") for x in str(row['consequents']).split(',')]
        itens_cluster.extend(list(antecedentes))
        itens_cluster.extend(list(consequentes))

    freq = pd.Series(itens_cluster).value_counts().head(5)
    print(f"\n=== Cluster {cluster_id} ({len(subset)} regras) ===")
    for questao, count in freq.items():
        descricao = codigo_para_habilidade(questao)
        print(f"  {questao} ({count}x): {descricao}")