# -*- coding: utf-8 -*-
"""Mapa H-> competencia de area, para as 4 areas do ENEM (prefixos LC/MT/CN/CH)."""

COMPETENCIAS = {
    "LC": {
        1: "Aplicar as tecnologias da comunicação e informação",
        2: "Conhecer e usar língua(s) estrangeira(s) moderna(s)",
        3: "Compreender e usar a linguagem corporal",
        4: "Compreender a arte como saber cultural e estético",
        5: "Analisar, interpretar e aplicar recursos expressivos das linguagens",
        6: "Compreender e usar os sistemas simbólicos das diferentes linguagens",
        7: "Confrontar opiniões e pontos de vista sobre as diferentes linguagens",
        8: "Compreender e usar a língua portuguesa como língua materna",
        9: "Entender as tecnologias da comunicação e informação (natureza, função e impacto)",
    },
    "MT": {
        1: "Construir significados para números naturais, inteiros, racionais e reais",
        2: "Utilizar o conhecimento geométrico",
        3: "Construir noções de grandezas e medidas",
        4: "Construir noções de variação de grandezas",
        5: "Modelar e resolver problemas com variáveis socioeconômicas/técnico-científicas (álgebra)",
        6: "Interpretar informações de gráficos e tabelas",
        7: "Compreender fenômenos aleatórios (estatística e probabilidade)",
    },
    "CN": {
        1: "Compreender as ciências naturais e tecnologias como construções humanas",
        2: "Identificar e aplicar tecnologias associadas às ciências naturais",
        3: "Associar degradação/conservação ambiental a processos produtivos e científico-tecnológicos",
        4: "Compreender interações organismo-ambiente e saúde humana",
        5: "Entender métodos e procedimentos das ciências naturais",
        6: "Apropriar-se de conhecimentos de física",
        7: "Apropriar-se de conhecimentos de química",
        8: "Apropriar-se de conhecimentos de biologia",
    },
    "CH": {
        1: "Compreender os elementos culturais que constituem as identidades",
        2: "Compreender as transformações dos espaços geográficos",
        3: "Compreender a produção e o papel histórico das instituições sociais, políticas e econômicas",
        4: "Entender as transformações técnicas e tecnológicas",
        5: "Utilizar conhecimentos históricos para cidadania e democracia",
        6: "Compreender a sociedade e a natureza e suas interações no espaço",
    },
}

# faixas de H por competencia, por area
FAIXAS = {
    "LC": {1: range(1, 5), 2: range(5, 9), 3: range(9, 12), 4: range(12, 15),
           5: range(15, 18), 6: range(18, 21), 7: range(21, 25), 8: range(25, 28), 9: range(28, 31)},
    "MT": {1: range(1, 6), 2: range(6, 10), 3: range(10, 15), 4: range(15, 19),
           5: range(19, 24), 6: range(24, 27), 7: range(27, 31)},
    "CN": {1: range(1, 5), 2: range(5, 8), 3: range(8, 13), 4: range(13, 17),
           5: range(17, 20), 6: range(20, 24), 7: range(24, 28), 8: range(28, 31)},
    "CH": {1: range(1, 6), 2: range(6, 11), 3: range(11, 16), 4: range(16, 21),
           5: range(21, 26), 6: range(26, 31)},
}


def build_map():
    m = {}
    for area, faixas in FAIXAS.items():
        for comp_num, rng in faixas.items():
            for h in rng:
                item = f"{area}_H{h}"
                m[item] = {
                    "area": area,
                    "h": h,
                    "competencia_num": comp_num,
                    "competencia_titulo": COMPETENCIAS[area][comp_num],
                }
    return m


H_MAP = build_map()

AREA_NOME = {"LC": "Linguagens, Códigos e suas Tecnologias", "MT": "Matemática e suas Tecnologias",
             "CN": "Ciências da Natureza e suas Tecnologias", "CH": "Ciências Humanas e suas Tecnologias"}


def label(item):
    """Retorna rotulo curto: 'LC_H7 (Ling. C2: Conhecer LEM...)'"""
    info = H_MAP.get(item)
    if not info:
        return item
    titulo = info["competencia_titulo"]
    titulo_curto = titulo if len(titulo) <= 55 else titulo[:52] + "..."
    return f"{item} [{info['area']}-C{info['competencia_num']}: {titulo_curto}]"


# Descricoes literais das habilidades (H1-H30), por area, conforme a Matriz
# de Referencia do ENEM (INEP/MEC) colada pelo usuario.
HABILIDADES = {
    "LC": {
        1: "Identificar as diferentes linguagens e seus recursos expressivos como elementos de caracterização dos sistemas de comunicação.",
        2: "Recorrer aos conhecimentos sobre as linguagens dos sistemas de comunicação e informação para resolver problemas sociais.",
        3: "Relacionar informações geradas nos sistemas de comunicação e informação, considerando a função social desses sistemas.",
        4: "Reconhecer posições críticas aos usos sociais que são feitos das linguagens e dos sistemas de comunicação e informação.",
        5: "Associar vocábulos e expressões de um texto em LEM ao seu tema.",
        6: "Utilizar os conhecimentos da LEM e de seus mecanismos como meio de ampliar as possibilidades de acesso a informações, tecnologias e culturas.",
        7: "Relacionar um texto em LEM, as estruturas linguísticas, sua função e seu uso social.",
        8: "Reconhecer a importância da produção cultural em LEM como representação da diversidade cultural e linguística.",
        9: "Reconhecer as manifestações corporais de movimento como originárias de necessidades cotidianas de um grupo social.",
        10: "Reconhecer a necessidade de transformação de hábitos corporais em função das necessidades cinestésicas.",
        11: "Reconhecer a linguagem corporal como meio de interação social, considerando os limites de desempenho e as alternativas de adaptação para diferentes indivíduos.",
        12: "Reconhecer diferentes funções da arte, do trabalho da produção dos artistas em seus meios culturais.",
        13: "Analisar as diversas produções artísticas como meio de explicar diferentes culturas, padrões de beleza e preconceitos.",
        14: "Reconhecer o valor da diversidade artística e das inter-relações de elementos que se apresentam nas manifestações de vários grupos sociais e étnicos.",
        15: "Estabelecer relações entre o texto literário e o momento de sua produção, situando aspectos do contexto histórico, social e político.",
        16: "Relacionar informações sobre concepções artísticas e procedimentos de construção do texto literário.",
        17: "Reconhecer a presença de valores sociais e humanos atualizáveis e permanentes no patrimônio literário nacional.",
        18: "Identificar os elementos que concorrem para a progressão temática e para a organização e estruturação de textos de diferentes gêneros e tipos.",
        19: "Analisar a função da linguagem predominante nos textos em situações específicas de interlocução.",
        20: "Reconhecer a importância do patrimônio linguístico para a preservação da memória e da identidade nacional.",
        21: "Reconhecer em textos de diferentes gêneros, recursos verbais e não-verbais utilizados com a finalidade de criar e mudar comportamentos e hábitos.",
        22: "Relacionar, em diferentes textos, opiniões, temas, assuntos e recursos linguísticos.",
        23: "Inferir em um texto quais são os objetivos de seu produtor e quem é seu público alvo, pela análise dos procedimentos argumentativos utilizados.",
        24: "Reconhecer no texto estratégias argumentativas empregadas para o convencimento do público, tais como a intimidação, sedução, comoção, chantagem, entre outras.",
        25: "Identificar, em textos de diferentes gêneros, as marcas linguísticas que singularizam as variedades linguísticas sociais, regionais e de registro.",
        26: "Relacionar as variedades linguísticas a situações específicas de uso social.",
        27: "Reconhecer os usos da norma padrão da língua portuguesa nas diferentes situações de comunicação.",
        28: "Reconhecer a função e o impacto social das diferentes tecnologias da comunicação e informação.",
        29: "Identificar pela análise de suas linguagens, as tecnologias da comunicação e informação.",
        30: "Relacionar as tecnologias de comunicação e informação ao desenvolvimento das sociedades e ao conhecimento que elas produzem.",
    },
    "MT": {
        1: "Reconhecer, no contexto social, diferentes significados e representações dos números e operações - naturais, inteiros, racionais ou reais.",
        2: "Identificar padrões numéricos ou princípios de contagem.",
        3: "Resolver situação-problema envolvendo conhecimentos numéricos.",
        4: "Avaliar a razoabilidade de um resultado numérico na construção de argumentos sobre afirmações quantitativas.",
        5: "Avaliar propostas de intervenção na realidade utilizando conhecimentos numéricos.",
        6: "Interpretar a localização e a movimentação de pessoas/objetos no espaço tridimensional e sua representação no espaço bidimensional.",
        7: "Identificar características de figuras planas ou espaciais.",
        8: "Resolver situação-problema que envolva conhecimentos geométricos de espaço e forma.",
        9: "Utilizar conhecimentos geométricos de espaço e forma na seleção de argumentos propostos como solução de problemas do cotidiano.",
        10: "Identificar relações entre grandezas e unidades de medida.",
        11: "Utilizar a noção de escalas na leitura de representação de situação do cotidiano.",
        12: "Resolver situação-problema que envolva medidas de grandezas.",
        13: "Avaliar o resultado de uma medição na construção de um argumento consistente.",
        14: "Avaliar proposta de intervenção na realidade utilizando conhecimentos geométricos relacionados a grandezas e medidas.",
        15: "Identificar a relação de dependência entre grandezas.",
        16: "Resolver situação-problema envolvendo a variação de grandezas, direta ou inversamente proporcionais.",
        17: "Analisar informações envolvendo a variação de grandezas como recurso para a construção de argumentação.",
        18: "Avaliar propostas de intervenção na realidade envolvendo variação de grandezas.",
        19: "Identificar representações algébricas que expressem a relação entre grandezas.",
        20: "Interpretar gráfico cartesiano que represente relações entre grandezas.",
        21: "Resolver situação-problema cuja modelagem envolva conhecimentos algébricos.",
        22: "Utilizar conhecimentos algébricos/geométricos como recurso para a construção de argumentação.",
        23: "Avaliar propostas de intervenção na realidade utilizando conhecimentos algébricos.",
        24: "Utilizar informações expressas em gráficos ou tabelas para fazer inferências.",
        25: "Resolver problema com dados apresentados em tabelas ou gráficos.",
        26: "Analisar informações expressas em gráficos ou tabelas como recurso para a construção de argumentos.",
        27: "Calcular medidas de tendência central ou de dispersão de um conjunto de dados expressos em uma tabela de frequências de dados agrupados (não em classes) ou em gráficos.",
        28: "Resolver situação-problema que envolva conhecimentos de estatística e probabilidade.",
        29: "Utilizar conhecimentos de estatística e probabilidade como recurso para a construção de argumentação.",
        30: "Avaliar propostas de intervenção na realidade utilizando conhecimentos de estatística e probabilidade.",
    },
    "CN": {
        1: "Reconhecer características ou propriedades de fenômenos ondulatórios ou oscilatórios, relacionando-os a seus usos em diferentes contextos.",
        2: "Associar a solução de problemas de comunicação, transporte, saúde ou outro, com o correspondente desenvolvimento científico e tecnológico.",
        3: "Confrontar interpretações científicas com interpretações baseadas no senso comum, ao longo do tempo ou em diferentes culturas.",
        4: "Avaliar propostas de intervenção no ambiente, considerando a qualidade da vida humana ou medidas de conservação, recuperação ou utilização sustentável da biodiversidade.",
        5: "Dimensionar circuitos ou dispositivos elétricos de uso cotidiano.",
        6: "Relacionar informações para compreender manuais de instalação ou utilização de aparelhos, ou sistemas tecnológicos de uso comum.",
        7: "Selecionar testes de controle, parâmetros ou critérios para a comparação de materiais e produtos, tendo em vista a defesa do consumidor, a saúde do trabalhador ou a qualidade de vida.",
        8: "Identificar etapas em processos de obtenção, transformação, utilização ou reciclagem de recursos naturais, energéticos ou matérias-primas, considerando processos biológicos, químicos ou físicos neles envolvidos.",
        9: "Compreender a importância dos ciclos biogeoquímicos ou do fluxo energia para a vida, ou da ação de agentes ou fenômenos que podem causar alterações nesses processos.",
        10: "Analisar perturbações ambientais, identificando fontes, transporte e(ou) destino dos poluentes ou prevendo efeitos em sistemas naturais, produtivos ou sociais.",
        11: "Reconhecer benefícios, limitações e aspectos éticos da biotecnologia, considerando estruturas e processos biológicos envolvidos em produtos biotecnológicos.",
        12: "Avaliar impactos em ambientes naturais decorrentes de atividades sociais ou econômicas, considerando interesses contraditórios.",
        13: "Reconhecer mecanismos de transmissão da vida, prevendo ou explicando a manifestação de características dos seres vivos.",
        14: "Identificar padrões em fenômenos e processos vitais dos organismos, como manutenção do equilíbrio interno, defesa, relações com o ambiente, sexualidade, entre outros.",
        15: "Interpretar modelos e experimentos para explicar fenômenos ou processos biológicos em qualquer nível de organização dos sistemas biológicos.",
        16: "Compreender o papel da evolução na produção de padrões, processos biológicos ou na organização taxonômica dos seres vivos.",
        17: "Relacionar informações apresentadas em diferentes formas de linguagem e representação usadas nas ciências físicas, químicas ou biológicas, como texto discursivo, gráficos, tabelas, relações matemáticas ou linguagem simbólica.",
        18: "Relacionar propriedades físicas, químicas ou biológicas de produtos, sistemas ou procedimentos tecnológicos às finalidades a que se destinam.",
        19: "Avaliar métodos, processos ou procedimentos das ciências naturais que contribuam para diagnosticar ou solucionar problemas de ordem social, econômica ou ambiental.",
        20: "Caracterizar causas ou efeitos dos movimentos de partículas, substâncias, objetos ou corpos celestes.",
        21: "Utilizar leis físicas e (ou) químicas para interpretar processos naturais ou tecnológicos inseridos no contexto da termodinâmica e(ou) do eletromagnetismo.",
        22: "Compreender fenômenos decorrentes da interação entre a radiação e a matéria em suas manifestações em processos naturais ou tecnológicos, ou em suas implicações biológicas, sociais, econômicas ou ambientais.",
        23: "Avaliar possibilidades de geração, uso ou transformação de energia em ambientes específicos, considerando implicações éticas, ambientais, sociais e/ou econômicas.",
        24: "Utilizar códigos e nomenclatura da química para caracterizar materiais, substâncias ou transformações químicas.",
        25: "Caracterizar materiais ou substâncias, identificando etapas, rendimentos ou implicações biológicas, sociais, econômicas ou ambientais de sua obtenção ou produção.",
        26: "Avaliar implicações sociais, ambientais e/ou econômicas na produção ou no consumo de recursos energéticos ou minerais, identificando transformações químicas ou de energia envolvidas nesses processos.",
        27: "Avaliar propostas de intervenção no meio ambiente aplicando conhecimentos químicos, observando riscos ou benefícios.",
        28: "Associar características adaptativas dos organismos com seu modo de vida ou com seus limites de distribuição em diferentes ambientes, em especial em ambientes brasileiros.",
        29: "Interpretar experimentos ou técnicas que utilizam seres vivos, analisando implicações para o ambiente, a saúde, a produção de alimentos, matérias primas ou produtos industriais.",
        30: "Avaliar propostas de alcance individual ou coletivo, identificando aquelas que visam à preservação e a implementação da saúde individual, coletiva ou do ambiente.",
    },
    "CH": {
        1: "Interpretar historicamente e/ou geograficamente fontes documentais acerca de aspectos da cultura.",
        2: "Analisar a produção da memória pelas sociedades humanas.",
        3: "Associar as manifestações culturais do presente aos seus processos históricos.",
        4: "Comparar pontos de vista expressos em diferentes fontes sobre determinado aspecto da cultura.",
        5: "Identificar as manifestações ou representações da diversidade do patrimônio cultural e artístico em diferentes sociedades.",
        6: "Interpretar diferentes representações gráficas e cartográficas dos espaços geográficos.",
        7: "Identificar os significados histórico-geográficos das relações de poder entre as nações.",
        8: "Analisar a ação dos estados nacionais no que se refere à dinâmica dos fluxos populacionais e no enfrentamento de problemas de ordem econômico-social.",
        9: "Comparar o significado histórico-geográfico das organizações políticas e socioeconômicas em escala local, regional ou mundial.",
        10: "Reconhecer a dinâmica da organização dos movimentos sociais e a importância da participação da coletividade na transformação da realidade histórico-geográfica.",
        11: "Identificar registros de práticas de grupos sociais no tempo e no espaço.",
        12: "Analisar o papel da justiça como instituição na organização das sociedades.",
        13: "Analisar a atuação dos movimentos sociais que contribuíram para mudanças ou rupturas em processos de disputa pelo poder.",
        14: "Comparar diferentes pontos de vista, presentes em textos analíticos e interpretativos, sobre situação ou fatos de natureza histórico-geográfica acerca das instituições sociais, políticas e econômicas.",
        15: "Avaliar criticamente conflitos culturais, sociais, políticos, econômicos ou ambientais ao longo da história.",
        16: "Identificar registros sobre o papel das técnicas e tecnologias na organização do trabalho e/ou da vida social.",
        17: "Analisar fatores que explicam o impacto das novas tecnologias no processo de territorialização da produção.",
        18: "Analisar diferentes processos de produção ou circulação de riquezas e suas implicações sócio-espaciais.",
        19: "Reconhecer as transformações técnicas e tecnológicas que determinam as várias formas de uso e apropriação dos espaços rural e urbano.",
        20: "Selecionar argumentos favoráveis ou contrários às modificações impostas pelas novas tecnologias à vida social e ao mundo do trabalho.",
        21: "Identificar o papel dos meios de comunicação na construção da vida social.",
        22: "Analisar as lutas sociais e conquistas obtidas no que se refere às mudanças nas legislações ou nas políticas públicas.",
        23: "Analisar a importância dos valores éticos na estruturação política das sociedades.",
        24: "Relacionar cidadania e democracia na organização das sociedades.",
        25: "Identificar estratégias que promovam formas de inclusão social.",
        26: "Identificar em fontes diversas o processo de ocupação dos meios físicos e as relações da vida humana com a paisagem.",
        27: "Analisar de maneira crítica as interações da sociedade com o meio físico, levando em consideração aspectos históricos e(ou) geográficos.",
        28: "Relacionar o uso das tecnologias com os impactos sócio-ambientais em diferentes contextos histórico-geográficos.",
        29: "Reconhecer a função dos recursos naturais na produção do espaço geográfico, relacionando-os com as mudanças provocadas pelas ações humanas.",
        30: "Avaliar as relações entre preservação e degradação da vida no planeta nas diferentes escalas.",
    },
}


def label_habilidade(item):
    """Retorna 'MT_H1: Reconhecer, no contexto social, ...' (descricao literal da habilidade, sem nome de area/competencia)."""
    info = H_MAP.get(item)
    if not info:
        return item
    desc = HABILIDADES[info["area"]][info["h"]]
    return f"{item}: {desc}"


if __name__ == "__main__":
    print(len(H_MAP), "itens mapeados")
    for area in ["LC", "MT", "CN", "CH"]:
        n = sum(1 for k in H_MAP if k.startswith(area + "_"))
        print(area, n)
