#!/usr/bin/env python3
"""Preenche o modelo oficial de resumo do EAIC 2026 com o conteúdo do projeto LIMLA.

Abre o ODT do modelo (zip), substitui os textos-placeholder por conteúdo definitivo
preservando todos os estilos (Arial, tamanhos, barras azuis, 2 colunas, margens)
e grava um novo ODT pronto para conversão em PDF.

Uso: python3 preencher_resumo.py [modelo.odt] [saida.odt]
"""
import sys
import shutil
import zipfile

MODELO = sys.argv[1] if len(sys.argv) > 1 else "2026_Modelo_Resumo_XXXV_EAIC_PORTUGUÊS_odt.odt"
SAIDA = sys.argv[2] if len(sys.argv) > 2 else "Resumo_EAIC_2026_LIMLA.odt"

# ----------------------------------------------------------------------------
# Conteúdo definitivo (condensado do relatório final PIBIC-AF 2025/2026)
# ----------------------------------------------------------------------------
TITULO = ("ANALISAR O IMPACTO DA COMPRESSÃO COM PERDAS EM MÍDIAS "
          "NOS ALGORITMOS DE MACHINE LEARNING")

AUTORES = ("Victor Angelo Legat Cerqueira (PIBIC-AF/FA), "
           "Jonathan de Matos (Orientador), e-mail: jonathan@uepg.br.")

AFILIACAO = "Universidade Estadual de Ponta Grossa/Departamento de Informática."

AREA = ("Ciências Exatas e da Terra: Ciência da Computação: "
        "Sistemas de Computação.")

PALAVRAS_CHAVE = ("redes neurais convolucionais, ataques adversariais, "
                  "mudança de domínio, JPEG")

RESUMO = ("A compressão com perdas reduz armazenamento e transmissão de mídias, "
          "mas altera o sinal recebido por modelos de aprendizado de máquina. "
          "Este trabalho investigou o efeito do JPEG sobre a classificação de "
          "imagens e a robustez adversarial. As bases Animals-10 e Imagenette "
          "foram versionadas em Original (PNG) e nos fatores de qualidade JPEG "
          "Q10, Q5 e Q1 — quanto menor o fator, mais agressiva a compressão — e "
          "avaliadas com MobileNetV2, VGG16 e VGG19 em cenários homogêneos e "
          "heterogêneos, com ataques FGSM e PGD. A compressão reduziu a "
          "acurácia monotonicamente, o desalinhamento treino–teste ampliou as "
          "perdas e Q5 apresentou o melhor compromisso. O JPEG após a "
          "perturbação mitigou o ataque; comprimir antes não protegeu.")

INTRODUCAO = ("Modelos de aprendizado profundo operam sobre grandes volumes de "
              "imagens, o que exige compressão com perdas para conciliar "
              "armazenamento e transmissão. O JPEG reduz componentes de alta "
              "frequência de forma pouco perceptível ao olho humano, porém capaz "
              "de degradar classificadores (URBANIAK, 2024; JACOBELLIS et al., "
              "2024). Diferenças de qualidade entre treino e teste configuram "
              "mudança de domínio, e transformações de baixo nível podem atuar "
              "como defesa condicional contra ataques adversariais (YIN et al., "
              "2020; NIU; YANG, 2023). Esta pesquisa investigou esse impacto em "
              "duas bases, avaliando desempenho, mudança de domínio e robustez "
              "adversarial.")

MATERIAIS_METODOS = ("Um pipeline em Rust versionou Animals-10 (26.128 "
                     "imagens) e Imagenette (13.394) em Original, Q10, Q5 e Q1, "
                      "com divisões 80/10/10 idênticas por manifesto "
                      "tipado. MobileNetV2, VGG16 e VGG19 foram ajustadas por "
                      "transferência de aprendizado com extrator congelado; "
                      "divisão, inicialização e aumento de dados foram fixados, "
                      "variando apenas a ordem de apresentação (5 execuções): "
                      "60 treinamentos por base e 240 avaliações treino×teste. "
                      "Cada modelo foi atacado no teste com FGSM "
                      "(ε∈{1,2,4,8}/255) e PGD (ε=4/255) nos cenários A "
                      "(ataque→JPEG), B (JPEG→ataque) e C (cruzado), comparados "
                      "por ANOVA (α=0,05) com Tukey HSD ou Games-Howell.")

RESULTADOS = ("Em condições homogêneas, a acurácia caiu monotonicamente com o "
              "fator de qualidade (Tabela 1). O desalinhamento treino–teste "
              "agrava a perda: no Animals-10, treinar em Original e testar em "
              "Q1 rendeu 34,87%, contra 68,75% ao treinar em Q1. Q5 ofereceu o "
              "melhor compromisso entre acurácia e compressão. No PGD "
              "(ε=4/255), a ordem de ataque e compressão dominou (p<0,001): "
              "comprimir após o ataque preservou acurácia robusta de 55,23% e "
              "65,28% nas duas bases, contra 15,30% e 16,47% ao comprimir "
              "antes; como pós-processamento, Q10 superou Q5 e Q1. VGG16 e "
              "VGG19 superaram MobileNetV2 em Original, mas, com o JPEG após "
              "o ataque, as arquiteturas não diferiram significativamente "
              "(p>0,05), corroborando a defesa condicional de Yin et al. "
              "(2020).")

TABELA_TITULO = ("Acurácia limpa média (%) em condições homogêneas.")
TABELA_HEADER = ("Fator", "Animals-10", "Imagenette")
TABELA_LINHAS = [
    ("Original", "95,82", "97,86"),
    ("Q10", "91,74", "96,76"),
    ("Q5", "83,20", "94,01"),
    ("Q1", "68,75", "87,26"),
]

CONCLUSOES = ("A compressão JPEG reduz a informação disponível, induz mudança de "
              "domínio entre treino e teste e altera a eficácia de ataques "
              "adversariais. Treinar em alta qualidade não protege contra "
              "entradas comprimidas; Q5 foi o melhor compromisso. Comprimir "
              "antes do ataque não atenuou a perturbação; após o ataque, o "
              "JPEG reduziu seu efeito e as arquiteturas não diferiram "
              "significativamente. Sistemas de visão devem ser avaliados com "
              "matrizes cruzadas de qualidade.")

AGRADECIMENTOS = "À Fundação Araucária (PIBIC-AF) e à UEPG, pelo apoio institucional."

REFERENCIAS = [
    "JACOBELLIS, D. et al. Machine perceptual quality: lossy compression on media models. arXiv, 2024.",
    "NIU, Z.-H.; YANG, Y.-B. Adversarial defense with frequency-adaptive compression. Pattern Recogn., 2023.",
    "URBANIAK, I. A. Compressed medical images in deep learning: a review. Appl. Sci., 2024.",
    "YIN, Z. et al. Defense against adversarial attacks by low-level transformations. IJIS, 2020.",
]
# Observação: as 4 referências acima são citadas no corpo em estilo autor-data
# (URBANIAK, 2024; JACOBELLIS et al., 2024) e (YIN et al., 2020; NIU; YANG, 2023).

# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------


def esc(s: str) -> str:
    """Escapa XML."""
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def replace_once(xml: str, old: str, new: str) -> str:
    """Substitui exatamente uma ocorrência; falha ruidosamente se ausente."""
    n = xml.count(old)
    if n != 1:
        raise SystemExit(f"ERRO: âncora {'ausente' if n == 0 else f'duplicada ({n})'}:\n{old[:120]}")
    return xml.replace(old, new, 1)


# ----------------------------------------------------------------------------
# Montagem do novo corpo
# ----------------------------------------------------------------------------


def p_text(style: str, text: str) -> str:
    return f"<text:p text:style-name=\"{style}\">{esc(text)}</text:p>"


def p_spans(style: str, spans: list) -> str:
    """Parágrafo com spans estilizados: [(text_style, text), ...]."""
    inner = "".join(
        f'<text:span text:style-name="{ts}">{esc(t)}</text:span>' for ts, t in spans
    )
    return f'<text:p text:style-name="{style}">{inner}</text:p>'


def build_table(header, rows) -> str:
    """Reconstrói a Tabela 1 do modelo (mesmos estilos de coluna/célula).

    Mantém a tabela íntegra (fo:keep-together) para não quebrar entre páginas.
    """
    col_names = ["TableColumn50", "TableColumn51", "TableColumn52", "TableColumn53"]
    # Modelo tem 4 colunas; usamos 3 (Fator, Animals-10, Imagenette).
    cols_xml = "".join(
        f'<table:table-column table:style-name="{c}"/>' for c in col_names[:3]
    )
    cell_style = "TableCell55"  # todas as células do modelo usam a mesma borda
    para_style = "P56"          # parágrafo dentro das células (Arial, justify)

    def cell(text: str) -> str:
        return (f'<table:table-cell table:style-name="{cell_style}">'
                f'<text:p text:style-name="{para_style}">{esc(text)}</text:p>'
                f'</table:table-cell>')

    out = [
        '<table:table table:style-name="Table49">',
        '<table:table-columns>', cols_xml, '</table:table-columns>',
    ]
    for i, row in enumerate([header] + rows):
        row_style = "TableRow54" if i == 0 else "TableRow63"
        out.append(
            f'<table:table-row table:style-name="{row_style}">'
            + "".join(cell(c) for c in row)
            + "</table:table-row>"
        )
    out.append("</table:table>")
    return "".join(out)


def main() -> None:
    with zipfile.ZipFile(MODELO) as z:
        xml = z.read("content.xml").decode("utf-8")
        outros = {n: z.read(n) for n in z.namelist() if n != "content.xml"}

    # Mantém a Tabela 1 íntegra (não dividir entre páginas/colunas)
    xml = replace_once(
        xml,
        '<style:style style:name="Table49" style:family="table">'
        '<style:table-properties style:width="3.0506in" fo:margin-left="0.0534in" '
        'table:align="left"/></style:style>',
        '<style:style style:name="Table49" style:family="table">'
        '<style:table-properties style:width="3.0506in" fo:margin-left="0.0534in" '
        'table:align="left" fo:keep-together="always"/></style:style>',
    )

    # Espaço simples nas normas EAIC: o corpo herda line-height 115% do estilo
    # "Normal" do modelo; ajusta os parágrafos de texto para 100% com margens
    # verticais mínimas (equivalente a 1 linha entre blocos).
    for estilo in ["P22", "P30", "P35", "P39", "P75", "P79", "P88", "P13"]:
        antigo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            'style:family="paragraph"><style:paragraph-properties '
            'fo:text-align="justify"/>'
        )
        novo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            'style:family="paragraph"><style:paragraph-properties '
            'fo:text-align="justify" fo:margin-top="0in" '
            'fo:margin-bottom="0.0138in" fo:line-height="100%"/>'
        )
        xml = replace_once(xml, antigo, novo)

    # Compacta cabeçalho: título/autores/afiliação com metade do espaçamento
    for estilo in ["P4", "P7", "P8"]:
        antigo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            'style:family="paragraph"><style:paragraph-properties '
            'fo:text-align="center" fo:margin-top="0in" fo:margin-bottom="0.0833in"'
        )
        novo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            'style:family="paragraph"><style:paragraph-properties '
            'fo:text-align="center" fo:margin-top="0in" fo:margin-bottom="0.0417in"'
        )
        xml = replace_once(xml, antigo, novo)

    # Referências em Arial 8: espaço ainda mais justo (sem margem inferior)
    antigo = (
        '<style:style style:name="P81" style:parent-style-name="Normal" '
        'style:family="paragraph"><style:paragraph-properties '
        'fo:text-align="justify"/>'
    )
    novo = (
        '<style:style style:name="P81" style:parent-style-name="Normal" '
        'style:family="paragraph"><style:paragraph-properties '
        'fo:text-align="justify" fo:margin-top="0in" '
        'fo:margin-bottom="0in" fo:line-height="100%"/>'
    )
    xml = replace_once(xml, antigo, novo)

    # ---- Cabeçalho (zona de coluna única) ----
    xml = replace_once(xml, "<text:p text:style-name=\"P4\">TÍTULO DO RESUMO</text:p>",
                       p_text("P4", TITULO))
    # Remove o parágrafo de instrução P5 inteiro (âncora única)
    i = xml.find('<text:p text:style-name="P5">')
    j = xml.find("</text:p>", i) + len("</text:p>")
    if i == -1:
        raise SystemExit("ERRO: parágrafo P5 não encontrado")
    xml = xml[:i] + xml[j:]

    xml = replace_once(
        xml,
        "<text:p text:style-name=\"P7\">Nome do Autor (PIBIC/CNPq/FA/UEPG), "
        "Coautores, Nome do Orientador (Orientador), e-mail: e-mail do orientador. "
        "Fonte Arial 10, normal, centralizado, espaço simples.</text:p>",
        p_text("P7", AUTORES),
    )
    xml = replace_once(
        xml,
        '<text:p text:style-name="P8"><text:span text:style-name="T9">Nome da '
        "Instituição/Nome do Departamento. Fonte Arial 10, normal, centralizado, "
        "espaço simples.</text:span></text:p>",
        p_text("P8", AFILIACAO),
    )
    xml = replace_once(
        xml,
        '<text:p text:style-name="P11"><text:span text:style-name="T12">Área e '
        "subárea do conhecimento conforme tabela do CNPq, fonte Arial 9, negrito, "
        "justificado, espaço simples.</text:span></text:p>",
        p_text("P11", AREA),
    )
    xml = replace_once(
        xml,
        '<text:p text:style-name="P13"><text:span text:style-name="T14">Palavras-Chave:</text:span>'
        "<text:span text:style-name=\"T15\"><text:s/>Inserir aqui as<text:s/></text:span>"
        "<text:span text:style-name=\"T16\">palavras-chave</text:span>"
        "<text:span text:style-name=\"T17\"><text:s/>(letra Arial 9, em itálico), separadas por<text:s/></text:span>"
        "<text:span text:style-name=\"T18\">vírgula</text:span>"
        "<text:span text:style-name=\"T19\"><text:s/>(mínimo de 3, máximo de 5 palavras).</text:span></text:p>",
        p_spans("P13", [("T14", "Palavras-Chave:"), ("T15", " " + PALAVRAS_CHAVE)]),
    )

    # ---- Seção de duas colunas ----
    xml = replace_once(
        xml,
        '<text:p text:style-name="P22">Inserir aqui o texto (Arial 10, espaço '
        "simples e parágrafo justificado).</text:p>",
        p_text("P22", RESUMO),
    )
    # Remove o aviso vermelho "Somente resumos com 01 página..." e os vazios P23-P25
    old = ('<text:p text:style-name="P23"/><text:p text:style-name="P24"/>'
           '<text:p text:style-name="P25"/><text:p text:style-name="P26">'
           '<text:span text:style-name="T27">Somente resumos com 01 página, '
           "e texto com duas colunas serão aceitos!</text:span></text:p>")
    xml = replace_once(xml, old, "")

    xml = replace_once(
        xml,
        "<text:p text:style-name=\"P30\">Inserir aqui o texto (Arial 10, espaço "
        "simples e parágrafo justificado).</text:p>",
        p_text("P30", INTRODUCAO),
    )
    xml = replace_once(
        xml,
        "<text:p text:style-name=\"P35\">Inserir aqui o texto (Arial 10, espaço "
        "simples e parágrafo justificado).</text:p>",
        p_text("P35", MATERIAIS_METODOS),
    )
    xml = replace_once(
        xml,
        '<text:p text:style-name="P39"><text:span text:style-name="T40">Inserir '
        "aqui o texto (Arial 10, espaço simples e parágrafo justificado)."
        "</text:span></text:p>",
        p_text("P39", RESULTADOS),
    )

    # Remove bloco de Figura 1 (não usamos figura) e o parágrafo vazio P41
    i = xml.find('<text:p text:style-name="P41"/>')
    j = xml.find("</text:p>", xml.find("Figura 1.")) + len("</text:p>")
    if i == -1:
        raise SystemExit("ERRO: bloco da Figura 1 não encontrado")
    xml = xml[:i] + xml[j:]

    # Tabela 1: título + tabela reconstruída
    xml = replace_once(
        xml,
        '<text:p text:style-name="P46"><text:span text:style-name="T47">Tabela 1.</text:span>'
        "<text:span text:style-name=\"T48\"><text:s/>Inserir o título da tabela "
        "(Arial 8, Negrito, justificado).</text:span></text:p>",
        p_spans("P46", [("T47", "Tabela 1."), ("T48", " " + TABELA_TITULO)]),
    )
    tabela_nova = build_table(TABELA_HEADER, TABELA_LINHAS)
    i = xml.find('<table:table table:style-name="Table49">')
    j = xml.find("</table:table>", i) + len("</table:table>")
    if i == -1:
        raise SystemExit("ERRO: tabela do modelo não encontrada")
    xml = xml[:i] + tabela_nova + xml[j:]

    # Conclusões: renomeia o título da seção e substitui o corpo.
    # Nota: o placeholder P75 do modelo não fecha com </text:p> (artefato do ODT);
    # portanto removemos o parágrafo inteiro por posição antes de inserir o novo.
    xml = replace_once(
        xml,
        '<text:p text:style-name="P73"><text:span text:style-name="T74">'
        "Conclusão ou Conclusões</text:span></text:p>",
        '<text:p text:style-name="P73"><text:span text:style-name="T74">'
        "Conclusões</text:span></text:p>",
    )
    i = xml.find('<text:p text:style-name="P75">')
    if i == -1:
        raise SystemExit("ERRO: parágrafo P75 não encontrado")
    j = xml.find("</text:p>", i) + len("</text:p>")
    xml = xml[:i] + p_text("P75", CONCLUSOES) + xml[j:]
    xml = replace_once(
        xml,
        '<text:p text:style-name="P79"><text:span text:style-name="T80">Inserir '
        "aqui o texto (Arial 10, espaço simples e parágrafo justificado</text:span></text:p>",
        p_text("P79", AGRADECIMENTOS),
    )

    # Remove parágrafos vazios residuais do modelo que consomem linhas
    # (P72 após a tabela, P76 antes de Agradecimentos, P88 no fim)
    for vazio, ctx in [
        ('<text:p text:style-name="P72"/>', "após tabela"),
        ('<text:p text:style-name="P76"/>', "antes de Agradecimentos"),
        ('<text:p text:style-name="P88"/>', "fim do documento"),
    ]:
        if xml.count(vazio) != 1:
            raise SystemExit(f"ERRO: parágrafo vazio ({ctx}) ausente ou duplicado")
        xml = xml.replace(vazio, "", 1)

    # Compacta levemente as barras de título de seção (mantém cor/pleno estilo
    # do modelo; apenas reduz o espaço acima, que somava ~55pt em 6 seções).
    for estilo, margem in [
        ("P20", "0.1388in"),
        ("P28", "0.1388in"),
        ("P33", "0.1527in"),
        ("P37", "0.1527in"),
        ("P73", "0.1527in"),
        ("P77", "0.1527in"),
    ]:
        antigo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            f'style:family="paragraph"><style:paragraph-properties fo:text-align="center" '
            f'fo:margin-top="{margem}"'
        )
        novo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            f'style:family="paragraph"><style:paragraph-properties fo:text-align="center" '
            f'fo:margin-top="0.0555in"'
        )
        xml = replace_once(xml, antigo, novo)

    # Parágrafos dentro das células da tabela tinham margin-bottom 12pt;
    # zerar em todas as linhas compacta a tabela em ~60pt sem alterar as fontes.
    xml = xml.replace(
        'fo:text-align="justify" fo:widows="0" fo:orphans="0" fo:margin-top="0in" '
        'fo:margin-bottom="0.1666in"',
        'fo:text-align="justify" fo:widows="0" fo:orphans="0" fo:margin-top="0in" '
        'fo:margin-bottom="0in"',
    )
    # (as células usam margin-bottom herdado do Normal via P56/P58/P65/P67 etc.)
    for estilo in ["P56", "P58", "P60", "P62", "P65", "P67", "P69", "P71"]:
        antigo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            'style:family="paragraph"><style:paragraph-properties fo:widows="0" '
            'fo:orphans="0" fo:text-align="justify" fo:margin-top="0in" '
            'fo:margin-bottom="0.1666in"/>'
        )
        novo = (
            f'<style:style style:name="{estilo}" style:parent-style-name="Normal" '
            'style:family="paragraph"><style:paragraph-properties fo:widows="0" '
            'fo:orphans="0" fo:text-align="justify" fo:margin-top="0in" '
            'fo:margin-bottom="0in"/>'
        )
        xml = replace_once(xml, antigo, novo)

    # Referências: substitui o parágrafo de instrução pelas referências.
    # Normas: Arial 8 — os spans herdam o texto sem estilo no p_text(),
    # então criamos um estilo de texto próprio (Arial 8pt).
    i = xml.find('<text:p text:style-name="P81">')
    j = xml.find("</text:p>", i) + len("</text:p>")
    if i == -1:
        raise SystemExit("ERRO: parágrafo de referências não encontrado")
    span_ref = '<text:span text:style-name="RefArial8">{}</text:span>'
    refs_xml = "".join(
        f'<text:p text:style-name="P81">'
        + span_ref.format(esc(r))
        + "</text:p>"
        for r in REFERENCIAS
    )
    xml = xml[:i] + refs_xml + xml[j:]

    # Registra o estilo de texto RefArial8 (Arial 8pt) nos estilos automáticos
    antigo = '</office:automatic-styles>'
    novo = (
        '<style:style style:name="RefArial8" style:family="text">'
        '<style:text-properties style:font-name="Arial" '
        'style:font-name-asian="Arial" style:font-name-complex="Arial" '
        'fo:font-size="8pt" style:font-size-asian="8pt" '
        'style:font-size-complex="8pt" fo:color="#000000"/>'
        "</style:style></office:automatic-styles>"
    )
    xml = replace_once(xml, antigo, novo)

    # ---- Grava o novo ODT ----
    with zipfile.ZipFile(SAIDA, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("content.xml", xml)
        for nome, dados in outros.items():
            z.writestr(nome, dados)

    print(f"OK: {SAIDA} gerado a partir de {MODELO}")


if __name__ == "__main__":
    main()