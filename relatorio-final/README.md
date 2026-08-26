# Relatório Final PIBIC-AF 2025/2026

O documento científico está em `main.tex`. As referências bibliográficas estão
em `referencias.bib`, e as figuras versionadas ficam em `figuras/`.

## Regenerar as figuras

Na raiz do repositório, execute:

```bash
python relatorio-final/gerar_figuras.py
```

O gerador usa somente a biblioteca padrão do Python e o comando
`rsvg-convert`. Ele valida as contagens dos CSVs, recalcula os agregados
adversariais, extrai a comparação visual do relatório semestral e produz SVG e
PNG. Os agregados limpos do Imagenette são os valores consolidados em
`docs/i18n/pt/cross-stage-synthesis.md`, pois o CSV limpo foi arquivado após a
conclusão do segundo benchmark.

## Compilar o relatório

O modo recomendado é usar o Tectonic. No diretório `relatorio-final`, execute:

```bash
tectonic main.tex
```

O arquivo gerado será `main.pdf`, no mesmo diretório. Na primeira execução, o
Tectonic baixa os pacotes e arquivos de fontes necessários; por isso, é preciso
estar conectado à internet. Os avisos sobre acesso a fontes em caminhos
absolutos são informativos e não impedem a criação do PDF.

O documento usa Liberation Sans, alternativa métrica livre à Arial. Para
compilar manualmente com uma instalação TeX completa, também é possível usar:

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

No Overleaf, selecione XeLaTeX como compilador.
