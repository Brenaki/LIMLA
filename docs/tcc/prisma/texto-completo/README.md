# Leitura do texto completo (#43)

`leitura.html` é a página de leitura e extração dos 353 relatórios que passaram pela triagem e pelo critério E10 (`../triagem/texto-completo.csv`). Abra direto no navegador (duplo clique). Não precisa de servidor nem de internet, exceto para os links dos artigos.

- **Leitura:** lista à esquerda com busca e filtros. À direita ficam o resumo, a decisão da triagem, os links (DOI, DOI via CAPES, arXiv, Scholar) e o formulário.
- **Atalhos:** `j`/`k` ou setas para próximo e anterior · `1` incluído · `2` excluído · `3` não recuperado · `4` em dúvida · `/` busca.
- **Fluxo PRISMA:** diagrama PRISMA 2020 e tabelas, atualizados a cada decisão.
- **Exportar:** `decisoes-texto-completo.csv`, `incluidos-extracao.csv`, `excluidos-motivos.csv`, `prisma-fluxo.md`, `prisma-fluxo.svg`, `incluidos.bib` e `leitura-backup.json`.

O preenchimento fica no `localStorage` do navegador. Exporte o `leitura-backup.json` de vez em quando e salve nesta pasta. Ele restaura tudo (aba Exportar, Restaurar backup) em outro navegador ou depois de limpar o cache.

Para regenerar a página depois de mudar a lista ou o modelo, rode `python gerar.py` (o modelo é `leitura.template.html`). As decisões salvas no navegador continuam valendo, porque são guardadas pelo id do registro.
