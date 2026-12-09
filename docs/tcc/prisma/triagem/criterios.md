# Triagem por título e resumo (PRISMA, issue #43)

Fonte: os 1.819 registros de `../registros.csv` com `rodada1 = nao`. Eles foram divididos em 8 lotes, e cada lote foi triado por um agente com estes critérios. A amostra de 20% para a dupla checagem humana está em `amostra-dupla-checagem.txt` (364 registros, sorteados com `random.seed(43)`).

## Contexto do TCC

O TCC estuda a interação entre **compressão com perdas na entrada** e **ataques adversariais** em classificação ou reconhecimento com aprendizado profundo, em três mídias:

- **imagem:** JPEG, JPEG2000 e AVIF; ResNet-50, ConvNeXt-Tiny e ViT-B/16;
- **áudio:** MP3 e Opus; CNN14/PANNs, AST e Whisper;
- **vídeo:** H.264 e HEVC; R(2+1)D, Swin3D e CNN por quadro.

Há três cenários: A (ataque e depois compressão), B (compressão e depois ataque) e C (cruzado). O cenário A também é avaliado com PGD+BPDA.

## Questões de pesquisa

- **QP1 (áudio):** ataques adversariais × codecs com perdas em áudio. Inclui codec como defesa, ataques que sobrevivem ao codec, ordem e ataques adaptativos (BPDA/EOT).
- **QP2 (vídeo):** as mesmas perguntas para H.264, HEVC, AV1, VP9 ou codecs aprendidos de vídeo.
- **QP3 (imagem):** JPEG como defesa e sua quebra adaptativa; codecs além do JPEG (JPEG2000, WebP, AVIF, BPG, codecs aprendidos); ordem ataque × compressão.
- **QP4 (arquiteturas):** CNN × ViT × ConvNeXt, ou equivalentes em áudio e vídeo, diferem em robustez a compressão e/ou a ataques adversariais?
- **QP5 (domínio):** o descasamento entre o nível de compressão no treino e no teste (qualidade, bitrate) causa deslocamento de domínio num classificador?

## Inclusão

Inclua quando **todos** os itens valem:

- (i) é um estudo empírico ou uma revisão sobre classificação ou reconhecimento com aprendizado profundo (classificação, ASR, verificação de locutor, reconhecimento de ação, detecção e similares);
- (ii) avalia **um codec com perdas aplicado à entrada do modelo** (JPEG, JPEG2000, WebP, AVIF, MP3, Opus, AAC, H.264, HEVC, codec neural etc.) **e/ou** um **ataque adversarial combinado com um codec**. Para a QP4, também conta comparar a robustez de famílias de arquiteturas a ataques ou a corrupções que incluam compressão;
- (iii) é revisado por pares ou é preprint;
- (iv) é de 2016 a 2026.

## Exclusão

Use o código do primeiro critério que se aplicar:

- **E1:** compressão **do modelo** (poda, quantização de pesos, destilação).
- **E2:** compressão sem perdas.
- **E3:** esteganografia, marca d'água ou forense de compressão (detectar dupla compressão) sem classificador sob ataque.
- **E4:** projeto ou melhoria de codec sem avaliação de um classificador a jusante. Inclui GAN usada como codec, "adversarial loss" em codec, ataques ao próprio codec sem classificador e otimização de taxa e distorção.
- **E5:** deepfake ou detecção de falsificação sem componente adversarial e sem codec como variável.
- **E6:** sem codec e sem compressão. Exemplos: estudo adversarial só com ruído, filtro ou transformações genéricas; robustez genérica sem compressão nem ataque.
- **E7:** backdoor ou envenenamento.
- **E8:** sem resumo e com título insuficiente para decidir.
- **E9:** fora do tema. A palavra "adversarial" aparece em outro sentido (GAN, aprendizado adversarial de domínio), ou o trabalho é sobre outra área (comunicação, química, redes).
- **E10 (emenda de 2026-12-09, aplicada depois da triagem aos registros incluir/incerto e aos incluídos da rodada 1):** publicado antes de 2021. Exceção: o registro é mantido se for citado por mais de dois (3 ou mais) artigos do corpus publicados de 2021 em diante **e** tiver significância para o TCC. Aplicação e contagens em `e10-resumo.md`; script `e10.py`.

## Decisão

- `incluir`: atende à inclusão com clareza.
- `incerto`: pode atender, mas o resumo não basta para decidir. Exemplos: não fica claro se há codec, se há classificador ou se o ataque interage com a compressão. **Na dúvida, marque `incerto`, não `excluir`.** O registro segue para a leitura completa.
- `excluir`: aplique um código de E1 a E9.

## Saída

Um CSV `decisoes-lote-N.csv` com cabeçalho `rid,decisao,qp,criterio,justificativa`:

- `qp`: QP1 a QP5 (pode haver mais de uma, separadas por `;`), ou vazio quando excluído;
- `criterio`: E1 a E9 quando excluído, ou vazio;
- `justificativa`: até 20 palavras, em português, dizendo o que o trabalho faz.
