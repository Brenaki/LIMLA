# Critério E10: corte temporal (2021)

Regra: registros anteriores a 2021 são excluídos, salvo se citados por mais de dois (>= 3) artigos do corpus publicados de 2021 em diante **e** significativos para o TCC.

| Origem | Antes do E10 | Excluídos por E10 | Seguem para texto completo |
|---|---|---|---|
| rodada1:incluido | 61 | 11 | 50 |
| triagem:incerto | 224 | 24 | 200 |
| triagem:incluir | 115 | 12 | 103 |
| **Total** | **400** | **47** | **353** |

## Anteriores a 2021 mantidos pela exceção

| id | ano | citado por (corpus >= 2021) | significância | justificativa |
|---|---|---|---|---|
| hendrycks2019imagenetc | 2019 | 33 | alta | benchmark de corrupções (inclui JPEG) usado para comparar arquiteturas; QP4/QP5 |
| athalye2018obfuscated | 2018 | 15 | alta | ataques adaptativos (BPDA) que derrubam defesas por JPEG; QP3 |
| carlini2018audio | 2018 | 11 | alta | ataque alvo a ASR, base da fase de áudio; QP1 |
| athalye2018synthesizing | 2018 | 10 | alta | EOT, ataque robusto a transformações como compressão; QP3 |
| dodge2016quality | 2016 | 10 | alta | efeito da qualidade (inclui JPEG) em DNNs, precursor direto do LIMLA; QP5 |
| dziugaite2016jpg | 2016 | 10 | alta | JPEG contra exemplos adversariais, origem da linha; QP3 |
| guo2018countering | 2018 | 10 | alta | transformações de entrada (inclui JPEG) como defesa; QP3 |
| R0709 | 2020 | 9 | media | paradigma video coding for machines, contexto para a fase de vídeo; QP2 |
| das2017keeping | 2017 | 8 | alta | JPEG como defesa e vacinação; QP3 |
| jia2019comdefend | 2019 | 7 | media | compressão aprendida como defesa; QP3 |
| shin2017jpegresistant | 2017 | 7 | alta | ataque que sobrevive ao JPEG; QP3 |
| R0957 | 2018 | 6 | alta | JPEG e JPEG 2000 em CNNs, comparação de codecs; QP5 |
| das2018shield | 2018 | 6 | alta | JPEG estocástico como defesa; QP3 |
| tramer2020adaptive | 2020 | 5 | alta | metodologia de avaliação de defesas com ataques adaptativos; QP3 |
| R1713 | 2020 | 3 | alta | treino com JPEG e descasamento treino/teste; QP5 |
| R1714 | 2020 | 3 | baixa | propõe codec orientado à tarefa; o TCC usa codecs padronizados — **excluído** |
| R1769 | 2020 | 3 | media | treino com vários níveis de degradação; QP5 |
| aydemir2018jpeg2000 | 2018 | 3 | alta | JPEG e JPEG 2000 contra ataques adversariais; QP3 |
| liu2019featuredistillation | 2019 | 3 | alta | JPEG adaptado a DNN como defesa; QP3 |
| andronic2020mp3 | 2020 | 2 | alta | exceção do autor (2026-12-09): 2 citações no corpus (contagem é piso), MP3 contra ruído adversarial em ASR, central para a fase de áudio; QP1/QP5 |

## Limiar por pouco (2 citações, excluídos)

- R1728 (2020): Feature Consistency Training With JPEG Compressed Images
- pourreza2019compressed (2019): Recognizing Compressed Videos: Challenges and Promises

## Procedimento e limitações

- Corpus citante: 334 registros de 2021 em diante (incluir/incerto da triagem + incluídos da rodada 1). Referências do Crossref; preprints e lacunas pelo Semantic Scholar.
- 31 citantes ficaram sem lista de referências (sem DOI resolvido ou sem dados abertos), então a contagem é um piso: um registro com 2 citações pode ter 3.
- Registros da triagem que já eram incluídos da rodada 1 (R1247, R1251, R2074) contam uma vez só, pela chave da rodada 1.
- O OpenAlex não foi usado porque a cota diária gratuita estava esgotada.
- Os excluídos por E10 continuam citáveis no texto do TCC como fundamentação; o critério vale para o corpus da revisão sistemática.
