# Revisão estruturada da literatura: ataques adversariais combinados com compressão com perdas em imagem, áudio e vídeo

> TCC de Engenharia de Computação (UEPG), extensão do projeto LIMLA (IC PIBIC-AF).
> Buscas executadas em **2026-12-09**. Referências em `revisao-estruturada.bib` (chaves no formato autorAno).
> Esta revisão segue um protocolo registrado e reprodutível, inspirado em PRISMA 2020. A triagem foi feita
> por um único revisor (assistente de IA), sem dupla checagem; ver §11.

---

## 0. Veredito em uma página

**Hipótese testada**: "não há (ou há pouco) trabalho que avalie ataques adversariais combinados com codecs com
perdas em áudio e vídeo, incluindo a ordem ataque×compressão e ataques adaptativos".

| Mídia | Veredito | Evidência mais próxima | O que continua aberto (lacuna real) |
|---|---|---|---|
| **Áudio** | **Refutada no sentido amplo; confirmada em forma estreita.** Há pelo menos 15 trabalhos sobre adversarial × codec de áudio, inclusive com BPDA/EOT. | `chen2022speakerguard` (7 codecs, BPDA e EOT, reconhecimento de locutor); `prescott2026attackdependent` (MP3/Opus/codecs neurais com BPDA+EOT, ASR); `roh2026codecattack` (ataques robustos a Opus/MP3/AAC). | Nenhum trabalho encontrado compara as ordens **ataque→codec × codec→ataque** (cenários A × B). Nenhum trabalho de **classificação de áudio/KWS** (Speech Commands) cruza grade de bitrate MP3/Opus 64–8 kbps × arquiteturas (CNN14 × AST × encoder do Whisper) × BPDA. Também não há matriz treino×teste de bitrate combinada com ataque. |
| **Vídeo** | **Confirmada em grande parte, com precedentes parciais.** | `zhao2022longliving` (UCF-101, R3D/R(2+1)D, MPEG4/H.264/HEVC aplicados depois do ataque; ataque com codec no laço); `chang2023rovisq`; `hussain2021adversarialdeepfakes`. | Nenhum trabalho encontrado avalia H.264/HEVC **como defesa** de reconhecimento de ações sob **BPDA/EOT**, compara a ordem A × B, compara famílias (2D por quadro × 3D CNN × transformer de vídeo) sob codec + ataque ou usa matriz treino×teste de CRF/bitrate com ataque. |
| **Imagem** | **Refutada para JPEG** (área madura). **Parcialmente aberta** para codecs modernos e comparações a bpp igual. | `evans2026amplifier` (a ordem importa: JPEG→ataque amplifica a vulnerabilidade); `raber2025keepitreal` e `raber2025humanaligned` (JPEG e codecs aprendidos sob BPDA, ResNet50 × ViT-B/16); `aydemir2018jpeg2000` (JPEG × JPEG2000, sem ataque adaptativo). | Não houve resultados para **AVIF** (nem WebP, JPEG XL ou HEIF) combinado com ataque adversarial. Não se encontrou comparação **JPEG × JPEG2000 × AVIF a bpp igual** sob ataque adaptativo, nem estudo com **ConvNeXt** sob codec + ataque. |

Achados da IC à luz da literatura (detalhes em §8):

- **(1) A ordem domina.** Confirmado em imagem por `evans2026amplifier`.
  - Ressalva forte de `raber2025keepitreal`: a proteção do cenário A colapsa sob BPDA. O resultado da IC (~50–65%) é, portanto, de ameaça não adaptativa.
- **(2) Q10 > Q5 > Q1.** Está em tensão com `raber2025humanaligned`, em que qualidade JPEG menor defende melhor contra ataques fortes.
- **(3) A vantagem de arquitetura é condicional.** Os trabalhos são consistentes com isso: ViT é menos robusto que ResNet atrás de JPEG.
- **(4) O descasamento de qualidade gera deslocamento de domínio.** Confirmado em vídeo e áudio.
- **(5) A direção generaliza, mas a magnitude não.** O resultado é análogo ao de `prescott2026attackdependent`, em que a conclusão de robustez depende do ataque.

---

## 1. Objetivo e hipótese

O objetivo é mapear o que já se sabe sobre a interação entre **compressão com perdas na entrada** e **ataques
adversariais** em classificação/reconhecimento com aprendizado profundo, nas três mídias do TCC:

- **Imagem**: JPEG, JPEG2000 e AVIF a bpp igual; ResNet-50, ConvNeXt-Tiny e ViT-B/16.
- **Áudio**: MP3 e Opus a 64/32/16/8 kbps; Speech Commands v2; CNN14/PANNs, AST e encoder do Whisper.
- **Vídeo**: H.264 e HEVC; UCF101; ResNet-50 por quadro, R(2+1)D-18 e Swin3D-T.

Em todas as mídias são usados os cenários A (ataque→compressão), B (compressão→ataque) e C (cruzado), além de PGD+BPDA no cenário A.

A hipótese do enunciado não foi presumida: as buscas foram desenhadas para **encontrar contraexemplos**.

## 2. Questões de pesquisa

- **QP1 (áudio)**: o que se sabe sobre ataques adversariais × codecs com perdas em áudio? Os codecs são estudados como defesa, como canal que o ataque precisa sobreviver, quanto à ordem e sob ataques adaptativos (BPDA/EOT)? Há ataques robustos à compressão?
- **QP2 (vídeo)**: as mesmas perguntas para H.264/HEVC/AV1 e codecs aprendidos em vídeo.
- **QP3 (imagem)**: os clássicos de JPEG como defesa e sua quebra adaptativa; codecs além do JPEG (JPEG2000, AVIF/WebP, codecs aprendidos); trabalhos sobre a ordem.
- **QP4 (arquiteturas)**: CNN × ViT × ConvNeXt (e equivalentes em áudio/vídeo) diferem em robustez à compressão e/ou a ataques?
- **QP5 (domínio)**: o descasamento entre o nível de compressão no treino e no teste provoca deslocamento de domínio?

## 3. Protocolo

### 3.1 Bases e estado de acesso (registro honesto)

| Base | Estado em 2026-12-09 | Uso |
|---|---|---|
| Google Scholar | **Bloqueada.** A página de busca retornou CAPTCHA ("Mostre que você não é um robô"). Raspagem automatizada também foi negada pelo ambiente. | **Não foi pesquisada.** |
| IEEE Xplore | **Bloqueada.** A busca retornou HTTP 418; a chamada à API REST foi negada pelo ambiente. | **Não foi pesquisada diretamente.** A cobertura de artigos IEEE vem indiretamente do OpenAlex e do Semantic Scholar, que indexam DOIs 10.1109. |
| arXiv | Acessível pela API oficial (`export.arxiv.org/api/query`), com campos `abs:` e ordenação por relevância. | Base principal. |
| **Substituto 1**: OpenAlex | API `works` com filtro `title_and_abstract.search` (booleano) e `publication_year:2016-2026`, ordenada por relevância. | Substitui Scholar/IEEE na cobertura de periódicos e conferências. |
| **Substituto 2**: Semantic Scholar | API `paper/search/bulk` (sintaxe `+`/`|`), `year=2016-2026`. Houve HTTP 429 inicial, resolvido com nova tentativa. | Cobertura complementar. |
| Suplementar: alphaXiv | `discover_papers` (busca semântica em arXiv), 1 consulta, 14 resultados. | Descoberta de preprints recentes. |
| Suplementar: Exa | Busca web semântica, 2 consultas (≈12 e ≈15 resultados; contagem aproximada, a ferramenta não informa o total). | Descoberta e leitura de trechos de texto completo. |

### 3.2 Critérios de elegibilidade

**Inclusão**, com todos os critérios abaixo atendidos:

- (i) estudo empírico ou revisão em classificação/reconhecimento com aprendizado profundo;
- (ii) avalia **codec com perdas na entrada** e/ou **ataque adversarial combinado com codec**. Para a QP4, também conta a robustez de famílias de arquiteturas a ataques ou corrupções que incluam compressão;
- (iii) revisado por pares ou preprint arXiv;
- (iv) 2016–2026, ou anterior se for seminal.

**Exclusão**:

- (E1) compressão de modelo (poda, quantização de pesos);
- (E2) compressão sem perdas;
- (E3) esteganografia ou marca-d'água;
- (E4) projeto de codec sem avaliação a jusante, inclusive ataques ao próprio codec sem classificador;
- (E5) deepfake sem componente adversarial;
- (E6) sem codec padronizado nem compressão. Aplica-se a estudos adversariais com transformações genéricas (quantização, filtragem), registrados como exclusões limítrofes;
- (E7) backdoor ou envenenamento, que é outro modelo de ameaça;
- (E8) sem resumo disponível e sem como verificar o conteúdo.

### 3.3 Procedimento

1. As strings booleanas foram executadas por QP e por base (§4). Os resultados foram salvos em JSON com título, ano, DOI, venue e resumo.
2. **Triagem de título e resumo** dos primeiros ≤40 resultados por busca, ordenados por relevância. Resultados além da posição 40 **não foram triados**; ver limitações.
3. Deduplicação por título normalizado: minúsculas, apenas caracteres alfanuméricos, primeiros 60 caracteres.
4. Avaliação de elegibilidade com resumo; texto completo quando disponível pelo alphaXiv ou por trechos do Exa.
5. Buscas suplementares (alphaXiv, Exa), busca dirigida por título dos seminais listados no plano do TCC e snowballing (§5).
6. Extração: mídia, tarefa, modelos, codec e níveis, ataques e ε, ordem ataque×compressão, ataque adaptativo, achado principal, QP e relação com os achados da IC.

## 4. Registro das buscas

Data de todas as buscas: **2026-12-09**. Filtro de ano: **2016–2026**, aplicado no OpenAlex e no S2. No arXiv, a busca foi sem filtro de data; os resultados anteriores a 2016 foram descartados na triagem.

Legendas usadas nas tabelas:

- **Base**: OA = OpenAlex; AX = arXiv API; S2 = Semantic Scholar.
- **N**: total retornado pela base.
- **Tri.**: registros triados (top ≤40).
- **Inc.**: quantos dos incluídos finais aparecem naquela busca. Um trabalho pode aparecer em várias buscas.

### 4.1 Rodada 1

| ID | Base | String booleana exata | N | Tri. | Inc. |
|---|---|---|---|---|---|
| Q1a-OA | OA | `adversarial AND (MP3 OR Opus OR AAC OR Vorbis OR "audio compression" OR "audio codec" OR "lossy codec") AND (speech OR audio OR speaker OR "keyword spotting" OR sound)` | 80 | 40 | 9 |
| Q1a-AX | AX | `abs:adversarial AND (abs:MP3 OR abs:Opus OR abs:AAC OR abs:Vorbis OR abs:"audio compression" OR abs:"audio codec" OR abs:"lossy codec")` | 88 | 40 | 7 |
| Q1a-S2 | S2 | `adversarial + (MP3 \| Opus \| AAC \| Vorbis \| "audio compression" \| "audio codec" \| "lossy codec") + (speech \| audio \| speaker \| "keyword spotting" \| sound)` | 57 | 40 | 8 |
| Q1b-OA | OA | `adversarial AND ("neural audio codec" OR EnCodec OR SoundStream OR "Descript audio codec")` | 32 | 32 | 5 |
| Q1b-AX | AX | `abs:adversarial AND (abs:"neural audio codec" OR abs:EnCodec OR abs:SoundStream OR abs:"neural codec")` | 30 | 30 | 5 |
| Q1c-OA | OA | `("adversarial example" OR "adversarial attack" OR "adversarial perturbation") AND ("speech recognition" OR "audio classification" OR "speaker verification") AND (defense OR defence) AND (compression OR MP3 OR "input transformation" OR quantization)` | 16 | 16 | 3 |
| Q1c-AX | AX | `(abs:"adversarial example" OR abs:"adversarial attack") AND (abs:speech OR abs:audio) AND abs:defense AND (abs:compression OR abs:MP3 OR abs:"input transformation")` | 6 | 6 | 3 |
| Q2a-OA | OA | `adversarial AND video AND ("H.264" OR "H.265" OR HEVC OR AV1 OR VP9 OR "video compression" OR "video codec")` | 128 | 40 | 3 |
| Q2a-AX | AX | `abs:adversarial AND abs:video AND (abs:"H.264" OR abs:HEVC OR abs:AV1 OR abs:VP9 OR abs:"video compression" OR abs:"video codec")` | 28 | 28 | 3 |
| Q2a-S2 | S2 | `adversarial + video + ("H.264" \| "H.265" \| HEVC \| AV1 \| VP9 \| "video compression" \| "video codec")` | 108 | 40 | 3 |
| Q2b-OA | OA | `adversarial AND ("action recognition" OR "video classification" OR "video recognition") AND (compression OR codec OR compressed)` | 16 | 16 | 3 |
| Q2b-AX | AX | `abs:adversarial AND (abs:"action recognition" OR abs:"video classification" OR abs:"video recognition") AND (abs:compression OR abs:codec OR abs:compressed)` | 7 | 7 | 2 |
| Q3a-OA | OA | `adversarial AND ("JPEG 2000" OR JPEG2000 OR WebP OR AVIF OR BPG OR "learned image compression" OR "neural image compression") AND (classification OR classifier OR recognition)` | 13 | 13 | 1 |
| Q3a-AX | AX | `abs:adversarial AND (abs:"JPEG 2000" OR abs:JPEG2000 OR abs:WebP OR abs:AVIF OR abs:BPG OR abs:"learned image compression" OR abs:"neural image compression")` | 36 | 36 | 2 |
| Q3b-OA | OA | `adversarial AND "JPEG compression" AND (defense OR defence) AND (classification OR classifier OR "neural network")` | 48 | 40 | 5 |
| Q3b-AX | AX | `abs:adversarial AND abs:"JPEG compression" AND (abs:defense OR abs:defence)` | 21 | 21 | 4 |
| Q3c-OA | OA | `(BPDA OR "obfuscated gradients" OR "adaptive attack" OR "expectation over transformation") AND (JPEG OR compression)` | 52 | 40 | 5 |
| Q3c-AX | AX | `(abs:BPDA OR abs:"obfuscated gradients" OR abs:"adaptive attack" OR abs:"expectation over transformation") AND (abs:JPEG OR abs:compression)` | 19 | 19 | 6 |
| Q3d-AX | AX | `abs:adversarial AND (abs:"JPEG-resistant" OR abs:"compression-resistant" OR abs:"robust to JPEG" OR abs:"survive JPEG" OR abs:"JPEG-robust")` | 4 | 4 | 0 |
| Q4a-OA | OA | `("vision transformer" OR ViT OR ConvNeXt) AND (CNN OR convolutional) AND robustness AND (JPEG OR compression OR corruption OR adversarial)` | 688 | 40 | 3 |
| Q4a-AX | AX | `(abs:"vision transformer" OR abs:ViT OR abs:ConvNeXt) AND (abs:CNN OR abs:convolutional) AND abs:robustness AND (abs:JPEG OR abs:compression OR abs:adversarial)` | 121 | 40 | 2 |
| Q4b-OA | OA | `("audio spectrogram transformer" OR Whisper OR PANNs OR CNN14) AND (robustness OR adversarial) AND (compression OR codec OR MP3 OR noise)` | 326 | 40 | 1 |
| Q4c-AX | AX | `(abs:"video transformer" OR abs:"Swin" OR abs:TimeSformer OR abs:"3D CNN") AND abs:robustness AND (abs:compression OR abs:adversarial OR abs:corruption) AND abs:video` | 6 | 6 | 0 |
| Q5a-OA | OA | `(JPEG OR "image compression") AND ("training" OR "fine-tuning") AND ("quality mismatch" OR "domain shift" OR "distribution shift" OR "compression level" OR "quality factor") AND (classification OR CNN)` | 46 | 40 | 2 |
| Q5a-AX | AX | `(abs:JPEG OR abs:"image compression" OR abs:"compressed images") AND (abs:"quality factor" OR abs:"compression level" OR abs:"domain shift" OR abs:mismatch) AND (abs:classification OR abs:CNN) AND abs:training` | 11 | 11 | 1 |
| Q5b-OA | OA | `(MP3 OR "audio compression" OR "audio codec" OR "compressed audio" OR bitrate) AND ("speech recognition" OR "sound classification" OR "audio classification" OR "speaker verification" OR "keyword spotting") AND (mismatch OR robustness OR degradation)` | 45 | 40 | 7 |
| Q5c-OA | OA | `("video compression" OR "H.264" OR HEVC OR "compressed video" OR bitrate) AND ("action recognition" OR "video classification") AND (robustness OR degradation OR mismatch OR "quality")` | 33 | 33 | 5 |

### 4.2 Rodada 2 (refinamento após a rodada 1)

| ID | Base | String booleana exata | N | Tri. | Inc. |
|---|---|---|---|---|---|
| R1d-S2 | S2 | `("adversarial example" \| "adversarial examples" \| "adversarial attack") + (MP3 \| "audio compression" \| Opus \| AAC) + (robust \| defense \| survive)` | 16 | 16 | 5 |
| R1d-AX | AX | `(abs:"audio adversarial" OR abs:"adversarial audio" OR abs:"speech adversarial") AND (abs:compression OR abs:MP3 OR abs:codec OR abs:transformation)` | 14 | 14 | 3 |
| R1e-OA | OA | `("audio adversarial" OR "adversarial audio" OR "adversarial speech") AND ("input transformation" OR "compression" OR MP3 OR "adaptive attack")` | 16 | 16 | 4 |
| R2d-S2 | S2 | `adversarial + (video \| "action recognition") + ("compression-resistant" \| "robust to compression" \| "H.264" \| "video compression") + (attack \| defense)` | 17 | 17 | 3 |
| R2d-AX | AX | `abs:adversarial AND (abs:video OR abs:"action recognition") AND (abs:"H.264" OR abs:"compression" OR abs:codec) AND (abs:defense OR abs:robust OR abs:attack)` | 20 | 20 | 2 |
| R2e-OA | OA | `("adversarial video" OR "video adversarial") AND (compression OR codec OR "H.264" OR HEVC)` | 8 | 8 | 3 |
| R3e-OA | OA | `adversarial AND ("compression-resistant" OR "JPEG-resistant" OR "robust to JPEG" OR "JPEG robust" OR "compression resistant")` | 15 | 15 | 2 |
| R3e-S2 | S2 | `adversarial + ("compression-resistant" \| "JPEG-resistant" \| "compression resistant" \| "robust to JPEG compression")` | 17 | 17 | 3 |
| R3f-OA | OA | `adversarial AND (WebP OR AVIF OR "JPEG XL" OR HEIF OR "JPEG AI") AND (classification OR classifier OR defense)` | 6 | 6 | **0** |
| R3g-AX | AX | `abs:adversarial AND (abs:"image compression" OR abs:"JPEG") AND abs:defense AND (abs:BPDA OR abs:adaptive OR abs:"white-box")` | 8 | 8 | 2 |

**Totais por base**:

| Base | Buscas | Registros |
|---|---|---|
| OpenAlex | 17 | 1.568 |
| arXiv | 15 | 419 |
| Semantic Scholar | 5 | 215 |
| **Total** | **37** | **2.202** |

**Observações sobre ruído**:

- Q3c-OA trouxe artigos de química, em que "BPDA" designa um monômero de poliimida.
- Q4b-OA trouxe sobretudo trabalhos de ASR sem relação com compressão. Foram descartados na triagem.

## 5. Buscas suplementares e snowballing

| Fonte | Consulta (resumo) | Resultados | Incluídos novos |
|---|---|---|---|
| alphaXiv `discover_papers` | ataques adversariais em vídeo + codec, sobrevivência à compressão; histórico | 14 | 1 (`evans2026amplifier`) |
| Exa (1) | exemplos adversariais em vídeo que sobrevivem a H.264/HEVC | ≈12 | 1 (`mu2023deepsava`) |
| Exa (2) | adversarial de áudio + MP3/Opus/AAC + BPDA/EOT | ≈15 | 1 (`wang2023antiforensics`) |
| Busca dirigida por título (OpenAlex/arXiv API) | seminais citados no plano do TCC e benchmarks de robustez conhecidos para QP4/QP5 | 22+18+33 títulos consultados | 11 (ver abaixo) |
| Snowballing **backward** | referências de `chen2022speakerguard`, `evans2026amplifier`, `raber2025keepitreal` | — | 2 (`carlini2018audio`, `jia2019comdefend`) |
| Snowballing **forward** | trabalhos que citam `zhao2022longliving`/`chang2023rovisq` | não executado de forma sistemática | 0 |

**Detalhes do snowballing backward**:

| Origem | Referências seguidas | Situação |
|---|---|---|
| `chen2022speakerguard` | Carlini & Wagner 2018, sobre ataques robustos a MP3 | Incluída. |
| `evans2026amplifier` | Das 2018, Liu 2019, ComDefend e Ferrari 2023 | Das 2018 e Liu 2019 já estavam incluídos; ComDefend foi incluído; Ferrari 2023 é elegível, mas não foi extraído. |
| `raber2025keepitreal` | Guo 2018, Shin & Song 2017 e Räber 2025 | Todos já tinham sido encontrados. |

**Itens obtidos por busca dirigida por título**:

- seminais: `dziugaite2016jpg`, `das2017keeping`, `athalye2018obfuscated`, `athalye2018synthesizing`, `tramer2020adaptive`;
- QP4 e QP5: `schiappa2023largescale`, `yi2021benchmarking`, `bhojanapalli2021understanding`, `bai2021transformers`, `hendrycks2019imagenetc`, `dodge2016quality`.

Esses trabalhos não apareceram no top-40 das strings, porque as strings exigiam co-ocorrência de termos de compressão e ataque.

## 6. Fluxo PRISMA

```
IDENTIFICAÇÃO
  Registros nas bases (37 buscas: OA 1.568 + AX 419 + S2 215) ............ 2.202
  Registros de outras fontes (alphaXiv 14, Exa ≈27, títulos dirigidos) ... ≈ 54
TRIAGEM
  Registros além do corte top-40 (não triados) ........................... 1.307
  Registros triados (título/resumo) ......................................   895
  Duplicatas removidas (título normalizado) ...............................   301
  Registros únicos triados ................................................   594
  Excluídos na triagem de título/resumo (fora do escopo) ..................   529
ELEGIBILIDADE
  Avaliados em detalhe (resumo completo e/ou texto completo) ..............    65 das bases + 17 de outras fontes = 82
  Excluídos com motivo (limítrofes, §9) ...................................    16
  Elegíveis não extraídos (falta de tempo/metadados, §9.2) ................     5
INCLUÍDOS
  Total incluído ..........................................................    61
    — via buscas nas bases ................................................    45
    — via outras fontes (suplementares 3, títulos dirigidos 11, snowballing 2)  16
  Com texto completo lido (integral ou trechos extensos) ..................    12
```

Distribuição dos 61 incluídos por QP principal:

| QP | Escopo | Incluídos |
|---|---|---|
| QP1 | áudio, adversarial × codec | 15 |
| QP2 | vídeo, adversarial × codec | 7 |
| QP3 | imagem, adversarial × codec | 17 |
| QP4/QP5 | áudio | 7 |
| QP4/QP5 | vídeo | 6 |
| QP4/QP5 | imagem | 9 |

Vários trabalhos também servem a mais de uma QP.

## 7. Trabalhos incluídos (extração)

Legendas das tabelas desta seção:

- **TC**: texto completo. "Sim" = lido integralmente; "Parcial" = seções ou trechos extensos; "Não" = título e resumo.
- **Ordem**: A = ataque→codec; B = codec→ataque; L = codec dentro do laço de otimização do ataque (ataque ciente do codec).
- **Adap.**: ataque adaptativo (BPDA/EOT ou ataque através do codec). "Sim" quando há.
- **IC**: relação com os achados (1)–(5) da IC. C = confirma; X = contradiz ou tensiona; E = estende.

### 7.1 QP1 — Áudio: adversarial × codec

| Chave | Tarefa / modelos | Codec e níveis | Ataques / ε | Ordem | Adap. | Achado principal | IC | TC |
|---|---|---|---|---|---|---|---|---|
| `chen2022speakerguard` (IEEE TDSC 2022) | Reconhecimento de locutor (vários modelos; plataforma SpeakerGuard) | 7 codecs entre 22 transformações: OPUS, SPEEX, AMR, AAC e MP3 em CBR, AAC e MP3 em VBR | FGSM, PGD, CW, FAKEBOB, SirenAttack, Kenansville; BPDA e EOT adaptativos | A | Sim | BPDA com aproximação identidade contorna codecs VBR e quantização, mas tem dificuldade com codecs CBR. VBR torna os codecs mais resistentes a ataques adaptativos black-box. Achados 6 e 7 dos autores; conferir a tabela antes de citar números. | E (1), E (A+BPDA) | Parcial |
| `prescott2026attackdependent` (arXiv 2026) | ASR: Whisper base, wav2vec 2.0; LibriSpeech | EnCodec, DAC e Mimi (profundidades RVQ); MP3 e Opus a ~4,5 kbps (MP3 a 8 kbps em uma tabela) | PGD ℓ∞; BPDA+EOT (ε 0,005/0,01/0,02); SoftVQ-PGD | A | Sim | Sob BPDA+EOT, MP3 e Opus degradam fortemente: WER do Whisper de 107% com MP3 e 55% com Opus a ε=0,02, contra 16% com DAC. BPDA+EOT sub-otimiza através da RVQ, e o SoftVQ-PGD anula a vantagem das profundidades intermediárias. A conclusão de robustez depende do ataque. | C (5), E (1) | Parcial |
| `roh2026codecattack` (arXiv 2026) | LLMs de áudio: Qwen2-Audio, Qwen2.5-Omni | Opus {16,24,32,64,128} kbps; transferência para MP3 e AAC-LC | CodecAttack, no espaço latente de codec neural, com EOT multi-bitrate | L | Sim | ASR-alvo médio de 85,5% em Opus a bitrates moderados, contra ≤26% do baseline no domínio da forma de onda. Transfere até 100% em MP3 e 84% em AAC-LC. Conclusão dos autores: compressão com perdas não é defesa confiável. | X (1) se A for usado como defesa | Parcial |
| `andronic2020mp3` (SPECOM 2020) | ASR fim-a-fim: ESPnet híbrido CTC-atenção | MP3 (vários bitrates) | Variante do FGSM | A | Não | MP3 reduz o CER em exemplos adversariais. Modelos treinados em dados MP3 foram comparados com modelos treinados sem compressão; MP3 piora o desempenho em ruído comum. | C (1), C (4) | Não |
| `das2018adagio` (ECML-PKDD 2018, demo) | ASR: DeepSpeech | AMR, MP3 | Ataque direcionado (Carlini–Wagner) | A | Não | A compressão AMR/MP3 reduz o sucesso do ataque de 92,5% para 0%. | C (1) | Não |
| `das2018rescue` (KDD 2018, resumo estendido) | Imagem e áudio | JPEG; MP3/AMR | Vários | A | Não | Propõe a compressão como defesa transversal a modalidades. | C (1) | Não |
| `subramanian2019robustness` (DCASE 2019) | Classificação de eventos sonoros | MP3, reamostragem, ruído branco, reverberação | Ataques de gradiente | A | Não | Os ataques não são robustos a transformações simples; ruído branco é a melhor (73,72%). | C (1) | Não |
| `rajaratnam2018isolated` (arXiv 2018) | KWS: **Speech Commands** | Compressão, codificação de fala, filtragem (detecção) | Ataque genético black-box | A | Não | Pré-processamentos isolados e em ensemble detectam exemplos adversariais. | E (detecção) | Não |
| `carlini2018audio` (IEEE SPW 2018) | ASR: DeepSpeech | MP3 | CW direcionado; gradiente identidade através do MP3 (tipo BPDA) | L | Sim | Constrói exemplos adversariais que sobrevivem ao MP3. Precedente do BPDA em áudio. | X (1) sob adaptação | Parcial (trecho) |
| `huang2025apft` (IEEE TIFS 2025) | ASR/privacidade de fala | Compressão de VoIP/rede | Exemplo universal (template de filtro fonêmico) | L | Sim | Gera em tempo real um exemplo adversarial de fala resistente à compressão. | E | Não |
| `wang2025qpgd` (IJCNN 2025) | Reconhecimento de locutor | Quantização MDCT inspirada no MP3 | Q-PGD | — | — | O codec é usado como mecanismo de furtividade do ataque, não como canal. Inclusão limítrofe. | E | Não |
| `wang2023antiforensics` (ICIC 2023) | Forense de áudio | AAC-HE, AAC-LC, MP3; plataforma real | Antiforense adversarial com aproximação da compressão no laço | L | Sim | Exemplos antiforenses robustos à compressão, testados numa plataforma real. | E | Não |
| `chen2024ncdetection` (Interspeech 2024) | Verificação de locutor | 15 codecs neurais | Vários (detecção) | A | Não | A ressíntese por codec neural detecta amostras adversariais; o DAC é o melhor. | E | Não |
| `tanaka2026nacvuln` (arXiv 2026) | Codecs neurais + ASR baseado em tokens | NACs | PGD white-box no codec | — | Sim | Perturbações degradam a reconstrução e o ASR a jusante. | E | Não |
| `bhattacharya2026naclatents` (Interspeech 2026) | Verificação automática de locutor (ASV) | Latentes de codec neural | Ataque generativo no espaço latente | L | — | Até 99% de sucesso direcionado. Inclusão limítrofe. | E | Não |

### 7.2 QP2 — Vídeo: adversarial × codec

| Chave | Tarefa / modelos | Codec e níveis | Ataques / ε | Ordem | Adap. | Achado principal | IC | TC |
|---|---|---|---|---|---|---|---|---|
| `zhao2022longliving` (UAI 2022, PMLR 180) | Reconhecimento de ações: UCF-101; R3D, R(2+1)D | MPEG4, H.264, HEVC | FGSM (ε 15/255); PGD e ataques esparsos (ε 5/255, 100 iterações) | A e L | Ciente do codec | A codificação reduz a "resistência" dos ataques existentes: R de ~56–71% sem alvo; ASR esparso direcionado cai para 4,5–29%. O ataque proposto, no espaço inteiro com codificação no laço, atinge 100%. | C (1) em vídeo; E | Parcial |
| `chang2023rovisq` (NDSS 2023) | Codec aprendido DVC; também H.264/H.265 black-box; a jusante I3D, SlowFast e TPN em UCF-101 e Jester | DVC; H.264/H.265 | I-FGSM, 50 passos, ε 10/255 | L | Ciente do codec | Ataques a vídeo anteriores perdem efeito após a compressão. O RoVISQ passa de 90% de sucesso. A defesa por JPEG por quadro falha. | C (1); E | Parcial |
| `hussain2021adversarialdeepfakes` (WACV 2021) | Detectores de deepfake (classificação de vídeo) | Codecs de imagem e vídeo | White-box e black-box; perturbações robustas à compressão | L | Sim | Perturbações robustas aos codecs burlam detectores; ameaça realista. | X (1) sob adaptação | Não |
| `zhao2024hevcdetection` (IEEE TIFS 2024) | Detecção de vídeo adversarial | HEVC (atributos de CTU) | Vários | — | — | Usa o domínio comprimido do HEVC para detectar exemplos adversariais. | E | Não |
| `cheng2021selfadaptivejpeg` (MMAsia 2021) | Reconhecimento de ações | JPEG por quadro (não é codec de vídeo) | Ataques a vídeo | A | Não | O JPEG autoadaptativo com textura óptica serve como defesa. | C (1) | Não |
| `mu2023deepsava` (Neural Networks 2023) | Reconhecimento de vídeo | Compressão de vídeo (destaque do resumo) | DeepSAVA: aditivo esparso + transformação espacial | A | Não | Perturbações aditivas somem com a compressão; a componente espacial é declarada imune. | C (1); E | Não |
| `cakiroglu2026phantom` (arXiv 2026) | Detector de vídeo gerado por IA baseado em vetores de movimento | Vetores de movimento do codec; proxy diferenciável do codec | Ataques de gradiente; ataques mais fortes | L | Sim | Avaliar só com gradiente dá falsa garantia: 50% de robustez aparente, contra 0% com ataques mais fortes. Inclusão limítrofe. | E (cuidado com mascaramento) | Não |

### 7.3 QP3 — Imagem: adversarial × codec

| Chave | Modelos / dados | Codec e níveis | Ataques / ε | Ordem | Adap. | Achado principal | IC | TC |
|---|---|---|---|---|---|---|---|---|
| `dziugaite2016jpg` (arXiv 2016) | CNN em ImageNet | JPEG | FGSM | A | Não | O JPEG reverte parte da queda de acurácia para perturbações pequenas. | C (1) | Não |
| `das2017keeping` (arXiv 2017) | ImageNet | JPEG | Vários | A | Não | JPEG como defesa e "vacinação" (re-treino com JPEG). | C (1), E (4) | Não |
| `das2018shield` (KDD 2018) | ResNet-50 em ImageNet | JPEG estocástico local, QF variados | Vários | A | Não | Defesa rápida; ensemble vacinado por QF. | C (1) | Não |
| `cornelius2019shield` (arXiv 2019) | ResNet-50 | SHIELD | Ataques white-box adaptativos | A | Sim | Reavalia o SHIELD sob modelos de ameaça mais fortes. | X (1) sob adaptação | Não |
| `guo2018countering` (ICLR 2018) | ResNet/Inception em ImageNet | JPEG, quilting, TVM e outras | FGSM, I-FGSM, DeepFool, CW | A | Gray-box | Transformações de entrada como defesa. | C (1) | Não |
| `shin2017jpegresistant` (NIPS-W 2017) | ImageNet | JPEG | Ataque com JPEG diferenciável | L | Sim | O JPEG deixa de defender quando o ataque o conhece. | X (1) sob adaptação | Não (só título) |
| `athalye2018obfuscated` (ICML 2018) | Vários | Defesas por transformação, inclusive JPEG via Guo 2018 | BPDA | A | Sim | Defesas com gradiente ofuscado são quebradas por BPDA. Base metodológica do PGD+BPDA do TCC. | X (1) sob adaptação | Não |
| `athalye2018synthesizing` (ICML 2018) | InceptionV3 | Transformações físicas | EOT | — | Sim | EOT produz exemplos robustos a distribuições de transformações. | Metodológico | Não |
| `tramer2020adaptive` (NeurIPS 2020) | 13 defesas | Inclui pré-processamentos | Ataques adaptativos sob medida | — | Sim | Guia para desenhar ataques adaptativos. | Metodológico | Não |
| `liu2019featuredistillation` (CVPR 2019) | ImageNet | JPEG orientado à DNN (tabela de quantização redesenhada) | Vários | A | Não | Melhora a defesa por JPEG e a acurácia limpa. | C (1), E (2) | Não |
| `jia2019comdefend` (CVPR 2019) | ImageNet/CIFAR | Compressão aprendida (ComCNN/ResCNN) | Vários | A | Não | Compressão-reconstrução aprendida como pré-processamento defensivo. | C (1) | Não |
| `aydemir2018jpeg2000` (arXiv 2018) | Inception v3; 1000 imagens do ImageNet | JPEG × **JPEG2000**; PSNR-alvo de 23/25/28/31 dB e compressão máxima | FGSM ε 5/10/20; BIM ε 15 (escala 0–255) | A | Não | Na compressão máxima o JPEG2000 supera o JPEG: FGSM ε5 0,634 × 0,475; BIM 0,511 × 0,229, contra 0,221/0,016 sem compressão. A PSNR igual, o resultado é misto. | C (1); E (codec além do JPEG) | **Sim** |
| `raber2025humanaligned` (arXiv 2025) | ResNet50 e ViT-B/16; **Imagenette** e ImageNet | JPEG q5–95 (q10 ≈ 0,48 bpp); HiFiC; ELIC | FGSM, iFGSM, PGD (2–12/255), CW, DeepFool | A | Parcial (WB através do JPEG) | Black-box no Imagenette a 8/255: JPEG 98% com ResNet, 56% com ViT. White-box através do JPEG: 21% com ResNet, 4% com ViT. Codecs aprendidos são melhores que JPEG, sobretudo para ViT. Qualidade JPEG menor defende melhor contra ataques fortes. Compressão sequencial ajuda. | C (1), X (2), C (3) | **Sim** |
| `raber2025keepitreal` (NeurIPS-W 2025) | ResNet50 e ViT-B/16; ImageNet val completo | JPEG q25, ELIC, Hyperprior, HiFiC, MRIC, CRDR | PGD BB e WB; ST-BPDA; U-Net BPDA; ACM; ARA | A | **Sim** | JPEG sob U-Net BPDA: ResNet 5,19% (4/255) e 0,24% (8/255); ViT 0,88% e 0,04%. Sob PGD BB: 65,68/60,76% (ResNet) e 36,86/15,34% (ViT). Codecs de alto realismo são os mais robustos. O Hyperprior mostra mascaramento de gradiente. | **X (1) sob BPDA**; C (3) | **Sim** |
| `evans2026amplifier` (arXiv 2026) | ResNet-18/34/50; ViT-B/16, B/32, L/16; CIFAR-10/100 e ImageNet | JPEG q25/55; PCA; PatchSVD | FGSM, PGD | **A e B** | Não | Comprimir **antes** do ataque amplifica a vulnerabilidade: ImageNet ResNet-50 JPEG→PGD 0,98%; ViT-B/16 0,57%. Assimetria de ordem em CIFAR-100 com ResNet-18: JPEG→FGSM 8,46% contra FGSM→JPEG 45,86% (FGSM sozinho: 23,38%). | **C (1) fortemente** | **Sim** |
| `sui2024transferable` (DCC 2024) | Classificadores | Codecs aprendidos | Perturbações resistentes à compressão, transferíveis | L | Sim | Perturbações sobrevivem a codecs aprendidos não vistos. | X (1) sob adaptação | Não |
| `wang2020photosharing` (MobiHoc 2020) | Classificadores (privacidade) | JPEG de redes sociais | Perturbação resistente à compressão | L | Sim | Proteção adversarial de fotos que sobrevive ao JPEG das plataformas. | E | Não |

### 7.4 QP4 — Famílias de arquiteturas

| Chave | Mídia | Comparação | Achado principal | IC | TC |
|---|---|---|---|---|---|
| `bhojanapalli2021understanding` (ICCV 2021) | Imagem | ViT × ResNet | Com pré-treino suficiente, ViT é ao menos tão robusto quanto ResNet a perturbações de entrada. | E (3) | Não |
| `mahmood2021robustness` (ICCV 2021) | Imagem | ViT × CNN (adversarial) | Exemplos adversariais transferem pouco entre CNNs e transformers; um ensemble explora isso. | E (3) | Não |
| `paul2022vit` (AAAI 2022) | Imagem | ViT × BiT (corrupções, distribuição) | ViT é mais robusto a corrupções e deslocamentos. | E (3) | Não |
| `bai2021transformers` (NeurIPS 2021) | Imagem | Transformer × CNN com receita igual | Com treino igual, CNNs podem ser tão robustas a ataques quanto transformers. A vantagem anterior vinha de comparações injustas. | **C (3)**: vantagem condicional | Não |
| `ali2024vitcnn` (IEEE Access 2024) | Imagem | ViT × CNN; FGSM, PGD, DeepFool | CNNs mais robustas a ataques fortes. | C (3) | Não |
| `janeiro2023compression` (arXiv 2023) | Imagem | Codecs clássicos e neurais, 0,1–2 bpp; classificação, detecção, segmentação | Compressão forte prejudica todas as tarefas. Fine-tuning com imagens comprimidas recupera parte da perda. | C (4), E | Não |
| `hendrycks2019imagenetc` (ICLR 2019) | Imagem | ImageNet-C (inclui JPEG) | Benchmark de corrupções; mudança pequena de robustez relativa entre arquiteturas. | E | Não |
| `raber2025humanaligned`, `raber2025keepitreal`, `evans2026amplifier` | Imagem | ResNet × ViT sob codec + ataque | ViT é **menos** robusto que ResNet atrás do JPEG, em BB e WB. | C (3) | Sim |
| `olivier2023whisper` (Interspeech 2023) | Áudio | Whisper | O Whisper, robusto a ruído, não é robusto a ataques adversariais. | E (3) | Não |
| `schiappa2023largescale` (CVPR 2023) | Vídeo | 6 modelos: R3D, I3D, SlowFast, X3D (CNN) × MViT, TimeSformer | 90 perturbações, incluindo JPEG, MPEG1 e MPEG2 em 5 severidades. Transformers são em geral mais robustos, inclusive à compressão. No SSv2, a compressão pesa mais. | E (3), C (4) | Parcial |
| `yi2021benchmarking` (NeurIPS D&B 2021) | Vídeo | S3D, I3D, 3D ResNet, SlowFast, X3D, TAM × TimeSformer | Corrupções **H.265 ABR e CRF**, 5 severidades. O TimeSformer é o mais robusto. Treinar com uma corrupção quase não generaliza para outras. | E (3), C (4) | Parcial |

### 7.5 QP5 — Deslocamento de domínio por nível de compressão (não adversarial)

| Chave | Mídia | Desenho | Achado principal | IC | TC |
|---|---|---|---|---|---|
| `otani2022lowquality` (IEEE Access 2022) | Vídeo | Kinetics transcodificado; qualidades de treino × teste | Mostra o compromisso entre a qualidade do vídeo de treino e a de teste. É o análogo mais direto da matriz treino×teste da IC. | **C (4)** | Não |
| `poyser2021impact` (ICPR 2020/2021) | Imagem e vídeo | JPEG e H.264 em 5 tarefas, inclusive reconhecimento de ações | Impacto da compressão no desempenho; treinar com dados comprimidos mitiga. | C (4) | Não |
| `pourreza2019compressed` (ICCVW 2019) | Vídeo | Reconhecimento em vídeos comprimidos | Desafios e mitigação. | C (4) | Não |
| `jubran2019rateaccuracy` (IEEE TCSVT 2019) | Vídeo | Taxa × acurácia | Compromisso entre bitrate e acurácia. | E | Não |
| `dodge2016quality` (QoMEX 2016) | Imagem | Blur, ruído, contraste, JPEG, JPEG2000; 4 DNNs | As DNNs são suscetíveis sobretudo a blur e ruído; JPEG/JPEG2000 afetam menos. | E | Não |
| `pistono2020training` (DCC 2020) | Imagem | Treino com JPEG parcialmente decodificado; MNIST, CIFAR-10 | Efeito do fator de qualidade no treino. | E (4) | Não |
| `sokol2022asvcompressed` (DESSERT 2022) | Áudio | ASV com áudio comprimido | Degradação da ASV com compressão. | C (4) | Não |
| `thakur2025nacsv` (APSIPA 2025) | Áudio | ASV × codecs neurais × Opus | Abaixo de 12 kbps, os codecs neurais superam o Opus em 6–8%. | E | Não |
| `ferrofilho2025speaker` (Interspeech 2025) | Áudio | Embeddings de locutor × domínio, taxa de amostragem e codec | Robustez a variações de codec. | C (4) | Não |
| `khare2020opus` (arXiv 2020) | Áudio | ASR multicanal com Opus em bitrate misto | WER degrada 12,6% relativo a 16 kbps; o treino com bitrate misto mitiga. | C (4) | Não |
| `borsky2016dithering` (Speech Communication 2016) | Áudio | ASR com fala corrompida por MP3 | Técnicas de dithering para fala com MP3. | C (4) | Não (só título) |
| `okocha2026african` (arXiv 2026) | Áudio | Codecs neurais × tarefas em fala africana | Qualidade perceptual não prediz desempenho a jusante. | E | Não |

Também servem à QP5: `andronic2020mp3` (treino com MP3) e `das2017keeping` (vacinação com JPEG).

## 8. Síntese por QP

### 8.1 QP1 — Áudio

**A literatura existe e já cobre ataques adaptativos.** A hipótese de que "não há trabalho" está errada para o áudio.

- **Cronologia**: há três fases.
  - **2018–2020: codec como defesa não adaptativa.** ADAGIO e Compression to the Rescue usam MP3/AMR contra o DeepSpeech; Andronic usa MP3 contra ESPnet; Subramanian trata eventos sonoros com MP3; Rajaratnam faz detecção em Speech Commands. Todos relatam mitigação forte, o que é consistente com o achado (1) da IC no cenário A.
  - **Em paralelo: quebra adaptativa.** Carlini & Wagner (2018) já construíam exemplos robustos ao MP3 com gradiente identidade, o que equivale a BPDA. WaveGuard (2021) e Yang et al. (2019) mostram que transformações de áudio são quebradas por BPDA. Os dois foram excluídos por não usarem codec padronizado, mas são citados como contexto.
  - **2022: avaliação sistemática.** `chen2022speakerguard` avalia 7 codecs (CBR e VBR) com BPDA e EOT em reconhecimento de locutor. A conclusão é matizada: o desenho do codec (CBR × VBR) muda o resultado sob ataque adaptativo.
  - **2024–2026: codecs neurais e ataques robustos a codec.** `prescott2026attackdependent` (MP3/Opus/EnCodec/DAC/Mimi, BPDA+EOT, SoftVQ-PGD) e `roh2026codecattack` (EOT multi-bitrate em Opus, transferindo para MP3/AAC). A conclusão converge: **codec com perdas não é defesa confiável contra atacante adaptativo**, e a robustez aparente depende do ataque escolhido.
- **Ordem**: todos os trabalhos de áudio encontrados usam ataque→codec (A) ou codec no laço (L). **Nenhum avalia B** (atacar o modelo que recebe áudio já comprimido) contra A. É aqui que o cenário B/C do TCC é inédito.
- **Tarefa**: locutor, ASR, eventos sonoros e LLMs de áudio. **KWS (Speech Commands)** aparece só em detecção (Rajaratnam 2018) e sem codec padronizado nem ataque adaptativo.
- **Arquiteturas**: Whisper aparece em `prescott2026attackdependent` e `olivier2023whisper`. **AST e CNN14/PANNs não apareceram** em nenhum estudo de codec + ataque.

### 8.2 QP2 — Vídeo

- **Codec como canal que o ataque precisa sobreviver.** É o enquadramento dominante: Zhao 2022, RoVISQ, NetFlick, Adversarial Deepfakes e Mu 2023. A conclusão é que **ataques aditivos ingênuos não sobrevivem** a H.264/HEVC (Zhao: ASR direcionado de 4,5–29% após codificação). Isso confirma, em vídeo, o mecanismo do achado (1).
- **Ataques cientes do codec**, com codificação no laço, recuperam ~100% de sucesso (Zhao 2022; RoVISQ >90%; Adversarial Deepfakes).
- **Lacunas**:
  - Nenhum trabalho encontrado trata H.264/HEVC como **defesa** de reconhecimento de ações sob **BPDA/EOT padronizado** (o cenário A+BPDA do TCC).
  - Nenhum compara A × B.
  - Nenhum compara famílias de arquiteturas sob codec + ataque. Zhao usa só CNNs 3D; RoVISQ testa I3D, SlowFast e TPN, todas CNNs.
- **Robustez não adversarial** (QP4/QP5): Yi 2021 (H.265 ABR/CRF) e Schiappa 2023 (JPEG/MPEG1/MPEG2) mostram transformers de vídeo mais robustos à compressão que CNNs 3D. Otani 2022 e Poyser 2021 documentam o descasamento de qualidade entre treino e teste. O TCC pode verificar se a vantagem dos transformers sob compressão natural **se inverte sob ataque**, como `raber2025keepitreal` mostra em imagem.

### 8.3 QP3 — Imagem

- **JPEG como defesa** é a área mais madura: Dziugaite 2016, Das 2017/2018, Guo 2018, Liu 2019, ComDefend. **Sua quebra adaptativa** também está bem estabelecida: Shin & Song 2017, Athalye 2018, Cornelius 2019 e, de forma mais completa, `raber2025keepitreal`.
  - Com U-Net BPDA, o JPEG q25 cai para 0,24% (ResNet50) e 0,04% (ViT) a 8/255.
  - Para a IC, isso significa que os ~50–65% de acurácia robusta no cenário A são **robustez gray-box**. O TCC deve reportar PGD+BPDA ao lado deles; isso já está no plano.
- **Ordem**: `evans2026amplifier` é o precedente direto. Comprimir **antes** do ataque amplifica a vulnerabilidade, enquanto comprimir **depois** mitiga (CIFAR-100: 8,46% × 45,86%). Isso **confirma o achado (1) da IC** com outros dados e modelos. A contribuição do TCC sobre a ordem em imagem é de replicação e generalização (codecs, bpp e famílias), não de originalidade.
- **Nível de compressão (achado 2)**:
  - Em `raber2025humanaligned`, qualidade menor defende melhor contra ataques fortes (q 5–95, ResNet50/ViT, não adaptativo). Na IC, Q10 > Q5 > Q1.
  - Hipótese a testar: em QF ≤ 5 a perda de acurácia limpa domina o ganho defensivo. Também influem o backbone congelado e o treino na qualidade correspondente, ambos da IC.
  - O TCC deve reportar acurácia limpa e robusta lado a lado, por bpp.
- **Além do JPEG**:
  - JPEG2000 aparece em Aydemir 2018 (não adaptativo; vence o JPEG na compressão máxima, resultado misto a PSNR igual) e Dodge 2016 (sem ataque).
  - Codecs aprendidos aparecem em Räber 2025a/b, Sui 2024 e ComDefend.
  - A busca R3f-OA (WebP/AVIF/JPEG XL/HEIF/JPEG AI + adversarial + classificação) retornou 6 registros e **nenhum relevante**.
  - **Comparar JPEG × JPEG2000 × AVIF a bpp igual sob BPDA, com ResNet × ConvNeXt × ViT, é lacuna genuína** dentro deste corpus.

### 8.4 QP4 — Famílias de arquiteturas

- **Sem ataque**, transformers são em geral mais robustos à compressão e a corrupções: Paul 2022 e Bhojanapalli 2021 em imagem; Yi 2021 e Schiappa 2023 em vídeo.
- **Sob ataque com codec**, o ViT foi menos robusto que o ResNet50 em todos os trabalhos que leram o texto completo: Räber 2025a/b e Evans 2026.
- Bai 2021 mostra que boa parte das diferenças vem da receita de treino. Isso é coerente com o achado (3) da IC: a vantagem de arquitetura é condicional.
- **ConvNeXt** não apareceu em nenhum estudo de codec + ataque. **AST e CNN14** também não, em áudio. **Swin3D** também não, em vídeo.

### 8.5 QP5 — Descasamento treino×teste

O deslocamento de domínio por nível de compressão está documentado nas três mídias:

- **Imagem**: Janeiro 2023, Dodge 2016, Pistono 2020 e Das 2017 (vacinação).
- **Vídeo**: Otani 2022, Poyser 2021 e Yi 2021, em que treinar com uma corrupção generaliza mal.
- **Áudio**: Khare 2020, Andronic 2020, Sokol 2022 e Ferro Filho 2025.

O achado (4) da IC é **esperado** pela literatura.

**Não se encontrou estudo** que combine a matriz treino×teste de qualidade **com ataque adversarial** em nenhuma das mídias. É o cenário C da IC estendido ao TCC.

## 9. Exclusões limítrofes

### 9.1 Excluídos após avaliação, com motivo

| Trabalho | Motivo |
|---|---|
| WaveGuard (`hussain2021waveguard`, USENIX Sec 2021) | E6. As transformações são quantização, down/up-sampling, filtragem, Mel e LPC, sem codec padronizado. Texto completo lido. É citado como contexto (BPDA em áudio). |
| Yang et al. 2019 (`yang2019temporal`, ICLR) | E6. Usa quantização, suavização, down-sampling e autoencoder, sem MP3. Texto completo lido. É citado como contexto. |
| SECVID (USENIX Security 2024) | E6. Usa sensoriamento compressivo, não codec com perdas. |
| NetFlick (`chang2023netflick`, arXiv 2023) | E4. Ataca o codec aprendido e a qualidade de experiência, sem classificador a jusante. |
| VideoFlip (DAC 2023) | E4. Bit flips de hardware no codec, fora do modelo de ameaça de entrada. |
| Exploring adversarial robustness of JPEG AI (`kovalev2024jpegai`) | E4. Ataque ao próprio codec, sem classificação. |
| NIC-RobustBench (2025) | E4. Robustez do codec neural, não do classificador. |
| Backdoor Attacks under Lossy Compression (arXiv 2603.13864) | E7. Backdoor. |
| MBRS e outros trabalhos de marca-d'água robusta a JPEG | E3. |
| FaceShield (ICCV 2025); Compression-Resistant Adversarial Perturbation for Real-World Proactive Defense Against Deepfakes (TCSVT 2026); MetaCloak-JPEG (arXiv 2026) | Perturbação protetiva contra geração de deepfake, sem classificador. Tecnicamente são ataques resistentes à compressão; servem de referência de técnica (perturbação em DCT estável), mas a tarefa não é de classificação. |
| A Controlled, Internally Audited Negative Result: ... H.264 Compression Levels and a Frequency-Stream Deepfake Detector (arXiv 2026) | E5. Deepfake sem componente adversarial. |
| Do Input-Level Defenses Transfer to Observation-Level Attacks on VideoLLMs? (arXiv 2026) | A "compressão" é de tokens, não de codec. |
| Deep Learning on Lossily Compressed Pathology Images (Fischer et al., MICCAI-W 2022) | E8. Sem resumo recuperado. É potencialmente relevante para a QP5 e deve ser verificado manualmente. |
| Fooling/robustness em ASR sem codec (diversos em Q4b-OA) | Fora do escopo: sem codec e sem comparação de famílias. |

### 9.2 Elegíveis, mas não extraídos

Estes trabalhos tiveram título e resumo vistos e atendem aos critérios. Ficaram de fora por falta de tempo ou de metadados completos e devem ser completados na versão final do TCC:

- *(Compress and Restore)^N: A Robust Defense Against Adversarial Attacks on Image Classification* (Ferrari et al., ACM TOMM 2023). Aparece em Q3b-OA, Q3c-OA e Q5a-OA. A lista de autores não foi verificada.
- *Defending Against Adversarial Examples with Adaptive Quantization Table-Guided Image Compression* (2025). Aparece em Q3c-OA.
- *Improving the JPEG-resistance of Adversarial Attacks on Face Recognition by Interpolation Smoothing* (2024). Aparece em Q3d-AX.
- *Adversarial Perturbations Straight on JPEG Coefficients* (2024). Aparece em Q3b-OA.
- *Exposing Vulnerabilities of Deepfake Detection Systems with Robust Attacks* (ACM DTRAP 2022, doi 10.1145/3464307). É a extensão de `hussain2021adversarialdeepfakes`.

## 10. Lacuna

### 10.1 O que a evidência diz

1. **A hipótese do enunciado, como escrita, não se sustenta para áudio.** Há trabalho, inclusive adaptativo e recente:
   - `chen2022speakerguard`: 7 codecs, BPDA e EOT;
   - `prescott2026attackdependent`: MP3, Opus e codecs neurais com BPDA+EOT;
   - `roh2026codecattack`: EOT multi-bitrate;
   - `carlini2018audio`: ataque que sobrevive ao MP3.

   O texto do TCC **não deve afirmar** que "não há trabalho sobre ataques adversariais e codecs de áudio".
2. **Para vídeo, a hipótese se sustenta em grande parte.** Os precedentes (`zhao2022longliving`, `chang2023rovisq`, `hussain2021adversarialdeepfakes`) tratam o codec como **canal que o ataque deve sobreviver** e propõem ataques cientes do codec. Nenhum avalia o codec como **defesa sob BPDA/EOT**, a **ordem** ou **famílias de arquiteturas**.
3. **Para imagem, a hipótese não se aplica ao JPEG.** A área é madura, e `evans2026amplifier` já demonstrou a assimetria de ordem. Codecs modernos (AVIF), bpp igual e ConvNeXt continuam pouco cobertos.

### 10.2 Lacuna reformulada (sugestão de redação para o TCC)

> Embora a interação entre ataques adversariais e compressão com perdas tenha sido estudada em imagem — inclusive
> sob ataques adaptativos (Athalye et al., 2018; Räber et al., 2025) e quanto à ordem entre ataque e compressão
> (Evans et al., 2026) — e em áudio, sobretudo em reconhecimento de locutor e de fala (Chen et al., 2022;
> Prescott et al., 2026), não encontramos estudo que (i) aplique **o mesmo protocolo controlado** às três mídias,
> (ii) compare sistematicamente as ordens **ataque→codec e codec→ataque** e um cenário cruzado de qualidade
> treino×teste, (iii) avalie, no cenário em que o codec atua como defesa, o ataque adaptativo **PGD+BPDA** em
> **classificação de áudio (KWS)** e **reconhecimento de ações em vídeo** com codecs padronizados (MP3/Opus;
> H.264/HEVC), e (iv) compare famílias de arquiteturas (CNN × transformer × CNN moderna) a **taxa de bits igual**.

### 10.3 Trabalho mais próximo por mídia e como o TCC difere

| Mídia | Mais próximo | Como o TCC difere |
|---|---|---|
| Áudio | `chen2022speakerguard`; `prescott2026attackdependent` | Muda a tarefa: KWS no Speech Commands, em vez de locutor ou ASR com LibriSpeech. Acrescenta o cenário B e a matriz C (bitrate treino×teste). Compara CNN14 × AST × encoder do Whisper. Usa a grade de bitrate 64→8 kbps de MP3 e Opus, em vez de um ponto de operação. Mantém o mesmo protocolo das outras mídias. |
| Vídeo | `zhao2022longliving`; `chang2023rovisq` | Usa o codec como **defesa**, com PGD+BPDA no cenário A, em vez de ataque ciente do codec. Acrescenta B e C. Compara ResNet-50 por quadro × R(2+1)D × Swin3D-T. Usa H.264 e HEVC com níveis controlados. |
| Imagem | `evans2026amplifier`; `raber2025keepitreal`; `raber2025humanaligned` | Compara JPEG × JPEG2000 × AVIF a **bpp igual**. Inclui ConvNeXt-Tiny. Combina ordem A/B com BPDA e a matriz treino×teste. Para a ordem em JPEG, é replicação e extensão, não originalidade. |

## 11. Limitações da busca

1. **Google Scholar e IEEE Xplore não foram pesquisados** (CAPTCHA e HTTP 418). O OpenAlex e o S2 indexam a maior parte do conteúdo IEEE, mas o ranqueamento e a cobertura diferem. Pode haver trabalhos IEEE e de conferências regionais não recuperados.
2. **Corte top-40 por relevância**: 1.307 registros não foram triados. O efeito é maior em Q4a-OA (688), Q4b-OA (326), Q2a-OA (128) e Q4a-AX (121). As buscas de interseção, as mais importantes para a lacuna, retornaram em geral ≤40 registros e foram triadas por completo.
3. **Revisor único** (assistente de IA), sem dupla triagem nem medida de concordância (kappa). Recomenda-se que o autor do TCC revise as exclusões da §9.
4. **Texto completo lido em 12 trabalhos** (integral ou trechos extensos). Para os demais, a extração se baseia no resumo. Números citados só vêm de trabalhos com texto lido.
   - Em `chen2022speakerguard`, os números de tabela não foram transcritos por ambiguidade entre acurácia e taxa de sucesso; conferir no PDF.
5. **Snowballing forward não foi sistemático**: não houve consulta de "citado por" para Zhao 2022 nem para RoVISQ. Um trabalho de 2023–2026 sobre vídeo e codec como defesa pode ter escapado. Recomenda-se rodar no Scholar manualmente.
6. **Preprints recentes** (2026) ainda não revisados por pares: `prescott2026attackdependent`, `roh2026codecattack`, `evans2026amplifier`, `tanaka2026nacvuln`, `cakiroglu2026phantom`, `okocha2026african`.
7. **Busca só em inglês**: periódicos chineses (ex.: Journal of Software, Acta Electronica Sinica) e anais em português não foram cobertos.
8. **Deduplicação por prefixo de título** pode juntar ou separar versões (ex.: SPECOM × tese TUM de Andronic; ICIP × TCSVT de Jubran).
9. **Contagens do Exa são aproximadas**; a ferramenta não informa o total.
10. **Metadados incompletos** em `das2018rescue`, `shin2017jpegresistant` (venue) e `raber2025keepitreal` (nome do workshop). Estão marcados no `.bib`.

## 12. Reprodutibilidade

- Strings exatas: §4. As APIs e os filtros estão descritos na §3.1. As contagens N correspondem à data de 2026-12-09 e podem variar com a reindexação das bases.
- Os resultados brutos (JSON por busca), os scripts de busca e as listas de inclusão ficaram em diretório temporário da sessão e **não foram versionados no repositório**. Para reexecutar, use as strings da §4 nas mesmas APIs.
- Referências: `docs/tcc/revisao-estruturada.bib`. São 61 incluídos e 4 entradas de contexto ou exclusão, marcadas no campo `note`.
