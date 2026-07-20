# Critérios de expansão

> Versão em português. O documento canônico está em
> [`docs/expansion-criteria.md`](../../expansion-criteria.md).

Este documento define **quando e como** o LIMLA pode crescer além do escopo
atual, em duas direções: (1) benchmarks adicionais de classificação de imagem
(mesma mídia) e (2) outras mídias (vídeo, áudio, detecção). Ambas seguem a mesma
filosofia dos gates do `controlled-v1`
([`controlled-v1-protocol.md`](controlled-v1-protocol.md) §8): nada é adicionado
até poder ser executado em condições controladas, reproduzíveis e totalmente
rastreáveis.

A expansão é diferida por padrão. Ela compete por compute com o ciclo de imagem
central, então um item só entra quando passa por todos os critérios abaixo —
coerente com [`PDR.md`](../../../PDR.md) "Fora do Escopo Imediato".

---

## Parte 1 — Benchmarks adicionais de classificação de imagem (mesma mídia)

**Gate:** avaliar benchmarks adicionais *somente após* consolidar o ciclo
controlado Animals-10. Esse ciclo está **concluído** (60 treinos controlados +
matriz adversarial + estatística), então este gate está satisfeito e a avaliação
abaixo está destravada. O candidato recomendado (Imagenette) foi então
**executado fim-a-fim** sob `controlled-v1` — ver §1.3.

### 1.1 Critérios de aceitação para um segundo benchmark

Um candidato só é aceito se atender **todos**:

1. **Compatível com class-folder.** Uma pasta por classe, para o pipeline Rust e
   o manifest tipado existentes ingerirem sem mudança de código.
2. **Resolução relevante para JPEG.** Imagens grandes o bastante para o fator de
   qualidade JPEG degradá-las de forma significativa. Datasets sub-64×64 (ex.:
   CIFAR) tornam o JPEG agressivo degenerado e são excluídos por razão
   científica.
3. **Suficiente estatisticamente.** Classes e imagens por classe bastantes para
   manter o desenho ANOVA/pós-teste com poder (Animals-10 = 10 classes, ~26k
   imagens é a referência).
4. **Licença e proveniência documentadas.** Licença compatível com uso em
   pesquisa e registrada em [`datasets.md`](datasets.md); direitos por imagem
   verificados quando coletadas da web.
5. **Hipótese distinta.** Adiciona algo que o Animals-10 não responde (mais
   classes, categorias de granularidade fina, um domínio visual diferente) — não
   uma quase-duplicata.
6. **Encaixa no `controlled-v1`.** Reproduzível sob o mesmo protocolo: manifest
   tipado, paridade `original`+JPEG, quatro seeds independentes, `split_id` e
   `data_order_id` explícitos.

### 1.2 Shortlist de candidatos

Avaliados contra os critérios acima (licenças são indicativas — **confirmar na
fonte antes de usar**):

| Candidato | Classes | Resolução típica | Relevante p/ JPEG | Class-folder | Licença (verificar) | Veredito |
|---|---:|---|---|---|---|---|
| **Imagenette** | 10 | full-res (subconjunto ImageNet) | ✅ | ✅ | Apache-2.0 | **Recomendado** — escala de 10 classes espelha Animals-10, drop-in limpo |
| **Imagewoof** | 10 | full-res | ✅ | ✅ | Apache-2.0 | Forte — granularidade fina (raças de cão), variante mais difícil |
| **Food-101** | 101 | full-res | ✅ | ✅ | Uso em pesquisa | Bom scale-up — testa o regime de muitas classes |
| **Oxford-IIIT Pet** | 37 | full-res | ✅ | ⚠️ (reagrupar) | CC BY-SA 4.0 | Viável — nº médio de classes, granularidade fina |
| **Caltech-256** | 257 | variável | ✅ | ✅ | Uso em pesquisa | Viável, mas tamanhos heterogêneos complicam paridade |
| **Tiny-ImageNet** | 200 | 64×64 | ⚠️ marginal | ✅ | Uso em pesquisa | Fraco — resolução no limite para o estudo JPEG |
| **CIFAR-10 / 100** | 10 / 100 | 32×32 | ❌ | ✅ | Livre (pesquisa) | **Excluído** — pequeno demais; JPEG QF degenerado |

### 1.3 Recomendação

Adotar **Imagenette** como segundo benchmark natural: a escala de 10 classes
permite comparação metodológica direta com o Animals-10, a resolução cheia
mantém o estudo JPEG significativo, a licença é permissiva e já é estruturado em
class-folder. **Food-101** é o scale-up recomendado quando o regime de muitas
classes entrar em escopo. O Imagenette foi então baixado e seu dataset card +
pipeline de reprodução preparados em
[`imagenette-benchmark.md`](imagenette-benchmark.md)
([`scripts/run_imagenette_pipeline.sh`](../../../scripts/run_imagenette_pipeline.sh));
o pipeline é dataset-agnóstico (mesmos passos do
[`reproduction-guide.md`](reproduction-guide.md)). A matriz de treino/adversarial
foi então **executada fim-a-fim** (60 treinos + FGSM/PGD cenários A/B/C +
estatística); os achados entre bases estão em
[`cross-dataset-comparison.md`](cross-dataset-comparison.md). **Food-101** segue
como o scale-up diferido para o regime de muitas classes.

---

## Parte 2 — Outras mídias (vídeo / áudio / detecção)

Vídeo, áudio e detecção estão diferidos. Uma mídia só entra quando passa por
**todos os cinco** gates abaixo — o mesmo rigor do ciclo de imagem, adaptado por
mídia.

### 2.1 Gates de aceitação

1. **Metodológico.** Existe um análogo do protocolo controlado para a mídia:
   seeds fixas (split / init do modelo / augmentation / ordem dos dados),
   `split_id` e id de ordem explícitos, política de pré-processamento/augmentation
   congelada, manifest tipado e um gate de paridade entre o baseline não
   comprimido e as variantes comprimidas.
2. **Dados.** Um benchmark documentado com licença compatível com pesquisa e um
   inventário de entrada com hash (como em [`datasets.md`](datasets.md)).
3. **Tooling.** Um pipeline de compressão com parâmetro de qualidade/quantização
   configurável, coberto por testes e uma checagem de paridade — H.264/HEVC (QP)
   para vídeo, MP3/Opus (bitrate/qualidade) para áudio. Detecção precisa ainda de
   um modelo de detecção e métricas de detecção (mAP, IoU).
4. **Pesquisa.** Uma hipótese concreta herdada dos achados de imagem que valha a
   pena testar na nova mídia (ex.: o "quem comprime por último vence" do cenário
   A se sustenta sob codecs temporais?).
5. **Orçamento.** Compute e tempo explicitamente aprovados, para a extensão não
   sufocar o ciclo de imagem central.

### 2.2 Status

As três mídias permanecem diferidas (ver [`PDR.md`](../../../PDR.md)). Este
documento só define a barreira de entrada; nenhuma mídia é agendada até seus
cinco gates ficarem verdes.

| Mídia | Codecs | Gates bloqueadores | Status |
|---|---|---|---|
| Vídeo | H.264, HEVC (QP) | tooling, dados, metodológico | Diferido |
| Áudio | MP3, Opus | tooling, dados, metodológico | Diferido |
| Detecção | (reusa codecs de imagem) | tooling (modelo + mAP/IoU), pesquisa | Diferido |
