# PDR - Plano de Ação para o Próximo Período

## Contexto

Este plano operacional deriva das atividades para o próximo período descritas no relatório semestral do projeto LIMLA. O objetivo imediato é tornar o treinamento dos modelos mais controlado e reproduzível antes da consolidação dos resultados e da execução final dos testes adversariais.

O ciclo experimental anterior continua válido como resultado parcial: ele avaliou MobileNetV2, VGG16 e VGG19 nas qualidades Original, Q10, Q5 e Q1 com múltiplas seeds. O próximo ciclo responde a uma pergunta mais específica: qual é o impacto da ordem de apresentação das imagens quando a seed do modelo permanece fixa?

## Decisões Metodológicas

- Usar `seed = 42` como seed fixa do modelo.
- Manter o split de treino, validação e teste fixo durante comparações controladas.
- Representar o split explicitamente como `split_id`.
- Representar a ordem de apresentação das imagens explicitamente como `data_order_id`.
- Manter `split_id` e `data_order_id` independentes.
- Congelar e documentar a política de augmentation.
- Usar Animals-10 como base de dados do ciclo controlado atual.
- Avaliar as qualidades Original, Q10, Q5 e Q1.
- Registrar hiperparâmetros, métricas e artefatos com Sacred.

Alterar `data_order_id` deve modificar somente a sequência de apresentação das imagens. A variação não deve alterar implicitamente o split do dataset nem introduzir mudanças não documentadas nas augmentations.

## Plano De Ação Priorizado

1. Formalizar o protocolo experimental com split fixo, `seed = 42` e `data_order_id`.
2. Garantir que variar `data_order_id` não introduza variações metodológicas não documentadas.
3. Integrar `manifest.vls` ao Sacred.
4. Executar um piloto com MobileNetV2 em Original, Q10, Q5 e Q1.
5. Escalar para VGG16 e VGG19 após validar o piloto.
6. Implementar FGSM como primeiro ataque adversarial.
7. Adicionar PGD e os cenários cruzados após validar o pipeline de robustez.

Os ataques podem ser prototipados com modelos antigos, mas os resultados finais devem usar modelos treinados com o novo protocolo controlado.

## Critérios De Validação Do Piloto

O piloto MobileNetV2 estará validado quando:

- o mesmo `split_id` for reutilizado em todas as qualidades;
- `seed = 42` permanecer fixa em todas as execuções;
- cada `data_order_id` estiver registrado e reproduzível;
- a política de augmentation estiver documentada e congelada;
- o Sacred registrar configuração, métricas e artefatos de cada execução;
- as avaliações homogêneas e heterogêneas forem geradas para Original, Q10, Q5 e Q1;
- Precision, Recall e F1-score forem registrados junto com Accuracy e Loss.

## Sequência Adversarial

1. Implementar FGSM com epsilon configurável.
2. Validar o pipeline FGSM usando modelos já treinados como protótipo.
3. Reexecutar FGSM com modelos produzidos pelo protocolo controlado.
4. Implementar PGD após validar FGSM.
5. Avaliar ataque antes da compressão, compressão antes do ataque e ataque cruzado por qualidade.
6. Registrar Robust Accuracy, TASR e degradação de acurácia em relação ao baseline limpo.

## Fora Do Escopo Imediato

- JPEG2000.
- Vídeo e codecs H.264/HEVC.
- Áudio e codecs MP3/Opus.
- Modelos de detecção.
- Novas bases benchmark antes da consolidação do ciclo Animals-10.

Essas extensões permanecem no roadmap, mas não devem competir com a execução do protocolo controlado atual.
