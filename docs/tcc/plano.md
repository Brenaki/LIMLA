# Plano do TCC — extensão do LIMLA

Engenharia de Computação (UEPG). Decidido em 2026-12-09 numa sessão de perguntas e respostas (Q1–Q44).
A IC (PIBIC, ciclo `controlled-v1`) cobriu classificação de imagens com JPEG, três CNNs, duas bases e
ataques FGSM/PGD nos cenários A/B/C. O TCC faz o que a IC não fez: arquiteturas e codecs novos na
imagem e a mesma metodologia para áudio e vídeo, sempre com ataques adversariais.

Revisão da literatura que fundamenta este plano: [`revisao-estruturada.md`](revisao-estruturada.md).

## Contribuição (Q44)

Uma avaliação sistemática e comparável entre mídias da interação entre codec com perdas e ataque
adversarial. Ela isola três fatores: a ordem (A: ataque→codec; B: codec→ataque), o atacante adaptativo
(PGD+BPDA) e o desalinhamento de qualidade entre treino e teste. Tudo roda sob um protocolo controlado
e reprodutível. Na imagem, a área do JPEG já está madura. Ali o TCC replica e generaliza os resultados,
e acrescenta JPEG2000 e AVIF comparados na mesma taxa de bits. Não se afirma que "não há trabalho" em
áudio e vídeo; a lacuna precisa é a descrita na revisão.

## Escopo e prazos

| Item | Decisão |
|---|---|
| Tarefa | Só classificação nas três mídias. Detecção fica fora e só entra na discussão (Q3). |
| Prioridade | Imagem → áudio → vídeo. O vídeo pode ser cortado (Q2). |
| Versão preliminar (qualificação) | mai/jun 2027: imagem completa, áudio com piloto, capítulos de introdução, fundamentação, metodologia e resultados de imagem (Q13). |
| Defesa | out/nov 2027. |
| Corte do vídeo | Se não houver piloto rodando até ago/2027, o vídeo vira trabalho futuro (Q13). |
| Formato do texto | Em aberto: monografia ou artigo, a decidir com o orientador. O regulamento de EC (Res. CEPE 2019.20) aceita os dois. LaTeX a partir de `relatorio-final/main.tex` ou do modelo abnTeX2/UEPG (Q22, Q32). |

## Imagem

- **Arquiteturas**: ResNet-50, ConvNeXt-Tiny e ViT-B/16, mais MobileNetV2 e VGG16. Todas pré-treinadas
  no ImageNet, com backbone congelado e cabeça nova, como na IC (Q4). O VGG19 foi aposentado por ser
  redundante. Os resultados JPEG da IC são reaproveitados (Q5).
- **Codecs**: JPEG (referência), JPEG2000 e AVIF. WebP foi descartado (Q6).
- **Níveis**: original, mais os bpp do JPEG Q50, Q10, Q5 e Q1 (Q8). JPEG2000 e AVIF são casados
  **imagem a imagem** com o bpp que o JPEG gerou, com tolerância de ±5% (Q7, Q25).
- **Bases**: Animals-10 e Imagenette. A inclusão de uma 3ª base será reavaliada em mar/2027 (Q9, Q14).
- **Avaliação**: matriz treino×teste completa entre todos os codecs e níveis (Q15). São 5 ordens de
  dados (Q11).
- **Controle (Q41)**: ResNet-50 no Imagenette com features em cache e sem augmentation, comparado ao
  protocolo da IC em todas as condições JPEG com 5 ordens. Ele valida o atalho usado em áudio e vídeo.
- **Volume estimado**: cerca de 570 treinos. Cada treino na IC levou de 5,6 a 7,7 min de mediana no
  Imagenette. São de 60 a 120 h de GPU, sem contar os ataques.

## Áudio

- **Base**: Speech Commands v2 (35 palavras, CC BY 4.0), com a divisão oficial que separa locutores.
  ESC-50 é opcional (Q16, Q28).
- **Arquiteturas**: PANNs CNN14, AST e o encoder do Whisper-base, todos congelados (Q17). Os embeddings
  de posição do AST e do Whisper são cortados para 1 s. Se o piloto mostrar uma perda grande em relação
  à CNN14, o Whisper é trocado por HuBERT-base (Q37).
- **Codecs**: MP3 (libmp3lame) e Opus (libopus) a 64, 32, 16 e 8 kbps, mais o original em WAV (Q18).
- **Ataque**: na forma de onda, com o espectrograma calculado dentro do modelo. O ε é definido pela SNR
  da perturbação, com níveis de 40 dB e 30 dB (Q19).
- **Treino**: com features em cache (linear probe), desde que o controle da Q41 confirme o atalho (Q39).

## Vídeo (cortável)

- **Base**: UCF101, com a split 1 oficial e a validação tirada do treino por grupo (Q20, Q28).
- **Arquiteturas**: ResNet-50 por quadro com média temporal, R(2+1)D-18 e Swin3D-T. Todas são do
  torchvision, pré-treinadas no Kinetics-400 e congeladas (Q20).
- **Codecs**: H.264 (libx264) com QP 23, 29, 35 e 41, e HEVC (libx265) com o mesmo bitrate médio, em 2
  passadas. Ambos inter-quadro (Q21). Os QPs 29/35/41 vêm de Baris 2025. Zhao 2022 é a linha de base
  direta: a grade precisa cobrir os parâmetros de codificação que ele usou, e se não cobrir, o ponto
  dele entra como nível extra só no teste (Q43).
- **Armazenamento**: o vídeo inteiro é codificado; depois uma janela fixa de 16 quadros por clipe é
  extraída e guardada sem perdas, com os mesmos índices em todas as condições. São cerca de 20 GB por
  condição (Q38).
- **Ataques**: num subconjunto fixo e estratificado de cerca de 1.010 clipes, com ε de 4/255 e 8/255 em
  pixel aplicados a todos os quadros. A acurácia limpa é medida no teste completo (Q30).
- **Treino**: com features em cache (Q39).

## Ataques e estatística

- FGSM como validação técnica. PGD oficial com ε de 4/255 e 8/255, ou o equivalente em SNR no áudio,
  nos cenários A, B e C (Q10).
- **PGD+BPDA** (o codec vira identidade no gradiente) no cenário A, **obrigatório nas três mídias**
  (Q34, Q42).
- ANOVA fatorial (arquitetura × codec × nível) com η² parcial. Os pós-testes continuam como na IC:
  Tukey ou Games-Howell, escolhido pelo teste de Levene. A ordem dos dados entra como réplica (Q29).
- Ponto a discutir: Raber 2025 encontra que qualidade **menor** defende melhor, o contrário do Q10 > Q5
  > Q1 da IC. O BPDA deve mostrar qual dos dois resultados se sustenta.

## Infraestrutura

- O pipeline Rust orquestra toda a compressão. Na imagem, usa bibliotecas para JPEG2000 e AVIF (com as
  ferramentas de linha de comando como alternativa). Em áudio e vídeo, chama o `ffmpeg` (Q26).
- O manifesto `controlled-v2` registra `media`, `codec` e o parâmetro de nível de cada condição. O
  Python continua lendo manifestos v1, então os resultados da IC seguem válidos (Q27).
- Cada matriz roda inteira numa GPU só. A RX 7600 de 8 GB (ROCm) cuida de imagem e áudio. O vídeo vai
  para a RTX 5080 da universidade se não couber em 8 GB. A placa e o backend ficam registrados no
  Sacred (Q36).
- Antes de cada matriz há um piloto obrigatório: 1 arquitetura × 2 condições × 1 ordem. Ele mede tempo,
  VRAM e acurácia limpa, e com isso se decide o número de ordens em áudio e vídeo (3 ou 5), a GPU e as
  trocas previstas (Q11, Q40).
- O fluxo de trabalho é uma issue por entrega, com branch `feat/issue-N-...` e PR para `main` com a CI
  verde. As decisões vão para o ai-memory (projeto `brenaki-limla`); o OpenSpec não é mais usado (Q12,
  Q31).

## Texto

- Corrigir a descrição do `split_seed`. A divisão vem do Rust, com semente derivada de `run_id` e do
  índice da classe, e não de 42. O código não muda (Q24).
- Citar Ferreira & Couto 2025 e Ferreira et al. 2025 só como motivação, porque há tabelas idênticas
  entre os dois artigos. Avisar o orientador (Q33).
- Não usar Obaid & Kadhim 2025 como referência de codec de áudio: o artigo diz "lossless", mas o
  método tem perdas. Também não citar Pavlitska 2023 como se tratasse de compressão de entrada: o tema
  dele é compressão de modelo.
- A revisão estruturada entra como seção de trabalhos relacionados da versão preliminar (Q35).

## Cronograma

| Período | Entrega |
|---|---|
| dez/26 – jan/27 | Revisão (feita); manifesto v2; JPEG2000/AVIF no Rust com casamento de bpp; JPEG Q50; 3 arquiteturas novas; BPDA; ANOVA fatorial; GPU na proveniência |
| fev – abr/27 | Matrizes de imagem nas 2 bases, ataques e o controle da Q41; reavaliar a 3ª base em março |
| abr – jun/27 | Pipeline e piloto de áudio; escrita; **versão preliminar** |
| jun – ago/27 | Matriz de áudio e ataques; pipeline e piloto de vídeo até ago (data de corte) |
| set – nov/27 | Matriz de vídeo (se não for cortado); análise; prévia, versão final e **defesa** |

## Em aberto

- O formato do TCC, monografia ou artigo, a decidir com o orientador.
- O cronograma do DEINFO para 2027. Em 2026, a versão preliminar foi entregue em 19/06 e as defesas
  foram de 19/10 a 06/11.
- A inclusão de uma 3ª base de imagem, a reavaliar em mar/2027.
