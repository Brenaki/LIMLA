# ROADMAP - LIMLA

Roadmap detalhado do projeto LIMLA, alinhado ao documento [subproject.md](./subproject.md). O roadmap é organizado em quatro etapas científicas experimentais, cada uma orientada por uma questão científica central. Itens concluídos incluem a data do commit que os implementou. Itens pendentes não possuem data.

**Legenda:**
- `[x]` = Concluído
- `[ ]` = Pendente

---

## Etapa 1: Padronização Experimental e Controle Metodológico

> Estabelecer uma linha de base experimental controlada antes de variar a compressão. As decisões tomadas aqui se propagam para todas as etapas seguintes: uma mudança metodológica na Etapa 1 invalida comparações em todo o estudo.

**Questão científica:** A ordem de apresentação das imagens influencia a estabilidade e a generalização mesmo com uma seed fixa?

### Reprodutibilidade e controle de seed

- [x] Seed global fixo (seed = 42) — 2026-01-08
- [x] Execução idempotente de experimentos (pula configurações já executadas) — 2026-01-08
- [ ] Definir `data_order_id` como variável experimental explícita (independente da seed)
- [ ] Congelar política de augmentation em todos os experimentos (sem variação implícita)

### Rastreabilidade de experimentos

- [x] Exportação de resultados em CSV — 2026-01-08
- [x] Salvamento de checkpoints (best.pt, last.pt) — 2026-01-08
- [ ] Integrar Sacred para rastreabilidade de execuções (hiperparâmetros, métricas, artefatos)

### Controle de divisão dos dados

- [x] Split train/val/test configurável — 2025-12-14
- [ ] Congelar splits entre experimentos (divisão determinística por seed + data_order_id)

### Infraestrutura e documentação

- [x] Inicialização do projeto — 2025-09-04
- [x] Testes unitários para compressão JPEG — 2025-09-04
- [x] CI/CD (GitHub Actions) — 2025-09-04
- [x] CLI com clap (Rust) — 2025-12-17
- [x] Documento subproject.md no repositório — 2025-12-17
- [x] README do projeto — 2025-12-17
- [x] README do módulo CNN — 2025-12-17

---

## Etapa 2: Matriz de Compressão em Imagens

> O núcleo experimental do projeto. Trabalhar exclusivamente com imagens — sem áudio ou vídeo nesta etapa. Aplicar múltiplos níveis de qualidade JPEG e medir tanto a avaliação homogênea (treino Qx → teste Qx) quanto a avaliação heterogênea (treino Qx → teste Qy, deslocamento de domínio). O MobileNetV2 é o modelo primário; VGG16 e VGG19 verificam se os achados se generalizam entre arquiteturas. Esta não é apenas uma etapa de pipeline — é a execução sistemática do núcleo experimental em imagens.

**Questão científica:** Qual nível de compressão produz o melhor equilíbrio entre desempenho e estabilidade sob deslocamento de domínio?

### Pipeline de compressão de imagens

- [x] Compressão JPEG com QF configurável (1–100) — 2025-09-04
- [x] Suporte a imagens .jpg e .jpeg — 2026-01-08
- [x] Múltiplos níveis de qualidade por execução — 2025-12-14
- [x] Organização hierárquica por qualidade (q1, q5, q10…) — 2025-12-17
- [x] Processamento paralelo (rayon) — 2025-12-16
- [x] Barra de progresso — 2025-12-16
- [x] Estrutura genérica para datasets de imagens (pastas por classe) — 2025-11-16
- [ ] Compressão JPEG2000 com níveis de qualidade (extensão futura)

### Modelos de classificação

- [x] MobileNetV2 para classificação — 2025-12-16
- [x] VGG16 para classificação — 2025-12-17
- [x] VGG19 para classificação — 2026-01-08
- [x] Transfer learning com modelos pré-treinados — 2025-12-16
- [x] Early stopping configurável — 2025-12-17
- [x] CLI para treinamento (modelo, epochs, batch_size, etc.) — 2025-12-17
- [x] Treinamento com dados originais (sem compressão) para baseline — 2026-03-12
- [x] Integração Rust → CNN (comando `run` após compressão) — 2025-12-17
- [x] Script para teste de imagem individual — 2025-12-17
- [x] Mapeamento de classes (classes.json) — 2025-12-17

### Matriz de avaliação

- [x] Acurácia — 2025-12-16
- [x] Loss (treino e validação) — 2025-12-16
- [x] Análise estatística (ANOVA + Tukey HSD) — 2026-01-08
- [x] Scripts de visualização para relatório semestral — 2026-03-22
- [ ] Experimentos prioritários: níveis Original, Q5 e Q1
- [ ] Matriz de avaliação homogênea (treino Qx → teste Qx) — documentação formal e tabela
- [ ] Matriz de avaliação heterogênea (treino Qx → teste Qy) — deslocamento de domínio cruzado
- [ ] Precisão (Precision), Revocação (Recall), F1-score
- [ ] Documentar e integrar bases benchmark para classificação (ex.: ImageNet, CIFAR-10/100)

---

## Etapa 3: Robustez Adversarial sob Compressão

> Basear-se na matriz de compressão da Etapa 2 e introduzir ataques adversariais. Três cenários são avaliados: (A) ataque antes da compressão, (B) compressão antes do ataque, (C) modelo treinado na qualidade Qx atacado na qualidade Qy. Esta etapa requer que a Etapa 2 esteja concluída, pois os modelos de baseline e os níveis de qualidade já devem estar definidos.

**Questão científica:** A compressão age como um degradador adicional ou como um mitigador parcial das perturbações adversariais?

### Implementação de ataques adversariais

- [ ] Implementar FGSM (Fast Gradient Sign Method)
- [ ] Implementar PGD (Projected Gradient Descent)
- [ ] Pipeline para geração de exemplos adversariais com epsilon configurável

### Cenários de avaliação

- [ ] Cenário A: ataque antes da compressão (exemplo adversarial → JPEG → modelo)
- [ ] Cenário B: compressão antes do ataque (original → JPEG → perturbação adversarial → modelo)
- [ ] Cenário C: ataque cruzado por qualidade (modelo treinado em Qx, imagem atacada em Qy)

### Métricas de robustez

- [ ] Acurácia robusta sob FGSM e PGD
- [ ] Degradação de acurácia em relação ao baseline limpo (ΔAcc)
- [ ] Avaliação nos diferentes níveis de compressão (Q1, Q5, Q10, original)

---

## Etapa 4: Consolidação e Expansão Controlada

> Consolidar todos os resultados de imagens das Etapas 1 a 3. Somente após essa consolidação o projeto deve reavaliar se vídeo e áudio entram como extensões controladas. Modelos de detecção, vídeo e áudio são adiados para esta etapa — eles não são o foco atual.

**Questão científica:** Quais resultados obtidos em imagens se generalizam ou servem como hipóteses para outras mídias? Quais são os critérios adequados para expansão?

### Consolidação dos resultados em imagens

- [ ] Síntese transversal das etapas: estabilidade da seed (Etapa 1), matriz de compressão (Etapa 2), robustez adversarial (Etapa 3)
- [ ] Definir critérios de aceitação para expansão controlada a outros tipos de mídia
- [ ] Documentação das bases de dados utilizadas
- [ ] Guia de reprodução dos experimentos

### Expansão controlada — Vídeo (adiado)

- [ ] Levantamento de bases de vídeo para ML
- [ ] Compressão H.264 com QP configurável
- [ ] Compressão HEVC com QP configurável
- [ ] Modelo de detecção para vídeo
- [ ] Pipeline de treinamento e avaliação para vídeo

### Expansão controlada — Áudio (adiado)

- [ ] Levantamento de bases de áudio para ML
- [ ] Compressão MP3 com níveis de qualidade
- [ ] Compressão Opus com níveis de qualidade
- [ ] Arquitetura para processamento de áudio
- [ ] Pipeline de treinamento para áudio

### Expansão controlada — Detecção (adiado)

- [ ] Modelo de detecção para imagens (ex.: YOLO, Faster R-CNN)
- [ ] Pipeline de treinamento e avaliação para detecção
- [ ] Métricas específicas para detecção (mAP, IoU, etc.)

---

## Resumo por etapa

| Etapa | Descrição | Concluído | Pendente |
|-------|-----------|-----------|----------|
| Etapa 1 | Padronização Experimental | 12 | 4 |
| Etapa 2 | Experimentação Principal em Imagens | 17 | 5 |
| Etapa 3 | Robustez Adversarial | 0 | 9 |
| Etapa 4 | Consolidação e Expansão | 0 | 13 |
