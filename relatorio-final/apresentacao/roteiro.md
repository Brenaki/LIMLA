# Roteiro — Apresentação oral XXXV EAIC 2026 (LIMLA)

Arquivo dos slides: `Apresentacao_EAIC_2026_LIMLA.pptx` (12 slides).
Meta: **~7:50** de fala (o limite do evento é 10 min). Ritmo de referência: ~135 palavras/min.
Todos os números vêm de `relatorio-final/main.tex`.

| Slide | Tema | Palavras | Tempo-alvo | Acumulado |
|---|---|---|---|---|
| 1 | Capa EAIC | — | 0:00 (só avançar) | 0:00 |
| 2 | Identificação | 49 | 0:22 | 0:22 |
| 3 | Introdução | 135 | 1:00 | 1:22 |
| 4 | Objetivos | 61 | 0:27 | 1:49 |
| 5 | Material e Métodos | 140 | 1:02 | 2:51 |
| 6 | Material e Métodos: pipeline | 161 | 1:12 | 4:03 |
| 7 | Resultados: qualidade da imagem | 159 | 1:11 | 5:14 |
| 8 | Resultados: ataques adversariais | 123 | 0:55 | 6:09 |
| 9 | Resultados: arquiteturas e bases | 101 | 0:45 | 6:54 |
| 10 | Conclusões + ODS 9 | 104 | 0:46 | 7:40 |
| 11 | Agradecimentos | 30 | 0:13 | 7:53 |
| 12 | Referências | — | perguntas | 7:53 |

Total: ~1.060 palavras, cerca de 7:50 a 135 palavras/min. Se o ensaio passar de 8:30, corte primeiro
o trecho "Se houver tempo" do slide 9 (ele já está fora da contagem) e depois a última frase do slide 7.

---|---|---|---|
| 1 | Capa EAIC | 0:00 (só avançar) | 0:00 |
| 2 | Identificação | 0:20 | 0:20 |
| 3 | Introdução | 0:55 | 1:15 |
| 4 | Objetivos | 0:25 | 1:40 |
| 5 | Material e Métodos | 1:05 | 2:45 |
| 6 | Material e Métodos: pipeline | 1:10 | 3:55 |
| 7 | Resultados: qualidade da imagem | 1:10 | 5:05 |
| 8 | Resultados: ataques adversariais | 1:00 | 6:05 |
| 9 | Resultados: arquiteturas e bases | 0:45 | 6:50 |
| 10 | Conclusões + ODS 9 | 0:40 | 7:30 |
| 11 | Agradecimentos | 0:15 | 7:45 |
| 12 | Referências | 0:05 | 7:50 |

---

## Antes de começar: 6 cuidados de vocabulário

1. **Q10, Q5 e Q1 não são "10%, 5% e 1% da qualidade original".** São **fatores de qualidade do
   JPEG**, uma escala de 1 a 100; quanto menor o número, mais forte a compressão. Fale "fator de
   qualidade 10, 5 e 1".
2. **"Original" não é o arquivo bruto.** É a mesma imagem, com o mesmo redimensionamento das outras,
   salva em PNG (sem perdas). Ela é a linha de base de controle.
3. **As "5 variações de apresentação" são 5 ordens das imagens no treino.** Todo o resto (divisão,
   pesos iniciais, aumento de dados) ficou fixo.
4. **Sobre Q5, não diga "sem perda significativa".** Não fizemos esse teste. Diga "estável" ou
   "melhor compromisso", e cite os números.
5. **Quando p > 0,05, diga "não detectamos diferença significativa".** Não diga "as arquiteturas
   ficaram iguais". Esse foi o ajuste pedido no resumo.
6. **Saúde, áudio e vídeo são motivação.** Não foram testados; o estudo é com imagens.

---

## Slide 1 — Capa
*(Só avance o slide.)*

## Slide 2 — Identificação · 0:20
> Boa tarde! Meu nome é Victor Cerqueira, sou estudante de Engenharia de Computação na UEPG e
> bolsista PIBIC da Fundação Araucária. Vou apresentar a pesquisa "Analisar o impacto da compressão
> com perdas em mídias nos algoritmos de machine learning", orientada pelo professor Jonathan de
> Matos, do Departamento de Informática.

## Slide 3 — Introdução · 0:55
> Hoje, quando se fala em aprendizado de máquina, quem chama atenção são os grandes modelos de
> linguagem. Mas os modelos que reconhecem padrões, inclusive padrões que nós não percebemos, também
> estão sendo usados para apoiar decisões em saúde, no audiovisual e no transporte.
>
> Esses sistemas lidam com um volume enorme de imagens. Para guardá-las e transmiti-las, usamos
> **compressão com perdas**, como o JPEG: o arquivo ocupa menos espaço, mas parte da informação é
> removida para sempre. *(aponte para o esquilo PNG e depois para o JPEG)* A pergunta é: o modelo
> ainda reconhece a imagem?
>
> E existe uma segunda questão. *(aponte para a linha de baixo)* Mesmo uma alteração mínima nos
> pixels, quase invisível para nós, pode levar o modelo ao erro. Isso se chama **ataque
> adversarial**. A literatura mostra que a compressão prejudica classificadores e que ela também
> pode funcionar como defesa contra esses ataques, dependendo de como é usada.

*Fontes do slide: Ferreira; Couto (2025); Urbaniak (2024); Jacobellis et al. (2024); Yin et al. (2020).*

## Slide 4 — Objetivos · 0:25
> Nosso objetivo foi medir como a compressão JPEG afeta a acurácia e a robustez de redes
> convolucionais. Fizemos quatro perguntas: quanto a qualidade da imagem muda a acurácia; o que
> acontece quando o modelo é treinado numa qualidade e testado em outra; se a compressão protege ou
> não contra ataques; e se esses efeitos se repetem numa segunda base de imagens.

## Slide 5 — Material e Métodos · 1:05
> Escolhemos trabalhar com imagens porque o efeito é mais visual. *(aponte para o esquilo)* Cada imagem
> foi gerada em quatro versões: a **Original**, salva em PNG sem perdas, e três versões JPEG com
> fatores de qualidade **10, 5 e 1**. Esses números vêm da escala de 1 a 100 do JPEG; quanto menor,
> mais compressão. Já no Q5 aparecem os blocos, e no Q1 sobra pouca coisa.
>
> *(aponte para a equação)* Usamos três redes pré-treinadas no ImageNet, a VGG16, a VGG19 e a
> MobileNetV2, e ajustamos cada uma em duas bases de dez classes: a **Animals-10**, com 26 mil
> imagens, e a **Imagenette**, com 13 mil. Fixamos a divisão dos dados, a inicialização e o aumento
> de dados, e variamos só a **ordem em que as imagens são apresentadas no treino**, cinco vezes.
> Então são 4 qualidades, vezes 3 modelos, vezes 2 bases, vezes 5 ordens: **120 treinamentos**.

## Slide 6 — Material e Métodos: pipeline · 1:10
> Para isso montamos um pipeline completo. *(siga as setas)* Primeiro selecionamos bases com dez ou
> mais classes. Depois, um programa em Rust gera as quatro qualidades e um manifesto que garante a
> **mesma divisão de treino, validação e teste** em todas elas. Em seguida treinamos os três modelos
> nas cinco ordens. Cada modelo é testado nas quatro qualidades, o que forma uma matriz de 4 por 4 de
> treino por teste. Por último, atacamos os modelos com o **Adversarial Robustness Toolbox (ART)**,
> usando os ataques FGSM e PGD. Tudo foi registrado com o **Sacred**, para que qualquer experimento
> possa ser reproduzido.
>
> *(aponte para os três cenários)* Nos ataques, testamos três ordens de operação. No **cenário A**,
> a imagem é atacada e depois comprimida. No **B**, ela é comprimida primeiro e o ataque é calculado
> sobre a imagem já comprimida. No **C, o cruzado**, o ataque é criado numa qualidade, por exemplo
> Q5, e avaliado em outra, como Q10. Assim medimos se o ataque continua funcionando quando a
> qualidade muda.

## Slide 7 — Resultados: qualidade da imagem · 1:10
> *(gráfico da esquerda)* Quando treino e teste usam a mesma qualidade, a acurácia cai conforme a
> compressão aumenta. Na Animals-10 ela vai de **95,8% no Original a 68,8% no Q1**. Na Imagenette,
> de 97,9% a 87,3%. A tendência é a mesma nas duas bases, mas o tamanho da queda muda.
>
> *(gráfico da direita)* O mais interessante aparece quando treino e teste são diferentes. A linha
> cinza é o modelo treinado no Original: testado em Q1, ele despenca para **34,9%**. Treinar
> direto em Q1 dá 68,8%, então boa parte do prejuízo vem do **desalinhamento** entre treino e teste,
> e não só da perda de detalhe.
>
> A linha vermelha é o modelo treinado em **Q5**. Ela fica estável, entre **79,6% e 83,9%**, de
> Original até Q5, e só cai em Q1. Na Imagenette isso se repete, entre 94% e 95,7%. Por isso o Q5 foi
> o **melhor compromisso** que encontramos entre compressão e acurácia. Não é um limite universal,
> mas abre espaço para estudar melhor esse nível.

## Slide 8 — Resultados: ataques adversariais · 1:00
> Nos ataques, os modelos perdem acurácia, como a literatura prevê. Mas o que mais pesou foi **a
> ordem das operações**. *(gráfico da esquerda)* Com o PGD, quando o JPEG vem **depois** do ataque,
> no cenário A, a acurácia fica em **55%** na Animals-10 e **65%** na Imagenette, porque a compressão
> apaga parte da perturbação. Quando comprimimos **antes**, no cenário B, ela cai para cerca de
> **15%**: o ataque já é calculado sobre a imagem comprimida, então comprimir antes **não protege**.
> O cenário cruzado fica no meio.
>
> *(gráfico da direita)* E comprimir mais não significa proteger mais. No cenário A, o **Q10** foi a
> melhor defesa, com 72% e 83%. O Q1 caiu para 37% e 43%, porque a compressão extrema também apaga
> o que o modelo precisa para classificar.

## Slide 9 — Resultados: arquiteturas e bases · 0:45
> As arquiteturas também se comportaram de formas diferentes. *(gráfico)* Sob o ataque FGSM em
> imagens Original, as VGG mantiveram entre 52% e 73%, enquanto a MobileNetV2 ficou em 17% e 39%.
> Elas têm acurácia limpa parecida, mas robustez muito diferente. *(cards)* No ataque cruzado, a
> MobileNetV2 praticamente colapsou, com 5,8% e 3,8%. No Q1 houve uma inversão, com a MobileNetV2
> melhor que as VGG, mas **só na Animals-10**; na Imagenette isso não se repetiu. E a variação entre
> as cinco ordens foi de cerca de **1 ponto percentual**, muito menor que esses efeitos. Ou seja, o
> que vimos não é ruído do treino.

*Se houver tempo:* quando o JPEG vem depois do ataque (cenário A), **não detectamos diferença
significativa entre as arquiteturas** (p = 0,061 na Animals-10 e p = 0,203 na Imagenette). Isso não
quer dizer que elas sejam iguais.

## Slide 10 — Conclusões + ODS 9 · 0:40
> A pesquisa atingiu seu objetivo. Modelos treinados com imagens comprimidas ainda alcançam acurácia
> relevante, e o **Q5** apareceu como o melhor compromisso, o que abre a pergunta sobre o que ainda
> está preservado na imagem nesse nível. Nos ataques, **a ordem domina**: comprimir depois do ataque
> mitiga, comprimir antes não protege. E a **direção** dos efeitos se repetiu nas duas bases, mas a
> **magnitude** depende da base: a Imagenette, com classes mais fáceis de separar, perdeu menos em
> tudo. A lição é avaliar os modelos cruzando qualidades, não só com dados limpos. O trabalho se
> conecta ao ODS 9, de indústria, inovação e infraestrutura.

## Slide 11 — Agradecimentos · 0:15
> Agradeço à Fundação Araucária pelo apoio, ao professor Jonathan de Matos pela orientação, ao
> professor Dierone César Foltran Júnior por ter me despertado para esta pesquisa e à UEPG.
> Obrigado!

## Slide 12 — Referências · 0:05
> *(Deixe na tela durante as perguntas.)*

---

## Se perguntarem (respostas curtas)

- **O que é FGSM?** Um ataque de um único passo, que soma ε vezes o sinal do gradiente da perda à
  imagem. Usamos ε = 1, 2, 4 e 8/255, como validação técnica.
- **O que é PGD?** A versão iterativa e mais forte do FGSM. As conclusões oficiais de robustez vêm
  dele, com ε = 4/255 e 8/255.
- **Por que ε = 4/255?** Dobrar para 8/255 quase não mudou o resultado (33,3% → 32,7% na
  Animals-10). O ataque já estava saturado.
- **Por que o Q10 defende melhor que o Q1?** O Q10 desfaz a perturbação e mantém o conteúdo da
  imagem. O Q1 também desfaz a perturbação, mas destrói o que o modelo precisa para classificar.
- **Por que a Imagenette perde menos?** Suas classes são mais fáceis de separar, então sobram
  características suficientes mesmo depois da compressão.
- **Por que variar só a ordem dos dados?** Para que a diferença entre as cinco execuções meça só a
  sensibilidade à ordem (cerca de 1 p.p.), e não misture inicialização e aumento de dados.
- **Testaram áudio ou vídeo?** Não. Primeiro fechamos um protocolo reproduzível com imagens e
  validamos numa segunda base. Áudio, vídeo e detecção ficam como próximos passos.
- **Estatística?** ANOVA (α = 0,05), com Tukey HSD ou Games-Howell, conforme a homogeneidade das
  variâncias.
