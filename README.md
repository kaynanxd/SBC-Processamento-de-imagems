# Segmentação de Verduras Verdes em Refeições

Trabalho final da disciplina de **Processamento Digital de Imagens** (Prof. Matheus Araújo). Tema: **Gastronomia**.

## Problema

Dada a foto de uma refeição, segmentar os pixels de **verduras verdes** e estimar a **proporção da imagem** que elas ocupam. A proporção é calculada sobre a área total da foto, e não sobre a área do prato, que não é segmentada.

Comparamos três abordagens:

| Nome nos resultados | Abordagem | Entrada |
|---|---|---|
| `hsv_classico` | Limiarização de cor (baseline clássico) | HSV |
| `rgb` | U-Net com encoder ResNet34 | RGB |
| `hsv` | U-Net com encoder ResNet34 | HSV |

## Dataset

[**FoodSeg103** (Hugging Face)](https://huggingface.co/datasets/json9473/FoodSeg103): 7.118 imagens com máscaras por classe. O download é feito pelo próprio projeto.

Foram consideradas verduras verdes 13 classes: `76` spring onion, `77` rape, `79` okra, `80` lettuce, `82` cucumber, `85` asparagus, `87` broccoli, `88` celery stick, `89` cilantro mint, `90` snow peas, `95` green beans, `96` French beans e `102` salad.

| Split usado | Imagens | Origem | Uso |
|---|---|---|---|
| `train` | 4.336 | `train` oficial | Treino |
| `val` | 592 | `train` oficial | Escolha do melhor modelo e calibração dos limiares |
| `test` | 2.135 | `validation` oficial | Avaliação final |
| `excluidas` | 55 | `train` oficial | Descartadas por serem parecidas com imagens do teste |

As listas ficam em `segmentacao/splits/`. As duplicatas e quase duplicatas (inclusive espelhadas) são detectadas por SHA-1, *difference hash* e diferença entre miniaturas.

## Pipeline

```text
FoodSeg103
  └─ máscaras binárias (verdura verde x resto)
  └─ conversão RGB → HSV
  └─ análise descritiva (entropia, assimetria, curtose)
  └─ splits sem duplicatas detectadas
       ├─ limiarização HSV (calibrada no val)
       └─ U-Net ResNet34 (RGB e HSV)
            └─ máscara → proporção de verdura → métricas e gráficos
```

## Técnicas utilizadas

### Implementadas pela equipe (NumPy / PyTorch)

- **Transformação no domínio espacial:** conversão pontual `RGB → HSV`. No arquivo salvo, H, S e V vão de 0 a 255.
- **Análise descritiva da informação:** entropia de Shannon, assimetria e curtose (em excesso) sobre a luminância `0,299R + 0,587G + 0,114B`; entropia por canal (R, G, B, H, S, V) comparando verdura e resto, nas imagens que contêm verdura.
- **Segmentação por limiarização:** `h_min ≤ H ≤ h_max`, `S ≥ s_min` e `V ≥ v_min`, com busca em grade que maximiza o IoU em até 2.000 pixels sorteados de cada imagem de validação.
- **Máscaras binárias** por tabela de consulta (*look-up table*).
- **Função de perda** BCE + Dice, **métricas** de avaliação, amostragem balanceada e normalização por canal.

### Com bibliotecas

- U-Net e encoder ResNet34 pré-treinado no ImageNet: `segmentation-models-pytorch`.
- Otimizador AdamW e treino: PyTorch.
- Leitura, escrita e redimensionamento de imagens: Pillow.
- Gráficos e tabelas: Matplotlib e pandas.

## Modelo e treino

**Por que U-Net com ResNet34:** a U-Net produz uma máscara por pixel e combina contexto com detalhes de borda. Com cerca de 4 mil imagens de treino, o encoder pré-treinado ajuda, e o modelo (cerca de 24,4 milhões de parâmetros) cabe em uma GPU de 8 GB.

| Hiperparâmetro | Valor padrão |
|---|---|
| Resolução de entrada | 384 × 384 |
| Tamanho do lote | 8 |
| Épocas | 20 |
| Taxa de aprendizado | 3e-4, com aquecimento linear e decaimento cosseno |
| Otimizador | AdamW (weight decay 1e-4) |
| Perda | BCE + Dice |
| Semente | 42 |

- **Aumento de dados:** recorte, espelhamento horizontal, brilho e contraste. Matiz e saturação não são alteradas, pois a cor ajuda a definir a classe. Na entrada HSV, brilho e contraste atuam só no canal V.
- **Lotes balanceados** (`--balancear`, ativado pelo menu): metade das imagens de cada lote tem verdura.
- **Seleção do modelo:** `best.pt` é a época com maior IoU na validação. O treino não lê o conjunto de teste.

## Instalação

### Pré-requisitos

- [Git](https://git-scm.com/)
- [`uv`](https://docs.astral.sh/uv/)
- Python 3.10 ou superior para preparar os dados; Python 3.12 para treino e análise
- Internet para baixar o dataset e os pesos do ImageNet
- GPU recomendada para o treino (CUDA, ou DirectML no Windows); sem ela, o código usa a CPU

### Passo a passo

São dois ambientes: um para preparar os dados e outro para treino e análise.

```bash
git clone https://github.com/kaynanxd/SBC-Processamento-de-imagems.git
cd SBC-Processamento-de-imagems

# 1. Ambiente de preparação dos dados
uv sync

# 2. Ambiente de treino e análise
uv venv --python 3.12 .venv-seg
```

Instale as dependências do segundo ambiente.

Windows:

```powershell
uv pip install --python .venv-seg\Scripts\python.exe -r requirements-seg.txt
```

Linux ou macOS:

```bash
uv pip install --python .venv-seg/bin/python -r requirements-seg.txt
```

## Execução

```bash
uv run main.py
```

| Opção | O que faz | Onde salva |
|---|---|---|
| `1` | Baixa o dataset, converte para HSV, gera máscaras binárias e calcula os descritores | `Dataset/` |
| `2` | Treina a U-Net (pergunta `rgb` ou `hsv`); retoma se já houver treino | `runs/unet_r34_<espaço>/` |
| `3` | Calibra e avalia a limiarização HSV | `runs/baseline_hsv/` |
| `4` | Gera proporções, comparação, gráficos e exemplos | `runs/` e `resultados/` |
| `0` | Sai | |

O menu usa automaticamente o Python de `.venv-seg` nas opções 2 a 4.

**Para reproduzir tudo:** rode a opção `1`, depois a `2` para `rgb`, a `2` de novo para `hsv`, e por fim a `4`.

Os pesos treinados (`runs/`) não estão no repositório. Sem treinar antes, a opção `4` pula os dois modelos U-Net e sobrescreve `resultados/` apenas com o baseline.

### Comandos diretos (opcional)

Ative o ambiente (`.venv-seg\Scripts\activate` no Windows, `source .venv-seg/bin/activate` no Linux/macOS):

```bash
# Treino (use --espaco hsv e outra pasta para o modelo HSV)
python -m segmentacao.treinar --saida runs/unet_r34_rgb --espaco rgb --balancear

# Retomar um treino interrompido
python -m segmentacao.treinar --retomar runs/unet_r34_rgb/last.pt

# Avaliar no teste e salvar as máscaras preditas
python -m segmentacao.inferir --checkpoint runs/unet_r34_rgb/best.pt --split test --salvar-mascaras

# Proporção de verdura por imagem
python -m analise.proporcao --checkpoint runs/unet_r34_rgb/best.pt --split test

# Baseline clássico
python -m analise.baseline_hsv
```

Teste rápido do treino, com poucas imagens: `python -m segmentacao.treinar --saida runs/smoke --limite 32 --epocas 2`.

## Resultados

Conjunto de teste (2.135 imagens). IoU, Dice, precisão e revocação somam os pixels de todas as imagens. MAE é o erro absoluto médio da proporção, em pontos percentuais (p.p.).

| Método | IoU | Dice | Precisão | Revocação | MAE (p.p.) | Viés (p.p.) | R² | Tempo (ms/img)¹ |
|---|---|---|---|---|---|---|---|---|
| Limiarização HSV | 0,424 | 0,595 | 0,584 | 0,608 | 4,18 | -0,23 | 0,455 | 6,5 |
| U-Net HSV | 0,673 | 0,805 | 0,795 | 0,814 | 2,07 | +0,04 | 0,736 | 184,5 |
| **U-Net RGB** | **0,718** | **0,836** | **0,831** | **0,841** | **1,71** | -0,14 | **0,799** | 177,7 |

¹ Inclui a leitura dos arquivos e depende da máquina usada.

| MAE por tipo de imagem (p.p.) | Com verdura | Sem verdura |
|---|---|---|
| Limiarização HSV | 5,46 | 2,87 |
| U-Net HSV | 2,89 | 1,24 |
| U-Net RGB | 2,54 | 0,85 |

![Comparação de métricas](resultados/comparacao_metricas.png)

![Proporção predita x referência](resultados/dispersao.png)

![Distribuição do erro](resultados/histograma_erro.png)

![Erro absoluto por modelo](resultados/boxplot_erro.png)

### Análise

- **A U-Net RGB teve o melhor resultado.** Em relação à limiarização, o IoU subiu de 0,424 para 0,718 e o MAE caiu cerca de 59%.
- **Cor sozinha não basta.** A limiarização não considera forma nem textura, então tende a marcar outros objetos verdes e a perder partes sombreadas ou claras das verduras.
- **HSV não superou RGB** na U-Net. Uma hipótese é que o encoder foi pré-treinado em imagens RGB; os experimentos não isolam essa causa.
- **O erro típico é menor que o médio:** na U-Net RGB, a mediana é 0,12 p.p. e a média é 1,71 p.p. Há poucos casos com erro grande.
- **Há dois tipos de falha visíveis na dispersão:** verdura inteira não detectada (predição perto de 0%) e falsos positivos em imagens sem verdura.
- **A velocidade favorece o método clássico**, cerca de 27 vezes mais rápido que a U-Net RGB nas medições feitas.

## Limitações

- A proporção é relativa à foto inteira, então varia com o enquadramento.
- A proporção mede área em 2D, não volume nem massa.
- A detecção de duplicatas pode deixar passar recortes fortes ou outras fotos do mesmo prato.
- As imagens HSV são salvas em JPEG, que tem perdas.

## Estrutura do repositório

```text
├── main.py                 # Menu interativo
├── scripts/                # Preparação dos dados
│   ├── download_dataset.py # Download do FoodSeg103
│   ├── rgb_to_hsv.py       # Conversão manual RGB → HSV
│   ├── binary_masks.py     # Máscaras binárias de verduras
│   ├── entropy.py          # Entropia, assimetria e curtose
│   └── utils.py
├── segmentacao/            # Modelo
│   ├── splits.py           # Splits e detecção de duplicatas
│   ├── splits/             # Listas de cada split
│   ├── dados.py            # Dataset, aumento e amostragem
│   ├── modelo.py           # U-Net, perda e métricas
│   ├── treinar.py          # Treino
│   └── inferir.py          # Inferência e avaliação
├── analise/                # Avaliação e comparação
│   ├── baseline_hsv.py     # Limiarização HSV
│   ├── proporcao.py        # Proporção por imagem
│   ├── overlays.py         # Melhores e piores casos
│   └── relatorio.py        # Tabela e gráficos
├── resultados/             # Tabela e gráficos finais
├── pyproject.toml          # Dependências da preparação
└── requirements-seg.txt    # Dependências do treino
```

Após a opção `1`, cada pasta `Dataset/train/` e `Dataset/validation/` contém `images/`, `hsv/`, `masks/`, `masks_binarias_verduras/` e `imagens_com_verduras.txt`. As estatísticas descritivas ficam em `Dataset/verduras_resumo.json`.
