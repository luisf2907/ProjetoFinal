# PF2 — Keyword Spotting no ESP32-S3

Reconhecimento de comandos de voz (*keyword spotting*) com uma DS-CNN treinada
no [Speech Commands v2](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz)
e otimizada para rodar em um ESP32-S3.

O experimento cruza dois eixos:

- **Vocabulário**: 5, 10, 20 ou 35 palavras.
- **Custo do modelo**: largura da rede (16/32/48/64 filtros) via treino do zero
  ou poda estruturada, e quantização pós-treino INT8.

Para cada ponto da grade medimos acurácia, tamanho, MACs e o custo estimado no chip.

## Setup

```bash
pip install -r requirements.txt
./setup_data.sh          # baixa e extrai o dataset em data/speech_commands/ (~2.3 GB)
```

O pré-processamento (WAV -> log-mel 98x40) fica em `src/preprocessing.py`. Seus
parâmetros são fixos e devem casar com o frontend em C do firmware.

## Estrutura

```
src/
  preprocessing.py   frontend de áudio (WAV -> log-mel)
  data.py            pipeline tf.data (cache + SpecAugment + silêncio)
  model.py           arquitetura DS-CNN (parametrizada por nº de filtros)
  vocab.py           vocabulários de 5/10/20/35 palavras

models/              modelos Keras treinados (.keras)
models_tflite/       modelos convertidos para TFLite (fp32 e int8)
results/             CSVs e matrizes de confusão dos experimentos
reference_features/  golden references do frontend (validação do C)
deploy_arrays/       arrays C prontos para o firmware ESP-IDF
```

## Pipeline

Todos os scripts são executados a partir da raiz do projeto.

**1. Treino**

```bash
python train.py            # baseline FP32 (64 filtros); escolha o vocabulário no topo
python train_width.py      # variantes estreitas: 32 e 16 filtros
python train_width48.py    # variante intermediária: 48 filtros
python prune_structured.py # poda estruturada 64 -> 48/32/16 + fine-tuning
```

**2. Avaliação e otimização**

```bash
python analyze_baselines.py    # métricas FP32 + matrizes de confusão -> results/
python ptq_int8.py             # quantização INT8 dos baselines
python fp32_tflite.py          # TFLite FP32 + comparação de tamanho
python eval_grid.py            # grade consolidada vocab x largura (FP32 e INT8)
python inspect_tflite_size.py  # decomposição do tamanho do .tflite
python estimate_esp32_cost.py  # flash, arena de RAM e latência estimados
```

**3. Deploy no ESP32**

```bash
python gen_reference_features.py   # golden references para validar o frontend C
python export_c_arrays.py --tflite <modelo.tflite> --feature <feature.npy>
python gen_multi_model.py          # embute vários modelos em um único array C
```

## Inferência no PC

```bash
python infer.py --wav audio.wav --vocab 10 --model models/baseline_fp32_10w.keras
python infer.py --folder <pasta_com_wavs>/ --vocab 10
python live_infer.py --vocab 35   # escuta contínua pelo microfone
```

Os modos de microfone dependem de `sounddevice` e podem não funcionar em WSL2.
