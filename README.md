# INCA-Research

Pesquisa em deep learning no INCA (Instituto Nacional de Câncer) para automatizar partes do pipeline de anotação de Videofluoroscopias da Deglutição (VFSS, *Videofluoroscopic Swallowing Studies*).

O repositório junta dois repositórios anteriores, que continuam no GitHub com o histórico completo:

- [`vfss_to_docker`](https://github.com/Vinicius0300/vfss_to_docker): extração de metadados, análise das anotações, re-rotulagem e revisão de literatura.
- [`INF2008_code`](https://github.com/Vinicius0300/INF2008_code): dataset, modelos, treino e avaliação.

## Estrutura

```
INCA-Research/
├── src/
│   ├── utils.py               # raiz do projeto, seeds, caminhos, visualização, CLAHE
│   ├── create_folders.py      # leitura de frames dos vídeos
│   ├── data_extraction/       # metadados de rótulos, atribuições, pacientes e video_frame
│   ├── target/                # heatmaps, ROI e pontos (Results.csv)
│   ├── dataset/               # VFSSImageDataset, splits, offline augmentation
│   ├── labeling/              # comparação entre rotuladores, re-rotulagem (napari), estatísticas
│   ├── models/                # UNet, HRNet, HRNet light, PoseNet, artigos (FullHRNet, ResNet 2 estágios), SOTA (RTMPose)
│   ├── training/              # config, holdout, validação cruzada, loss, checkpoints, Optuna
│   └── evaluation/            # inferência, comparação de modelos, visualizador de vídeo (Qt)
├── notebooks/
│   ├── 01_dados/              # extração de metadados, análise exploratória, divisão dos dados
│   ├── 02_anotacoes/          # comparação e re-rotulagem das anotações
│   ├── 03_modelos/            # treino e comparação dos modelos
│   └── literatura/            # busca, unificação e triagem de artigos
├── data/
│   ├── metadados/             # video_dictionary.csv, video_frame_metadata.csv, split_folds_test.csv
│   └── relabeling/            # listas de frames para re-rotular, por rotulador e tipo
├── requirements/              # base.txt, labeling.txt, literature.txt
├── templates/                 # template de apresentação
└── obsoleto/                  # código antigo guardado para consulta (ver obsoleto/README.md)
```

Todo notebook começa com uma célula que muda o diretório de trabalho para a raiz do repositório. Por isso os caminhos dentro deles são relativos à raiz (`data/...`) e os imports são `from src...`.

## Instalação

Python 3.10.

```bash
git clone https://github.com/Vinicius0300/INCA-Research.git
cd INCA-Research
python -m venv .venv
pip install -r requirements/base.txt         # dados, treino e avaliação
pip install -r requirements/labeling.txt     # + ferramenta de re-rotulagem (napari)
```

A revisão de literatura usa um ambiente separado, porque precisa de versões mais novas de matplotlib e seaborn:

```bash
pip install -r requirements/literature.txt
```

## Dados

Os dados não ficam no git. Monte esta estrutura a partir do Google Drive do INCA:

- `data/videos/`: vídeos reindexados (`1.avi`, `2.avi`, ...).
- `data/rotulos/`: conteúdo da pasta `anotacoes-tecgraf/` do Drive (por exemplo `anotacoes-tecgraf/batch-3/VC/v1_f83/`).
- `data/model_weights/`: pesos pré-treinados e dos modelos treinados.
- `data/artigos/`: exports e PDFs da revisão de literatura.

Pastas geradas pelo código (`data/frames/`, `data/frames_augmentation/`, `data/training_runs/`, `figs/`, ...) também ficam fora do git.

### Metadados de frames

```bash
python -m src.data_extraction.video_frame --videos_dir data/videos/ --labels_dir data/rotulos/anotacoes-tecgraf/ --target mask
```

Também dá para usar o notebook `notebooks/01_dados/extrair-metadados-inca.ipynb`.

### Metadados de pacientes

O arquivo `patients_metadata.csv` é **sensível** e não vai para o git. Ele é gerado a partir dos caminhos originais dos vídeos do INCA, antes da reindexação. A correspondência entre esses caminhos e os índices novos fica em `data/metadados/video_dictionary.csv`.

```bash
python -m src.data_extraction.patients
```

## VFSSImageDataset

```python
from src.dataset.vfss_dataset import VFSSImageDataset

VFSSImageDataset(
    video_frame_df: pd.DataFrame,
    output_dim: tuple = (512, 512),
    transform: A.Compose | None = None,
    offline_augmentation: bool = False,
    sigma: int = 10)
```

- **video_frame_df**: DataFrame de `video_frame_metadata.csv`. Se `offline_augmentation=True`, use o DataFrame devolvido pela função de offline augmentation.
- **output_dim**: dimensão da imagem de saída. Deve bater com os resizes da transformação.
- **transform**: transformação aplicada à entrada e ao alvo. Se tiver partes aleatórias, é online augmentation e só deve ser usada no treino.
- **offline_augmentation**: com `True`, a aleatoriedade já foi aplicada na base aumentada. Nesse caso a transformação online deve ficar só com resize e conversão para tensor.
- **sigma**: desvio padrão da Gaussiana usada nos heatmaps.

A classe espera frames com pontos marcados. A partir deles gera um heatmap por ponto e uma ROI que contém todos os pontos. Para ver uma amostra, use `plot_sample(idx, display_keypoints, display_heatmaps, display_roi)`.
