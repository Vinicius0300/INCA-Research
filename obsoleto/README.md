# obsoleto/

Código antigo, guardado para consulta. **Não é mantido e pode não rodar.** Foi substituído pelo que está em `src/` e `notebooks/`, ou ainda não foi migrado para o pipeline novo.

| Conteúdo | Origem | Situação |
|---|---|---|
| `aplicacao-unet.py`, `aplicacao-posenet.py`, `aplicacao-posenet-roi.py` | INF2008_code (raiz) | Scripts de treino da primeira versão, substituídos por `src/training` e `notebooks/03_modelos` |
| `docker/` | INF2008_code | O `dockerfile` roda `aplicacao-unet.py` com `WORKDIR /INF2008_code`. Precisa de um novo ponto de entrada |
| `playground_VC/` | INF2008_code `notebooks/playground_VC` | Notebooks de experimentos e cópias antigas dos modelos (as versões atuais estão em `src/models`) |
| `notebook_teste.ipynb`, `teste-dataset.ipynb` | INF2008_code | Rascunhos |
| `load_data.py` | INF2008_code `src/load_data.py` | Ninguém usa, e já estava quebrado (`from vfss_dataset import ...` sem o prefixo `src.`) |

Os imports foram atualizados para os caminhos novos (`src.dataset...`, `obsoleto.playground_VC...`), mas nada aqui foi testado.
