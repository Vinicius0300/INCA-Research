"""
Execute este script UMA ÚNICA VEZ para baixar os pesos pré-treinados do backbone
do RTMPose (CSPResNeXt-50 / ImageNet) e salvá-los localmente.

Uso (na raiz do projeto):
    python -m src.models.models_sota.rtmpose.download_rtmpose_weights

Requisito: huggingface_hub instalado e compatível com timm==0.9.16
    pip install "huggingface_hub>=0.19.0,<0.23.0"
"""
import os

from src.models.models_sota.rtmpose.rtmpose import download_rtmpose_backbone_weights
from src.utils import get_project_root_directory


if __name__ == "__main__":
    # Salva sempre em <raiz do projeto>/data/model_weights, de onde quer que seja chamado
    save_path = os.path.join(get_project_root_directory(), 'data', 'model_weights', 'RTMPose', 'model_rtmpose_coco.pth')
    download_rtmpose_backbone_weights(save_path)
