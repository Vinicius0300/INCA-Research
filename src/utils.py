import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import os
import kornia
import torch


from src.target.points import get_corners_from_angle, load_points  # reexportados por compatibilidade

def set_seed(seed_value=42):
    random.seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)

def get_script_directory() -> str:
    '''Get the directory of the current script.'''
    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    return script_dir

def get_project_root_directory() -> str:
    '''Get the root directory of the project: the parent of the src/ folder.

    Does not depend on the repository folder name. Set the INCA_ROOT environment
    variable to override it (e.g. when data lives outside the source tree).
    '''
    env_root = os.environ.get("INCA_ROOT")
    if env_root:
        return os.path.abspath(env_root)
    return os.path.dirname(get_script_directory())

def get_script_relative_path(relative_path: str) -> str:
    '''Get the absolute path to a file relative to the script's directory.'''
    script_dir = get_script_directory()
    return os.path.join(script_dir, relative_path)

def resolve_dataframe_path(row:pd.DataFrame):
    row.video_path = resolve_path(row.video_path)
    row.frame_path = resolve_path(row.frame_path)
    row.target_dir = resolve_path(row.target_dir)
    return row

def resolve_path(path: str) -> str:
    root = get_project_root_directory()
    # Aceita caminhos salvos no Windows ("..\\data\\videos") ou no Linux ("../data/videos")
    clean = path.replace("\\", "/")
    while clean.startswith("../"):
        clean = clean[3:]
    return os.path.normpath(os.path.join(root, clean))

def avalia_status_GPU():
    print("\n" + "="*50)
    print("VERIFICAÇÃO DE GPU")
    print("="*50)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA disponível: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Número de GPUs: {torch.cuda.device_count()}")
    else:
        print("❌ CUDA NÃO DISPONÍVEL - USANDO CPU!")
    print("="*50 + "\n")


#============================================
# VISUALIZAÇÕES
#============================================


def draw_mask(image, mask, alpha_mask=0.3, color=(0,255,0)):
    '''Overlay a mask on an image with specified color and transparency.'''
    # Normalize color
    color = np.array(color, dtype='float32')
    color = color/color.max()

    masked_image = image.copy()

    masked_image = np.where(
        mask.astype(int),
        color,
        masked_image
    )

    masked_image = masked_image.astype(np.float32)
    weight_image = 1 - alpha_mask

    return cv.addWeighted(image, weight_image, masked_image, alpha_mask, 0)

def plot_image_with_mask(frame, mask, plot_mask=True, size_inches=8, alpha_mask=0.3, color=(0, 255, 0)):
    '''Plot image with mask overlaid. '''

    # Change CxHxW to HxWxC
    frame_np = frame.permute(1, 2, 0).numpy()

    if plot_mask and mask != None:
        mask_np = mask.permute(1, 2, 0).numpy().astype(bool)
        masked_image = draw_mask(frame_np, mask_np, color=color, alpha_mask=alpha_mask)
    else:
        masked_image = frame_np

    # Return a matplotlib figure
    fig, ax = plt.subplots()
    ax.imshow(masked_image, vmin=0, vmax=1)
    fig.set_size_inches(size_inches, size_inches)
    ax = ax.axis('off')
    return ax


#============================================
# USADOS NO TREINAMENTO
#============================================


def clahe(img):
    img_clahe = kornia.enhance.equalize_clahe(img, clip_limit = 5.0)#, clip_limit=20.0, grid_size=(8, 8))
    return img_clahe

def modify_input(img):
    # Garante o formato (B, C, H, W)
    if len(img.shape) != 4:
        img = img.unsqueeze(0)

    # Aplica CLAHE no batch inteiro
    img_clahe = kornia.enhance.equalize_clahe(img, clip_limit=5.0)

    # Aplica Double CLAHE no batch inteiro
    img_double_clahe = kornia.enhance.equalize_clahe(img_clahe, clip_limit=5.0)

    # Empilha os canais para formar (B, 3, H, W)
    img_new = torch.cat([img, img_clahe, img_double_clahe], dim=1)

    return img_new

def custom_collate_fn(batch):
    """
    batch: [(frame, pontos, heatmaps, roi), (frame, pontos, heatmaps, roi),...]
    """

    frames = torch.stack([item[0] for item in batch])

    # Pontos → garantir tensor
    pontos = torch.stack([
        torch.tensor(item[1], dtype=torch.float32)
        for item in batch
    ])

    heatmaps = torch.stack([item[2] for item in batch])

    roi = torch.stack([item[3] for item in batch])

    return frames, pontos, heatmaps, roi