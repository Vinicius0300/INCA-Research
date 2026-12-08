import cv2 as cv
import numpy as np
import json
import pandas as pd
import os
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
from typing import Dict, List, Tuple, Callable
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.optim as optim
import optuna
import kornia
import seaborn as sns
from scipy.stats import pearsonr


# Importar sua classe existente
from obsoleto.playground_VC.unet.unet_regression import UNet
from src.dataset.vfss_dataset import VFSSImageDataset
from src.data_extraction.video_frame import create_video_frame_df, load_video_frame_metadata_from_csv
from src.dataset.split_data import split_data_k_fold
from src.utils import get_corners_from_angle
from src.target.heatmap import generate_heatmap_from_points
from src.utils import plot_image_with_mask
from src.utils import get_script_relative_path, get_project_root_directory

warnings.filterwarnings('ignore', category=UserWarning, module='torchvision')


# =======================================
# UTILS
# =======================================

def clahe(img):
    img_clahe = kornia.enhance.equalize_clahe(img, clip_limit = 5.0)#, clip_limit=20.0, grid_size=(8, 8))
    return img_clahe

def modify_input(img):
    # Padroniza tudo para o formato (batch, filtro, H, W)
    if (len(img.shape) != 4):
        img = img.unsqueeze(0) 
    
    # Modifica cada uma das imagens
    list_imgs = []
    n_batch = img.shape[0]
    for i in range(n_batch):
        img_orig = img[i][0] # (filtro, H, W)

        # Aplica CLAHE
        img_clahe = clahe(img_orig)

        # Aplica Double CLAHE
        img_double_clahe = clahe(img_clahe)

        # Stack Channels
        img_channels = torch.stack([img_orig, img_clahe, img_double_clahe])

        # Stack Batch
        list_imgs.append(img_channels)

    img_new = torch.stack(list_imgs, dim = 0)
    
    return img_new

def custom_collate_fn(batch):
    """
    batch é uma lista de tuplas: [(frame, target_dict, meta), (frame, target_dict, meta), ...]
    """
    frames = torch.stack([item[0] for item in batch])  # Empilha os inputs (frames)
    
    # Agrupa os targets por chave
    target_dicts = [item[1] for item in batch]

    batched_targets = {}
    for key in target_dicts[0].keys():
        list_aux = []
        for td in target_dicts:
            list_aux.append(td[key])
        batched_targets[key] = torch.stack(list_aux)

    # Mantém os metadados como lista
    metas = [item[2] for item in batch]

    return frames, batched_targets, metas

# =======================================
# CONFIGURAÇÕES DE TREINAMENTO
# =======================================

class TrainingConfig:
    """Centraliza configurações de treinamento"""
    def __init__(
        self,
        learning_rate: float = 3e-4,
        batch_size: int = 8,
        epochs: int = 200,
        patience: int = 5,
        lr_patience: float = 1e-10,
        scheduler = None,
        criterion_roi = nn.BCELoss(),
        criterion_heatmap = nn.MSELoss(),
        weight_roi: float = 0.4,
        weight_heatmap: float = 0.5,
        weight_penalty: float = 0.1,
        checkpoint_dir: str = "./checkpoints/unet",
        device: str = "cuda"
    ):
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.lr_patience = lr_patience
        self.scheduler = scheduler
        self.criterion_roi = criterion_roi
        self.criterion_heatmap = criterion_heatmap
        self.weight_roi = weight_roi
        self.weight_heatmap = weight_heatmap
        self.weight_penalty = weight_penalty
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

# =======================================
# GERENCIADOR DE CHECKPOINT
# =======================================

class CheckpointManager:
    """Gerencia salvamento e carregamento de checkpoints"""
    def __init__(self, checkpoint_dir: Path, fold: int):
        self.checkpoint_dir = checkpoint_dir
        self.fold = fold
        self.best_loss = float('inf')
        
    def save_checkpoint(
        self, 
        model: nn.Module, 
        optimizer: optim.Optimizer,
        epoch: int,
        val_loss: float,
        train_loss: float,
        is_best: bool = False
    ):
        """Salva checkpoint do modelo"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'train_loss': train_loss,
            'fold': self.fold
        }
        
        # Salva checkpoint da última época
        last_path = self.checkpoint_dir / f"fold_{self.fold}_last.pth"
        torch.save(checkpoint, last_path)
        
        # Salva melhor modelo
        if is_best:
            best_path = self.checkpoint_dir / f"fold_{self.fold}_best.pth"
            torch.save(checkpoint, best_path)
            self.best_loss = val_loss
            print(f"✓ Melhor modelo salvo (val_loss: {val_loss:.4f})")
    
    def load_checkpoint(self, model: nn.Module, optimizer: optim.Optimizer, best: bool = True):
        """Carrega checkpoint"""
        suffix = "best" if best else "last"
        checkpoint_path = self.checkpoint_dir / f"fold_{self.fold}_{suffix}.pth"
        
        if not checkpoint_path.exists():
            print(f"Checkpoint não encontrado: {checkpoint_path}")
            return None
        
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"✓ Checkpoint carregado: epoch {checkpoint['epoch']}, val_loss: {checkpoint['val_loss']:.4f}")
        return checkpoint

# =======================================
# CALCULADOR DA LOSS
# =======================================

class FocalMSELoss(nn.Module):
    def __init__(self, alpha=2.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        # L2 básico
        mse = (pred - target) ** 2
        
        # fator de foco baseado na região do pico
        focal_weight = 1 + self.alpha * (target ** self.gamma)
        
        # aplica foco
        loss = focal_weight * mse
        
        return loss.mean()

class FocalMSEMaskedLoss(nn.Module):
    def __init__(self, alpha=2.0, gamma=2.0, threshold=1e-3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.threshold = threshold

    def forward(self, pred, target):
        # L2 básico
        mse = (pred - target) ** 2
        
        # Focal: dá mais peso onde o GT é alto
        focal_weight = 1 + self.alpha * (target ** self.gamma)
        focal_mse = focal_weight * mse
        
        # MÁSCARA: só considera o que é relevante
        mask = (target > self.threshold).float()
        
        # Aplica máscara e evita divisões por zero
        masked_loss = (focal_mse * mask)
        
        if mask.sum() == 0:
            return focal_mse.mean()   # fallback
            
        return masked_loss.sum() / mask.sum()
    
class LossCalculator:
    """Centraliza o cálculo de perdas"""
    def __init__(self, criterion_roi, criterion_heatmap, config: TrainingConfig):
        self.criterion_roi = criterion_roi
        self.criterion_heatmap = criterion_heatmap
        self.config = config
    
    def calculate_loss(self, pred_roi, pred_heatmap, gt_roi, gt_heatmap):
        """Calcula perda combinada"""
        loss_roi = self.criterion_roi(pred_roi, gt_roi)
        loss_heatmap = self.criterion_heatmap(pred_heatmap, gt_heatmap)
        mask_penalty = torch.mean(pred_heatmap * (1 - gt_roi))
        
        loss_total = (
            self.config.weight_roi * loss_roi +
            self.config.weight_heatmap * loss_heatmap +
            self.config.weight_penalty * mask_penalty
        )
        
        return loss_total, {
            'roi': loss_roi.item(),
            'heatmap': loss_heatmap.item(),
            'penalty': mask_penalty.item()
        }

# =======================================
# TREINA UMA EPOCA
# =======================================

def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    loss_calculator: LossCalculator,
    optimizer: optim.Optimizer,
    device: str,
    modify_input_fn: Callable,
    accumulation_steps: int = 2,
    scaler: torch.cuda.amp.GradScaler = None
) -> Tuple[float, Dict]:
    
    """Treina uma época com gradient accumulation"""

    model.train()
    running_loss = 0.0
    loss_components = {'roi': 0.0, 'heatmap': 0.0, 'penalty': 0.0}

    # Zero grad no início
    optimizer.zero_grad()
    
    for batch_idx, (inputs, targets, _) in enumerate(tqdm(train_loader, desc="Treinando")):

        # Mover para GPU
        inputs = inputs.to(device, non_blocking=True)
        inputs = modify_input_fn(inputs)
        gt_heatmap = targets['heatmap'].to(device, non_blocking=True)
        gt_roi = targets['roi'].to(device, non_blocking=True)
        
        # Forward pass com ou sem mixed precision
        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred_roi, pred_heatmap = model(inputs)
                loss_total, components = loss_calculator.calculate_loss(
                    pred_roi, pred_heatmap, gt_roi, gt_heatmap
                )
            
            # Dividir loss pela acumulação
            loss_scaled = loss_total / accumulation_steps
            
            # Backward com scaler
            scaler.scale(loss_scaled).backward()
        
        else:
            pred_roi, pred_heatmap = model(inputs)
            loss_total, components = loss_calculator.calculate_loss(
                pred_roi, pred_heatmap, gt_roi, gt_heatmap
            )
            
            loss_scaled = loss_total / accumulation_steps
            loss_scaled.backward()
        
        # Acumular stats (usar loss ORIGINAL, não scaled)
        running_loss += loss_total.item()
        for key in components:
            if key in loss_components:
                loss_components[key] += components[key]
            else:
                loss_components[key] = components[key]
        
        # Atualizar pesos a cada N steps
        if (batch_idx + 1) % accumulation_steps == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            
            optimizer.zero_grad()
    
    # Apenas se houver gradientes não processados - últimos gradientes calculados
    if len(train_loader) % accumulation_steps != 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        
        optimizer.zero_grad()
    
    # Calcular médias (proteger contra divisão por zero)
    n_batches = len(train_loader)
    if n_batches == 0:
        return 0.0, loss_components
    
    avg_loss = running_loss / n_batches
    avg_components = {k: v / n_batches for k, v in loss_components.items()}
    
    return avg_loss, avg_components

# =======================================
# VALIDAÇÃO
# =======================================

def validate(
    model: nn.Module,
    val_loader: DataLoader,
    loss_calculator: LossCalculator,
    device: str,
    modify_input_fn: Callable
) -> Tuple[float, Dict]:
    """Valida o modelo"""
    model.eval()
    val_loss = 0.0
    loss_components = {'roi': 0.0, 'heatmap': 0.0, 'penalty': 0.0}
    
    with torch.no_grad():
        for inputs, targets, _ in val_loader:

            # Manda pra GPU
            inputs = inputs.to(device, non_blocking=True)
            inputs = modify_input_fn(inputs)
            gt_heatmap = targets['heatmap'].to(device)
            gt_roi = targets['roi'].to(device)
            
            pred_roi, pred_heatmap = model(inputs)
            
            loss_total, components = loss_calculator.calculate_loss(
                pred_roi, pred_heatmap, gt_roi, gt_heatmap
            )
            
            val_loss += loss_total.item()
            for key in loss_components:
                loss_components[key] += components[key]
    
    n_batches = len(val_loader)
    avg_loss = val_loss / n_batches
    avg_components = {k: v / n_batches for k, v in loss_components.items()}
    
    return avg_loss, avg_components

# =======================================
# TREINA UM FOLD
# ======================================= 

def train_one_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    fold: int,
    modify_input_fn: Callable
) -> Tuple[nn.Module, List[Dict]]:
    """Treina um fold completo com early stopping e checkpoints"""
    
    model.to(config.device)
    
    # Configuração
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = config.scheduler(
        optimizer,
        mode="min",
        factor=0.1,
        patience=config.patience // 3,  # Quando ver que o negócio tá ficando esquisito, mexe.
    )

    loss_calculator = LossCalculator(config.criterion_roi, config.criterion_heatmap, config)
    checkpoint_manager = CheckpointManager(config.checkpoint_dir, fold)
    
    # Tracking
    best_val_loss = float('inf')
    patience_counter = 0
    history = []
    
    for epoch in range(config.epochs):

        scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

        # Treino
        train_loss, train_components = train_one_epoch(
            model, train_loader, loss_calculator, optimizer,
            config.device, modify_input_fn, scaler = scaler
        )
        
        # Validação
        val_loss, val_components = validate(
            model, val_loader, loss_calculator, config.device,
            modify_input_fn
        )
        
        # Scheduler
        scheduler.step(val_loss)

        # Logging
        epoch_info = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_components': train_components,
            'val_components': val_components,
            'lr': optimizer.param_groups[0]['lr']
        }
        history.append(epoch_info)
        
        print(f"Época {epoch+1}/{config.epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Val Components - ROI: {val_components['roi']:.4f}, "
              f"Heatmap: {val_components['heatmap']:.4f}, "
              f"Penalty: {val_components['penalty']:.4f}")
        
        # Scheduler Early Stopping (Learning Rate)
        if optimizer.param_groups[0]["lr"] <= config.lr_patience:
            print("LR mínima atingida, parando.")
            break
        
        # Checkpoint e Early Stopping
        is_best = val_loss < best_val_loss
        checkpoint_manager.save_checkpoint(
            model, optimizer, epoch, val_loss, train_loss, is_best
        )
        
        if is_best:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"Early stopping ativado na época {epoch+1}")
                break
    
    # Carrega melhor modelo
    checkpoint_manager.load_checkpoint(model, optimizer, best=True)
    
    return model, history

# =======================================
# VALIDAÇÃO CRUZADA
# ======================================= 

def cross_validate(
    model_class,
    folds: List[pd.DataFrame],
    config: TrainingConfig,
    target: str,
    output_dim: Tuple[int, int],
    modify_input_fn: Callable,
    dataset_class,
    sigma: float,
    collate_fn: Callable,
    model_kwargs: Dict = None
) -> Dict:
    """Executa validação cruzada K-Fold"""
    
    model_kwargs = model_kwargs or {}
    k = len(folds)
    results = {
        'fold_losses': [],
        'fold_histories': [],
        'best_fold': None,
        'best_loss': float('inf')
    }
    
    for i in range(k):
        print(f"\n{'='*50}")
        print(f"FOLD {i+1}/{k}")
        print(f"{'='*50}")
        
        # Preparação dos dados
        df_val = folds[i]
        df_train = pd.concat([folds[j] for j in range(k) if j != i], ignore_index=True)
        
        train_set = dataset_class(df_train, target, output_dim, sigma = sigma)
        val_set = dataset_class(df_val, target, output_dim, sigma = sigma)
        
        train_loader = DataLoader(
            train_set, batch_size=config.batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=0, pin_memory=True#, persistent_workers=True
        )
        val_loader = DataLoader(
            val_set, batch_size=config.batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=0, pin_memory=True#, persistent_workers=True
        )
        
        # Novo modelo para cada fold
        model = model_class(**model_kwargs)
        
        # Treina fold
        model, history = train_one_fold(
            model, train_loader, val_loader, config, i+1, modify_input_fn
        )
        
        # Validação final
        final_val_loss, _ = validate(
            model, val_loader, 
            LossCalculator(config.criterion_roi, config.criterion_heatmap, config),
            config.device, modify_input_fn
        )
        
        results['fold_losses'].append(final_val_loss)
        results['fold_histories'].append(history)
        
        # Atualiza melhor fold
        if final_val_loss < results['best_loss']:
            results['best_loss'] = final_val_loss
            results['best_fold'] = i + 1
        
        print(f"\nFold {i+1} Loss Final: {final_val_loss:.4f}")
    
    # Estatísticas finais
    results['mean_loss'] = np.mean(results['fold_losses'])
    results['std_loss'] = np.std(results['fold_losses'])
    
    print(f"\n{'='*50}")
    print(f"RESULTADOS FINAIS")
    print(f"{'='*50}")
    print(f"Média dos Folds: {results['mean_loss']:.4f} ± {results['std_loss']:.4f}")
    print(f"Melhor Fold: {results['best_fold']} (Loss: {results['best_loss']:.4f})")
    
    # Salva resultados
    results_path = config.checkpoint_dir / "cross_validation_results.json"
    with open(results_path, 'w') as f:
        json.dump({
            'fold_losses': results['fold_losses'],
            'mean_loss': results['mean_loss'],
            'std_loss': results['std_loss'],
            'best_fold': results['best_fold'],
            'best_loss': results['best_loss']
        }, f, indent=2)
    
    return results

# =======================================
# TUNAGEM DE HIPERPARÂMETROS
# ======================================= 

def objective_optuna(
    trial: optuna.Trial,
    model_class,
    folds: List[pd.DataFrame],
    target: str,
    output_dim: Tuple[int, int],
    modify_input_fn: Callable,
    dataset_class,
    sigma: float,
    collate_fn: Callable,
    device: str,
    epochs: int,
    model_kwargs: Dict = None
) -> float:
    """Função objetivo para otimização Optuna"""
    
    # Hiperparâmetros a serem otimizados
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [4, 8, 16, 32])
    weight_roi = trial.suggest_float("weight_roi", 0.2, 0.6)
    weight_heatmap = trial.suggest_float("weight_heatmap", 0.3, 0.7)
    weight_penalty = trial.suggest_float("weight_penalty", 0.05, 0.2)
    
    # Configuração com hiperparâmetros sugeridos
    config = TrainingConfig(
        learning_rate=lr,
        batch_size=batch_size,
        epochs=epochs,  # Reduzido para Optuna
        patience=10,
        weight_roi=weight_roi,
        weight_heatmap=weight_heatmap,
        weight_penalty=weight_penalty,
        checkpoint_dir=f"./optuna_trials/trial_{trial.number}",
        device=device
    )
    
    # Executa cross-validation
    results = cross_validate(
        model_class, folds, config, target, output_dim,
        modify_input_fn, dataset_class, sigma, collate_fn, model_kwargs
    )

    # Limpa memória após cada trial
    torch.cuda.empty_cache()
    
    # Pruning - reporta loss intermediária para parar trials ruins
    # Optuna pode cancelar trials que claramente não vão dar certo
    trial.report(results['mean_loss'], step=0)
    if trial.should_prune():
        raise optuna.TrialPruned()
    
    return results['mean_loss']


def tune_hyperparameters(
    model_class,
    folds: List[pd.DataFrame],
    target: str,
    output_dim: Tuple[int, int],
    modify_input_fn: Callable,
    dataset_class,
    sigma: float,
    collate_fn: Callable,
    device: str,
    epochs: int = 50,
    n_trials: int = 20,
    model_kwargs: Dict = None
) -> optuna.Study:
    """Tunagem de hiperparâmetros com Optuna"""
    
    study = optuna.create_study(
        direction="minimize",
        study_name="unet_hyperparameter_tuning"
    )
    
    study.optimize(
        lambda trial: objective_optuna(
            trial, model_class, folds, target, output_dim,
            modify_input_fn, dataset_class, sigma, collate_fn, device, epochs, model_kwargs
        ),
        n_trials=n_trials,
        show_progress_bar=True
    )
    
    print("\n" + "="*50)
    print("MELHORES HIPERPARÂMETROS")
    print("="*50)
    print(f"Melhor Loss: {study.best_value:.4f}")
    print("Parâmetros:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    return study

# =======================================
# VISUALIZAÇÃO E ANÁLISE DE RESULTADOS
# ======================================= 

class TestEvaluator:
    """Avalia modelo no conjunto de teste e gera visualizações"""
    
    def __init__(
        self,
        model_class,
        model_kwargs: Dict,
        checkpoint_path: str,
        device: str,
        modify_input_fn: Callable
    ):
        self.model_class = model_class
        self.model_kwargs = model_kwargs or {}
        self.device = device
        self.modify_input_fn = modify_input_fn
        
        # Carrega modelo
        self.model = model_class(**self.model_kwargs).to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✓ Modelo carregado: {checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    
    def extract_keypoints_from_heatmap(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Extrai coordenadas dos keypoints do heatmap"""
        num_keypoints = heatmap.shape[0]
        points = torch.zeros(num_keypoints, 2)
        
        for k in range(num_keypoints):
            heatmap_k = heatmap[k].cpu().numpy()
            idx = np.unravel_index(np.argmax(heatmap_k), heatmap_k.shape)
            points[k] = torch.tensor([idx[0], idx[1]])  # (y, x)
        
        return points
    
    def euclidean_distance(self, point1: torch.Tensor, point2: torch.Tensor) -> float:
        """Calcula distância euclidiana entre dois pontos"""
        return torch.sqrt(torch.sum((point1 - point2) ** 2)).item()
    
    def evaluate_test_set(
        self,
        test_dataset,
        loss_calculator: LossCalculator
    ) -> Dict:
        """Avalia modelo no conjunto de teste"""
        
        num_keypoints = self.model_kwargs['num_keypoints']
        
        results = {
            'keypoint_distances': [[] for _ in range(num_keypoints)],
            'heatmap_losses': [],
            'roi_losses': [],
            'total_losses': [],
            'predictions': [],
            'ground_truths': [],
            'images': []
        }
        
        print(f"\nAvaliando {len(test_dataset)} amostras do conjunto de teste...")
        
        for idx in tqdm(range(len(test_dataset)), desc="Avaliando"):
            input_img, target, _ = test_dataset[idx]
            
            # Preparação
            input_tensor = self.modify_input_fn(input_img).float().to(self.device)
            gt_roi = target['roi'].float().to(self.device)
            gt_heatmap = target['heatmap'].float().to(self.device)
            
            # Inferência
            with torch.no_grad():
                pred_roi, pred_heatmap = self.model(input_tensor)
            
            pred_heatmap = pred_heatmap.squeeze(0)
            pred_roi = pred_roi.squeeze(0)
            
            # Extrai pontos
            gt_points = self.extract_keypoints_from_heatmap(gt_heatmap)
            pred_points = self.extract_keypoints_from_heatmap(pred_heatmap)
            
            # Calcula distâncias por keypoint
            for k in range(num_keypoints):
                dist = self.euclidean_distance(gt_points[k], pred_points[k])
                results['keypoint_distances'][k].append(dist)
            
            # Calcula losses
            loss_total, components = loss_calculator.calculate_loss(
                pred_roi, pred_heatmap, gt_roi, gt_heatmap
            )
            
            results['heatmap_losses'].append(components['heatmap'])
            results['roi_losses'].append(components['roi'])
            results['total_losses'].append(loss_total.item())
            
            # Armazena para visualização
            results['predictions'].append({
                'points': pred_points,
                'heatmap': pred_heatmap.cpu(),
                'roi': pred_roi.cpu()
            })
            results['ground_truths'].append({
                'points': gt_points,
                'heatmap': gt_heatmap.cpu(),
                'roi': gt_roi.cpu()
            })
            results['images'].append(input_tensor.squeeze(0).cpu())
        
        # Converte para arrays
        for k in range(num_keypoints):
            results['keypoint_distances'][k] = np.array(results['keypoint_distances'][k])
        results['heatmap_losses'] = np.array(results['heatmap_losses'])
        results['roi_losses'] = np.array(results['roi_losses'])
        results['total_losses'] = np.array(results['total_losses'])
        
        return results
    
    def plot_loss_distributions(
        self,
        results: Dict,
        save_path: str = None
    ):
        """Plota histogramas das distribuições de loss"""
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Distribuição das Losses no Conjunto de Teste', fontsize=16, y=1.0)
        
        # 1. Heatmap Loss
        ax = axes[0, 0]
        ax.hist(results['heatmap_losses'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(results['heatmap_losses']), color='red', linestyle='--', 
                   label=f'Média: {np.mean(results["heatmap_losses"]):.4f}')
        ax.axvline(np.median(results['heatmap_losses']), color='green', linestyle='--',
                   label=f'Mediana: {np.median(results["heatmap_losses"]):.4f}')
        ax.set_xlabel('Heatmap Loss')
        ax.set_ylabel('Frequência')
        ax.set_title('Distribuição: Heatmap Loss')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 2. Total Loss
        ax = axes[0, 1]
        ax.hist(results['total_losses'], bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(results['total_losses']), color='red', linestyle='--',
                   label=f'Média: {np.mean(results["total_losses"]):.4f}')
        ax.axvline(np.median(results['total_losses']), color='green', linestyle='--',
                   label=f'Mediana: {np.median(results["total_losses"]):.4f}')
        ax.set_xlabel('Total Loss')
        ax.set_ylabel('Frequência')
        ax.set_title('Distribuição: Total Loss')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 3. Scatter: Heatmap vs Total Loss
        ax = axes[1, 0]
        ax.scatter(results['heatmap_losses'], results['total_losses'], 
                  alpha=0.5, s=20, color='purple')
        
        # Adiciona linha de tendência
        z = np.polyfit(results['heatmap_losses'], results['total_losses'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(results['heatmap_losses'].min(), results['heatmap_losses'].max(), 100)
        ax.plot(x_line, p(x_line), "r--", alpha=0.8, label='Tendência')
        
        # Correlação
        corr, _ = pearsonr(results['heatmap_losses'], results['total_losses'])
        ax.set_xlabel('Heatmap Loss')
        ax.set_ylabel('Total Loss')
        ax.set_title(f'Heatmap Loss vs Total Loss (Corr: {corr:.3f})')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # 4. ROI Loss
        ax = axes[1, 1]
        ax.hist(results['roi_losses'], bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(results['roi_losses']), color='red', linestyle='--',
                   label=f'Média: {np.mean(results["roi_losses"]):.4f}')
        ax.axvline(np.median(results['roi_losses']), color='green', linestyle='--',
                   label=f'Mediana: {np.median(results["roi_losses"]):.4f}')
        ax.set_xlabel('ROI Loss')
        ax.set_ylabel('Frequência')
        ax.set_title('Distribuição: ROI Loss')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Gráfico salvo: {save_path}")
        
        plt.show()
    
    def plot_keypoint_analysis(
        self,
        results: Dict,
        save_path: str = None
    ):
        """Plota análise detalhada por keypoint"""
        
        num_keypoints = len(results['keypoint_distances'])
        fig, axes = plt.subplots(1, num_keypoints, figsize=(6*num_keypoints, 5))
        
        if num_keypoints == 1:
            axes = [axes]
        
        fig.suptitle('Análise de Distâncias por Keypoint', fontsize=16)
        
        for k in range(num_keypoints):
            ax = axes[k]
            distances = results['keypoint_distances'][k]
            
            # Histograma
            ax.hist(distances, bins=30, color='orange', edgecolor='black', alpha=0.7)
            
            # Estatísticas
            mean_dist = np.mean(distances)
            median_dist = np.median(distances)
            std_dist = np.std(distances)
            
            ax.axvline(mean_dist, color='red', linestyle='--', linewidth=2,
                      label=f'Média: {mean_dist:.2f}px')
            ax.axvline(median_dist, color='green', linestyle='--', linewidth=2,
                      label=f'Mediana: {median_dist:.2f}px')
            
            ax.set_xlabel('Distância Euclidiana (pixels)')
            ax.set_ylabel('Frequência')
            ax.set_title(f'Keypoint {k+1}\n(Std: {std_dist:.2f}px)')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Gráfico salvo: {save_path}")
        
        plt.show()
    
    def visualize_predictions(
        self,
        results: Dict,
        metric_type: str = 'total_loss',
        save_path: str = None
    ):
        """Visualiza melhor, mediana e pior predição por keypoint"""
        
        num_keypoints = len(results['keypoint_distances'])
        
        for k in range(num_keypoints):
            print(f"\n--- Visualizações para Keypoint {k+1} ---")
            
            # Define métrica
            if metric_type == 'distance':
                metric = results['keypoint_distances'][k]
                metric_name = "Distância Euclidiana"
            elif metric_type == 'heatmap_loss':
                metric = results['heatmap_losses']
                metric_name = "Heatmap Loss"
            else:  # total_loss
                metric = results['total_losses']
                metric_name = "Total Loss"
            
            # Encontra índices
            idx_min = np.argmin(metric)
            idx_max = np.argmax(metric)
            idx_med = np.argsort(metric)[len(metric)//2]
            
            indices = [idx_min, idx_med, idx_max]
            values = [metric[idx_min], metric[idx_med], metric[idx_max]]
            titles = ["Melhor Caso", "Caso Mediano", "Pior Caso"]
            
            # Cria figura
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle(f'Keypoint {k+1} - Análise por {metric_name}', fontsize=16)
            
            for col, (idx, val, title) in enumerate(zip(indices, values, titles)):
                # Imagem original com pontos
                ax_img = axes[0, col]
                img = results['images'][idx][0].numpy()
                ax_img.imshow(img, cmap='gray')
                
                # Ground truth
                gt_point = results['ground_truths'][idx]['points'][k]
                ax_img.scatter(gt_point[1], gt_point[0], color='lime', marker='x', 
                              s=150, linewidths=3, label='Ground Truth')
                
                # Predição
                pred_point = results['predictions'][idx]['points'][k]
                ax_img.scatter(pred_point[1], pred_point[0], color='red', marker='o',
                              s=100, linewidths=2, label='Predição')
                
                # Linha conectando
                ax_img.plot([gt_point[1], pred_point[1]], [gt_point[0], pred_point[0]],
                           'yellow', linewidth=2, alpha=0.7)
                
                dist = self.euclidean_distance(gt_point, pred_point)
                ax_img.set_title(f'{title}\n{metric_name}: {val:.4f}\nDist: {dist:.2f}px')
                ax_img.axis('off')
                ax_img.legend(loc='upper right')
                
                # Heatmap predito
                ax_heat = axes[1, col]
                pred_heatmap = results['predictions'][idx]['heatmap'][k].numpy()
                im = ax_heat.imshow(pred_heatmap, cmap='hot')
                ax_heat.scatter(pred_point[1], pred_point[0], color='cyan', marker='o',
                               s=100, linewidths=2)
                ax_heat.set_title('Heatmap Predito')
                ax_heat.axis('off')
                plt.colorbar(im, ax=ax_heat, fraction=0.046)
            
            plt.tight_layout()
            
            if save_path:
                path_final = f"{save_path}_keypoint{k+1}.png"
                plt.savefig(path_final, dpi=300, bbox_inches='tight')
                print(f"✓ Figura salva: {path_final}")
            
            plt.show()
    
    def generate_report(self, results: Dict, save_path: str = None):
        """Gera relatório textual completo"""
        
        report = []
        report.append("="*70)
        report.append("RELATÓRIO DE AVALIAÇÃO NO CONJUNTO DE TESTE")
        report.append("="*70)
        report.append(f"\nNúmero de amostras: {len(results['total_losses'])}")
        
        # Loss Total
        report.append("\n" + "-"*70)
        report.append("LOSS TOTAL")
        report.append("-"*70)
        report.append(f"Média:    {np.mean(results['total_losses']):.6f}")
        report.append(f"Mediana:  {np.median(results['total_losses']):.6f}")
        report.append(f"Std:      {np.std(results['total_losses']):.6f}")
        report.append(f"Min:      {np.min(results['total_losses']):.6f}")
        report.append(f"Max:      {np.max(results['total_losses']):.6f}")
        
        # Heatmap Loss
        report.append("\n" + "-"*70)
        report.append("HEATMAP LOSS")
        report.append("-"*70)
        report.append(f"Média:    {np.mean(results['heatmap_losses']):.6f}")
        report.append(f"Mediana:  {np.median(results['heatmap_losses']):.6f}")
        report.append(f"Std:      {np.std(results['heatmap_losses']):.6f}")
        
        # ROI Loss
        report.append("\n" + "-"*70)
        report.append("ROI LOSS")
        report.append("-"*70)
        report.append(f"Média:    {np.mean(results['roi_losses']):.6f}")
        report.append(f"Mediana:  {np.median(results['roi_losses']):.6f}")
        report.append(f"Std:      {np.std(results['roi_losses']):.6f}")
        
        # Por keypoint
        num_keypoints = len(results['keypoint_distances'])
        for k in range(num_keypoints):
            distances = results['keypoint_distances'][k]
            report.append("\n" + "-"*70)
            report.append(f"KEYPOINT {k+1} - DISTÂNCIA EUCLIDIANA (pixels)")
            report.append("-"*70)
            report.append(f"Média:    {np.mean(distances):.2f}")
            report.append(f"Mediana:  {np.median(distances):.2f}")
            report.append(f"Std:      {np.std(distances):.2f}")
            report.append(f"Min:      {np.min(distances):.2f}")
            report.append(f"Max:      {np.max(distances):.2f}")
            report.append(f"Quartis:  Q1={np.percentile(distances, 25):.2f}, "
                         f"Q3={np.percentile(distances, 75):.2f}")
        
        # Correlações
        report.append("\n" + "-"*70)
        report.append("CORRELAÇÕES")
        report.append("-"*70)
        corr_heat_total, _ = pearsonr(results['heatmap_losses'], results['total_losses'])
        report.append(f"Heatmap Loss vs Total Loss: {corr_heat_total:.4f}")
        
        corr_roi_total, _ = pearsonr(results['roi_losses'], results['total_losses'])
        report.append(f"ROI Loss vs Total Loss:     {corr_roi_total:.4f}")
        
        report.append("\n" + "="*70)
        
        report_text = "\n".join(report)
        print(report_text)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"\n✓ Relatório salvo: {save_path}")
        
        return report_text

# =======================================
# INFERÊNCIA
# ======================================= 

def evaluate_model_on_test(
    model_class,
    model_kwargs: Dict,
    checkpoint_path: str,
    test_dataset,
    config: TrainingConfig,
    modify_input_fn: Callable,
    output_dir: str = "./evaluation_results"
):
    """
    Pipeline completo de avaliação no conjunto de teste
    
    Args:
        model_class: Classe do modelo
        model_kwargs: Argumentos do modelo
        checkpoint_path: Caminho do checkpoint a ser avaliado
        test_dataset: Dataset de teste
        config: Configuração de treinamento
        modify_input_fn: Função para modificar input
        output_dir: Diretório para salvar resultados
    """
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("INICIANDO AVALIAÇÃO NO CONJUNTO DE TESTE")
    print("="*70)
    
    # Inicializa avaliador
    evaluator = TestEvaluator(
        model_class=model_class,
        model_kwargs=model_kwargs,
        checkpoint_path=checkpoint_path,
        device=config.device,
        modify_input_fn=modify_input_fn
    )
    
    # Avalia conjunto de teste
    loss_calculator = LossCalculator(
        criterion_roi=config.criterion_roi,
        criterion_heatmap=config.criterion_heatmap,
        config=config
    )
    
    results = evaluator.evaluate_test_set(test_dataset, loss_calculator)
    
    # Gera visualizações
    print("\n" + "="*70)
    print("GERANDO VISUALIZAÇÕES")
    print("="*70)
    
    # 1. Distribuições de loss
    evaluator.plot_loss_distributions(
        results,
        save_path=str(output_path / "loss_distributions.png")
    )
    
    # 2. Análise por keypoint
    evaluator.plot_keypoint_analysis(
        results,
        save_path=str(output_path / "keypoint_analysis.png")
    )
    
    # 3. Visualizações de predições (por distância)
    evaluator.visualize_predictions(
        results,
        metric_type='distance',
        save_path=str(output_path / "predictions_by_distance")
    )
    
    # 4. Visualizações de predições (por total loss)
    evaluator.visualize_predictions(
        results,
        metric_type='total_loss',
        save_path=str(output_path / "predictions_by_loss")
    )
    
    # 5. Gera relatório
    evaluator.generate_report(
        results,
        save_path=str(output_path / "evaluation_report.txt")
    )
    
    print("\n" + "="*70)
    print("AVALIAÇÃO CONCLUÍDA!")
    print(f"Resultados salvos em: {output_path}")
    print("="*70)
    
    return results



if __name__ == '__main__':

    # Parser de argumentos de linha de comando
    parser = argparse.ArgumentParser(description='Treinamento UNet com parâmetros configuráveis')
    parser.add_argument('--name-run', type=str, default='teste',
                        help='Nome da pasta que serão salvas imagens e pesos')
    parser.add_argument('--training', action='store_true',
                        help='Se usada a tag --training será feito o treinamento')
    parser.add_argument('--tuning', action='store_true',
                        help='Se usada a tag --tuning será feita a tunagem e as pastas de tunagem serão consideradas')
    parser.add_argument('--epochs-tuning', type=int, default=1,
                        help='Número de épocas para tunagem com Optuna (padrão: 1)')
    parser.add_argument('--epochs-cv', type=int, default=1, 
                        help='Número de épocas para cross-validation (padrão: 1)')
    parser.add_argument('--n-trials', type=int, default=1,
                        help='Número de trials para Optuna (padrão: 1)')
    
    args = parser.parse_args()
    
    print(f"\n{'='*50}")
    print(f"CONFIGURAÇÃO DE TREINAMENTO")
    print(f"{'='*50}")
    print(f"Nome da Run: {args.name_run}")
    print(f"Realiza Treinamento: {args.training}")
    print(f"Realiza Tuning: {args.tuning}")
    print(f"Épocas Tunagem Optuna: {args.epochs_tuning}")
    print(f"Épocas Cross-Validation: {args.epochs_cv}")
    print(f"Número de Trials: {args.n_trials}")
    print(f"{'='*50}\n")
        
    # =======================================
    # APLICAÇÃO - INICIALIZAÇÃO
    # ======================================= 

    device = "cuda" if torch.cuda.is_available() else "cpu"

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


    # Configuração
    config = TrainingConfig(
        learning_rate=3e-4,
        batch_size=8,
        epochs=args.epochs_cv,
        patience=10,
        lr_patience = 1e-10,
        criterion_roi= nn.BCEWithLogitsLoss(),
        criterion_heatmap= FocalMSELoss(),
        scheduler = optim.lr_scheduler.ReduceLROnPlateau,
        checkpoint_dir=f"data/model_weights/unet/{args.name_run}",
        device=device
    )

    sigma_heatmap = 20 # Tem que mudar dentro das funções também...

    # Parâmetros do modelo
    target = "heatmap+roi+points"
    output_dim = (256, 256)
    model_kwargs = {
        "in_channels": 3,
        "num_keypoints": 2,
    }

    videos_dir = 'data/videos/' 
    labels_dir = 'data/rotulos/anotacoes-tecgraf/'
    frames_dir = 'data/frames'
    path_dataframe = "data/metadados/video_frame_metadata.csv"

    root = get_project_root_directory()
    path_dataframe = os.path.join(root, path_dataframe)
    video_frame_df = pd.read_csv(path_dataframe)
    video_frame_df = video_frame_df.replace(r"\\", "/", regex=True)


    print("\nSplit Dados")
    list_df_folds, df_test = split_data_k_fold(video_frame_df, test_size=0.2, n_folds=5)

    # =======================================
    # APLICAÇÃO - TREINO
    # ======================================= 

    if args.training:
        if args.tuning:
            # Tunagem de hiperparâmetros com Optuna

            study = tune_hyperparameters(
                model_class=UNet,
                folds=list_df_folds,
                target=target,
                output_dim=output_dim,
                modify_input_fn=modify_input,
                dataset_class=VFSSImageDataset,
                sigma = sigma_heatmap,
                collate_fn=custom_collate_fn,
                device=config.device,
                n_trials=args.n_trials,
                epochs = args.epochs_tuning,
                model_kwargs=model_kwargs
            )

            # Treina com melhores hiperparâmetros
            best_config = TrainingConfig(
                learning_rate=study.best_params['lr'],
                batch_size=study.best_params['batch_size'],
                weight_roi=study.best_params['weight_roi'],
                weight_heatmap=study.best_params['weight_heatmap'],
                weight_penalty=study.best_params['weight_penalty'],
                epochs=args.epochs_cv,       # Usar uma epoca maior, visto que é o melhor modelo...
                patience=10,
                lr_patience = 1e-10,
                criterion_roi= nn.BCEWithLogitsLoss(),
                criterion_heatmap= FocalMSEMaskedLoss(),
                scheduler = optim.lr_scheduler.ReduceLROnPlateau,
                checkpoint_dir=f"data/model_weights/unet_tunning/{args.name_run}",
                device=config.device
            )

            final_results = cross_validate(
                model_class=UNet,
                folds=list_df_folds,
                config=best_config,
                target=target,
                output_dim=output_dim,
                modify_input_fn=modify_input,
                dataset_class=VFSSImageDataset,
                sigma = sigma_heatmap,
                collate_fn=custom_collate_fn,
                model_kwargs=model_kwargs
            )
        
        else:
            # Cross-validation sem tunagem

            results = cross_validate(
                model_class=UNet,
                folds=list_df_folds,
                config=config,
                target=target,
                output_dim=output_dim,
                modify_input_fn=modify_input,
                dataset_class=VFSSImageDataset,
                sigma = sigma_heatmap,
                collate_fn=custom_collate_fn,
                model_kwargs=model_kwargs
            )


    # =======================================
    # # APLICAÇÃO - TESTE
    # =======================================

    for fold_idx in range(len(list_df_folds)):

        # Carrega melhor modelo de cada fold
        if args.tuning:
            # Tunagem de hiperparâmetros com Optuna
            checkpoint_path = f"data/model_weights/unet_tuning/{args.name_run}/fold_{fold_idx+1}_best.pth"
            output_dir_vis = f"figs/unet_tuning/{args.name_run}/fold{fold_idx+1}"
        else:
            checkpoint_path = f"data/model_weights/unet/{args.name_run}/fold_{fold_idx+1}_best.pth"
            output_dir_vis = f"figs/unet/{args.name_run}/fold{fold_idx+1}"

        # Cria dataset de teste
        test_dataset = VFSSImageDataset(
            video_frame_df=df_test,
            target="heatmap+roi+points",
            output_dim=(256, 256),
            sigma = sigma_heatmap
        )
        
        model_kwargs = {
            "in_channels": 3,
            "num_keypoints": 2,
        }

        # Executa avaliação completa
        results = evaluate_model_on_test(
            model_class=UNet,
            model_kwargs=model_kwargs,
            checkpoint_path=checkpoint_path,
            test_dataset=test_dataset,
            config=config,
            modify_input_fn=modify_input,
            output_dir=output_dir_vis
        )
        