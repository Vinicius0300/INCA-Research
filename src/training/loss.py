import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training.config import TrainingConfig

class FocalMSELoss(nn.Module):
    def __init__(self, alpha=2.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        # F.mse_loss com reduction='none' é mais otimizado na VRAM
        mse = F.mse_loss(pred, target, reduction='none')

        # O peso focal só depende do target (que não precisa de gradientes!)
        with torch.no_grad():
            focal_weight = 1.0 + self.alpha * (target ** self.gamma)

        return (focal_weight * mse).mean()

class FocalMSEMaskedLoss(nn.Module):
    def __init__(self, alpha=2.0, gamma=2.0, threshold=1e-3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.threshold = threshold

    def forward(self, pred, target):
        mse = F.mse_loss(pred, target, reduction='none')

        # Isola os cálculos do GT para poupar memória do Backward Pass
        with torch.no_grad():
            focal_weight = 1.0 + self.alpha * (target ** self.gamma)
            mask = (target > self.threshold).float()
            mask_sum = mask.sum().clamp(min=1.0)

        focal_mse = focal_weight * mse
        masked_loss = focal_mse * mask

        # Evita torch.where computando os dois galhos inteiros
        if mask_sum > 1.0: # clamp(min=1) significa que se era 0 virou 1
            return masked_loss.sum() / mask_sum
        else:
            return focal_mse.mean()

class SimCCKLLoss(nn.Module):
    """
    KL entre os logits SimCC e rótulos gaussianos 1-D (KLDiscretLoss do RTMPose).

    Não recebe coordenadas preditas: o LossCalculator passa os logits guardados
    no modelo (model.simcc_logits), os keypoints GT em pixels e o output_dim.

    sigma : (sigma_x, sigma_y) da gaussiana do rótulo, em bins.
    beta  : temperatura aplicada aos logits (e aos rótulos se label_softmax).
    """
    requires_simcc_logits = True

    def __init__(self, sigma=(5.66, 5.66), beta=10.0, label_softmax=True):
        super().__init__()
        self.sigma = sigma
        self.beta = beta
        self.label_softmax = label_softmax

    def forward(self, simcc_logits, gt_keypoints, output_dim):
        logits_x, logits_y = simcc_logits
        B, K, w_bins = logits_x.shape
        h_bins = logits_y.shape[-1]
        H, W = output_dim

        gt = gt_keypoints.reshape(B, K, 2).float()
        target_x = self._gaussian_labels(gt[..., 0] * (w_bins / W), w_bins, self.sigma[0])
        target_y = self._gaussian_labels(gt[..., 1] * (h_bins / H), h_bins, self.sigma[1])

        return self._kl(logits_x, target_x) + self._kl(logits_y, target_y)

    @staticmethod
    def _gaussian_labels(mu, n_bins, sigma):
        bins = torch.arange(n_bins, device=mu.device, dtype=torch.float32)
        return torch.exp(-((bins - mu.unsqueeze(-1)) ** 2) / (2 * sigma ** 2))

    def _kl(self, logits, target):
        # float32 explícito: sob autocast os logits chegam em fp16
        log_pred = F.log_softmax(logits.float() * self.beta, dim=-1)
        if self.label_softmax:
            target = F.softmax(target * self.beta, dim=-1)
        else:
            target = target / target.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # KL somada nos bins, média em batch e keypoints
        return F.kl_div(log_pred, target, reduction='none').sum(dim=-1).mean()

class LossCalculator:
    """Centraliza o cálculo de perdas"""
    def __init__(self, config: TrainingConfig, model: nn.Module = None):
        self.criterion_roi = config.criterion_roi
        self.criterion_heatmap = config.criterion_heatmap
        self.criterion_keypoints = config.criterion_keypoints
        self.config = config
        # Só é usado por losses que leem saídas internas do modelo (ex.: SimCCKLLoss)
        self.model = model

    def calculate_loss(self,
                       pred_roi, pred_heatmap, pred_keypoints,
                       gt_roi, gt_heatmap, gt_keypoints):


        if pred_roi is None:
            loss_roi = torch.tensor(0.0, device=gt_roi.device)
        else:
            loss_roi = self.criterion_roi(pred_roi, gt_roi)


        if pred_heatmap is None:
            loss_heatmap = torch.tensor(0.0, device=gt_heatmap.device)
            mask_penalty = torch.tensor(0.0, device=gt_heatmap.device)
        else:
            loss_heatmap = self.criterion_heatmap(pred_heatmap, gt_heatmap)
            # Avisa o PyTorch que (1 - gt_roi) é estático
            with torch.no_grad():
                inv_gt_roi = 1.0 - gt_roi

            mask_penalty = torch.mean(pred_heatmap * inv_gt_roi)


        if pred_keypoints is None:
            loss_keypoints = torch.tensor(0.0, device = gt_keypoints.device)
        elif getattr(self.criterion_keypoints, 'requires_simcc_logits', False):
            if self.model is None:
                raise ValueError("criterion_keypoints precisa dos logits SimCC: "
                                 "crie o LossCalculator com LossCalculator(config, model).")
            loss_keypoints = self.criterion_keypoints(self.model.simcc_logits,
                                                      gt_keypoints,
                                                      self.config.output_dim)
        else:
            loss_keypoints = self.criterion_keypoints(pred_keypoints/self.config.output_dim[0], gt_keypoints/self.config.output_dim[0])

        loss_total = (
            self.config.weight_keypoints * loss_keypoints +
            self.config.weight_roi * loss_roi +
            self.config.weight_heatmap * loss_heatmap +
            self.config.weight_penalty * mask_penalty
        )

        return loss_total, {
            'roi': loss_roi,
            'heatmap': loss_heatmap,
            'penalty': mask_penalty,
            'keypoints':loss_keypoints
        }