"""
RTMPose adaptado para detecção de keypoints em vértebras C2/C4.

Referência: RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose
            (Jiang et al., 2023) — https://arxiv.org/abs/2303.07399

Backbone: CSPResNeXt-50 via timm (disponível em timm==0.9.16, já no requirements.txt).
Neck:     CSP-PAN (fusão multi-escala P3/P4/P5).
Head:     SimCC (Simple Coordinate Classification) — prediz coordenadas diretamente
          via classificação 1-D ao longo dos eixos X e Y.

          Pipeline da cabeça SimCC:
            P3 → DWSConv × 2 → Conv 7×7 (K canais) → flatten (h·w)
            → ScaleNorm + Linear → Linear_x / Linear_y → logits
            → argmax → coords (B, K, 2)  [pixel space]
          Retorno: (roi, None, coords)  ← pred_keypoints no pipeline de treino.
          Os logits ficam em model.simcc_logits para a SimCCKLLoss
          (src/training/loss.py), que é a loss usada no paper.

Pré-treinamento
---------------
O RTMPose original usa um backbone CSPNeXt pré-treinado na ImageNet e depois afina o
modelo completo (backbone + neck + head) no COCO para pose estimation.

Como a implementação aqui é independente do MMPose, os pesos disponíveis para
transferência são os do backbone CSPResNeXt-50 pré-treinado na **ImageNet** via timm.
Isso já provê uma inicialização forte que acelera a convergência.

    Treinar do zero : pretrained_path=None
    Fine-tuning     : pretrained_path='data/model_weights/RTMPose/model_rtmpose_coco.pth'
                      (pesos gerados por download_rtmpose_backbone_weights)
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# ─────────────────────────────────────────────
#  BUILDING BLOCKS
# ─────────────────────────────────────────────

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.dw  = nn.Conv2d(in_channels, in_channels, kernel_size,
                             stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pw  = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class CSPLayer(nn.Module):
    """Cross Stage Partial layer para o neck PAN."""
    def __init__(self, in_channels, out_channels, n_blocks=3):
        super().__init__()
        hidden = out_channels // 2
        self.conv_pre   = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(inplace=True))
        self.conv_short = nn.Conv2d(out_channels, hidden, 1, bias=False)
        self.conv_main  = nn.Conv2d(out_channels, hidden, 1, bias=False)
        self.blocks     = nn.Sequential(*[
            DepthwiseSeparableConv(hidden, hidden) for _ in range(n_blocks)])
        self.conv_out   = nn.Sequential(
            nn.Conv2d(hidden * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(inplace=True))

    def forward(self, x):
        x     = self.conv_pre(x)
        short = self.conv_short(x)
        main  = self.blocks(self.conv_main(x))
        return self.conv_out(torch.cat([main, short], dim=1))


class ScaleNorm(nn.Module):
    """ScaleNorm (Nguyen & Salazar, 2019), usada pela RTMCCHead antes do MLP."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.scale = dim ** -0.5
        self.eps   = eps
        self.g     = nn.Parameter(torch.ones(1))

    def forward(self, x):
        norm = torch.norm(x, dim=-1, keepdim=True) * self.scale
        return x / norm.clamp(min=self.eps) * self.g


class DownsampleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.conv(x)


# ─────────────────────────────────────────────
#  BACKBONE  (CSPResNeXt-50 via timm)
# ─────────────────────────────────────────────

class CSPResNeXtBackbone(nn.Module):
    """
    Wrapper do CSPResNeXt-50 do timm como extrator de features multi-escala.

    Produz 3 feature maps usados pelo neck:
        P3: stride 8   (512 canais)
        P4: stride 16  (1024 canais)
        P5: stride 32  (2048 canais)

    Suporta entrada monocanal (grayscale) convertendo os pesos da primeira
    convolução de RGB para 1 canal por média.

    Parâmetros
    ----------
    in_channels : int
        Canais de entrada (1 = grayscale, 3 = RGB).
    pretrained_timm : bool
        Se True, carrega pesos ImageNet do timm ao construir o backbone.
        Usado internamente por download_rtmpose_backbone_weights; durante o
        treinamento normal use pretrained_path no RTMPose, não este flag.
    """

    # Canais do cspresnext50 nas escalas P3, P4, P5
    OUT_CHANNELS = [512, 1024, 2048]

    def __init__(self, in_channels: int = 1, pretrained_timm: bool = False):
        super().__init__()
        self.body = timm.create_model(
            'cspresnext50',
            pretrained=pretrained_timm,
            features_only=True,
            out_indices=(2, 3, 4),   # P3 (stride8), P4 (stride16), P5 (stride32)
        )

        # Adaptação RGB → grayscale na primeira convolução.
        # Com features_only=True o timm renomeia a stem (ex.: 'stem_conv1.conv'
        # no timm 1.x), então localizamos a primeira Conv2d pelo nome.
        if in_channels != 3:
            conv_name, old_conv = next(
                (n, m) for n, m in self.body.named_modules() if isinstance(m, nn.Conv2d))
            new_conv = nn.Conv2d(
                in_channels, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
            new_conv.weight.data = (old_conv.weight.data.mean(dim=1, keepdim=True)
                                    .repeat(1, in_channels, 1, 1))
            if old_conv.bias is not None:
                new_conv.bias.data = old_conv.bias.data.clone()

            parent_name, _, attr = conv_name.rpartition('.')
            parent = self.body.get_submodule(parent_name) if parent_name else self.body
            setattr(parent, attr, new_conv)

    def forward(self, x):
        p3, p4, p5 = self.body(x)
        return p3, p4, p5


# ─────────────────────────────────────────────
#  NECK  (CSP-PAN)
# ─────────────────────────────────────────────

class CSPPAN(nn.Module):
    """
    Neck PAN com camadas CSP.
    Recebe (P3, P4, P5) e devolve (out_p3, out_p4) — strides 8 e 16.

    Parâmetros
    ----------
    in_channels : list[int]
        Canais do backbone [c3, c4, c5] = [512, 1024, 2048] para cspresnext50.
    width_mult : float
        Multiplicador dos canais de saída do neck.
        1.0 → canais completos (c3=512, c4=1024).
        0.5 → metade dos canais (c3=256, c4=512).
    """
    def __init__(self, in_channels, width_mult: float = 1.0):
        super().__init__()
        c3_in, c4_in, c5_in = in_channels        # 512, 1024, 2048

        # Canais de saída escalados por width_mult
        c3 = int(c3_in * width_mult)             # ex: 512 → 256 com width_mult=0.5
        c4 = int(c4_in * width_mult)             # ex: 1024 → 512 com width_mult=0.5

        # Top-down
        self.reduce_p5  = nn.Sequential(
            nn.Conv2d(c5_in, c4, 1, bias=False), nn.BatchNorm2d(c4), nn.SiLU(True))
        self.fuse_p4_td = CSPLayer(c4 + c4_in, c4, n_blocks=3)

        self.reduce_p4  = nn.Sequential(
            nn.Conv2d(c4, c3, 1, bias=False), nn.BatchNorm2d(c3), nn.SiLU(True))
        self.fuse_p3_td = CSPLayer(c3 + c3_in, c3, n_blocks=3)

        # Bottom-up
        self.down_p3    = DownsampleConv(c3, c3)
        self.fuse_p4_bu = CSPLayer(c3 + c4, c4, n_blocks=3)

        self.out_channels = [c3, c4]

    def forward(self, features):
        p3, p4, p5 = features

        # Top-down
        p5r  = F.interpolate(self.reduce_p5(p5), size=p4.shape[-2:], mode='nearest')
        p4td = self.fuse_p4_td(torch.cat([p5r, p4], dim=1))

        p4r  = F.interpolate(self.reduce_p4(p4td), size=p3.shape[-2:], mode='nearest')
        p3td = self.fuse_p3_td(torch.cat([p4r, p3], dim=1))

        # Bottom-up
        p3d  = self.down_p3(p3td)
        p4bu = self.fuse_p4_bu(torch.cat([p3d, p4td], dim=1))

        return p3td, p4bu


# ─────────────────────────────────────────────
#  HEAD  (SimCC — Simple Coordinate Classification)
# ─────────────────────────────────────────────

class RTMPoseSimCCHead(nn.Module):
    """
    Cabeça SimCC no estilo da RTMCCHead do paper RTMPose.

    Pipeline
    --------
    P3 → DWSConv × 2 → Conv k×k (K canais) → flatten espacial (h·w por keypoint)
    → ScaleNorm + Linear(h·w → hidden) → [cls_x, cls_y]
    → logits_x (B, K, W_bins)  /  logits_y (B, K, H_bins)
    → argmax → coords (B, K, 2) em espaço pixel

    Cada keypoint vira um vetor com o mapa espacial achatado, então as Linear
    enxergam *onde* a ativação está — ao contrário de um GAP, que descarta a
    posição. O bloco GAU do paper (self-attention entre keypoints) não foi
    incluído.

    ROI branch
    ----------
    Ramo paralelo sobre P3 refinado → upsample → Conv 1×1.
    Ativado quando predict_roi=True; retorna None caso contrário.

    Decodificação e loss
    --------------------
    Como no paper, as coordenadas saem por argmax dos logits (não diferenciável).
    O treino deve usar a SimCCKLLoss (src/training/loss.py), que lê os logits
    guardados em `last_logits` a cada forward. Uma loss sobre `coords`
    (ex.: nn.MSELoss) não propaga gradiente para a head.

    Parâmetros
    ----------
    in_channels : int
        Canais do feature map de entrada (P3 após o neck).
    num_keypoints : int
        Número de keypoints (K).
    output_size : tuple[int, int]
        (H, W) da imagem de saída em pixels — usado para escalar coordenadas
        e para o upsample do branch ROI.
    feat_size : tuple[int, int]
        (h, w) do feature map P3. Define a dimensão achatada (h·w) da Linear.
    simcc_split_ratio : float
        Granularidade dos bins: W_bins = W * ratio, H_bins = H * ratio.
        Valor típico: 2.0 (512 bins para imagem 256px).
    hidden_dims : int
        Dimensão da representação de cada keypoint antes dos classificadores.
    final_kernel_size : int
        Kernel da conv que projeta P3 para K canais (7 no paper).
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 2,
        output_size: tuple = (256, 256),
        feat_size: tuple = (32, 32),
        simcc_split_ratio: float = 2.0,
        hidden_dims: int = 256,
        final_kernel_size: int = 7,
    ):
        super().__init__()
        self.output_size       = output_size
        self.feat_size         = tuple(feat_size)
        self.simcc_split_ratio = simcc_split_ratio
        self.num_keypoints     = num_keypoints

        H, W      = output_size
        self.h_bins = int(H * simcc_split_ratio)   # bins no eixo Y (linhas)
        self.w_bins = int(W * simcc_split_ratio)   # bins no eixo X (colunas)

        # Refinamento espacial compartilhado
        self.refine = nn.Sequential(
            DepthwiseSeparableConv(in_channels, in_channels),
            DepthwiseSeparableConv(in_channels, in_channels),
        )

        # Branch SimCC — um mapa por keypoint, achatado e projetado nos bins
        self.final_layer = nn.Conv2d(in_channels, num_keypoints, final_kernel_size,
                                     padding=final_kernel_size // 2)
        flatten_dims = self.feat_size[0] * self.feat_size[1]
        self.mlp = nn.Sequential(
            ScaleNorm(flatten_dims),
            nn.Linear(flatten_dims, hidden_dims, bias=False),
        )
        self.cls_x = nn.Linear(hidden_dims, self.w_bins, bias=False)
        self.cls_y = nn.Linear(hidden_dims, self.h_bins, bias=False)

        # Branch ROI (opcional)
        self.roi_head = nn.Conv2d(in_channels, 1, kernel_size=1)

        # Logits do último forward — lidos pela SimCCKLLoss
        self.last_logits = None

    def forward(self, feat, predict_roi: bool = True):
        feat = self.refine(feat)

        # ── SimCC ──────────────────────────────────────────────
        kp_feat = self.final_layer(feat)                     # (B, K, h, w)
        if tuple(kp_feat.shape[-2:]) != self.feat_size:
            raise ValueError(
                f"[RTMPose] Feature map P3 com tamanho {tuple(kp_feat.shape[-2:])}, "
                f"mas a head espera {self.feat_size}. A imagem de entrada deve ter "
                f"o mesmo tamanho de output_size={self.output_size}.")

        vec = self.mlp(kp_feat.flatten(2))                   # (B, K, hidden)
        logits_x = self.cls_x(vec)                           # (B, K, W_bins)
        logits_y = self.cls_y(vec)                           # (B, K, H_bins)
        self.last_logits = (logits_x, logits_y)

        # Bin de maior probabilidade → pixel
        x_coord = logits_x.argmax(dim=-1).float() / self.simcc_split_ratio   # (B, K)
        y_coord = logits_y.argmax(dim=-1).float() / self.simcc_split_ratio   # (B, K)

        coords = torch.stack([x_coord, y_coord], dim=-1)   # (B, K, 2) — [col, row]

        # ── ROI ────────────────────────────────────────────────
        if predict_roi:
            feat_up = F.interpolate(feat, size=self.output_size,
                                    mode='bilinear', align_corners=False)
            roi = self.roi_head(feat_up)
        else:
            roi = None

        return roi, None, coords


# ─────────────────────────────────────────────
#  MODELO PRINCIPAL
# ─────────────────────────────────────────────

class RTMPose(nn.Module):
    """
    RTMPose com cabeça SimCC adaptado para keypoints em vértebras C2/C4.

    Parâmetros
    ----------
    num_keypoints : int
        Número de keypoints de saída (default=2).
    in_channels : int
        Canais de entrada — 1 para grayscale (default).
    output_size : tuple[int, int]
        Resolução (H, W) da imagem de saída em pixels (default=(256, 256)).
        Usada para escalar coordenadas e para o upsample do branch ROI.
    simcc_split_ratio : float
        Granularidade dos bins SimCC: n_bins = output_size * ratio.
        Valor típico: 2.0 (512 bins para imagem 256px).
    width_mult : float
        Multiplicador de largura do neck (CSPPAN).
        1.0 → canais completos (P3=512, P4=1024).
        0.5 → metade dos canais (P3=256, P4=512) — modelo mais compacto.
    pretrained_path : str | None
        Caminho para pesos pré-treinados do backbone (gerados por
        download_rtmpose_backbone_weights). None = treinar do zero.
    return_mode : str
        "roi_and_keypoints" → (roi, None, coords)   ← recomendado
        "keypoints_only"    → (None, None, coords)
        "roi_only"          → (roi,  None, None)

    Saída
    -----
    (roi, heatmap, coords) — formato padrão do pipeline:
        roi    : Tensor (B,1,H,W) ou None
        heatmap: sempre None (SimCC não produz heatmaps 2-D)
        coords : Tensor (B,K,2) com [x(col), y(row)] em pixels, ou None

    Os logits SimCC do último forward ficam em `model.simcc_logits`
    (tupla logits_x (B,K,W_bins), logits_y (B,K,H_bins)) para a SimCCKLLoss.
    """

    # O modelo já inicializa neck/head e carrega o backbone pré-treinado no __init__;
    # cross_validate/holdout não devem aplicar init_weights por cima.
    skip_global_init = True

    def __init__(
        self,
        num_keypoints: int = 2,
        in_channels: int = 1,
        output_size: tuple = (256, 256),
        simcc_split_ratio: float = 2.0,
        width_mult: float = 1.0,
        pretrained_path: str | None = None,
        return_mode: str = "roi_and_keypoints",
    ):
        super().__init__()
        self.return_mode = return_mode
        self.width_mult  = width_mult

        # Backbone
        self.backbone = CSPResNeXtBackbone(in_channels=in_channels)

        # Neck
        self.neck = CSPPAN(CSPResNeXtBackbone.OUT_CHANNELS, width_mult=width_mult)

        # Head SimCC (usa P3 — stride 8; as convs stride 2 do timm arredondam para cima)
        self.head = RTMPoseSimCCHead(
            in_channels=self.neck.out_channels[0],
            num_keypoints=num_keypoints,
            output_size=output_size,
            feat_size=tuple(math.ceil(s / 8) for s in output_size),
            simcc_split_ratio=simcc_split_ratio,
        )

        # Inicialização do neck e head
        self._init_neck_head()

        # Pré-treinamento do backbone
        if pretrained_path is not None:
            self._load_pretrained(pretrained_path)

    # ------------------------------------------------------------------

    def _init_neck_head(self):
        """Kaiming para neck e head; backbone já inicializado pelo timm."""
        for module in (self.neck, self.head):
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                            nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

    def _load_pretrained(self, weight_path: str):
        """
        Carrega pesos do backbone a partir de um arquivo .pth gerado por
        download_rtmpose_backbone_weights().

        Apenas as camadas do backbone são atualizadas; neck e head são
        mantidos com inicialização aleatória (Kaiming/trunc_normal).

        Conversão RGB→grayscale automática para a primeira convolução.
        """
        if not os.path.exists(weight_path):
            print(f"[RTMPose] Arquivo de pesos não encontrado: {weight_path}")
            return

        checkpoint   = torch.load(weight_path, map_location='cpu', weights_only=False)
        state_dict   = (checkpoint.get('backbone_state_dict')
                        or checkpoint.get('state_dict')
                        or checkpoint)

        model_dict   = self.backbone.state_dict()
        matched, skipped = {}, []

        for k, v in state_dict.items():
            # Remove prefixo 'body.' se o checkpoint foi salvo com ele
            k_clean = k[len('body.'):] if k.startswith('body.') else k

            # Tenta com e sem o prefixo 'body.'
            for target in (f'body.{k_clean}', k_clean, k):
                if target in model_dict:
                    v_load = v
                    # RGB → grayscale para a primeira conv
                    if ('conv1' in target and v.dim() == 4
                            and v.shape[1] == 3
                            and model_dict[target].shape[1] == 1):
                        v_load = v.mean(dim=1, keepdim=True)

                    if v_load.shape == model_dict[target].shape:
                        matched[target] = v_load
                    else:
                        skipped.append(target)
                    break

        self.backbone.load_state_dict(matched, strict=False)
        print(f"[RTMPose] Backbone: {len(matched)} camadas carregadas, "
              f"{len(skipped)} ignoradas (shape incompatível).")

    @property
    def simcc_logits(self):
        """(logits_x, logits_y) do último forward — usado pela SimCCKLLoss."""
        if self.head.last_logits is None:
            raise RuntimeError("[RTMPose] simcc_logits só existe após um forward.")
        return self.head.last_logits

    def set_return_mode(self, mode: str):
        self.return_mode = mode

    def forward(self, x):
        features   = self.backbone(x)              # (P3, P4, P5)
        p3, _      = self.neck(features)

        predict_roi = self.return_mode in ("roi_and_keypoints", "roi_only")
        roi, _, coords = self.head(p3, predict_roi=predict_roi)

        if self.return_mode == "roi_and_keypoints":
            return roi, None, coords
        elif self.return_mode == "keypoints_only":
            return None, None, coords
        elif self.return_mode == "roi_only":
            return roi, None, None
        else:
            raise ValueError(f"[RTMPose] return_mode inválido: '{self.return_mode}'. "
                             f"Use 'roi_and_keypoints', 'keypoints_only' ou 'roi_only'.")


# ─────────────────────────────────────────────
#  UTILITÁRIO — download de pesos
# ─────────────────────────────────────────────

def download_rtmpose_backbone_weights(
    save_path: str = 'data/model_weights/RTMPose/model_rtmpose_coco.pth'
):
    """
    Baixa os pesos do backbone CSPResNeXt-50 pré-treinado na ImageNet via timm
    e salva localmente para uso em RTMPose(pretrained_path=...).

    Sobre o nome "model_rtmpose_coco"
    ----------------------------------
    O RTMPose paper tem dois estágios de treinamento:
      1. Backbone (CSPNeXt) pré-treinado na **ImageNet**.
      2. Modelo completo (backbone + neck + head) afinado no **COCO** para pose.

    Os pesos aqui salvos correspondem ao estágio 1 — backbone ImageNet —
    disponíveis no timm 0.9.16 através do modelo cspresnext50.
    Os pesos COCO do estágio 2 (modelo completo) exigiriam a implementação
    exata do MMPose para ser carregados, o que foge do escopo deste projeto.

    Como usar
    ---------
    # 1. Baixar uma única vez:
    from src.models.models_sota.rtmpose.rtmpose import download_rtmpose_backbone_weights
    download_rtmpose_backbone_weights('data/model_weights/RTMPose/model_rtmpose_coco.pth')

    # 2. Usar no TrainingConfig:
    model_kwargs = dict(pretrained_path='data/model_weights/RTMPose/model_rtmpose_coco.pth', ...)

    Parâmetros
    ----------
    save_path : str
        Caminho completo onde o arquivo .pth será salvo.

    Retorna
    -------
    str : save_path confirmado.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print("[RTMPose] Baixando backbone CSPResNeXt-50 (ImageNet) via timm...")
    backbone = CSPResNeXtBackbone(in_channels=3, pretrained_timm=True)

    # Salva o state_dict do backbone inteiro (com prefixo 'body.')
    torch.save({'backbone_state_dict': backbone.state_dict()}, save_path)

    n_params = sum(p.numel() for p in backbone.parameters())
    print(f"[RTMPose] Pesos salvos em: {save_path}")
    print(f"[RTMPose] Parâmetros do backbone: {n_params:,}")
    return save_path
