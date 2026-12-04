"""Modelo, loss, métricas e escolha do dispositivo."""

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F


def criar_modelo(pre_treinado: bool) -> torch.nn.Module:
    """U-Net com encoder ResNet34 e 1 canal de saída (logit de verdura verde)."""
    return smp.Unet("resnet34", encoder_weights="imagenet" if pre_treinado else None, in_channels=3, classes=1)


def loss_bce_dice(logits: torch.Tensor, alvo: torch.Tensor) -> torch.Tensor:
    """BCE + soft Dice no lote inteiro: o Dice compensa os ~6% de pixels positivos.

    A BCE usa softplus porque log_sigmoid não roda na GPU pelo DirectML (cai na CPU).
    """
    bce = (F.softplus(logits) - logits * alvo).mean()
    p = logits.sigmoid()
    dice = (2 * (p * alvo).sum() + 1) / (p.sum() + alvo.sum() + 1)
    return bce + 1 - dice


def contar(pred: torch.Tensor, alvo: torch.Tensor) -> tuple[int, int, int]:
    """TP, FP e FN da classe verdura verde (tensores booleanos)."""
    return int((pred & alvo).sum()), int((pred & ~alvo).sum()), int((~pred & alvo).sum())


def iou_dice(tp: int, fp: int, fn: int) -> tuple[float, float]:
    """IoU e Dice da classe verde com os pixels de todo o conjunto somados.

    A média por imagem não serviria: metade das imagens não tem verdura.
    """
    return tp / max(1, tp + fp + fn), 2 * tp / max(1, 2 * tp + fp + fn)


def escolher_dispositivo(nome: str = "auto"):
    """'auto' tenta CUDA, depois DirectML (GPU AMD/Intel no Windows), depois CPU."""
    if nome in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if nome in ("auto", "dml"):
        try:
            import torch_directml

            if torch_directml.is_available():
                return torch_directml.device()
        except ImportError:
            pass
    if nome in ("auto", "cpu"):
        return torch.device("cpu")
    raise RuntimeError(f"Dispositivo '{nome}' indisponível")


def nome_do_dispositivo(device: torch.device) -> str:
    """Nome da placa informado pelo CUDA ou pelo DirectML, ou 'CPU'."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "privateuseone":  # DirectML
        import torch_directml

        return torch_directml.device_name(device.index).rstrip("\x00")
    return "CPU"
