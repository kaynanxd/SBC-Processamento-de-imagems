"""Dataset e pré-processamento compartilhado por treino, validação e inferência.

Este módulo é importado pelos workers do DataLoader (obrigatório no Windows).
"""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

from scripts.utils import DEFAULT_DATASET_DIR

MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet
DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def carregar_par(chave: str, dataset_dir: Path = DEFAULT_DATASET_DIR) -> tuple[Image.Image, Image.Image]:
    """Carrega a foto RGB e a máscara binária (0/255) de uma chave 'pasta/id'."""
    pasta, nome = chave.split("/")
    with Image.open(dataset_dir / pasta / "images" / f"{nome}.jpg") as img:
        imagem = img.convert("RGB")
    with Image.open(dataset_dir / pasta / "masks_binarias_verduras" / f"{nome}.png") as msk:
        mascara = msk.convert("L")
    if imagem.size != mascara.size:
        raise ValueError(f"{chave}: imagem {imagem.size} e máscara {mascara.size} têm tamanhos diferentes")
    return imagem, mascara


def imagem_para_tensor(imagem: Image.Image, tamanho: int, box=None) -> torch.Tensor:
    """RGB -> tensor (3, tamanho, tamanho) normalizado. Sem `box`, usa a imagem inteira."""
    redim = imagem.resize((tamanho, tamanho), Image.BILINEAR, box=box)
    arr = (np.asarray(redim, dtype=np.float32) / 255.0 - MEDIA) / DESVIO
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def mascara_para_tensor(mascara: Image.Image, tamanho: int, box=None) -> torch.Tensor:
    """Máscara 0/255 -> tensor (1, tamanho, tamanho) com 0.0/1.0 (vizinho mais próximo)."""
    redim = mascara.resize((tamanho, tamanho), Image.NEAREST, box=box)
    return torch.from_numpy((np.asarray(redim) > 127).astype(np.float32))[None]


def aumentar(imagem, mascara, tamanho: int, rng: np.random.Generator):
    """Recorte e espelhamento iguais na imagem e na máscara; brilho/contraste só na imagem.

    Matiz e saturação não mudam, porque a cor verde faz parte do que define a classe.
    """
    larg, alt = imagem.size
    escala, razao = rng.uniform(0.5, 1.0), np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
    w = larg * min(1.0, np.sqrt(escala * razao))
    h = alt * min(1.0, np.sqrt(escala / razao))
    x0, y0 = rng.uniform(0, larg - w), rng.uniform(0, alt - h)
    box = (x0, y0, min(larg, x0 + w), min(alt, y0 + h))

    x = imagem_para_tensor(imagem, tamanho, box)
    y = mascara_para_tensor(mascara, tamanho, box)
    if rng.random() < 0.5:
        x, y = x.flip(-1), y.flip(-1)

    media = torch.from_numpy(MEDIA)[:, None, None]
    desvio = torch.from_numpy(DESVIO)[:, None, None]
    rgb = (x * desvio + media) * float(rng.uniform(0.8, 1.2))
    centro = rgb.mean()
    rgb = ((rgb - centro) * float(rng.uniform(0.8, 1.2)) + centro).clamp(0, 1)
    return (rgb - media) / desvio, y


class VerdurasDataset(Dataset):
    """Recebe índices (época, i), para o aumento depender só de (seed, época, i)."""

    def __init__(self, chaves: list[str], tamanho: int, seed: int, treino: bool):
        self.chaves, self.tamanho, self.seed, self.treino = chaves, tamanho, seed, treino

    def __len__(self) -> int:
        return len(self.chaves)

    def __getitem__(self, indice: tuple[int, int]):
        epoca, i = indice
        imagem, mascara = carregar_par(self.chaves[i])
        if self.treino:
            return aumentar(imagem, mascara, self.tamanho, np.random.default_rng([self.seed, epoca, i]))
        return imagem_para_tensor(imagem, self.tamanho), mascara_para_tensor(mascara, self.tamanho)


class AmostradorPorEpoca(Sampler):
    """Ordem determinada por (seed, época): retomar o treino repete a mesma sequência."""

    def __init__(self, total: int, seed: int, embaralhar: bool):
        self.total, self.seed, self.embaralhar, self.epoca = total, seed, embaralhar, 0

    def __len__(self) -> int:
        return self.total

    def __iter__(self):
        ordem = np.arange(self.total)
        if self.embaralhar:
            np.random.default_rng([self.seed, self.epoca]).shuffle(ordem)
        return iter([(self.epoca, int(i)) for i in ordem])
