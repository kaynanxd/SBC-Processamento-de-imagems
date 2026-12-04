"""Dataset e pré-processamento compartilhado por treino, validação e inferência.

Este módulo é importado pelos workers do DataLoader (obrigatório no Windows).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

from scripts.utils import DEFAULT_DATASET_DIR

MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet
DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PASTAS = {"rgb": "images", "hsv": "hsv"}  # espaço de cor -> subpasta do dataset


class Entrada(NamedTuple):
    """Imagem de 3 canais e o que eles significam: (R, G, B) ou (H, S, V)."""

    imagem: Image.Image
    espaco: str


class Preparo(NamedTuple):
    """Espaço de cor que o modelo espera e a normalização de cada canal (escala 0-1)."""

    espaco: str = "rgb"
    media: np.ndarray = MEDIA
    desvio: np.ndarray = DESVIO


def completar_config(cfg: dict) -> dict:
    """Configs antigas não têm estes campos: significam RGB, ImageNet e lotes sem balanceamento."""
    cfg = {"espaco": "rgb", "balanceado": False, **cfg}
    if cfg["espaco"] == "rgb":
        cfg = {"media": MEDIA.tolist(), "desvio": DESVIO.tolist(), **cfg}
    elif cfg["espaco"] != "hsv" or not {"media", "desvio"} <= cfg.keys():
        raise ValueError(f"Config inválida: espaço '{cfg['espaco']}' desconhecido ou sem média e desvio")
    return cfg


def preparo_da_config(cfg: dict) -> Preparo:
    cfg = completar_config(cfg)
    media, desvio = (np.array(cfg[k], dtype=np.float32) for k in ("media", "desvio"))
    return Preparo(cfg["espaco"], media, desvio)


def carregar_par(
    chave: str, espaco: str = "rgb", dataset_dir: Path = DEFAULT_DATASET_DIR
) -> tuple[Entrada, Image.Image]:
    """Carrega a imagem (foto RGB ou HSV gerado pela equipe) e a máscara binária de 'pasta/id'."""
    pasta, nome = chave.split("/")
    with Image.open(dataset_dir / pasta / PASTAS[espaco] / f"{nome}.jpg") as img:
        if espaco == "hsv" and img.mode != "RGB":
            raise ValueError(f"{chave}: o HSV deveria ter 3 canais, mas o modo é {img.mode}")
        # O arquivo HSV se declara "RGB", mas seus canais já são H, S e V. Como o modo
        # já é esse, convert("RGB") só lê os três canais, sem converter cor nenhuma.
        imagem = img.convert("RGB")
    with Image.open(dataset_dir / pasta / "masks_binarias_verduras" / f"{nome}.png") as msk:
        mascara = msk.convert("L")
    if imagem.size != mascara.size:
        raise ValueError(f"{chave}: imagem {imagem.size} e máscara {mascara.size} têm tamanhos diferentes")
    return Entrada(imagem, espaco), mascara


def imagem_para_tensor(entrada: Entrada, tamanho: int, preparo: Preparo, box=None) -> torch.Tensor:
    """Imagem -> tensor (3, tamanho, tamanho) normalizado. Sem `box`, usa a imagem inteira."""
    if entrada.espaco != preparo.espaco:
        raise ValueError(f"A imagem está em {entrada.espaco}, mas o modelo espera {preparo.espaco}")
    redim = entrada.imagem.resize((tamanho, tamanho), Image.BILINEAR, box=box)
    arr = (np.asarray(redim, dtype=np.float32) / 255.0 - preparo.media) / preparo.desvio
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def mascara_para_tensor(mascara: Image.Image, tamanho: int, box=None) -> torch.Tensor:
    """Máscara 0/255 -> tensor (1, tamanho, tamanho) com 0.0/1.0 (vizinho mais próximo)."""
    redim = mascara.resize((tamanho, tamanho), Image.NEAREST, box=box)
    return torch.from_numpy((np.asarray(redim) > 127).astype(np.float32))[None]


def calcular_normalizacao(chaves: list[str], espaco: str, tamanho: int) -> tuple[list[float], list[float]]:
    """Média e desvio padrão de cada canal (0-1), após o redimensionamento e sem aumento."""

    def somar(chave: str) -> tuple[np.ndarray, np.ndarray]:
        imagem = carregar_par(chave, espaco)[0].imagem.resize((tamanho, tamanho), Image.BILINEAR)
        v = np.asarray(imagem).reshape(-1, 3).astype(np.int64)
        return v.sum(0), (v * v).sum(0)

    with ThreadPoolExecutor(4) as executor:
        somas, quadrados = (sum(parcelas) for parcelas in zip(*executor.map(somar, chaves)))
    n = len(chaves) * tamanho * tamanho
    media = somas / n
    desvio = np.sqrt(quadrados / n - media**2)
    return (media / 255).tolist(), (desvio / 255).tolist()


def aumentar(entrada: Entrada, mascara, tamanho: int, preparo: Preparo, rng: np.random.Generator):
    """Recorte e espelhamento iguais na imagem e na máscara; brilho/contraste só na imagem.

    Matiz e saturação não recebem aumento, porque a cor faz parte do que define a classe.
    Os sorteios são os mesmos em RGB e HSV. Em RGB, brilho/contraste mudam os três
    canais (como sempre); em HSV, só o V, e o H e o S ficam intactos.
    """
    larg, alt = entrada.imagem.size
    escala, razao = rng.uniform(0.5, 1.0), np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
    w = larg * min(1.0, np.sqrt(escala * razao))
    h = alt * min(1.0, np.sqrt(escala / razao))
    x0, y0 = rng.uniform(0, larg - w), rng.uniform(0, alt - h)
    box = (x0, y0, min(larg, x0 + w), min(alt, y0 + h))

    x = imagem_para_tensor(entrada, tamanho, preparo, box)
    y = mascara_para_tensor(mascara, tamanho, box)
    if rng.random() < 0.5:
        x, y = x.flip(-1), y.flip(-1)

    canais = slice(2, 3) if preparo.espaco == "hsv" else slice(0, 3)
    media = torch.from_numpy(preparo.media)[canais, None, None]
    desvio = torch.from_numpy(preparo.desvio)[canais, None, None]
    cor = (x[canais] * desvio + media) * float(rng.uniform(0.8, 1.2))
    centro = cor.mean()
    cor = ((cor - centro) * float(rng.uniform(0.8, 1.2)) + centro).clamp(0, 1)
    x[canais] = (cor - media) / desvio
    return x, y


class VerdurasDataset(Dataset):
    """Recebe (época, i) ou, com lotes balanceados, (época, i, posição na época).

    O aumento só depende da seed e desses números. Com a posição, uma imagem
    repetida na mesma época recebe outro aumento.
    """

    def __init__(self, chaves: list[str], tamanho: int, seed: int, treino: bool, preparo: Preparo = Preparo()):
        self.chaves, self.tamanho, self.seed, self.treino = chaves, tamanho, seed, treino
        self.preparo = preparo

    def __len__(self) -> int:
        return len(self.chaves)

    def __getitem__(self, indice: tuple[int, ...]):
        entrada, mascara = carregar_par(self.chaves[indice[1]], self.preparo.espaco)
        if self.treino:
            rng = np.random.default_rng([self.seed, *indice])
            return aumentar(entrada, mascara, self.tamanho, self.preparo, rng)
        return imagem_para_tensor(entrada, self.tamanho, self.preparo), mascara_para_tensor(mascara, self.tamanho)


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


def separar_grupos(chaves: list[str], dataset_dir: Path = DEFAULT_DATASET_DIR) -> tuple[list[int], list[int]]:
    """Índices das chaves de treino com e sem verdura, segundo train/imagens_com_verduras.txt.

    Só classifica as chaves recebidas e confere cada uma com a sua máscara binária.
    """
    lista = (dataset_dir / "train" / "imagens_com_verduras.txt").read_text(encoding="utf-8")
    com_verdura = {f"train/{nome}" for nome in lista.split()}

    def mascara_tem_verdura(chave: str) -> bool:
        pasta, nome = chave.split("/")
        with Image.open(dataset_dir / pasta / "masks_binarias_verduras" / f"{nome}.png") as msk:
            return msk.getbbox() is not None  # None = todos os pixels são 0

    with ThreadPoolExecutor(4) as executor:
        nas_mascaras = list(executor.map(mascara_tem_verdura, chaves))
    diferentes = [c for c, tem in zip(chaves, nas_mascaras) if (c in com_verdura) != tem]
    if diferentes:
        raise ValueError(f"imagens_com_verduras.txt não bate com as máscaras: {diferentes[:5]}")
    com = [i for i, c in enumerate(chaves) if c in com_verdura]
    sem = [i for i, c in enumerate(chaves) if c not in com_verdura]
    return com, sem


class AmostradorBalanceado(Sampler):
    """Cada lote tem metade de imagens com verdura e metade sem.

    Cada grupo fornece metade das imagens da época. Um grupo maior do que isso usa só
    uma parte; um menor repete algumas. Os sorteios só dependem de (seed, época).
    Isso não equilibra os pixels: mesmo nas imagens com verdura, em geral a maioria
    deles é resto. Desse desequilíbrio quem cuida é a loss BCE + Dice.
    """

    def __init__(self, com: list[int], sem: list[int], lote: int, seed: int):
        if lote % 2 or not com or not sem:
            raise ValueError("O balanceamento precisa de lote par e de imagens com e sem verdura")
        self.grupos, self.metade, self.seed, self.epoca = (com, sem), lote // 2, seed, 0
        self.lotes = (len(com) + len(sem)) // lote

    def __len__(self) -> int:
        return self.lotes * self.metade * 2

    def _sortear(self, grupo: list[int], rng: np.random.Generator) -> np.ndarray:
        """Matriz (lotes, metade): em cada linha, as imagens deste grupo em um lote."""
        copias, extras = divmod(self.lotes * self.metade, len(grupo))
        vezes = np.full(len(grupo), copias)
        vezes[:extras] += 1
        itens = np.repeat(rng.permutation(grupo), vezes)
        # Cópias vizinhas em `itens` caem em linhas (lotes) diferentes. Só há repetição
        # em um lote se o grupo tiver menos imagens do que as vagas dele no lote.
        return rng.permutation(itens.reshape(self.metade, self.lotes).T)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoca])
        lotes = np.concatenate([self._sortear(grupo, rng) for grupo in self.grupos], axis=1)
        ordem = rng.permuted(lotes, axis=1).ravel()
        return iter([(self.epoca, int(i), posicao) for posicao, i in enumerate(ordem)])
