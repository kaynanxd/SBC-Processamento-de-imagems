"""Gera splits reprodutíveis, sem duplicatas detectadas pelo método entre eles.

Não altera o dataset.

- test: todo o split oficial `validation` (não é usado no treino nem na seleção);
- train/val: divisão do `train` oficial, estratificada e por grupo de duplicatas detectadas;
- excluidas: imagens do `train` oficial agrupadas pelo método com alguma do teste.

Uso: python -m segmentacao.splits
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import random

import numpy as np
from PIL import Image

from scripts.utils import DEFAULT_DATASET_DIR, listar_imagens

SEED = 42
FRACAO_VAL = 0.12
# Limiares folgados de propósito: agrupar demais só custa algumas imagens de
# treino, enquanto agrupar de menos causa vazamento. Em uma amostra vista à mão,
# havia duplicatas reais até ~20 e falsos positivos a partir de ~15 (as faixas se
# misturam), então parte das exclusões é só precaução. Recortes fortes e rotações
# podem escapar.
MAX_DHASH = 16
MAX_DIF_MINIATURA = 22.0
PASTA_SPLITS = Path(__file__).resolve().parent / "splits"
_BITS = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def ler_split(nome: str) -> list[str]:
    """Lê os itens 'pasta/id' de segmentacao/splits/<nome>.txt."""
    return (PASTA_SPLITS / f"{nome}.txt").read_text(encoding="utf-8").split()


def _dhash(cinza: np.ndarray) -> np.ndarray:
    return np.packbits((cinza[:, 1:] > cinza[:, :-1]).ravel())


def _assinatura(caminho: Path):
    with Image.open(caminho) as img:
        img = img.convert("RGB")
    sha = hashlib.sha1(str(img.size).encode() + img.tobytes()).hexdigest()
    mini = np.asarray(img.resize((16, 16), Image.BILINEAR)).astype(np.float32)
    cinza = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR)).astype(int)
    return sha, _dhash(cinza), _dhash(cinza[:, ::-1]), mini


def encontrar_duplicatas(caminhos: list[Path]) -> list[tuple[int, int, str]]:
    """Retorna pares (i, j, tipo): 'exata' (mesmos pixels) ou 'quase' (inclui espelhadas)."""
    with ThreadPoolExecutor(8) as executor:
        shas, hashes, espelhados, minis = zip(*executor.map(_assinatura, caminhos))
    hashes, minis = np.stack(hashes), np.stack(minis)

    pares = []
    for i in range(len(caminhos)):
        resto = slice(i + 1, None)
        perto = np.zeros(len(caminhos) - i - 1, dtype=bool)
        for h, mini in ((hashes[i], minis[i]), (espelhados[i], minis[i][:, ::-1])):
            candidatos = _BITS[hashes[resto] ^ h].sum(1) <= MAX_DHASH
            idx = np.flatnonzero(candidatos)
            dif = np.abs(minis[resto][idx] - mini).mean((1, 2, 3))
            perto[idx[dif < MAX_DIF_MINIATURA]] = True
        for j in range(i + 1, len(caminhos)):
            if shas[i] == shas[j]:
                pares.append((i, j, "exata"))
            elif perto[j - i - 1]:
                pares.append((i, j, "quase"))
    return pares


def gerar_splits(dataset_dir: Path = DEFAULT_DATASET_DIR) -> dict[str, int]:
    caminhos = [p for s in ("train", "validation") for p in listar_imagens(dataset_dir / s / "images")]
    chaves = [f"{p.parent.parent.name}/{p.stem}" for p in caminhos]
    pares = encontrar_duplicatas(caminhos)

    # Union-find: duplicatas detectadas (inclusive transitivas) ficam no mesmo grupo.
    pai = list(range(len(chaves)))

    def raiz(i: int) -> int:
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    for i, j, _ in pares:
        pai[raiz(j)] = raiz(i)
    grupos = defaultdict(list)
    for i, chave in enumerate(chaves):
        grupos[raiz(i)].append(chave)

    com_verdura = set((dataset_dir / "train" / "imagens_com_verduras.txt").read_text(encoding="utf-8").split())
    test = [c for c in chaves if c.startswith("validation/")]
    excluidas, estratos = [], {True: [], False: []}
    for grupo in grupos.values():
        do_treino = [c for c in grupo if c.startswith("train/")]
        do_teste = [c for c in grupo if c.startswith("validation/")]
        if do_teste:
            excluidas += [f"{c}\tduplicata_de={','.join(do_teste)}" for c in do_treino]
        elif do_treino:
            estratos[any(c.split("/")[1] in com_verdura for c in do_treino)].append(do_treino)

    rng = random.Random(SEED)
    train, val = [], []
    for lista in (estratos[True], estratos[False]):
        lista.sort()
        rng.shuffle(lista)
        alvo, usados = FRACAO_VAL * sum(map(len, lista)), 0
        for grupo in lista:
            if usados < alvo:
                val += grupo
                usados += len(grupo)
            else:
                train += grupo

    PASTA_SPLITS.mkdir(exist_ok=True)
    resultado = {"train": train, "val": val, "test": test, "excluidas": excluidas}
    for nome, itens in resultado.items():
        texto = "\n".join(sorted(itens)) + "\n"
        (PASTA_SPLITS / f"{nome}.txt").write_text(texto, encoding="utf-8", newline="\n")

    # Verificação final: nenhum par conhecido pode cruzar dois splits.
    de = {c: n for n in ("train", "val", "test") for c in resultado[n]}
    assert len(de) == len(train) + len(val) + len(test), "splits se sobrepõem"
    vazados = [(chaves[i], chaves[j]) for i, j, _ in pares
               if chaves[i] in de and chaves[j] in de and de[chaves[i]] != de[chaves[j]]]
    assert not vazados, f"duplicatas em splits diferentes: {vazados[:5]}"

    cruzam = [tipo for i, j, tipo in pares if chaves[i].split("/")[0] != chaves[j].split("/")[0]]
    resumo = {nome: len(itens) for nome, itens in resultado.items()}
    resumo["pares_exatos"] = sum(t == "exata" for *_, t in pares)
    resumo["pares_quase"] = sum(t == "quase" for *_, t in pares)
    resumo["pares_entre_splits_oficiais_exatos"] = cruzam.count("exata")
    resumo["pares_entre_splits_oficiais_quase"] = cruzam.count("quase")
    resumo["pares_entre_splits_finais"] = len(vazados)
    return resumo


if __name__ == "__main__":
    for nome, valor in gerar_splits().items():
        print(f"{nome}: {valor}")
