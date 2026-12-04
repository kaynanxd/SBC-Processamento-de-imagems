"""Treina o modelo de segmentação de verduras verdes.

Novo treino:  python -m segmentacao.treinar --saida runs/pasta_nova --espaco hsv --balancear
Retomar:      python -m segmentacao.treinar --retomar runs/pasta_nova/last.pt
Teste rápido: python -m segmentacao.treinar --saida runs/smoke --limite 32 --epocas 2

O conjunto de teste nunca é lido aqui: best.pt é escolhido pelo IoU de validação.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from segmentacao.dados import (
    AmostradorBalanceado,
    AmostradorPorEpoca,
    VerdurasDataset,
    calcular_normalizacao,
    completar_config,
    preparo_da_config,
    separar_grupos,
)
from segmentacao.modelo import (
    contar,
    criar_modelo,
    escolher_dispositivo,
    iou_dice,
    loss_bce_dice,
    nome_do_dispositivo,
)
from segmentacao.splits import ler_split


def ler_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treino da U-Net ResNet34")
    destino = p.add_mutually_exclusive_group(required=True)
    destino.add_argument("--saida", type=Path, help="pasta nova para o treino")
    destino.add_argument("--retomar", type=Path, help="caminho do last.pt (usa a configuração salva nele)")
    p.add_argument("--espaco", choices=("rgb", "hsv"), help="entrada do modelo (padrão: rgb)")
    p.add_argument("--balancear", action="store_true", help="metade de cada lote com verdura e metade sem")
    p.add_argument("--epocas", type=int, default=20)
    p.add_argument("--lote", type=int, default=8)
    p.add_argument("--tamanho", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limite", type=int, default=0, help="limita as imagens de treino e de val (smoke)")
    p.add_argument("--workers", type=int, default=4, help="pode mudar ao retomar")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "dml", "cpu"), help="pode mudar ao retomar")
    p.add_argument("--parar-apos", type=int, default=0, help="para após N épocas nesta execução (testa a retomada)")
    return p.parse_args()


def hash_splits(train: list[str], val: list[str]) -> str:
    return hashlib.sha1("\n".join(["train", *train, "val", *val]).encode()).hexdigest()


def salvar_atomico(estado: dict, destino: Path) -> None:
    """Grava em arquivo temporário e troca no fim; uma queda não corrompe o checkpoint."""
    tmp = destino.with_suffix(".tmp")
    torch.save(estado, tmp)
    # No Windows, a troca falha enquanto outro processo (ex.: inferência) lê o arquivo.
    for tentativa in range(60):
        try:
            os.replace(tmp, destino)
            return
        except PermissionError:
            if tentativa == 59:
                raise
            time.sleep(1)


def salvar_csv(historico: list[dict], destino: Path) -> None:
    """Recria o CSV do histórico do checkpoint, então retomar não duplica linhas."""
    try:
        with destino.open("w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=list(historico[0]))
            escritor.writeheader()
            escritor.writerows(historico)
    except PermissionError:  # ex.: aberto no Excel; a próxima época regrava tudo
        print(f"Aviso: não foi possível gravar {destino}; o histórico está no last.pt", flush=True)


def para_cpu(obj):
    """Copia tensores para a CPU, para o checkpoint abrir em qualquer dispositivo."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: para_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [para_cpu(v) for v in obj]
    return obj


def lr_no_passo(passo: int, total: int, aquecimento: int, lr: float) -> float:
    """Aquecimento linear e depois cosseno. Só depende do passo, então não há estado a salvar."""
    if passo < aquecimento:
        return lr * (passo + 1) / aquecimento
    progresso = (passo - aquecimento) / max(1, total - aquecimento)
    return lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progresso)))


@torch.no_grad()
def validar(modelo, loader, device) -> tuple[float, float, float]:
    """Loss média (lotes ponderados pelo tamanho) e IoU/Dice na resolução de entrada."""
    modelo.eval()
    soma, n, totais = 0.0, 0, np.zeros(3, dtype=np.int64)
    for x, y in loader:
        logits = modelo(x.to(device))
        soma += loss_bce_dice(logits, y.to(device)).item() * len(x)
        n += len(x)
        totais += contar(logits.cpu() > 0, y > 0.5)
    iou, dice = iou_dice(*totais.tolist())
    return soma / n, iou, dice


def main() -> None:
    args = ler_argumentos()
    estado = None
    if args.retomar:
        estado = torch.load(args.retomar, map_location="cpu", weights_only=True)
        cfg, saida = completar_config(estado["config"]), args.retomar.parent
        if args.espaco not in (None, cfg["espaco"]) or (args.balancear and not cfg["balanceado"]):
            sys.exit(f"O treino salvo usa espaco={cfg['espaco']} e balanceado={cfg['balanceado']}; isso não muda.")
    else:
        saida = args.saida
        if (saida / "last.pt").exists():
            sys.exit(f"{saida} já tem um treino. Use --retomar {saida / 'last.pt'} ou outra pasta.")
        saida.mkdir(parents=True, exist_ok=True)
        cfg = {k: getattr(args, k) for k in ("epocas", "lote", "tamanho", "lr", "weight_decay", "seed", "limite")}
        cfg.update(espaco=args.espaco or "rgb", balanceado=args.balancear)

    chaves_train, chaves_val = ler_split("train"), ler_split("val")
    if cfg["limite"]:
        sorteio = random.Random(cfg["seed"])
        chaves_train = sorteio.sample(chaves_train, min(cfg["limite"], len(chaves_train)))
        chaves_val = sorteio.sample(chaves_val, min(cfg["limite"], len(chaves_val)))
    assinatura = hash_splits(chaves_train, chaves_val)
    if estado is None:
        cfg.update(modelo="unet_resnet34_imagenet", splits_sha1=assinatura)
    elif cfg["splits_sha1"] != assinatura:
        sys.exit("Os splits mudaram desde o checkpoint; retomar misturaria treino e validação.")

    device = escolher_dispositivo(args.device)
    if cfg["espaco"] == "hsv" and estado is None:
        # Só as imagens de treino, e todas elas, mesmo com --limite.
        print("Calculando a média e o desvio do HSV no treino...", flush=True)
        cfg["media"], cfg["desvio"] = calcular_normalizacao(ler_split("train"), "hsv", cfg["tamanho"])
    cfg = completar_config(cfg)
    torch.manual_seed(cfg["seed"])
    modelo = criar_modelo(pre_treinado=estado is None)
    if estado:
        modelo.load_state_dict(estado["modelo"])
    modelo.to(device)
    # foreach=False: foi esta versão do AdamW que conferimos contra a CPU no DirectML.
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
    historico, melhor_iou, inicio = [], -1.0, 0
    if estado:
        otimizador.load_state_dict(estado["otimizador"])
        historico, melhor_iou, inicio = estado["historico"], estado["melhor_iou"], estado["epoca"]
        torch.set_rng_state(estado["rng_torch"])

    preparo = preparo_da_config(cfg)
    ds_train = VerdurasDataset(chaves_train, cfg["tamanho"], cfg["seed"], treino=True, preparo=preparo)
    ds_val = VerdurasDataset(chaves_val, cfg["tamanho"], cfg["seed"], treino=False, preparo=preparo)
    if cfg["balanceado"]:
        com, sem = separar_grupos(chaves_train)
        print(f"lotes balanceados: {len(com)} imagens com verdura e {len(sem)} sem", flush=True)
        amostrador = AmostradorBalanceado(com, sem, cfg["lote"], cfg["seed"])
    else:
        amostrador = AmostradorPorEpoca(len(ds_train), cfg["seed"], embaralhar=True)
    opcoes = dict(batch_size=cfg["lote"], num_workers=args.workers, persistent_workers=args.workers > 0)
    loader_train = DataLoader(ds_train, sampler=amostrador, drop_last=True, **opcoes)
    loader_val = DataLoader(ds_val, sampler=AmostradorPorEpoca(len(ds_val), cfg["seed"], False), **opcoes)
    if not len(loader_train):
        sys.exit("Menos imagens de treino do que o tamanho do lote.")

    passos = len(loader_train)
    total, aquecimento = cfg["epocas"] * passos, max(1, passos // 2)
    (saida / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(
        f"pid={os.getpid()} device={device} ({nome_do_dispositivo(device)}) "
        f"torch={torch.__version__} saida={saida}",
        flush=True,
    )
    print(f"config={json.dumps(cfg)}", flush=True)
    print(
        f"treino={len(ds_train)} val={len(ds_val)} passos/época={passos} "
        f"épocas concluídas={inicio}/{cfg['epocas']}",
        flush=True,
    )

    fim = min(cfg["epocas"], inicio + args.parar_apos) if args.parar_apos else cfg["epocas"]
    for epoca in range(inicio, fim):
        t0, espera, soma = time.time(), 0.0, 0.0
        amostrador.epoca = epoca
        modelo.train()
        t_dados = time.time()
        for i, (x, y) in enumerate(loader_train):
            espera += time.time() - t_dados
            x, y = x.to(device), y.to(device)
            if epoca == inicio and i == 0:
                tipos = {t.device.type for t in (*modelo.parameters(), *modelo.buffers(), x, y)}
                if tipos != {device.type}:
                    sys.exit(f"Esperava tudo em {device.type}, mas há tensores em {tipos}.")
                print(f"parâmetros, buffers e primeiro lote em {x.device}", flush=True)
            lr = lr_no_passo(epoca * passos + i, total, aquecimento, cfg["lr"])
            for grupo in otimizador.param_groups:
                grupo["lr"] = lr
            otimizador.zero_grad()
            loss = loss_bce_dice(modelo(x), y)
            valor = loss.item()
            if not math.isfinite(valor):
                sys.exit(f"Loss não finita na época {epoca + 1}, passo {i + 1}. Último checkpoint preservado.")
            loss.backward()
            otimizador.step()
            soma += valor
            if (i + 1) % 50 == 0:
                print(
                    f"  época {epoca + 1} passo {i + 1}/{passos} loss={soma / (i + 1):.4f} lr={lr:.2e} "
                    f"{(time.time() - t0) / (i + 1):.2f}s/passo (espera de dados {espera / (i + 1):.2f}s)",
                    flush=True,
                )
            t_dados = time.time()

        val_loss, val_iou, val_dice = validar(modelo, loader_val, device)
        linha = {
            "epoca": epoca + 1,
            "train_loss": soma / passos,
            "val_loss": val_loss,
            "val_iou": val_iou,
            "val_dice": val_dice,
            "lr_final": lr,
            "segundos": round(time.time() - t0, 1),
        }
        historico.append(linha)
        melhorou = val_iou > melhor_iou
        melhor_iou = max(melhor_iou, val_iou)

        comum = {
            "modelo": para_cpu(modelo.state_dict()),
            "config": cfg,
            "epoca": epoca + 1,
            "melhor_iou": melhor_iou,
        }
        if melhorou:
            salvar_atomico({**comum, "metricas_val": linha}, saida / "best.pt")
        salvar_atomico(
            {
                **comum,
                "otimizador": para_cpu(otimizador.state_dict()),
                "historico": historico,
                "rng_torch": torch.get_rng_state(),
            },
            saida / "last.pt",
        )
        salvar_csv(historico, saida / "metricas.csv")
        print(
            f"época {epoca + 1}/{cfg['epocas']} train_loss={linha['train_loss']:.4f} val_loss={val_loss:.4f} "
            f"val_iou={val_iou:.4f} val_dice={val_dice:.4f} {linha['segundos']:.0f}s"
            f"{' *melhor*' if melhorou else ''}",
            flush=True,
        )

    print("TREINO CONCLUÍDO" if fim == cfg["epocas"] else f"PARADO após a época {fim} (--parar-apos)", flush=True)


if __name__ == "__main__":
    main()
