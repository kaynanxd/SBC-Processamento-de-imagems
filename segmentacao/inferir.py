"""Verifica a inferência em imagens fora do treino, na resolução original.

Durante o treino: python -m segmentacao.inferir --checkpoint runs/unet_r34/best.pt --split val
Ao terminar:      python -m segmentacao.inferir --checkpoint runs/unet_r34/best.pt --split test
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from segmentacao.dados import (
    Entrada,
    carregar_par,
    completar_config,
    imagem_para_tensor,
    mascara_para_tensor,
    preparo_da_config,
)
from segmentacao.modelo import contar, criar_modelo, escolher_dispositivo, iou_dice
from segmentacao.splits import ler_split


def carregar_modelo(checkpoint: Path, device):
    """Carrega os pesos e descobre se o checkpoint é smoke, parcial ou final."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    modelo = criar_modelo(pre_treinado=False)
    modelo.load_state_dict(ck["modelo"])
    modelo.to(device).eval()

    cfg = completar_config(ck["config"])
    # best.pt pode ser de uma época anterior; quem diz se o treino acabou é o last.pt.
    ultimo = checkpoint.parent / "last.pt"
    feitas = ck["epoca"]
    if ultimo.exists():
        feitas = torch.load(ultimo, map_location="cpu", weights_only=True)["epoca"]
    tipo = "smoke" if cfg["limite"] else ("final" if feitas >= cfg["epocas"] else "parcial")
    info = {
        "checkpoint": str(checkpoint),
        "tipo": tipo,
        "espaco": cfg["espaco"],
        "balanceado": cfg["balanceado"],
        "epoca_do_checkpoint": ck["epoca"],
        "epocas_concluidas": feitas,
        "epocas_planejadas": cfg["epocas"],
    }
    return modelo, cfg, info


@torch.no_grad()
def prever(modelo, entrada: Entrada, cfg: dict, device) -> tuple[np.ndarray, torch.Tensor]:
    """Retorna a máscara booleana (H, W) no tamanho original e os logits na entrada do modelo.

    Dá erro se a entrada (RGB ou HSV) não for a da config do checkpoint.
    """
    x = imagem_para_tensor(entrada, cfg["tamanho"], preparo_da_config(cfg))
    logits = modelo(x[None].to(device)).cpu()
    larg, alt = entrada.imagem.size
    ampliado = F.interpolate(logits, size=(alt, larg), mode="bilinear", align_corners=False)
    return (ampliado[0, 0] > 0).numpy(), logits


def montar_overlay(foto: Image.Image, real: np.ndarray, pred: np.ndarray, altura: int = 320) -> Image.Image:
    """Painel lado a lado: foto RGB | gabarito (verde) | predição (vermelho)."""
    base = np.asarray(foto, dtype=np.float32)
    paineis = [foto]
    for mascara, cor in ((real, (0, 255, 0)), (pred, (255, 0, 0))):
        painel = base.copy()
        painel[mascara] = 0.5 * painel[mascara] + 0.5 * np.array(cor, dtype=np.float32)
        paineis.append(Image.fromarray(painel.astype(np.uint8)))
    largura = max(1, round(foto.width * altura / foto.height))
    saida = Image.new("RGB", (3 * largura + 20, altura), "white")
    for k, painel in enumerate(paineis):
        saida.paste(painel.resize((largura, altura), Image.BILINEAR), (k * (largura + 10), 0))
    return saida


def escolher_exemplos(chaves: list[str], total: int, seed: int) -> set[str]:
    """Sorteia exemplos com seed fixa, sem olhar as predições (3/4 com verdura)."""
    com, sem = [], []
    for chave in np.random.default_rng(seed).permutation(sorted(chaves)).tolist():
        (com if np.asarray(carregar_par(chave)[1]).any() else sem).append(chave)
        if len(com) >= total and len(sem) >= total:
            break
    n_com = round(total * 0.75)
    return set(com[:n_com] + sem[: total - n_com])


def main() -> None:
    p = argparse.ArgumentParser(description="Verificação da inferência")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val", help="'test' só com o checkpoint final")
    p.add_argument("--espaco", choices=("rgb", "hsv"), help="opcional: dá erro se não for o do checkpoint")
    p.add_argument("--exemplos", type=int, default=8)
    p.add_argument("--salvar-mascaras", action="store_true", help="salva todas as máscaras preditas em mascaras/")
    p.add_argument("--limite", type=int, default=0, help="avalia só as N primeiras imagens (0 = todas)")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "dml", "cpu"))
    args = p.parse_args()

    device = escolher_dispositivo(args.device)
    modelo, cfg, info = carregar_modelo(args.checkpoint, device)
    if args.espaco not in (None, cfg["espaco"]):
        p.error(f"o checkpoint foi treinado com {cfg['espaco']}, não com {args.espaco}.")
    if args.split == "test" and info["tipo"] != "final":
        p.error(f"o checkpoint é '{info['tipo']}'; o teste fica reservado para o final. Use --split val.")
    chaves = ler_split(args.split)
    if args.limite:
        chaves = chaves[: args.limite]
    exemplos = escolher_exemplos(chaves, args.exemplos, cfg["seed"])
    nome_pasta = f"inferencia_{args.split}_{info['tipo']}_ep{info['epoca_do_checkpoint']}"
    if args.limite:  # não sobrescreve o resultado do conjunto inteiro
        nome_pasta += f"_limite{args.limite}"
    destino = args.checkpoint.parent / nome_pasta
    destino.mkdir(exist_ok=True)
    pasta_mascaras = destino / "mascaras"
    if args.salvar_mascaras:
        pasta_mascaras.mkdir(exist_ok=True)

    pix_original, pix_entrada = np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64)
    for chave in chaves:
        entrada, mascara = carregar_par(chave, cfg["espaco"])
        real = np.asarray(mascara) > 127
        pred, logits = prever(modelo, entrada, cfg, device)
        if pred.shape != (entrada.imagem.height, entrada.imagem.width) or pred.shape != real.shape:
            raise RuntimeError(f"{chave}: predição {pred.shape}, gabarito {real.shape}")
        pix_original += contar(torch.from_numpy(pred), torch.from_numpy(real))
        pix_entrada += contar(logits[0] > 0, mascara_para_tensor(mascara, cfg["tamanho"]) > 0.5)
        if args.salvar_mascaras or chave in exemplos:
            mascara_img = Image.fromarray(pred.astype(np.uint8) * 255)
        if args.salvar_mascaras:
            mascara_img.save(pasta_mascaras / f"{chave.split('/')[1]}.png")
        if chave in exemplos:
            nome = chave.replace("/", "_")
            foto = carregar_par(chave, "rgb")[0].imagem  # o overlay sempre usa a foto original
            montar_overlay(foto, real, pred).save(destino / f"{nome}_overlay.png")
            mascara_img.save(destino / f"{nome}_pred.png")

    iou_orig, dice_orig = iou_dice(*pix_original.tolist())
    iou_ent, dice_ent = iou_dice(*pix_entrada.tolist())
    resultado = {
        **info,
        "split": args.split,
        "imagens": len(chaves),
        "device": str(device),
        "resolucao_original": {"iou": iou_orig, "dice": dice_orig},
        "resolucao_de_entrada": {"iou": iou_ent, "dice": dice_ent},
    }
    texto = json.dumps(resultado, indent=2, ensure_ascii=False)
    (destino / "metricas.json").write_text(texto, encoding="utf-8")
    print(texto)
    print(f"As {len(chaves)} predições têm o tamanho da imagem original. Overlays: {destino}")
    if args.salvar_mascaras:
        print(f"Todas as máscaras foram salvas em: {pasta_mascaras}")


if __name__ == "__main__":
    main()
