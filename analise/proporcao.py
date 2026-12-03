# pesquisar sobre a biblioteca argparse
import argparse
import csv
from pathlib import Path

import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from segmentacao.dados import carregar_par
from segmentacao.inferir import carregar_modelo, prever
from segmentacao.modelo import escolher_dispositivo, iou_dice
from segmentacao.splits import ler_split

COLUNAS = ["chave", "prop_ref", "prop_pred", "erro", "erro_abs", "tp", "fp", "fn"]

def main() -> None:
    p = argparse.ArgumentParser(description="Estimativa da proporção de verduras por imagem")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--limite", type=int, default=0, help="só as N primeiras imagens (0 = todas)")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "dml", "cpu"))
    args = p.parse_args()

    device = escolher_dispositivo(args.device)
    modelo, cfg, info = carregar_modelo(args.checkpoint, device)
    if args.split == "test" and info["tipo"] != "final":
        p.error(f"o checkpoint é '{info['tipo']}'; o teste fica reservado para o final. Use --split val.")

    chaves = ler_split(args.split)
    if args.limite:
        chaves = chaves[: args.limite]

    linhas = []
    for chave in tqdm(chaves, desc=f"Proporção ({cfg['espaco']}, {args.split})", unit="img"):
        entrada, mascara = carregar_par(chave, cfg["espaco"])
        real = np.asarray(mascara) > 127
        pred, _ = prever(modelo, entrada, cfg, device)
        prop_ref, prop_pred = float(real.mean()), float(pred.mean())
        linhas.append(
            {
                "chave": chave,
                "prop_ref": prop_ref,
                "prop_pred": prop_pred,
                "erro": prop_pred - prop_ref,
                "erro_abs": abs(prop_pred - prop_ref),
                "tp": int((pred & real).sum()),
                "fp": int((pred & ~real).sum()),
                "fn": int((~pred & real).sum()),
            }
        )

    
    nome_pasta = f"analise_{args.split}_{info['tipo']}_ep{info['epoca_do_checkpoint']}"
    if args.limite:
        nome_pasta += f"_limite{args.limite}"
    destino = args.checkpoint.parent / nome_pasta
    destino.mkdir(exist_ok=True)
    with (destino / "proporcoes.csv").open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS)
        escritor.writeheader()
        escritor.writerows(linhas)

    
    iou, dice = iou_dice(*(sum(l[k] for l in linhas) for k in ("tp", "fp", "fn")))
    mae = float(np.mean([l["erro_abs"] for l in linhas]))
    print(f"{len(linhas)} imagens | MAE = {100 * mae:.3f} p.p. | IoU = {iou:.4f} | Dice = {dice:.4f}")
    print(f"CSV salvo em: {destino / 'proporcoes.csv'}")

if __name__ == "__main__":
    main()