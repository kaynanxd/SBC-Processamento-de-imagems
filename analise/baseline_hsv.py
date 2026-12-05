import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image 
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analise.overlays import escolher_casos, salvar_overlay
from analise.proporcao import linha_metricas, salvar_csv
from segmentacao.dados import carregar_par
from segmentacao.modelo import iou_dice
from segmentacao.splits import ler_split


def segmentar(hsv, h_min, h_max, s_min, v_min):
    h = hsv[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]

    return (
        (h >= h_min) & (h <= h_max) &
        (s >= s_min) & (v >= v_min)
    )


def carregar(chave):
    entrada, mascara = carregar_par(chave, "hsv")
    return np.asarray(entrada.imagem), np.asarray(mascara) > 127


def calibrar(chaves):
    rng = np.random.default_rng(0)

    pixels = []
    rotulos = []

    for chave in tqdm(chaves, desc="Calibrando", unit="img"):
        hsv, real = carregar(chave)
        indices = rng.choice(real.size, min(2000, real.size), replace=False)
        pixels.append(hsv.reshape(-1, 3)[indices])
        rotulos.append(real.ravel()[indices])

    pixels = np.concatenate(pixels)
    real = np.concatenate(rotulos)

    melhor_iou = -1
    melhores_parametros = {}

    for h_min in range(40, 101, 10):
        for h_max in range(70, 131, 10):
            if h_min >= h_max:
                continue
            for s_min in range(0, 121, 30):
                for v_min in range(0, 121, 30):
                    pred = segmentar(pixels, h_min, h_max, s_min, v_min)
                    tp = int((pred & real).sum())
                    fp = int((pred & ~real).sum())
                    fn = int((~pred & real).sum())
                    iou, _ = iou_dice(tp, fp, fn)

                    if iou > melhor_iou:
                        melhor_iou = iou
                        melhores_parametros = {
                            "h_min": h_min, "h_max": h_max,
                            "s_min": s_min, "v_min": v_min,
                            "iou_val": float(iou),
                        }

    return melhores_parametros


def main():
    parser = argparse.ArgumentParser(
        description="Baseline clássico: segmentação de vegetais por limiares HSV"
    )
    parser.add_argument("--saida", type=Path, default=Path("runs/baseline_hsv"))
    parser.add_argument("--limite", type=int, default=0, help="só as N primeiras imagens do test (0 = todas)")
    parser.add_argument("--overlays", type=int, default=6, help="N melhores e N piores casos (0 = não gera)")
    args = parser.parse_args()

    pasta = args.saida / "mascaras_test"
    pasta.mkdir(parents=True, exist_ok=True)

    parametros = calibrar(ler_split("val"))
    (args.saida / "parametros.json").write_text(json.dumps(parametros, indent=2), encoding="utf-8")
    print("Parâmetros:", parametros)

    limiares = (parametros["h_min"], parametros["h_max"], parametros["s_min"], parametros["v_min"])

    chaves = ler_split("test")
    if args.limite > 0:
        chaves = chaves[: args.limite]

    resultados = []
    for chave in tqdm(chaves, desc="Testando", unit="img"):
        inicio = time.perf_counter()
        hsv, real = carregar(chave)
        pred = segmentar(hsv, *limiares)
        tempo_ms = (time.perf_counter() - inicio) * 1000

        Image.fromarray((pred * 255).astype(np.uint8)).save(pasta / (chave.replace("/", "_") + ".png"))
        resultados.append(linha_metricas(chave, real, pred, tempo_ms))

    salvar_csv(resultados, args.saida / "proporcoes.csv")

    if args.overlays > 0:
        destino = args.saida / "overlays"
        destino.mkdir(exist_ok=True)
        casos = escolher_casos(pd.DataFrame(resultados), args.overlays)
        for rotulo, lista in casos.items():
            for k, chave in enumerate(lista, start=1):
                hsv, real = carregar(chave)
                salvar_overlay(destino, rotulo, k, chave, real, segmentar(hsv, *limiares))
        print(f"Overlays salvos em: {destino}")

    iou, dice = iou_dice(*(sum(r[k] for r in resultados) for k in ("tp", "fp", "fn")))
    mae = float(np.mean([r["erro_abs"] for r in resultados]))
    print(f"{len(resultados)} imagens | MAE = {100 * mae:.3f} p.p. | IoU = {iou:.4f} | Dice = {dice:.4f}")
    print(f"Resultados salvos em: {args.saida}")


if __name__ == "__main__":
    main()