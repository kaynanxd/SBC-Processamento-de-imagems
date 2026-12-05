import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from segmentacao.dados import carregar_par
from segmentacao.inferir import carregar_modelo, montar_overlay, prever
from segmentacao.modelo import escolher_dispositivo


def escolher_casos(df: pd.DataFrame, n: int) -> dict:
    return {
        "pior": df.nlargest(n, "erro_abs").chave.tolist(),
        "melhor": df[df.prop_ref > 0].nsmallest(n, "erro_abs").chave.tolist(),
    }


def salvar_overlay(destino: Path, rotulo: str, k: int, chave: str, real, pred) -> None:
    foto = carregar_par(chave, "rgb")[0].imagem
    montar_overlay(foto, real, pred).save(destino / f"{rotulo}{k}_{chave.replace('/', '_')}.png")


def main() -> None:
    p = argparse.ArgumentParser(description="Overlays dos melhores e piores casos")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True, help="proporcoes.csv gerado por analise.proporcao")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "dml", "cpu"))
    args = p.parse_args()

    casos = escolher_casos(pd.read_csv(args.csv), args.n)

    device = escolher_dispositivo(args.device)
    modelo, cfg, _ = carregar_modelo(args.checkpoint, device)
    destino = args.csv.parent / "overlays"
    destino.mkdir(exist_ok=True)

    for rotulo, chaves in casos.items():
        for k, chave in enumerate(chaves, start=1):
            entrada, mascara = carregar_par(chave, cfg["espaco"])
            real = np.asarray(mascara) > 127
            pred, _ = prever(modelo, entrada, cfg, device)
            salvar_overlay(destino, rotulo, k, chave, real, pred)
    print(f"Overlays salvos em: {destino}")


if __name__ == "__main__":
    main()