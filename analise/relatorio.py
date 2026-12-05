import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def carregar(entradas: list[str]) -> pd.DataFrame:
    quadros = []
    for item in entradas:
        nome, caminho = item.split("=", 1)
        quadro = pd.read_csv(caminho)
        quadro["modelo"] = nome
        quadros.append(quadro)
    return pd.concat(quadros, ignore_index=True)


def tabela_metricas(df: pd.DataFrame) -> pd.DataFrame:
    linhas = {}
    for nome, g in df.groupby("modelo"):
        com, sem = g[g.prop_ref > 0], g[g.prop_ref == 0]
        tp, fp, fn = int(g.tp.sum()), int(g.fp.sum()), int(g.fn.sum())
        r = np.corrcoef(g.prop_ref, g.prop_pred)[0, 1]
        linhas[nome] = {
            "imagens": len(g),
            "MAE (p.p.)": 100 * g.erro_abs.mean(),
            "mediana do erro abs. (p.p.)": 100 * g.erro_abs.median(),
            "desvio do erro abs. (p.p.)": 100 * g.erro_abs.std(),
            "viés (p.p.)": 100 * g.erro.mean(),
            "MAE só c/ verdura (p.p.)": 100 * com.erro_abs.mean(),
            "MAE só s/ verdura (p.p.)": 100 * sem.erro_abs.mean(),
            "IoU": tp / max(1, tp + fp + fn),
            "Dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "precisão": tp / max(1, tp + fp),
            "revocação": tp / max(1, tp + fn),
            "correlação (r)": r,
            "R²": r ** 2,
            "tempo (ms/img)": g.tempo_ms.mean() if "tempo_ms" in g else np.nan,
        }
    return pd.DataFrame(linhas).T


def graficos(df: pd.DataFrame, saida: Path) -> None:
    modelos = sorted(df.modelo.unique())

    fig, eixos = plt.subplots(1, len(modelos), figsize=(5 * len(modelos), 5), squeeze=False)
    for ax, m in zip(eixos[0], modelos):
        g = df[df.modelo == m]
        ax.scatter(100 * g.prop_ref, 100 * g.prop_pred, s=12, alpha=0.5)
        lim = 100 * max(g.prop_ref.max(), g.prop_pred.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set(title=m, xlabel="Referência (% da imagem)", ylabel="Predição (% da imagem)")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(saida / "dispersao.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for m in modelos:
        ax.hist(100 * df[df.modelo == m].erro, bins=40, alpha=0.5, label=m)
    ax.set(xlabel="Erro (p.p.)", ylabel="Imagens", title="Distribuição do erro (predição - referência)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(saida / "histograma_erro.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([100 * df[df.modelo == m].erro_abs for m in modelos])
    ax.set_xticklabels(modelos)
    ax.set(ylabel="Erro absoluto (p.p.)", title="Erro absoluto por modelo")
    fig.tight_layout()
    fig.savefig(saida / "boxplot_erro.png", dpi=150)
    plt.close(fig)


def grafico_metricas(tabela: pd.DataFrame, saida: Path) -> None:
    """IoU, Dice e MAE lado a lado, com uma barra por modelo (ex.: rgb, hsv e hsv_classico)."""
    metricas = ["IoU", "Dice", "MAE (p.p.)"]
    modelos = list(tabela.index)

    fig, eixos = plt.subplots(1, len(metricas), figsize=(11, 4))
    for ax, metrica in zip(eixos, metricas):
        valores = tabela[metrica]
        barras = ax.bar(modelos, valores.values, color=plt.cm.tab10.colors[: len(modelos)])
        ax.bar_label(barras, fmt="%.3f", padding=2)
        ax.set_title(metrica)
        if metrica == "MAE (p.p.)":
            ax.set_ylim(0, valores.max() * 1.2)
            ax.set_ylabel("p.p. (menor é melhor)")
        else:
            ax.set_ylim(0, 1)
            ax.set_ylabel("maior é melhor")
    fig.suptitle("Comparação de métricas por modelo")
    fig.tight_layout()
    fig.savefig(saida / "comparacao_metricas.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Tabelas e gráficos da estimativa de proporção")
    p.add_argument("--csv", nargs="+", required=True, help="pares nome=caminho/proporcoes.csv")
    p.add_argument("--saida", type=Path, default=Path("resultados"))
    args = p.parse_args()

    args.saida.mkdir(parents=True, exist_ok=True)
    df = carregar(args.csv)
    tabela = tabela_metricas(df)
    tabela.to_csv(args.saida / "tabela_metricas.csv", float_format="%.4f")
    graficos(df, args.saida)
    grafico_metricas(tabela, args.saida)
    print(tabela.round(3).to_string())
    print(f"Arquivos salvos em: {args.saida}")


if __name__ == "__main__":
    main()