"""Menu principal interativo."""

from pathlib import Path
import subprocess
import sys

from scripts.binary_masks import gerar_mascaras_binarias_verduras
from scripts.download_dataset import DEFAULT_DATASET_DIR, baixar_e_preparar_dataset
from scripts.entropy import (
    calcular_entropia_canais_verduras,
    calcular_entropia_dataset,
)
from scripts.rgb_to_hsv import converter_dataset_para_hsv

RAIZ = Path(__file__).resolve().parent


def _python_seg() -> str:
    """Usa o Python de .venv-seg se existir; caso contrário, o interpretador atual."""
    for candidato in (
        RAIZ / ".venv-seg" / "Scripts" / "python.exe",
        RAIZ / ".venv-seg" / "bin" / "python",
    ):
        if candidato.exists():
            return str(candidato)
    return sys.executable


def _executar_modulo(modulo: str, *args: str) -> None:
    comando = [_python_seg(), "-m", modulo, *args]
    print(f"\nExecutando: {' '.join(comando)}\n")
    subprocess.run(comando, check=True, cwd=RAIZ)


def _encontrar_run(nome: str) -> Path | None:
    """Procura uma pasta de treino em runs/<nome> ou runs/runs/<nome>."""
    for base in (RAIZ / "runs", RAIZ / "runs" / "runs"):
        pasta = base / nome
        if (pasta / "best.pt").exists() or (pasta / "last.pt").exists():
            return pasta
    return None


def _encontrar_proporcoes_csv(pasta_run: Path) -> Path | None:
    arquivos = sorted(pasta_run.glob("analise_test_*/proporcoes.csv"))
    return arquivos[-1] if arquivos else None


def preparar_dataset_completo() -> None:
    """Executa download, conversão HSV, máscaras binárias e métricas de entropia."""
    baixar_e_preparar_dataset(DEFAULT_DATASET_DIR)
    converter_dataset_para_hsv(DEFAULT_DATASET_DIR)
    calcular_entropia_dataset(DEFAULT_DATASET_DIR)
    gerar_mascaras_binarias_verduras(DEFAULT_DATASET_DIR)
    calcular_entropia_canais_verduras(DEFAULT_DATASET_DIR)


def treinar_modelo_interativo() -> None:
    """Pergunta as opções básicas e executa o treino da U-Net."""
    espaco = input("Espaço de cor [rgb/hsv] (padrão: rgb): ").strip().lower() or "rgb"
    if espaco not in ("rgb", "hsv"):
        print("Espaço inválido. Use 'rgb' ou 'hsv'.")
        return

    pasta_padrao = RAIZ / "runs" / f"unet_r34_{espaco}"
    last_pt = pasta_padrao / "last.pt"
    if last_pt.exists():
        retomar = input(f"Encontrado {last_pt}. Retomar treino? [S/n]: ").strip().lower()
        if retomar in ("", "s", "sim"):
            _executar_modulo("segmentacao.treinar", "--retomar", str(last_pt))
            return

    epocas = input("Número de épocas (padrão: 20): ").strip() or "20"

    args = ["--saida", str(pasta_padrao), "--espaco", espaco, "--epocas", epocas, "--balancear"]
    _executar_modulo("segmentacao.treinar", *args)


def rodar_baseline_hsv() -> None:
    """Executa a calibração e avaliação do baseline clássico HSV."""
    _executar_modulo("analise.baseline_hsv")


def gerar_todos_resultados() -> None:
    """Gera proporções (se faltarem), baseline clássico e relatório final em resultados/."""
    entradas_csv: list[str] = []

    for espaco in ("rgb", "hsv"):
        pasta_run = _encontrar_run(f"unet_r34_{espaco}")
        if pasta_run is None or not (pasta_run / "best.pt").exists():
            print(f"Aviso: modelo '{espaco}' não encontrado (best.pt ausente). Pulando.")
            continue

        mascaras_dirs = [d for d in pasta_run.glob("inferencia_test_*/mascaras") if any(d.glob("*.png"))]
        if not mascaras_dirs:
            _executar_modulo(
                "segmentacao.inferir",
                "--checkpoint",
                str(pasta_run / "best.pt"),
                "--split",
                "test",
                "--salvar-mascaras",
            )

        csv_path = _encontrar_proporcoes_csv(pasta_run)
        if csv_path is None:
            _executar_modulo(
                "analise.proporcao",
                "--checkpoint",
                str(pasta_run / "best.pt"),
                "--split",
                "test",
            )
            csv_path = _encontrar_proporcoes_csv(pasta_run)

        if csv_path is not None:
            overlays_dir = csv_path.parent / "overlays"
            if not overlays_dir.exists() or not any(overlays_dir.glob("*.png")):
                _executar_modulo(
                    "analise.overlays",
                    "--checkpoint",
                    str(pasta_run / "best.pt"),
                    "--csv",
                    str(csv_path),
                    "--n",
                    "6",
                )
            entradas_csv.append(f"{espaco}={csv_path}")

    baseline_csv = RAIZ / "runs" / "baseline_hsv" / "proporcoes.csv"
    if not baseline_csv.exists():
        rodar_baseline_hsv()
    if baseline_csv.exists():
        entradas_csv.append(f"hsv_classico={baseline_csv}")

    if not entradas_csv:
        print("Nenhum arquivo proporcoes.csv disponível para gerar o relatório.")
        return

    _executar_modulo("analise.relatorio", "--csv", *entradas_csv, "--saida", str(RAIZ / "resultados"))


def exibir_menu() -> None:
    print("\n=== Segmentação Verduras Verdes ===")
    print("1 - Baixar e preparar dataset completo")
    print("2 - Treinar modelo U-Net (RGB ou HSV)")
    print("3 - Rodar baseline clássico (Limiarização HSV)")
    print("4 - Gerar todos os resultados (proporções e gráficos)")
    print("0 - Sair")


def executar_opcao(opcao: str) -> bool:
    """Executa a opção escolhida. Retorna False para encerrar o menu."""
    acoes = {
        "1": preparar_dataset_completo,
        "2": treinar_modelo_interativo,
        "3": rodar_baseline_hsv,
        "4": gerar_todos_resultados,
    }
    if opcao in acoes:
        try:
            acoes[opcao]()
        except Exception as exc:
            print(f"\nErro ao executar opção {opcao}: {exc}")
        return True

    if opcao == "0":
        print("Saindo...")
        return False

    print("Opção inválida. Escolha uma opção do menu.")
    return True


def main() -> None:
    while True:
        exibir_menu()
        try:
            opcao = input("\nEscolha uma opção: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando...")
            break

        if not executar_opcao(opcao):
            break


if __name__ == "__main__":
    main()
