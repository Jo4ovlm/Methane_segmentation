"""
Lógica comum aos scripts de treino por configuração de entrada (treinar_hsi8.py, treinar_hsi9.py, ...).

Cada script de entrada só define a lista de bandas e o sufixo, e chama executar_cli().
O treino em si é o mesmo do main.ipynb (Treinos/Treinamento.py), então os resultados vão para:
    Modelos_treinados/<NOME>_<BANDAS>_<LOSS>.pth            (melhor F1 de validação)
    Checkpoints/<NOME>_<BANDAS>_<LOSS>/treino<N>_epoca_<EEE>.pth
    Resultados_treinamento/historico_treinamento.csv        (uma linha por época)
"""
import argparse
import os
import sys

from Treinos.Treinamento import treinar_modelo
from Utils.CacheDataset import garantir_cache
from Modelos.HyperSTARCOP import HyperSTARCOP
from Modelos.UNet_MobileNet_v3 import UNetMobileNetV3
from Modelos.UNet_MobileNetV3_AttentionGates import UNetMobileNetV3AttentionGates
from Modelos.UNet_SegFormer import SegFormerB0
from Modelos.UNet_SegFormer_AttentionGates import SegFormerB0_Attention

# (classe, nome usado nos arquivos, starting_point do F1) - mesmos nomes do main.ipynb
MODELS = [
    (UNetMobileNetV3, "MobileNet_v3", 0),                                  # MobileNetV3-Small U-Net
    (UNetMobileNetV3AttentionGates, "MobileNetV3_AttentionGates", 0),     # MobileNetV3-Small U-Net + Attention Gates
    (SegFormerB0, "UNet_SegFormer", 0),                                    # SegFormer-B0
    (SegFormerB0_Attention, "UNet_SegFormer_AttGate", 0),                  # SegFormer-B0 + Attention Gates
    (HyperSTARCOP, "HyperSTARCOP", 0),                                     # baseline (Růžička et al., 2023)
]

LOSSES = ["BCE", "FD"]

# Blocos de bandas: definidos em Utils/Bandas.py (módulo leve), reexportados aqui.
from Utils.Bandas import MAG1C, RGB_AVIRIS, SWIR_AVIRIS  # noqa: E402,F401

RAIZ_PROJETO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def montar_fila(produtos, sufixo, modelos=None, losses=None):
    """Ordem LOSSES -> MODELS, igual ao main.ipynb (com um único grupo de bandas)."""
    models = [m for m in MODELS if not modelos or m[1] in modelos]
    losses = [l for l in LOSSES if not losses or l in losses]
    fila = []
    for i_loss, loss in enumerate(losses, 1):
        for i_modelo, (classe, nome, starting_point) in enumerate(models, 1):
            fila.append(dict(
                classe=classe, nome_base=nome, starting_point=starting_point, loss=loss,
                nome_modelo=nome + sufixo + "_" + loss,
                posicao=f"Modelo {i_modelo}/{len(models)} | Loss {i_loss}/{len(losses)}",
            ))
    return fila


def executar_cli(produtos, sufixo, descricao):
    """Lê os argumentos da linha de comando e treina a fila para a configuração de entrada dada."""
    nome_bandas = sufixo.lstrip("_")
    parser = argparse.ArgumentParser(description=f"Treina os modelos com a entrada {nome_bandas}: {descricao}")
    parser.add_argument("--modelos", nargs="+", choices=[m[1] for m in MODELS], help="Subconjunto de modelos.")
    parser.add_argument("--losses", nargs="+", choices=LOSSES, help="Subconjunto de losses.")
    parser.add_argument("--pular-treinados", action="store_true",
                        help="Pula treinos cujo Modelos_treinados/<nome>.pth já existe "
                             "(atenção: um treino interrompido também já terá o .pth do melhor F1).")
    parser.add_argument("--listar", action="store_true", help="Só lista a fila de treinos e sai.")
    parser.add_argument("--sem-cache", action="store_true",
                        help="Lê direto dos GeoTIFFs, sem gerar nem usar o cache em disco (Utils/CacheDataset.py).")
    args = parser.parse_args()

    # Os caminhos do pipeline (Datasets/, Modelos_treinados/, ...) são relativos à raiz do projeto.
    os.chdir(RAIZ_PROJETO)

    fila = montar_fila(produtos, sufixo, args.modelos, args.losses)
    if args.pular_treinados:
        fila = [t for t in fila if not os.path.exists(f"Modelos_treinados/{t['nome_modelo']}.pth")]

    if args.listar:
        print(f"Entrada {nome_bandas} ({len(produtos)} canais): {', '.join(produtos)}")
        for i, t in enumerate(fila, 1):
            print(f"{i:2d}. {t['nome_modelo']}")
        return

    if not os.path.exists("Datasets/STARCOP_train/train.csv"):
        sys.exit("Datasets/STARCOP_train/train.csv não encontrado: extraia o dataset antes de treinar.")

    if fila and not args.sem_cache:
        # Gera só as bandas que ainda faltam no cache (na primeira vez leva alguns minutos).
        garantir_cache(produtos)

    for i, t in enumerate(fila, 1):
        cabecalho = (f"[{nome_bandas}] Treino {i}/{len(fila)} | {t['posicao']}\n"
                     f"Treinando atualmente: {t['nome_modelo']}")
        treinar_modelo(t["classe"], t["nome_modelo"], t["starting_point"], selected_loss=t["loss"],
                       produtos_entrada=produtos, cabecalho=cabecalho,
                       nome_base=t["nome_base"], nome_bandas=nome_bandas, usar_cache=not args.sem_cache)
