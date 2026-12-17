"""
Gera (uma vez) o cache em disco das janelas do STARCOP: ver Utils/CacheDataset.py.

Só grava as bandas que ainda faltam; rodar de novo é instantâneo se o cache já estiver completo.
Os treinos (treinar_hsi8.py / treinar_hsi9.py) também chamam isto automaticamente antes da fila.

Exemplos (PowerShell, na raiz do projeto, com o venv ativado):
    python preparar_cache.py                              # bandas do HSI8 e do HSI9, treino e teste
    python preparar_cache.py --entradas HSI9 --conjuntos train
    python preparar_cache.py --produtos mag1c TOA_WV3_SWIR1 TOA_WV3_SWIR2
"""
import argparse
import os

from Utils.CacheDataset import CONJUNTOS, garantir_cache
import treinar_hsi8
import treinar_hsi9

# Cada script de entrada é a fonte das suas bandas; uma entrada nova entra aqui também.
ENTRADAS = {
    "HSI8": treinar_hsi8.PRODUTOS_ENTRADA,
    "HSI9": treinar_hsi9.PRODUTOS_ENTRADA,
}


def main():
    parser = argparse.ArgumentParser(description="Gera o cache em disco das janelas do STARCOP.")
    parser.add_argument("--entradas", nargs="+", choices=list(ENTRADAS), default=list(ENTRADAS),
                        help="Configurações de entrada cujas bandas entram no cache (padrão: todas).")
    parser.add_argument("--produtos", nargs="+", help="Bandas explícitas (substitui --entradas).")
    parser.add_argument("--conjuntos", nargs="+", choices=list(CONJUNTOS), default=list(CONJUNTOS))
    parser.add_argument("--workers", type=int, default=8, help="Threads de leitura dos GeoTIFFs.")
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    produtos = args.produtos or [p for nome in args.entradas for p in ENTRADAS[nome]]
    produtos = list(dict.fromkeys(produtos))
    print(f"Produtos: {', '.join(produtos)}")
    garantir_cache(produtos, conjuntos=args.conjuntos, workers=args.workers)
    print("Cache pronto.")


if __name__ == "__main__":
    main()
