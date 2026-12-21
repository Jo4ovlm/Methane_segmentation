"""
Verifica que o cache em disco (Utils/CacheDataset.py) entrega exatamente os mesmos tensores que a leitura
direta dos GeoTIFFs (STARCOPDataset), bit a bit, para todas as janelas e todos os produtos gravados.

Também confere que o recorte dos patches na GPU (recortar_patches_lote) é idêntico ao recorte original
(extrair_patches_treino): mesma grade e mesma ordem.

Rodar pelo main.ipynb depois de gerar o cache e antes dos treinos oficiais. Se tudo bater, o cache é uma
mudança só de velocidade: os modelos recebem os mesmos dados que receberiam lendo os GeoTIFFs.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from Utils.CacheDataset import CONJUNTOS, STARCOPCacheDataset, _ler_manifesto, cache_valido, pasta_cache_padrao
from Utils.DataLoader import STARCOPDataset, carregar_dataframe_starcop, extrair_patches_treino, recortar_patches_lote


def iguais_bit_a_bit(a, b):
    """Igualdade exata, inclusive de NaN (compara a representação binária, não o valor)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


def verificar_conjunto(conjunto, amostras=None, workers=8):
    caminho_csv, diretorio_imagens = CONJUNTOS[conjunto]
    pasta_cache = pasta_cache_padrao(diretorio_imagens)
    df = carregar_dataframe_starcop(caminho_csv, diretorio_imagens)
    manifesto = _ler_manifesto(pasta_cache)
    if manifesto is None:
        print(f"[{conjunto}] cache não encontrado em {pasta_cache}: rode antes a célula do cache.")
        return False

    produtos = list(manifesto["produtos"])
    if not cache_valido(pasta_cache, df, produtos):
        print(f"[{conjunto}] cache em {pasta_cache} não corresponde ao CSV atual.")
        return False
    tem_peso = "weight_mag1c" in produtos
    entradas = [p for p in produtos if p not in ("labelbinary", "weight_mag1c")]
    kwargs = dict(weight_loss="weight_mag1c" if tem_peso else None, modo_treino=False)
    ds_tif = STARCOPDataset(df, entradas, ["labelbinary"], **kwargs)
    ds_cache = STARCOPCacheDataset(df, entradas, ["labelbinary"], pasta_cache=pasta_cache, **kwargs)

    indices = np.arange(len(df))
    if amostras and amostras < len(df):
        indices = np.sort(np.random.default_rng(0).choice(len(df), amostras, replace=False))
    ds_cache[int(indices[0])]  # abre os memmaps antes das threads

    def comparar(i):
        a, b = ds_tif[int(i)], ds_cache[int(i)]
        return [chave for chave in a if not iguais_bit_a_bit(a[chave], b[chave])]

    print(f"[{conjunto}] {len(indices)} janelas x {len(produtos)} produtos ({', '.join(produtos)})")
    inicio, divergentes = time.time(), []
    with ThreadPoolExecutor(workers) as pool:
        for n, (i, chaves) in enumerate(zip(indices, pool.map(comparar, indices)), 1):
            if chaves:
                divergentes.append((df.iloc[int(i)]["id"], chaves))
            if n % 250 == 0 or n == len(indices):
                print(f"  {n}/{len(indices)} janelas | divergentes: {len(divergentes)} | {time.time() - inicio:.0f} s", flush=True)

    # Recorte dos patches: GPU (unfold) x original (laço em Python), nas primeiras janelas verificadas
    lote = torch.stack([ds_cache[int(i)]["input"] for i in indices[:4]])
    patches_lote = recortar_patches_lote(lote.cuda() if torch.cuda.is_available() else lote).cpu()
    patches_ref = torch.cat([extrair_patches_treino(janela) for janela in lote])
    patches_ok = iguais_bit_a_bit(patches_lote, patches_ref)

    for id_, chaves in divergentes[:20]:
        print(f"  DIVERGENTE: {id_} -> {chaves}")
    print(f"[{conjunto}] janelas idênticas: {len(indices) - len(divergentes)}/{len(indices)} | "
          f"recorte dos patches idêntico: {'sim' if patches_ok else 'NÃO'}")
    return not divergentes and patches_ok


def verificar_cache(conjuntos=("train", "test"), amostras=None, workers=8):
    """Verifica o cache dos conjuntos dados. amostras=None verifica todas as janelas. Retorna True se tudo bater."""
    resultados = [verificar_conjunto(c, amostras, workers) for c in conjuntos]
    ok = all(resultados)
    print("\nRESULTADO:", "OK - cache idêntico aos GeoTIFFs" if ok else "FALHOU - não use este cache")
    return ok
