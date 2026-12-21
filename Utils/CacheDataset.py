"""
Cache em disco das janelas do STARCOP, para tirar a leitura dos GeoTIFFs de dentro de cada época.

Por que existe
    O STARCOPDataset abre e decodifica (LZW) um GeoTIFF por banda a cada amostra, em toda época
    (~160 ms por janela 512x512 com 9 bandas). Com o cache, cada janela é lida dos GeoTIFFs uma
    única vez e depois servida por memory mapping (~5 ms por janela).

Formato (um cache por CSV/pasta do dataset, ex.: Datasets/cache/STARCOP_train/)
    <produto>.npy    array (N, bandas, H, W) com a janela inteira de cada linha do CSV
    manifest.json    ids na ordem das linhas, impressão digital das janelas e produtos gravados

Contrato
    - Um arquivo por produto (banda): HSI8, HSI9, HSI4, MSI17... compartilham as bandas em comum,
      e uma configuração nova só grava as bandas que ainda faltam.
    - Valores BRUTOS, já no tipo que o STARCOPDataset entrega depois do .float(): float32 para
      bandas reais (mag1c e weight_mag1c são float64 nos GeoTIFFs) e o tipo original para inteiros
      (labelbinary em uint8). A normalização e o data augmentation continuam na GPU dentro do
      treinar_modelo, então o STARCOPCacheDataset devolve tensores idênticos (bit a bit) aos do
      STARCOPDataset. Normalizar antes / usar float16 mudaria os resultados: o sentinela do mag1c
      (~100000) não cabe em float16 e viraria inf -> NaN na rotação do augmentation.
    - O Dataset encontra cada amostra pelo `id`, então o mesmo cache serve para qualquer subconjunto
      do CSV (ex.: as divisões treino/validação do GroupShuffleSplit).
"""
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from Utils.DataLoader import carregar_dataframe_starcop, extrair_patches_treino

PASTA_CACHE_RAIZ = "Datasets/cache"
NOME_MANIFESTO = "manifest.json"
VERSAO_CACHE = 1

# Conjuntos do projeto: nome -> (CSV, pasta das imagens). Mesmos caminhos de Treinamento.py e Testes.py.
CONJUNTOS = {
    "train": ("Datasets/STARCOP_train/train.csv", "Datasets/STARCOP_train"),
    "test": ("Datasets/STARCOP_test/test.csv", "Datasets/STARCOP_test"),
}

# Produtos que o treino/teste leem além das bandas de entrada.
PRODUTOS_ROTULO = ["labelbinary", "weight_mag1c"]

_COLUNAS_JANELA = ["window_col_off", "window_row_off", "window_width", "window_height"]


def pasta_cache_padrao(diretorio_imagens):
    """Datasets/STARCOP_train -> Datasets/cache/STARCOP_train"""
    return os.path.join(PASTA_CACHE_RAIZ, os.path.basename(os.path.normpath(diretorio_imagens)))


def impressao_digital(dataframe):
    """Hash das colunas que definem o que cada linha lê (id + janela), sensível à ordem das linhas."""
    texto = dataframe[["id"] + _COLUNAS_JANELA].astype(str).to_csv(index=False)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _ler_manifesto(pasta_cache):
    caminho = os.path.join(pasta_cache, NOME_MANIFESTO)
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def _gravar_manifesto(pasta_cache, manifesto):
    caminho = os.path.join(pasta_cache, NOME_MANIFESTO)
    temporario = caminho + ".parcial"
    with open(temporario, "w", encoding="utf-8") as f:
        json.dump(manifesto, f)
    os.replace(temporario, caminho)


def _tipo_cache(dtype):
    """Tipo gravado = tipo que o STARCOPDataset produz após .float(), sem perder nada."""
    dtype = np.dtype(dtype)
    return np.dtype(np.float32) if np.issubdtype(dtype, np.floating) else dtype


def produtos_faltando(pasta_cache, dataframe, produtos):
    """Produtos ainda não gravados para este dataframe (todos, se o cache não existe ou é de outro CSV)."""
    manifesto = _ler_manifesto(pasta_cache)
    if (manifesto is None or manifesto.get("versao") != VERSAO_CACHE
            or manifesto.get("impressao_digital") != impressao_digital(dataframe)):
        return list(dict.fromkeys(produtos))
    gravados = manifesto.get("produtos", {})
    return [p for p in dict.fromkeys(produtos)
            if p not in gravados or not os.path.exists(os.path.join(pasta_cache, gravados[p]["arquivo"]))]


def cache_valido(pasta_cache, dataframe, produtos):
    """True se o cache em `pasta_cache` corresponde a `dataframe` e já tem todos os `produtos`."""
    return not produtos_faltando(pasta_cache, dataframe, produtos)


def construir_cache(caminho_csv, diretorio_imagens, produtos, pasta_cache=None, workers=8, mostrar_progresso=True):
    """Lê cada janela do CSV uma única vez e grava os `produtos` que faltam no cache. Retorna a pasta do cache.

    A leitura usa threads (o rasterio libera o GIL ao decodificar). Cada produto é gravado num
    arquivo temporário e só é renomeado para <produto>.npy no fim, então um cache interrompido
    nunca parece válido.
    """
    pasta_cache = pasta_cache or pasta_cache_padrao(diretorio_imagens)
    dataframe = carregar_dataframe_starcop(caminho_csv, diretorio_imagens)
    faltando = produtos_faltando(pasta_cache, dataframe, produtos)
    if not faltando:
        return pasta_cache

    tamanhos = dataframe[["window_height", "window_width"]].drop_duplicates()
    if len(tamanhos) != 1:
        raise ValueError(f"O cache exige janelas de tamanho único; {caminho_csv} tem {len(tamanhos)} tamanhos.")
    altura, largura = int(tamanhos.iloc[0].window_height), int(tamanhos.iloc[0].window_width)

    os.makedirs(pasta_cache, exist_ok=True)
    manifesto = _ler_manifesto(pasta_cache)
    impressao = impressao_digital(dataframe)
    if manifesto is None or manifesto.get("versao") != VERSAO_CACHE or manifesto.get("impressao_digital") != impressao:
        # Cache inexistente ou de outro CSV: começa do zero.
        for arquivo in os.listdir(pasta_cache):
            if arquivo.endswith(".npy") or arquivo.endswith(".parcial"):
                os.remove(os.path.join(pasta_cache, arquivo))
        manifesto = {"versao": VERSAO_CACHE, "origem_csv": caminho_csv.replace(os.sep, "/"),
                     "impressao_digital": impressao, "ids": dataframe["id"].astype(str).tolist(),
                     "altura": altura, "largura": largura, "produtos": {}}

    # Tipo e número de bandas de cada produto, pela primeira linha.
    primeira = dataframe.iloc[0]
    arrays, temporarios, formatos = {}, {}, {}
    for produto in faltando:
        with rasterio.open(os.path.join(primeira.folder, f"{produto}.tif")) as src:
            bandas, dtype = src.count, _tipo_cache(src.dtypes[0])
        formatos[produto] = (bandas, dtype)
        temporarios[produto] = os.path.join(pasta_cache, f"{produto}.npy.parcial")
        arrays[produto] = np.lib.format.open_memmap(temporarios[produto], mode="w+", dtype=dtype,
                                                    shape=(len(dataframe), bandas, altura, largura))

    erro = threading.Event()

    def ler_linha(i):
        if erro.is_set():
            return
        linha = dataframe.iloc[i]
        for produto in faltando:
            with rasterio.open(os.path.join(linha.folder, f"{produto}.tif")) as src:
                arrays[produto][i] = src.read(window=linha.window).astype(formatos[produto][1], copy=False)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futuros = [pool.submit(ler_linha, i) for i in range(len(dataframe))]
            barra = tqdm(as_completed(futuros), total=len(futuros), disable=not mostrar_progresso,
                         desc=f"Cache {os.path.basename(pasta_cache)} ({len(faltando)} produtos)", ncols=100)
            for futuro in barra:
                try:
                    futuro.result()
                except Exception:
                    erro.set()
                    raise
    finally:
        for produto, array in arrays.items():
            array.flush()
            array._mmap.close()  # no Windows o arquivo precisa estar fechado para ser renomeado/apagado
        arrays.clear()
        if erro.is_set():
            for temporario in temporarios.values():
                if os.path.exists(temporario):
                    os.remove(temporario)

    for produto in faltando:
        arquivo = f"{produto}.npy"
        os.replace(temporarios[produto], os.path.join(pasta_cache, arquivo))
        bandas, dtype = formatos[produto]
        manifesto["produtos"][produto] = {"arquivo": arquivo, "dtype": dtype.name, "bandas": bandas}
    _gravar_manifesto(pasta_cache, manifesto)
    return pasta_cache


def garantir_cache(produtos, conjuntos=("train", "test"), workers=8):
    """Grava, para cada conjunto, as bandas de entrada + rótulos que ainda não estão no cache."""
    for conjunto in conjuntos:
        caminho_csv, diretorio_imagens = CONJUNTOS[conjunto]
        produtos_conjunto = list(produtos) + PRODUTOS_ROTULO
        if conjunto == "test":
            produtos_conjunto.remove("weight_mag1c")  # o teste não usa o peso da loss
        construir_cache(caminho_csv, diretorio_imagens, produtos_conjunto, workers=workers)


class STARCOPCacheDataset(Dataset):
    """Mesma interface e mesma saída do STARCOPDataset, lendo do cache em disco em vez dos GeoTIFFs."""

    def __init__(self, dataframe, input_products, output_products, weight_loss=None, modo_treino=True,
                 pasta_cache=None):
        self.dataframe = dataframe
        self.input_products = input_products
        self.output_products = output_products
        self.weight_loss = weight_loss
        self.modo_treino = modo_treino
        self.pasta_cache = pasta_cache

        manifesto = _ler_manifesto(pasta_cache)
        produtos = list(input_products) + list(output_products) + ([weight_loss] if weight_loss else [])
        ausentes = [p for p in produtos if p not in manifesto["produtos"]]
        if ausentes:
            raise ValueError(f"Cache {pasta_cache} sem os produtos {ausentes}: rode a célula do cache no main.ipynb.")
        self._arquivos = {p: os.path.join(pasta_cache, manifesto["produtos"][p]["arquivo"]) for p in produtos}

        posicao = {id_: i for i, id_ in enumerate(manifesto["ids"])}
        ids_fora = [i for i in dataframe["id"].astype(str) if i not in posicao]
        if ids_fora:
            raise ValueError(f"{len(ids_fora)} amostras não estão no cache {pasta_cache} (ex.: {ids_fora[0]}).")
        self.linhas_cache = np.array([posicao[i] for i in dataframe["id"].astype(str)], dtype=np.int64)
        # Os memmaps são abertos só dentro de cada worker (no primeiro __getitem__): abrir aqui faria o
        # Windows (spawn) copiar os arrays inteiros para cada processo do DataLoader.
        self._arrays = None

    def __len__(self):
        return self.dataframe.shape[0]

    def __getstate__(self):
        estado = self.__dict__.copy()
        estado["_arrays"] = None
        return estado

    def __getitem__(self, idx):
        if self._arrays is None:
            self._arrays = {p: np.load(caminho, mmap_mode="r") for p, caminho in self._arquivos.items()}
        linha = self.linhas_cache[idx]

        out_dict = {}
        names_outputs = ["input", "output"]
        output_products = [self.input_products, self.output_products]
        if self.weight_loss is not None:
            names_outputs.append("weight_loss")
            output_products.append([self.weight_loss])

        for io_name, products in zip(names_outputs, output_products):
            tensors = [torch.from_numpy(np.array(self._arrays[p][linha])) for p in products]
            tensor_concat = torch.cat(tensors, dim=0).float() if len(tensors) > 1 else tensors[0].float()
            out_dict[io_name] = extrair_patches_treino(tensor_concat) if self.modo_treino else tensor_concat

        return out_dict
