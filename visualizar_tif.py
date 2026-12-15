"""
Gera uma imagem RGB visualizável a partir das bandas TOA do AVIRIS (dataset STARCOP).

  R = TOA_AVIRIS_640nm.tif
  G = TOA_AVIRIS_550nm.tif
  B = TOA_AVIRIS_460nm.tif

Os .tif são float (radiância), então cada banda é normalizada com um
"percentile stretch" (2%-98% por padrão) antes de virar uint8.

Uso:
    python rgb_from_tif.py
    python rgb_from_tif.py --pasta "D:\\...\\ang2019..." --saida "D:\\saida" --escala 4 --mostrar

Saída: R_640nm.png, G_550nm.png, B_460nm.png (tons de cinza) e RGB.png

Dependências:
    pip install numpy pillow tifffile matplotlib
    (se tiver rasterio instalado, ele é usado no lugar do tifffile)
"""

import argparse
import os

import numpy as np
from PIL import Image

PASTA_PADRAO = (
    r"D:/Faculdade/TCC/STARCOP/Minha_implementacao/Datasets/STARCOP_train"
    r"/ang20190922t192642_r4578_c217_w151_h151"
    ang20190922t192642_r4834_c257_w151_h151
)

BANDAS = {
    "R": "TOA_AVIRIS_640nm.tif",
    "G": "TOA_AVIRIS_550nm.tif",
    "B": "TOA_AVIRIS_460nm.tif",
}


def ler_tif(caminho):
    """Lê a primeira banda de um .tif como float32 e marca nodata como NaN."""
    try:
        import rasterio

        with rasterio.open(caminho) as src:
            arr = src.read(1).astype(np.float32)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
    except ImportError:
        import tifffile

        arr = tifffile.imread(caminho).astype(np.float32)
        if arr.ndim == 3:  # (bandas, H, W) ou (H, W, bandas)
            arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]

    arr[~np.isfinite(arr)] = np.nan
    arr[arr <= -9999] = np.nan  # nodata comum em produtos AVIRIS
    return arr


def normalizar(banda, p_min=2.0, p_max=98.0, vmin=None, vmax=None):
    """Percentile stretch para [0, 1]. Pixels inválidos viram 0."""
    validos = banda[np.isfinite(banda)]
    if validos.size == 0:
        return np.zeros_like(banda)
    if vmin is None or vmax is None:
        vmin, vmax = np.percentile(validos, [p_min, p_max])
    if vmax <= vmin:
        vmax = vmin + 1e-6
    out = (banda - vmin) / (vmax - vmin)
    out = np.clip(out, 0, 1)
    return np.nan_to_num(out, nan=0.0)


def montar_rgb(pasta, p_min=2.0, p_max=98.0, gamma=1.0, mesmo_stretch=False):
    bandas = []
    for canal, nome in BANDAS.items():
        caminho = os.path.join(pasta, nome)
        if not os.path.isfile(caminho):
            raise FileNotFoundError(f"Banda {canal} não encontrada: {caminho}")
        bandas.append(ler_tif(caminho))

    if mesmo_stretch:
        # Mesmo vmin/vmax para as 3 bandas (preserva o balanço de cor original)
        todos = np.concatenate([b[np.isfinite(b)] for b in bandas])
        vmin, vmax = np.percentile(todos, [p_min, p_max])
        canais = [normalizar(b, vmin=vmin, vmax=vmax) for b in bandas]
    else:
        # Stretch independente por banda (cores mais "naturais"/contrastadas)
        canais = [normalizar(b, p_min, p_max) for b in bandas]

    if gamma != 1.0:
        canais = [c ** (1.0 / gamma) for c in canais]
    canais = [(c * 255).round().astype(np.uint8) for c in canais]
    return np.dstack(canais), canais  # (H, W, 3) e lista [R, G, B] em uint8


def salvar(arr, caminho, escala=1):
    img = Image.fromarray(arr)  # (H,W,3) -> RGB ; (H,W) -> tons de cinza ("L")
    if escala > 1:
        img = img.resize((img.width * escala, img.height * escala), Image.NEAREST)
    img.save(caminho)
    print(f"Imagem salva em: {caminho}  ({img.width}x{img.height})")


def main():
    ap = argparse.ArgumentParser(description="Bandas TOA AVIRIS (.tif) -> imagem RGB")
    ap.add_argument("--pasta", default=PASTA_PADRAO, help="pasta com os 3 .tif")
    ap.add_argument("--saida", default=None,
                    help="pasta de saída (padrão: a própria pasta das bandas)")
    ap.add_argument("--sem-rgb", action="store_true",
                    help="salva só as bandas em tons de cinza, sem a composição RGB")
    ap.add_argument("--pmin", type=float, default=2.0, help="percentil inferior do stretch")
    ap.add_argument("--pmax", type=float, default=98.0, help="percentil superior do stretch")
    ap.add_argument("--gamma", type=float, default=1.0, help="correção gama (ex.: 1.5 clareia)")
    ap.add_argument("--mesmo-stretch", action="store_true",
                    help="usa o mesmo vmin/vmax para R, G e B")
    ap.add_argument("--escala", type=int, default=1,
                    help="fator de ampliação (nearest) para salvar maior, ex.: 4")
    ap.add_argument("--mostrar", action="store_true", help="abre a imagem com matplotlib")
    args = ap.parse_args()

    rgb, canais = montar_rgb(args.pasta, args.pmin, args.pmax, args.gamma, args.mesmo_stretch)

    saida = args.saida or args.pasta
    os.makedirs(saida, exist_ok=True)

    # Bandas separadas em tons de cinza: R_640nm.png, G_550nm.png, B_460nm.png
    for (canal, nome), banda in zip(BANDAS.items(), canais):
        comp = nome.replace("TOA_AVIRIS_", "").replace(".tif", "")  # ex.: "640nm"
        salvar(banda, os.path.join(saida, f"{canal}_{comp}.png"), args.escala)

    if not args.sem_rgb:
        salvar(rgb, os.path.join(saida, "RGB.png"), args.escala)

    if args.mostrar:
        import matplotlib.pyplot as plt

        paineis = list(zip(BANDAS.keys(), canais))
        if not args.sem_rgb:
            paineis.append(("RGB", rgb))
        fig, axs = plt.subplots(1, len(paineis), figsize=(4 * len(paineis), 4))
        for ax, (titulo, img) in zip(axs, paineis):
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None,
                      vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(titulo)
            ax.axis("off")
        fig.suptitle(os.path.basename(os.path.normpath(args.pasta)), fontsize=9)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()