"""
Blocos de bandas (nomes dos arquivos .tif em Datasets/STARCOP_*/<id>/).

Módulo propositalmente leve (sem torch): os scripts treinar_*.py o importam no topo, e os workers do
DataLoader no Windows (spawn) reimportam o script principal; importar os modelos ali custaria ~10 s
a mais por worker.
"""
MAG1C = ["mag1c"]
RGB_AVIRIS = ["TOA_AVIRIS_460nm", "TOA_AVIRIS_550nm", "TOA_AVIRIS_640nm"]
SWIR_AVIRIS = ["TOA_AVIRIS_2004nm", "TOA_AVIRIS_2109nm", "TOA_AVIRIS_2310nm", "TOA_AVIRIS_2350nm", "TOA_AVIRIS_2360nm"]
SWIR_WV3 = [f"TOA_WV3_SWIR{i}" for i in range(1, 9)]
