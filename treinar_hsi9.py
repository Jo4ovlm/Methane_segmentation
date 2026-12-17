"""
Treino com a entrada HSI9 (9 canais): RGB + mag1c + 5 bandas SWIR do AVIRIS-NG (2004, 2109, 2310, 2350 e 2360 nm).

Exemplos (PowerShell, na raiz do projeto, com o venv ativado):
    python treinar_hsi9.py                                  # 5 modelos x 2 losses
    python treinar_hsi9.py --listar                         # só mostra a fila
    python treinar_hsi9.py --losses FD --modelos MobileNet_v3 UNet_SegFormer
    python treinar_hsi9.py --pular-treinados                # retoma pulando os .pth já existentes
"""
from Utils.Bandas import MAG1C, RGB_AVIRIS, SWIR_AVIRIS

PRODUTOS_ENTRADA = MAG1C + RGB_AVIRIS + SWIR_AVIRIS
SUFIXO_BANDAS = "_HSI9"

if __name__ == "__main__":
    # Obrigatória no Windows: o DataLoader usa num_workers=4 (processos via spawn), e cada worker
    # reimporta este arquivo. Por isso o FilaTreinos (que importa todos os modelos) só entra aqui.
    from Treinos.FilaTreinos import executar_cli
    executar_cli(PRODUTOS_ENTRADA, SUFIXO_BANDAS, "RGB + mag1c + 5 SWIR AVIRIS-NG")
