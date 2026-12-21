import os
import csv
import time
import random
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from kornia.morphology import erosion, dilation
import kornia.augmentation as K
from Utils.FocalDiceLoss import FocalDiceLoss
from sklearn.model_selection import GroupShuffleSplit

from Utils.DataLoader import carregar_dataframe_starcop, STARCOPDataset, DataNormalizer, recortar_patches_lote
from Utils.CacheDataset import STARCOPCacheDataset, cache_valido, pasta_cache_padrao

def binary_opening(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    eroded = torch.clamp(erosion(x.float(), kernel), 0, 1) > 0
    return torch.clamp(dilation(eroded.float(), kernel), 0, 1) > 0

def calcular_f1_score(previsao_logits, gabarito, threshold=0.0):
    device = previsao_logits.device
    previsao_binaria = (previsao_logits > threshold).float()
    
    kernel_cruz = torch.tensor([[0, 1, 0],
                                [1, 1, 1],
                                [0, 1, 0]]).float().to(device)
    
    previsao_limpa = binary_opening(previsao_binaria, kernel_cruz).float()
    
    intersecao = (previsao_limpa * gabarito).sum(dim=(2, 3))
    soma_areas = previsao_limpa.sum(dim=(2, 3)) + gabarito.sum(dim=(2, 3))
    f1 = (2 * intersecao + 1e-6) / (soma_areas + 1e-6)
    
    return f1.sum().item(), f1.numel()

def limpar_saida():
    """Limpa a saída da célula do Jupyter (ou o terminal, se rodar fora do notebook)."""
    try:
        from IPython import get_ipython
        from IPython.display import clear_output
        if get_ipython() is not None:
            clear_output(wait=True)
            return
    except ImportError:
        pass
    # Fora do Jupyter (ex.: rodando como script) o clear_output não limpa a tela.
    os.system("cls" if os.name == "nt" else "clear")

def fixar_sementes(semente):
    """Fixa as sementes de todos os geradores aleatórios usados no treino (inicialização dos pesos,
    embaralhamento, augmentations). Não torna o treino 100% determinístico na GPU (algumas operações
    do cuDNN não são), mas elimina a maior fonte de variação entre execuções."""
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)

def mostrar_painel(cabecalho, linhas_status):
    """Limpa a saída e reimprime o cabeçalho do treino atual + as linhas de status."""
    limpar_saida()
    separador = "=" * 60
    print(separador)
    if cabecalho:
        print(cabecalho)
        print(separador)
    for linha in linhas_status:
        print(linha)
    print(separador, flush=True)

CAMINHO_HISTORICO_TREINO = "Resultados_treinamento/historico_treinamento.csv"
COLUNAS_HISTORICO_TREINO = ["Treino #", "Nome do Modelo", "Modelo", "Bandas", "Canais", "Loss", "Época",
                            "Loss Treino", "Loss Validação", "F1 Validação", "Melhor F1", "Época Melhor F1",
                            "Novo Melhor", "Épocas sem Melhora", "Tempo Época (s)", "GPU", "Semente",
                            "Leitura dos Dados", "Data/Hora", "Checkpoint"]

def atualizar_colunas_historico():
    """Se o histórico foi criado com colunas antigas, reescreve-o com as colunas atuais (vazias nas linhas antigas)."""
    if not os.path.exists(CAMINHO_HISTORICO_TREINO):
        return
    with open(CAMINHO_HISTORICO_TREINO, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        if leitor.fieldnames == COLUNAS_HISTORICO_TREINO:
            return
        linhas = list(leitor)
    with open(CAMINHO_HISTORICO_TREINO, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_HISTORICO_TREINO, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(linhas)

def proximo_numero_treino(nome_modelo):
    """Número da execução deste modelo (1 na primeira vez; incrementa se o modelo for treinado de novo)."""
    if not os.path.exists(CAMINHO_HISTORICO_TREINO):
        return 1
    with open(CAMINHO_HISTORICO_TREINO, newline="", encoding="utf-8") as f:
        numeros = [int(linha["Treino #"]) for linha in csv.DictReader(f) if linha["Nome do Modelo"] == nome_modelo]
    return max(numeros) + 1 if numeros else 1

def salvar_epoca_csv(registro):
    """Acrescenta uma linha (uma época) ao histórico de treinamento, criando o arquivo se necessário."""
    os.makedirs(os.path.dirname(CAMINHO_HISTORICO_TREINO), exist_ok=True)
    novo_arquivo = not os.path.exists(CAMINHO_HISTORICO_TREINO)
    with open(CAMINHO_HISTORICO_TREINO, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUNAS_HISTORICO_TREINO)
        if novo_arquivo:
            writer.writeheader()
        writer.writerow(registro)

def treinar_modelo(modelo_escolhido, nome_modelo_salvar, starting_point, produtos_entrada, selected_loss,
                   cabecalho="", nome_base=None, nome_bandas=None, usar_cache=True, semente=42):
    # Mesma semente para todos os modelos: mesma ordem de embaralhamento e mesmas augmentations entre
    # treinos, e cada treino pode ser repetido. Para média ± desvio, treinar de novo com outras sementes.
    fixar_sementes(semente)
    atualizar_colunas_historico()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nome_base = nome_base or modelo_escolhido.__name__
    nome_bandas = nome_bandas or f"{len(produtos_entrada)} canais"
    nome_gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    if not cabecalho:
        cabecalho = f"Treinando atualmente: {nome_modelo_salvar}"
    mostrar_painel(cabecalho, ["Preparando dados..."])

    CAMINHO_CSV = "Datasets/STARCOP_train/train.csv"
    DIRETORIO_DADOS = "Datasets/STARCOP_train"
    
    df_train = carregar_dataframe_starcop(CAMINHO_CSV, DIRETORIO_DADOS)
    
    # Divisão 85/15 por linha de voo (coluna "name", ex: ang20190922t192642): todos os chips de uma
    # mesma linha de voo ficam no mesmo conjunto, evitando data leakage entre treino e validação.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(gss.split(df_train, groups=df_train['name']))

    df_treino_split = df_train.iloc[train_idx].reset_index(drop=True)
    df_val_split = df_train.iloc[val_idx].reset_index(drop=True)

    linhas_treino = set(df_treino_split['name'])
    linhas_val = set(df_val_split['name'])
    assert linhas_treino.isdisjoint(linhas_val), "Linha de voo presente em treino e validação!"

    info_split = (f"Treino: {len(df_treino_split)} amostras ({len(linhas_treino)} linhas de voo) | "
                  f"Validação: {len(df_val_split)} amostras ({len(linhas_val)} linhas de voo)")

    # Cache em disco (Utils/CacheDataset.py): se existir para estas bandas, as janelas são lidas por
    # memory mapping em vez de reabrir e decodificar os GeoTIFFs a cada época. Os tensores entregues
    # são idênticos aos do STARCOPDataset; sem cache válido, cai na leitura direta dos GeoTIFFs.
    pasta_cache = pasta_cache_padrao(DIRETORIO_DADOS)
    produtos_cache = list(produtos_entrada) + ["labelbinary", "weight_mag1c"]
    if usar_cache and cache_valido(pasta_cache, df_train, produtos_cache):
        ClasseDataset = lambda df, modo: STARCOPCacheDataset(df, produtos_entrada, ["labelbinary"], weight_loss="weight_mag1c",
                                                             modo_treino=modo, pasta_cache=pasta_cache)
        leitura_dados = "cache"
        info_split += f"\nLeitura dos dados: cache em disco ({pasta_cache.replace(os.sep, '/')})"
    else:
        ClasseDataset = lambda df, modo: STARCOPDataset(df, produtos_entrada, ["labelbinary"], weight_loss="weight_mag1c",
                                                        modo_treino=modo)
        motivo_sem_cache = "desativado" if not usar_cache else "cache ausente/incompleto: rode a célula do cache no main.ipynb"
        leitura_dados = "GeoTIFF"
        info_split += f"\nLeitura dos dados: GeoTIFF ({motivo_sem_cache})"

    # Treino também recebe a janela inteira: os 49 patches de 128x128 são recortados na GPU (ver loop).
    dataset_treino = ClasseDataset(df_treino_split, False)
    dataset_val = ClasseDataset(df_val_split, False)
    
    normalizador = DataNormalizer(produtos_entrada).to(device)
    
    # persistent_workers: os workers do treino continuam vivos entre as épocas. No Windows (spawn) cada
    # pool de 4 workers leva de 30 s a 1 min para subir; sem isso, esse custo se repetia em toda época.
    # A validação não é persistente: manter os dois pools vivos deixa 8 processos (cada um com o torch
    # carregado) ocupando RAM o treino inteiro. prefetch_factor: lotes preparados à frente da GPU.
    dataloader_treino = DataLoader(
        dataset_treino, batch_size=4, shuffle=True, num_workers=4, pin_memory=True,
        persistent_workers=True, prefetch_factor=4,
        generator=torch.Generator().manual_seed(semente)  # ordem de embaralhamento reprodutível
    )

    dataloader_val = DataLoader(
        dataset_val, batch_size=4, shuffle=False, num_workers=4, pin_memory=True,
        persistent_workers=False, prefetch_factor=2
    )

    modelo = modelo_escolhido(in_channels=len(produtos_entrada), out_channels=1).to(device)
    
    caminho_salvamento = f"Modelos_treinados/{nome_modelo_salvar}.pth"
    os.makedirs("Modelos_treinados", exist_ok=True)
    
    if os.path.exists(caminho_salvamento):
        info_split += "\nPesos existentes carregados de: " + caminho_salvamento
        modelo.load_state_dict(torch.load(caminho_salvamento, map_location=device, weights_only=True))

    # Checkpoints de todas as épocas: Checkpoints/<nome do modelo>/treino<N>_epoca_<EEE>.pth
    # O número do treino evita sobrescrever checkpoints caso o mesmo modelo seja treinado novamente.
    numero_treino = proximo_numero_treino(nome_modelo_salvar)
    pasta_checkpoints = os.path.join("Checkpoints", nome_modelo_salvar)
    os.makedirs(pasta_checkpoints, exist_ok=True)

    optimizer = optim.Adam(modelo.parameters(), lr=1e-4)

    if selected_loss == "FD":
        criterion = FocalDiceLoss(alpha=0.25, gamma=2.0, weight_focal=1.0, weight_dice=1.0)
    else:
        criterion = nn.BCEWithLogitsLoss(reduction='none')

    scaler = torch.amp.GradScaler('cuda') 

    augmentacoes = K.AugmentationSequential(
        K.RandomHorizontalFlip(p=0.5),
        K.RandomVerticalFlip(p=0.5),
        K.RandomRotation(degrees=90.0, p=0.5),
        data_keys=["input", "mask", "mask"], 
        same_on_batch=False
    )

    epocas = 200
    paciencia_maxima = 10 
    melhor_f1 = starting_point
    paciencia_atual = 0
    ultimo_f1 = None
    ultima_loss = None
    epoca_melhor = None

    def linhas_status(titulo_epoca):
        txt_melhor = f"{melhor_f1:.4f}" + (f" (época {epoca_melhor})" if epoca_melhor else "")
        txt_ultimo = f"{ultimo_f1:.4f}" if ultimo_f1 is not None else "-"
        txt_loss = f"{ultima_loss:.4f}" if ultima_loss is not None else "-"
        return [info_split,
                "",
                titulo_epoca,
                f"Melhor F1-score     : {txt_melhor}",
                f"Último F1-score     : {txt_ultimo}",
                f"Loss média (última) : {txt_loss}",
                f"Épocas sem melhora  : {paciencia_atual}/{paciencia_maxima}"]

    # Painel + barra de progresso são redesenhados juntos (no máximo 1x por segundo).
    # Não usamos o tqdm para escrever na saída: no Jupyter do VS Code os códigos de controle
    # do tqdm (stderr) sobrescreviam o painel impresso no stdout.
    ultimo_desenho = [0.0]

    def desenhar_progresso(etapa, n, total, inicio, postfix="", forcar=False):
        agora = time.time()
        if not forcar and n < total and agora - ultimo_desenho[0] < 1.0:
            return
        ultimo_desenho[0] = agora
        barra = tqdm.format_meter(n, total, agora - inicio, ncols=100,
                                  prefix=f"Época {epoca+1} [{etapa}]", postfix=postfix or None)
        mostrar_painel(cabecalho, linhas_status(f"Época atual         : {epoca+1}/{epocas}") + ["", barra])

    for epoca in range(epocas):
        modelo.train()
        loss_acumulada = 0.0
        inicio_epoca = time.time()

        total_treino = len(dataloader_treino)
        inicio = time.time()
        desenhar_progresso("Treino", 0, total_treino, inicio, forcar=True)
        for i_batch, batch in enumerate(dataloader_treino, 1):
            # Janelas 512x512 -> 49 patches 128x128 (passo 64) por janela, recortados já na GPU.
            # Mesma grade e ordem de extrair_patches_treino (Růžička et al., 2023).
            inputs = recortar_patches_lote(batch["input"].to(device, non_blocking=True))
            targets = recortar_patches_lote(batch["output"].to(device, non_blocking=True))
            pesos_loss = recortar_patches_lote(batch["weight_loss"].to(device, non_blocking=True))

            indices_shuffled = torch.randperm(inputs.shape[0], device=device)
            inputs = inputs[indices_shuffled]
            targets = targets[indices_shuffled]
            pesos_loss = pesos_loss[indices_shuffled]

            inputs, targets, pesos_loss = augmentacoes(inputs, targets, pesos_loss)

            inputs = normalizador(inputs)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                previsoes = modelo(inputs)
                if selected_loss == "FD":
                    loss = criterion(previsoes, targets, weight_map=pesos_loss)
                else:
                    loss = (criterion(previsoes, targets) * pesos_loss).mean() #LOSS DO BCE 

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_acumulada += loss.item()
            desenhar_progresso("Treino", i_batch, total_treino, inicio,
                               postfix=f"Loss={loss.item():.4f}")

        media_loss = loss_acumulada / len(dataloader_treino)
        ultima_loss = media_loss

        modelo.eval()
        f1_total = 0.0
        num_amostras = 0
        loss_val_acumulada = 0.0

        with torch.no_grad():
            total_val = len(dataloader_val)
            inicio = time.time()
            desenhar_progresso("Validação", 0, total_val, inicio, forcar=True)
            for i_batch, batch in enumerate(dataloader_val, 1):
                inputs = batch["input"].to(device, non_blocking=True)
                targets = batch["output"].to(device, non_blocking=True)
                pesos_loss = batch["weight_loss"].to(device, non_blocking=True)

                inputs = normalizador(inputs)

                with torch.amp.autocast('cuda'):
                    previsoes = modelo(inputs)
                    if selected_loss == "FD":
                        loss_val = criterion(previsoes, targets, weight_map=pesos_loss)
                    else:
                        loss_val = (criterion(previsoes, targets) * pesos_loss).mean()
                loss_val_acumulada += loss_val.item()

                soma_f1_batch, qtd_amostras = calcular_f1_score(previsoes, targets)
                f1_total += soma_f1_batch
                num_amostras += qtd_amostras
                desenhar_progresso("Validação", i_batch, total_val, inicio)

        media_f1 = f1_total / num_amostras
        media_loss_val = loss_val_acumulada / len(dataloader_val)
        ultimo_f1 = media_f1

        caminho_checkpoint = os.path.join(pasta_checkpoints, f"treino{numero_treino}_epoca_{epoca+1:03d}.pth")
        torch.save(modelo.state_dict(), caminho_checkpoint)

        novo_melhor = media_f1 > melhor_f1
        if novo_melhor:
            melhor_f1 = media_f1
            epoca_melhor = epoca + 1
            paciencia_atual = 0
            torch.save(modelo.state_dict(), caminho_salvamento)
        else:
            paciencia_atual += 1

        salvar_epoca_csv({
            "Treino #": numero_treino,
            "Nome do Modelo": nome_modelo_salvar,
            "Modelo": nome_base,
            "Bandas": nome_bandas,
            "Canais": len(produtos_entrada),
            "Loss": selected_loss,
            "Época": epoca + 1,
            "Loss Treino": round(media_loss, 6),
            "Loss Validação": round(media_loss_val, 6),
            "F1 Validação": round(media_f1, 6),
            "Melhor F1": round(melhor_f1, 6),
            "Época Melhor F1": epoca_melhor if epoca_melhor else "",
            "Novo Melhor": "Sim" if novo_melhor else "Não",
            "Épocas sem Melhora": paciencia_atual,
            "Tempo Época (s)": round(time.time() - inicio_epoca, 1),
            "GPU": nome_gpu,
            "Semente": semente,
            "Leitura dos Dados": leitura_dados,
            "Data/Hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Checkpoint": caminho_checkpoint.replace(os.sep, "/"),
        })

        if paciencia_atual >= paciencia_maxima:
            break

    motivo = "early stopping" if paciencia_atual >= paciencia_maxima else "limite de épocas atingido"
    mostrar_painel(cabecalho, linhas_status(f"Treino finalizado   : {epoca+1} épocas ({motivo})"))