import torch.nn as nn
import segmentation_models_pytorch as smp


class HyperSTARCOP(nn.Module):
    """
    Modelo oficial HyperSTARCOP (Růžička et al., 2023 - Scientific Reports 13:19999).

    Reproduz exatamente a arquitetura do repositório oficial
    (https://github.com/spaceml-org/STARCOP, starcop/models/model_module.py -> configure_architecture,
    model_type "unet_semseg", semseg_backbone "mobilenet_v2"):

    - U-Net do segmentation_models_pytorch com encoder MobileNetV2 (~6.6M parâmetros).
    - Pesos do encoder: ImageNet apenas quando a entrada tem 3 canais (caso MultiSTARCOP);
      para qualquer outro número de canais o modelo é treinado do zero, como o HyperSTARCOP do artigo.
    - Saída em logits (activation=None), compatível com BCEWithLogitsLoss e com a FocalDiceLoss.

    Obs.: o smp exige altura e largura de entrada múltiplas de 32 (128x128 no treino e 512x512 no teste atendem).
    """
    def __init__(self, in_channels=4, out_channels=1):
        super().__init__()
        self.model = smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet" if in_channels == 3 else None,
            in_channels=in_channels,
            classes=out_channels,
            activation=None,
        )

    def forward(self, x):
        return self.model(x)
