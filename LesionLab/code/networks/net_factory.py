from networks.unet2d import UNet2D
from transformers import SegformerForSemanticSegmentation, SegformerConfig
import torch
import numpy as np


def net_factory(net_type="unet"):
    if net_type == "unet":
        net = UNet2D().cuda()
    elif net_type =="segformer":
        model_name = "nvidia/mit-b2"
        net = SegformerForSemanticSegmentation.from_pretrained(model_name)
        net.config.num_labels = 2  
        net.decode_head.classifier = torch.nn.Conv2d(768, net.config.num_labels, kernel_size=1)
        net.cuda()
    else:
        net = None 
    return net