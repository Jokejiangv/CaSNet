from model.generator.CaSNet_CWQ import ABNet
import torch
from ptflops import get_model_complexity_info
from torch import nn


model = ABNet()
print(sum(p.numel() for p in model.parameters()))

macs, params = get_model_complexity_info(model, (6, 16000), as_strings=True, backend='pytorch', print_per_layer_stat=False, verbose=True)
print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
print('{:<30}  {:<8}'.format('Number of parameters: ', params))