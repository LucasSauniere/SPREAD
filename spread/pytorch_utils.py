import torch 
import torch.nn as nn

#    ___        _               _                   
#   / __|  _ __| |_ ___ _ __   | |___ ______ ___ ___
#  | (_| || (_-<  _/ _ \ '  \  | / _ (_-<_-</ -_|_-<
#   \___\_,_/__/\__\___/_|_|_| |_\___/__/__/\___/__/
#                                                   


class RMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        
    def forward(self,yhat,y):
        return torch.sqrt(self.mse(yhat,y))


def set_deterministic(seed=42):
    import torch, random, numpy as np
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def init_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')