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
