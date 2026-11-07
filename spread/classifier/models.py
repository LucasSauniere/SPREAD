

"""
  _        _  _     _   ___  
 | |   ___| \| |___| |_| __| 
 | |__/ -_) .` / -_)  _|__ \ 
 |____\___|_|\_\___|\__|___/ 
                             
"""


import torch.nn as nn

class LeNet5(nn.Module):
    def __init__(self, num_classes=10, n_input_channels=1, n_input_padding=0):
        super(LeNet5, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(n_input_channels, 6, kernel_size=5, stride=1, padding=n_input_padding),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2))  # apply average pooling instead
        self.layer2 = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2))
        self.fc0 = nn.Linear(400, 120)
        # self.fc0 = nn.Linear(256, 120)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(120, 84)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(84, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc0(out)
        out = self.relu(out)
        out = self.fc1(out)
        out = self.relu1(out)
        out = self.fc2(out)
        return out

"""
  _        _  _     _     ___                               _ 
 | |   ___| \| |___| |_  |_ _|_ __  _ __ _ _ _____ _____ __| |
 | |__/ -_) .` / -_)  _|  | || '  \| '_ \ '_/ _ \ V / -_) _` |
 |____\___|_|\_\___|\__| |___|_|_|_| .__/_| \___/\_/\___\__,_|
                                   |_|                        
"""


class LeNet5_Improved(nn.Module):
    def __init__(self,num_classes):
        # Super function. It inherits from nn.Module and we can access everythink in nn.Module
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), # inplace=True helps to save some memory
            
            nn.Conv2d(32, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 32, kernel_size=5, stride=2, padding=14), # compute same padding by hand
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), # inplace=True helps to save some memory
            
            nn.Conv2d(64, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 64, kernel_size=5, stride=2, padding=6), # compute same padding by hand
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.25)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(128*1*1, num_classes)
        )
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(-1, 128*1*1)
        x = self.fc(x)
        
        return x


"""
  ___        _  _     _   
 | _ \___ __| \| |___| |_ 
 |   / -_|_-< .` / -_)  _|
 |_|_\___/__/_|\_\___|\__|
                          
"""

# class ResNet(nn.Module):

#     def __init__(self, block, layers):
#         self.inplanes = 64
#         super(ResNet, self).__init__()
#         self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=1, padding=3,
#                                bias=False)
#         self.bn1 = nn.BatchNorm2d(64)
#         self.relu = nn.ReLU(inplace=True)
#         self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
#         self.layer1 = self._make_layer(block, 64, layers[0])
#         self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
#         self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
#         self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
#         self.avgpool = nn.AvgPool2d(7, stride=1)
#         self.fc = nn.Linear(2048, num_classes)

#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
#                 m.weight.data.normal_(0, math.sqrt(2. / n))
#             elif isinstance(m, nn.BatchNorm2d):
#                 m.weight.data.fill_(1)
#                 m.bias.data.zero_()

#     def _make_layer(self, block, planes, blocks, stride=1):
#         downsample = None
#         if stride != 1 or self.inplanes != planes * block.expansion:
#             downsample = nn.Sequential(
#                 nn.Conv2d(self.inplanes, planes * block.expansion,
#                           kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(planes * block.expansion),
#             )

#         layers = []
#         layers.append(block(self.inplanes, planes, stride, downsample))
#         self.inplanes = planes * block.expansion
#         for i in range(1, blocks):
#             layers.append(block(self.inplanes, planes))

#         return nn.Sequential(*layers)

#     def forward(self, x):
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         x = self.maxpool(x)

#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.layer4(x)

#         x = self.avgpool(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)

#         return x


# def resnet18(pretrained=False, **kwargs):
#     model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs).cuda()
#     name = "resnet18"
#     return model, name



# def resnet34(pretrained=False, **kwargs):
#     model = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs).cuda()
#     name = "resnet34"
#     return model, name


class TanhSecure(nn.Module):
    def __init__(self,sec_factor=1.2):
        super(TanhSecure, self).__init__()
        self.sec_factor = sec_factor
        self.tanh = nn.Tanh()

    def forward(self, x):
        return self.sec_factor * self.tanh(x)

# class ZerNet(nn.Module):
#     def __init__(self,num_classes,sec_factor=1.2):
#         super(ZerNet, self).__init__()

#         self.cvs = nn.Sequential(
#             nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3),
#             nn.BatchNorm2d(32),
#             nn.ReLU(),
#             nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3),
#             nn.MaxPool2d(kernel_size = 2, stride = 2),
#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
#             nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3),
#             nn.MaxPool2d(kernel_size = 2, stride = 2),
#         )

#         self.fcs = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(1600, 256),
#             nn.ReLU(),
#             nn.Linear(256, num_classes),
#             # nn.Tanh(),
#             TanhSecure(sec_factor)
#         )

#     def forward(self, x):
#         x = self.cvs(x)
#         x = self.fcs(x)
#         return x

class ZerNet(nn.Module):
    def __init__(self, num_classes, img_size=32, sec_factor=1.2):
        super(ZerNet, self).__init__()
        
        self.img_size = img_size
        
        self.cvs = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3),
            # Paper-era architecture (D-21): batch norm + ReLU after the first convolution.
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Calculate the flattened size after convolutions
        self.flattened_size = self._get_flattened_size(img_size)
        
        self.fcs = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flattened_size, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
            TanhSecure(sec_factor)
        )

    def _get_flattened_size(self, img_size):
        """Calculate the size of the flattened tensor after conv layers"""
        # Simulate the forward pass through conv layers
        x = torch.zeros(1, 1, img_size, img_size)
        x = self.cvs(x)
        return x.numel()  # Total number of elements

    def forward(self, x):
        x = self.cvs(x)
        x = self.fcs(x)
        return x


"""
 _____         _   _      _                _                              _ 
|__  /___ _ __| \ | | ___| |_    ___ _ __ | |__   __ _ _ __   ___ ___  __| |
  / // _ \ '__|  \| |/ _ \ __|  / _ \ '_ \| '_ \ / _` | '_ \ / __/ _ \/ _` |
 / /|  __/ |  | |\  |  __/ |_  |  __/ | | | | | | (_| | | | | (_|  __/ (_| |
/____\___|_|  |_| \_|\___|\__|  \___|_| |_|_| |_|\__,_|_| |_|\___\___|\__,_|
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, num_filters=16, kernel_size=3, activation='relu', pooling=False):
        super(ConvBlock, self).__init__()
        self.pooling = pooling
        self.activation = activation
        
        if not pooling:
            # 1x1 conv
            self.conv1x1 = nn.Conv2d(in_channels, num_filters, kernel_size=1, padding=0)
            self.conv_main = nn.Conv2d(num_filters, 2*num_filters, kernel_size=kernel_size, padding=kernel_size//2)
        else:
            # Max pooling followed by conv
            self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size//2)
            self.conv_main = nn.Conv2d(in_channels, 2*num_filters, kernel_size=kernel_size, padding=kernel_size//2)
        
        # Batch normalization for better training stability
        self.bn = nn.BatchNorm2d(2*num_filters)
    
    def forward(self, x):
        if not self.pooling:
            x = self.conv1x1(x)
            if self.activation == 'relu':
                x = F.relu(x)
        else:
            x = self.maxpool(x)
        
        x = self.conv_main(x)
        x = self.bn(x)  # Added batch normalization
        
        if self.activation == 'relu':
            x = F.relu(x)
        
        return x

class InceptionBlock(nn.Module):
    def __init__(self, in_channels, num_filters=16, activation='relu'):
        super(InceptionBlock, self).__init__()
        
        # Three parallel paths
        self.conv_block1 = ConvBlock(in_channels, num_filters, kernel_size=3, activation=activation, pooling=False)
        self.conv_block2 = ConvBlock(in_channels, num_filters, kernel_size=5, activation=activation, pooling=False)
        self.conv_block3 = ConvBlock(in_channels, num_filters, kernel_size=3, activation=activation, pooling=True)
        
        # 1x1 conv to reduce channels after concatenation
        total_filters = 2*num_filters * 3  # Each block outputs 2*num_filters
        self.reduce_conv = nn.Conv2d(total_filters, num_filters*2, kernel_size=1)
        self.bn_reduce = nn.BatchNorm2d(num_filters*2)
    
    def forward(self, x):
        branch1 = self.conv_block1(x)
        branch2 = self.conv_block2(x)
        branch3 = self.conv_block3(x)
        
        # Concatenate along channel dimension
        concat = torch.cat([branch1, branch2, branch3], dim=1)
        
        # Reduce channels
        out = self.reduce_conv(concat)
        out = self.bn_reduce(out)
        out = F.relu(out)
        
        return out

class DenseBlock(nn.Module):
    def __init__(self, input_size, num_filters=256, activation='relu', 
                 dropout_rate=0.25, final_activation='tanh', output_size=None):
        super(DenseBlock, self).__init__()
        
        self.dense1 = nn.Linear(input_size, num_filters)
        self.dropout = nn.Dropout(dropout_rate)
        self.output_layer = nn.Linear(num_filters, output_size)
        self.final_activation = final_activation
        self.bn = nn.BatchNorm1d(num_filters)  # Added batch normalization
    
    def forward(self, x):
        x = self.dense1(x)
        x = self.bn(x)  # Added batch normalization
        x = F.relu(x)
        x = self.dropout(x)
        x = self.output_layer(x)
        
        if self.final_activation == 'tanh':
            x = torch.tanh(x)
        elif self.final_activation == 'sigmoid':
            x = torch.sigmoid(x)
        # For 'relu' or None, return as is (linear output)
        
        return x

class ImprovedZerNet(nn.Module):
    def __init__(self, img_size, N_orders, final_activation='tanh', dropout_rate=0.25):
        super(ImprovedZerNet, self).__init__()
        
        # Three inception blocks
        self.inception1 = InceptionBlock(1, num_filters=16)  # Input has 1 channel
        self.inception2 = InceptionBlock(32, num_filters=16)  # Previous block outputs 32 channels
        self.inception3 = InceptionBlock(32, num_filters=16)  # Previous block outputs 32 channels
        
        # Global Average Pooling instead of just flattening for better generalization
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Calculate flattened size after inception blocks and pooling
        self.flatten_size = 32  # After global avg pooling: 32 channels * 1 * 1
        
        # Dense block
        self.dense_block = DenseBlock(
            input_size=self.flatten_size,
            num_filters=256,
            dropout_rate=dropout_rate,
            final_activation=final_activation,
            output_size=N_orders
        )
    
    def forward(self, x):
        x = self.inception1(x)
        x = self.inception2(x)
        x = self.inception3(x)
        
        # Global average pooling instead of flatten
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        x = self.dense_block(x)
        
        return x


class ZerNetMini(nn.Module):
    """
    Minimal, physics-aware CNN for 16x16 PSFs → Zernike coefficients [-1, 1].
    """
    def __init__(self, num_classes, img_size=16, dense_units=128):
        super().__init__()
        self.img_size = img_size

        # --- Feature extractor ---
        self.encoder = nn.Sequential(
            # Conv1: preserve spatial size
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            
            # Conv2: preserve size, mild regularization
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 → 8
            
            # Conv3: extract more compact spatial info
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 8 → 4
        )

        # --- Compute flattened feature size dynamically ---
        with torch.no_grad():
            x = torch.zeros(1, 1, img_size, img_size)
            fsize = self.encoder(x).numel()

        # --- Lightweight regressor ---
        self.decoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fsize, dense_units),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(dense_units, num_classes),
            nn.Hardtanh(min_val=-1.1, max_val=1.1)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# def zernet_enhanced(img_size, N_orders, final_activation='tanh', dropout_rate=0.25):
#     """
#     Create the ImprovedZerNet model
    
#     Args:
#         img_size: Size of input images (assumed square)
#         N_orders: Number of output neurons
#         final_activation: Final activation function ('tanh', 'sigmoid', or None)
#         dropout_rate: Dropout rate for regularization
    
#     Returns:
#         PyTorch model
#     """
#     model = ImprovedZerNet(img_size, N_orders, final_activation, dropout_rate)

#         # Initialize weights using Xavier/Glorot initialization
#     def init_weights(m):
#         if isinstance(m, (nn.Conv2d, nn.Linear)):
#             nn.init.xavier_uniform_(m.weight)
#             if m.bias is not None:
#                 nn.init.zeros_(m.bias)
#         elif isinstance(m, nn.BatchNorm2d):
#             nn.init.ones_(m.weight)
#             nn.init.zeros_(m.bias)
    
#     model.apply(init_weights)

#     # name = "ZerNet_Enhanced"
#     return model

