import math
import torch
from torch import nn, einsum
import torch.nn.functional as F
from inspect import isfunction

from torch.utils import data
from torchvision import transforms, utils

import numpy as np
# from tqdm import tqdm
from tqdm.auto import tqdm
from einops import rearrange

from time import time
from functools import partial

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import copy

from pathlib import Path

# from torch.nn import Module, ModuleList
from torch.amp import autocast
from torch.utils.data import DataLoader

from torch.optim import Adam



#   _   _      _
#  | | | | ___| |_ __   ___ _ __ ___
#  | |_| |/ _ \ | '_ \ / _ \ '__/ __|
#  |  _  |  __/ | |_) |  __/ |  \__ \
#  |_| |_|\___|_| .__/ \___|_|  |___/
#               |_|

def default(val, d):
    if val is not None:
        return val
    return d() if isfunction(d) else d

def cycle(dl):
    while True:
        for data in dl:
            yield data

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

class EMA():
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose2d(dim, dim, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)

class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.InstanceNorm2d(dim, affine = True)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)

# class Rezero(nn.Module):
#     def __init__(self, fn):
#         super().__init__()
#         self.fn = fn
#         self.g = nn.Parameter(torch.zeros(1))
        
class Rezero(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.g = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.fn(x) * self.g


#   ____        _ _     _ _               _     _            _
#  | __ ) _   _(_) | __| (_)_ __   __ _  | |__ | | ___   ___| | _____
#  |  _ \| | | | | |/ _` | | '_ \ / _` | | '_ \| |/ _ \ / __| |/ / __|
#  | |_) | |_| | | | (_| | | | | | (_| | | |_) | | (_) | (__|   <\__ \
#  |____/ \__,_|_|_|\__,_|_|_| |_|\__, | |_.__/|_|\___/ \___|_|\_\___/
#                                 |___/

class Block(nn.Module):
    def __init__(self, dim, dim_out, groups = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim_out, 3, padding=1),
            nn.GroupNorm(groups, dim_out),
            Mish()
        )
    def forward(self, x):
        return self.block(x)

class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim, groups = 8):
        super().__init__()
        self.mlp = nn.Sequential(
            Mish(),
            nn.Linear(time_emb_dim, dim_out)
        )

        self.block1 = Block(dim, dim_out)
        self.block2 = Block(dim_out, dim_out)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        h += self.mlp(time_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.res_conv(x)


class LinearAttention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 32):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x)
        q, k, v = rearrange(qkv, 'b (qkv heads c) h w -> qkv b heads c (h w)', heads = self.heads, qkv=3)
        k = k.softmax(dim=-1)
        context = torch.einsum('bhdn,bhen->bhde', k, v)
        out = torch.einsum('bhde,bhdn->bhen', context, q)
        out = rearrange(out, 'b heads c (h w) -> b (heads c) h w', heads=self.heads, h=h, w=w)
        return self.to_out(out)

#   _   _            _                         _      _
#  | | | |_ __   ___| |_   _ __ ___   ___   __| | ___| |
#  | | | | '_ \ / _ \ __| | '_ ` _ \ / _ \ / _` |/ _ \ |
#  | |_| | | | |  __/ |_  | | | | | | (_) | (_| |  __/ |
#   \___/|_| |_|\___|\__| |_| |_| |_|\___/ \__,_|\___|_|
# 


class Unet(nn.Module):
    def __init__(
        self,
        dim,
        out_dim=None,
        dim_mults=(1, 2, 4, 8),
        groups=8,
        channels=3,
        num_classes=None  # Default to None for denoising-only mode
    ):
        super().__init__()
        self.channels = channels
        self.num_classes = num_classes  # Store num_classes

        dims = [channels, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        self.time_pos_emb = SinusoidalPosEmb(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            Mish(),
            nn.Linear(dim * 4, dim)
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                ResnetBlock(dim_in, dim_out, time_emb_dim=dim),
                ResnetBlock(dim_out, dim_out, time_emb_dim=dim),
                Residual(Rezero(LinearAttention(dim_out))),
                Downsample(dim_out) if not is_last else nn.Identity()
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = ResnetBlock(mid_dim, mid_dim, time_emb_dim=dim)
        self.mid_attn = Residual(Rezero(LinearAttention(mid_dim)))
        self.mid_block2 = ResnetBlock(mid_dim, mid_dim, time_emb_dim=dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)

            self.ups.append(nn.ModuleList([
                ResnetBlock(dim_out * 2, dim_in, time_emb_dim=dim),
                ResnetBlock(dim_in, dim_in, time_emb_dim=dim),
                Residual(Rezero(LinearAttention(dim_in))),
                Upsample(dim_in) if not is_last else nn.Identity()
            ]))

        out_dim = default(out_dim, channels)
        self.final_conv = nn.Sequential(
            Block(dim, dim),
            nn.Conv2d(dim, out_dim, 1)
        )

        # Classification head (initialized only if num_classes is specified)
        if num_classes is not None:
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),  # Global average pooling
                nn.Flatten(),
                nn.Linear(mid_dim, num_classes)  # Fully connected for class logits
            )
        else:
            self.classifier = None

    def forward(self, x, time):
        t = self.time_pos_emb(time)
        t = self.mlp(t)

        h = []

        # Downsampling path
        for resnet, resnet2, attn, downsample in self.downs:
            x = resnet(x, t)
            x = resnet2(x, t)
            x = attn(x)
            h.append(x)
            x = downsample(x)

        # Bottleneck
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # Upsampling path
        for resnet, resnet2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, t)
            x = resnet2(x, t)
            x = attn(x)
            x = upsample(x)

        # Denoising output
        denoised_image = self.final_conv(x)

        # Classification output (only if classifier is defined)
        if self.classifier is not None:
            class_logits = self.classifier(x)  # Classify based on bottleneck features
            return denoised_image, class_logits

        # Denoising-only mode
        return denoised_image






#    ____                     _                   _ _  __  __           _
#   / ___| __ _ _   _ ___ ___(_) __ _ _ __     __| (_)/ _|/ _|_   _ ___(_) ___  _ __
#  | |  _ / _` | | | / __/ __| |/ _` | '_ \   / _` | | |_| |_| | | / __| |/ _ \| '_ \
#  | |_| | (_| | |_| \__ \__ \ | (_| | | | | | (_| | |  _|  _| |_| \__ \ | (_) | | | |
#   \____|\__,_|\__,_|___/___/_|\__,_|_| |_|  \__,_|_|_| |_|  \__,_|___/_|\___/|_| |_|
#

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def noise_like(shape, device, repeat=False):
    repeat_noise = lambda: torch.randn((1, *shape[1:]), device=device).repeat(shape[0], *((1,) * (len(shape) - 1)))
    noise = lambda: torch.randn(shape, device=device)
    return repeat_noise() if repeat else noise()

def cosine_beta_schedule(timesteps, s = 0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, a_min = 0, a_max = 0.999)

class GaussianDiffusion(nn.Module):
    def __init__(
        self, 
        denoise_fn, 
        *,
        image_size=256,
        channels=3,
        timesteps=1000,
        loss_type='l1',
        betas=None,
        denoising_loss_weight=1.0,
        classification_loss_weight=1.0,
        num_classes=None  # Optional parameter to enable classification
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.denoise_fn = denoise_fn
        self.denoising_loss_weight = denoising_loss_weight
        self.classification_loss_weight = classification_loss_weight
        self.num_classes = num_classes  # Track num_classes to enable classification if specified

        if betas is not None:
            betas = betas.detach().cpu().numpy() if isinstance(betas, torch.Tensor) else betas
        else:
            betas = cosine_beta_schedule(timesteps)

        # Register buffers for betas and alphas
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def q_sample(self, x_start, t, noise=None):
        noise = noise if noise is not None else torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def p_losses(self, x_start, t, noise=None, labels=None):
        b, c, h, w = x_start.shape
        noise = noise if noise is not None else torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        
        # Get both denoised image and class predictions
        denoised_image, class_logits = self.denoise_fn(x_noisy, t)
        
        # Denoising loss
        if self.loss_type == 'l1':
            denoising_loss = F.l1_loss(denoised_image, noise)
        elif self.loss_type == 'l2':
            denoising_loss = F.mse_loss(denoised_image, noise)
        else:
            raise NotImplementedError("Unknown loss type")

        # Classification loss (if labels are provided and num_classes is set)
        if labels is not None and self.num_classes is not None:
            classification_loss = F.cross_entropy(class_logits, labels)
        else:
            classification_loss = torch.tensor(0.0, device=x_start.device)

        # Combine losses with their respective weights
        total_loss = (
            self.denoising_loss_weight * denoising_loss +
            self.classification_loss_weight * classification_loss
        )
        
        return total_loss, denoising_loss, classification_loss

    def forward(self, x, labels=None):
        b, c, h, w, device = *x.shape, x.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(x, t, labels=labels)


class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        dataset,
        *,
        ema_decay=0.995,
        image_size=256,
        train_batch_size=32,
        train_lr=2e-5,
        train_num_steps=100000,
        gradient_accumulate_every=2,
        fp16=False,
        step_start_ema=2000,
        update_ema_every=10,
        rank=[0, 1, 2],
        num_workers=128,
        save_every=5000,
        sample_every=5000,
        logdir='./logs',
        denoising_loss_weight=0.7,  # Customizable weight for denoising loss
        classification_loss_weight=0.3,  # Customizable weight for classification loss
    ):
        super().__init__()
        self.model = torch.nn.DataParallel(diffusion_model, device_ids=rank)
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every

        self.step_start_ema = step_start_ema
        self.save_every = save_every
        self.sample_every = sample_every

        self.batch_size = train_batch_size
        self.image_size = image_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps

        # self.logdir = Path(logdir)
        # self.logdir.mkdir(exist_ok=True)

        # self.ds = Galaxies(folder, image_size, minmaxnorms=(0, 5.5))
        # self.ds = dataset
        # self.dl = cycle(DataLoader(self.ds, batch_size=train_batch_size, shuffle=True, num_workers=num_workers))

        self.dl = dataset
        self.dl = cycle(self.dl)


        self.opt = Adam(diffusion_model.parameters(), lr=train_lr)

        self.denoising_loss_weight = denoising_loss_weight
        self.classification_loss_weight = classification_loss_weight

        # Loss functions for denoising and classification
        self.denoising_loss_fn = nn.MSELoss()
        # self.classification_loss_fn = nn.MSELoss()  # Replace with CrossEntropyLoss if needed
        self.classification_loss_fn = nn.CrossEntropyLoss()


        self.fp16 = fp16
        if self.fp16:
            self.scaler = GradScaler()

        self.step = 0
        self.reset_parameters()

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    # def save(self, milestone):
    #     data = {
    #         'step': self.step,
    #         'model': self.model.state_dict(),
    #         'ema': self.ema_model.state_dict()
    #     }
    #     torch.save(data, str(self.logdir / f'{milestone:08d}-model.pt'))

    # def load(self, milestone):
    #     data = torch.load(str(self.logdir / f'{milestone:08d}-model.pt'))
    #     self.step = data['step']
    #     self.model.load_state_dict(data['model'])
    #     self.ema_model.load_state_dict(data['ema'])

    def train(self):
        t1 = time()
        while self.step < self.train_num_steps:
            for i in range(self.gradient_accumulate_every):
                data, labels = next(self.dl)  # Assuming dataset returns 
                data, labels = data.cuda(), labels.cuda()

                while torch.any(~torch.isfinite(data)):
                    print("NAN DETECTED!!")
                    data = next(self.dl).cuda()

                self.opt.zero_grad()
                # Use autocast for mixed precision training if enabled
                if self.fp16:
                    with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                        denoised_psfs, zernike_coeffs_pred = self.model(data, labels=labels)

                        # Calculate losses
                        denoising_loss = self.denoising_loss_fn(denoised_psfs, data)
                        classification_loss = self.classification_loss_fn(zernike_coeffs_pred, zernike_coeffs)

                        # Weighted total loss
                        total_loss = (self.denoising_loss_weight * denoising_loss) + \
                                     (self.classification_loss_weight * classification_loss)
                    
                    self.scaler.scale(total_loss).backward()
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    denoised_psfs, zernike_coeffs_pred = self.model(data)

                    # Calculate losses
                    denoising_loss = self.denoising_loss_fn(denoised_psfs, data)
                    classification_loss = self.classification_loss_fn(zernike_coeffs_pred, zernike_coeffs)

                    # Weighted total loss
                    total_loss = (self.denoising_loss_weight * denoising_loss) + \
                                 (self.classification_loss_weight * classification_loss)

                    total_loss.backward()
                    self.opt.step()

                t0 = time.time()
                print(f'{self.step}: Total Loss: {total_loss.item()}, '
                      f'Denoising Loss: {denoising_loss.item()}, '
                      f'Classification Loss: {classification_loss.item()}, delta_t: {t0 - t1:.03f}')
                t1 = time.time()

                # # Log the loss
                # with open(str(self.logdir / 'loss.txt'), 'a') as df:
                #     df.write(f'{self.step},{total_loss.item()},{denoising_loss.item()},{classification_loss.item()}\n')

            # EMA update
            if self.step % self.update_ema_every == 0:
                self.step_ema()

            # Save samples periodically
            if self.step % self.sample_every == 0:
                batches = num_to_groups(18, self.batch_size)
                all_images_list = list(map(lambda n: self.ema_model.module.sample(self.image_size, batch_size=n), batches))
                all_images = torch.cat(all_images_list, dim=0)
                all_images = torch.flip(all_images, dims=[1])  # map channels correctly for output
                all_images = all_images + 1
                all_images = list(map(lambda x: (x - x.min()) / (x.max() - x.min()), all_images))

                # utils.save_image(all_images, str(self.logdir / f'{self.step:08d}-sample.jpg'), nrow=6)

            # Save model periodically
            if self.step != 0 and self.step % self.save_every == 0:
                self.save(self.step)

            self.step += 1

        print('training completed')