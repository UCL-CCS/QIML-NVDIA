import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from functools import reduce
import operator
from vae_base import *

from restormer_arch import *

import pdb


torch.set_default_dtype(torch.float32)
torch.manual_seed(0)
np.random.seed(0)


######### Transformer based VAE(Koopman) model #########
class VAE_fwd_2d_trans(nn.Module):
    def __init__(self, in_channel, out_channel, dim = 4, num_blocks = [2, 2, 2, 2], heads = [1, 2, 4, 4], ffn_expansion_factor = 2.66, bias = False, LayerNorm_type = 'WithBias', init_scale=1, grid_info = True):
        super(VAE_fwd_2d_trans, self).__init__()

        self.latent_dim = dim * 2 * 2 * 2
        
        if grid_info:
            self.grid_dim = 2
        else:
            self.grid_dim = 0

        self.patch_embed = OverlapPatchEmbed(self.grid_dim + in_channel, dim)

        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])
        
        self.down1_2 = Downsample(dim) ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        
        self.down2_3 = Downsample_4x(int(dim*2**1)) ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample_4x(int(dim*2**2)) ## From Level 3 to Level 4
        self.latent_mu = nn.Sequential(*[TransformerBlock(dim=int(dim*2**3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])
        self.latent_logvar = nn.Sequential(*[TransformerBlock(dim=int(dim*2**3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])


        self.up4_3 = Upsample_4x(int(dim*2**3)) ## From Level 4 to Level 3
        # self.reduce_chan_level3 = nn.Conv2d(int(dim*2**3), int(dim*2**2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])


        self.up3_2 = Upsample_4x(int(dim*2**2)) ## From Level 3 to Level 2
        # self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        
        self.up2_1 = Upsample(int(dim*2**1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        # self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])
        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.output = nn.Conv2d(dim, out_channel, kernel_size=3, stride=1, padding=1, bias=bias)

        self.encoder = nn.Sequential(
            self.patch_embed,  # [batch, dim, 64, 64]
            self.encoder_level1, # [batch, dim, 64, 64]
            self.down1_2, # [batch, dim*2, 32, 32]
            self.encoder_level2, # [batch, dim*2, 32, 32]
            self.down2_3, # [batch, dim*2*2, 8, 8]
            self.encoder_level3, # [batch, dim*2*2, 8, 8]
            self.down3_4) # [batch, dim*2*2*2, 2, 2]

        self.decoder = nn.Sequential(
            self.up4_3, # [batch, dim*2*2, 8, 8]
            self.decoder_level3, # [batch, dim*2*2, 8, 8]
            self.up3_2, # [batch, dim*2, 32, 32]
            self.decoder_level2, # [batch, dim*2, 32, 32]
            self.up2_1, # [batch, dim, 64, 64]
            self.decoder_level1, # [batch, dim, 64, 64]
            self.output) # [batch, out_channel, 64, 64]

        # assert forward_layers[0] == forward_layers[1], 'forward operator must be a square matrix'
        # self.forward_operator = nn.Linear(32 * 2 * 2, 32 * 2 * 2, bias=False)
        # self.next_mu = nn.Linear(32 * 2 * 2, 32 * 2 * 2, bias=False)
        # self.next_logvar = nn.Linear(32 * 2 * 2, 32 * 2 * 2, bias=False)
        self.forward_operator = nn.Linear(self.latent_dim * 2 * 2, self.latent_dim * 2 * 2, bias=False)
        self.next_mu = nn.Linear(self.latent_dim * 2 * 2, self.latent_dim * 2 * 2, bias=False)
        self.next_logvar = nn.Linear(self.latent_dim * 2 * 2, self.latent_dim * 2 * 2, bias=False)

    def reparameterize(self, mu, logvar):
        # equals to draw a sample from Gaussian distribution
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std  

    def forward(self, x):
        # Encoding
        if self.grid_dim > 0:
            grid = self.get_grid(x.shape[1], x.shape[0], x.device)
            x_grid = torch.cat((x, grid.permute(0, 2, 3, 1)), dim=-1)
            x_grid = x_grid.permute(0, 3, 1, 2)
        
        z_t = self.encoder(x_grid)
        # get mu and logvar
        mu1 = self.latent_mu(z_t)
        logvar1 = self.latent_logvar(z_t)
        logvar1 = torch.clamp(logvar1, -10, 10)
        x_identity = self.decoder(z_t)

        #  Forward
        # z_t_flat = z_t.reshape(z_t.size(0), -1) # flatten to [batch, (dim*2*2*2, *2, *2)]
        # z_t1 = self.forward_operator(z_t_flat)
        # z_t1 = z_t1.view(z_t1.size(0), 32, 2, 2) # reshape to [batch, dim*2*2*2, 2, 2]
        # # print('After forward operator: z_t:', z_t.shape, 'z_t1:', z_t1.shape)
        mu1_flat = mu1.reshape(mu1.size(0), -1) # flatten to [batch, latent_dim * 2 * 2]
        logvar1_flat = logvar1.reshape(logvar1.size(0), -1) # flatten to [batch, latent_dim * 2 * 2]
        z_t_re = self.reparameterize(mu1_flat, logvar1_flat)
        z_t1_re = self.forward_operator(z_t_re)

        # Get mu2 and logvar2 for the next time step
        mu2_flat = self.next_mu(z_t1_re)
        logvar2_flat = self.next_logvar(z_t1_re)
        logvar2_flat = torch.clamp(logvar2_flat, -10, 10)

        z_t1 = self.reparameterize(mu2_flat, logvar2_flat)
        # z_t1 = z_t1.view(z_t1.size(0), 32, 2, 2) # reshape to [batch, 32, 2, 2]
        z_t1 = z_t1.view(z_t1.size(0), self.latent_dim, 2, 2) # reshape to [batch, 32, 2, 2]
        # print('After forward operator: z_t:', z_t.shape, 'z_t1:', z_t1.shape)

        # Decoding
        x_pred = self.decoder(z_t1)
        # print('After decoder: x_pred:', x_pred.shape, 'x_identity:', x_identity.shape)
        return x_pred, x_identity, mu1_flat, logvar1_flat, mu2_flat, logvar2_flat

        
    def get_grid(self, S, batchsize, device):
        gridx = torch.tensor(np.linspace(0, 1, S), dtype=torch.float)
        gridx = gridx.reshape(1, 1, S, 1).repeat([batchsize, 1, 1, S])
        gridy = torch.tensor(np.linspace(0, 1, S), dtype=torch.float)
        gridy = gridy.reshape(1, 1, 1, S).repeat([batchsize, 1, S, 1])
        return torch.cat((gridx, gridy), dim=1).to(device)
    
    def count_params(self): 
        c_en = 0
        for p in self.encoder.parameters():
            c_en += reduce(operator.mul, list(p.size()))
        c_de = 0
        for p in self.decoder.parameters():
            c_de += reduce(operator.mul, list(p.size()))
        c_op = 0
        for p in self.forward_operator.parameters():
            c_op += reduce(operator.mul, list(p.size()))
        return c_en+c_op+c_de

