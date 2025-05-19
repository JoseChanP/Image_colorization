import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import wandb
from tqdm import tqdm
from torch import nn, optim


def load_data():
    l_data = torch.tensor(np.load('gray_scale.npy'))
    ab1 = torch.tensor(np.load('ab1.npy'))
    ab2 = torch.tensor(np.load('ab2.npy'))
    ab3 = torch.tensor(np.load('ab3.npy'))
    AB_data = torch.tensor(np.concatenate([ab1, ab2, ab3], axis=0))

    l_data = l_data/100
    AB_data = (AB_data - 128)/128

    return l_data, AB_data

class ColorizationDataset(Dataset):
    def __init__(self, L_data, AB_data):
        self.L_data = L_data
        self.AB_data = AB_data

    def __len__(self):
        return len(self.L_data)

    def __getitem__(self, idx):
        L_img = self.L_data[idx]
        AB_img = self.AB_data[idx]

        L_img = torch.tensor(L_img, dtype=torch.float32).unsqueeze(0)
        AB_img = torch.tensor(AB_img, dtype=torch.float32).permute(2, 0, 1)

        return L_img, AB_img

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, n_slope, layers, sampling_factor):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.encoder.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding='same'))
        self.encoder.append(nn.LeakyReLU(inplace=True, negative_slope=n_slope))
        for _ in range(layers-1):
            self.encoder.append(nn.Conv2d(out_channels, out_channels, kernel_size, padding='same'))
            self.encoder.append(nn.LeakyReLU(inplace=True, negative_slope=n_slope))
        self.mp = nn.MaxPool2d(sampling_factor)

    def forward(self, x):
        for enc in self.encoder:
            x = enc(x)
        mp_out = self.mp(x)
        return mp_out, x

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, n_slope, layers=2, padding='same', skip_connections=True, sampling_factor=2):
        super().__init__()        
        self.decoder = nn.ModuleList()

        if skip_connections:
            self.decoder.append(nn.Conv2d(in_channels * 2, in_channels, kernel_size, padding=padding))
        else:
            self.decoder.append(nn.Conv2d(in_channels//2, in_channels, kernel_size, padding=padding))
        self.decoder.append(nn.LeakyReLU(inplace=True, negative_slope=n_slope))

        for _ in range(layers-1):
            self.decoder.append(nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding))
            self.decoder.append(nn.LeakyReLU(inplace=True, negative_slope=n_slope))
        
        self.tconv = nn.ConvTranspose2d(in_channels, out_channels, sampling_factor, stride=sampling_factor)

        self.skip_connection = skip_connections

    def forward(self, x, enc_features=None):
        if self.skip_connection:
            x = torch.cat((enc_features, x), dim = 1)
        for dec in self.decoder:
            x = dec(x)
        x = self.tconv(x)
        return x

class Unet(nn.Module):
    def __init__(self, out_channels, kernel_size, n_slope, nclass=2, in_channel=1, depth=5, layers=2, samping_factor=2, padding='same'):
        super().__init__()     
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        
        for _ in range(depth):
            self.encoder.append(EncoderBlock(in_channel, out_channels, kernel_size, n_slope, layers, samping_factor))
            in_channel, out_channels = out_channels, out_channels *2

        in_channel, out_channels= out_channels, out_channels //2
        self.decoder.append(DecoderBlock(in_channel, out_channels, kernel_size,n_slope, layers, skip_connections=False ))
        for _ in range(depth - 1):
            in_channel, out_channels = out_channels, out_channels //2
            self.decoder.append(DecoderBlock(in_channel, out_channels, kernel_size,n_slope, layers))
        in_channel = out_channels * 2
        self.logits = nn.ModuleList()

        self.logits.append(nn.Conv2d(in_channel, out_channels, kernel_size, padding=padding))
        self.logits.append(nn.LeakyReLU(inplace=True, negative_slope=n_slope))

        for _ in range(layers - 1):
            self.logits.append(nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding))
            self.logits.append(nn.LeakyReLU(inplace=True, negative_slope=n_slope))

        self.logits.append(nn.Conv2d(out_channels, nclass, 1 ))

    def forward(self, x):
        encoded = []
        for enc in self.encoder:
            x, enc_output = enc(x)
            encoded.append(enc_output)
            enc_output = None
        for dec in self.decoder:
            x = dec(x, enc_output)
            enc_output = encoded.pop()
        logits_input = torch.cat((enc_output, x), dim=1)
        for layer in self.logits:
            logits_input = layer(logits_input)
        return logits_input

class Discriminator(nn.Module):
    def __init__(self, n_slope, in_channel = 3, num_filters = 64, layers=3,kernel_size=3):
        super().__init__()
        self.model = nn.ModuleList()
        self.model.append(nn.Conv2d(in_channel, num_filters, kernel_size=kernel_size))
        self.model.append(nn.LeakyReLU(negative_slope=n_slope, inplace=True))
        in_channel, out_channel = num_filters, num_filters * 2
        for _ in range(layers):
            self.model.append(nn.Conv2d(in_channel, out_channel, kernel_size, padding='same'))
            self.model.append(nn.BatchNorm2d(out_channel))
            self.model.append(nn.LeakyReLU(negative_slope=n_slope, inplace=True))
            in_channel, out_channel = out_channel, out_channel * 2
        self.model.append(nn.Conv2d(in_channel, 1, kernel_size))

    def forward(self, x):
        for layer in self.model:
            x = layer(x)
        return x




class GAN(nn.Module):
    def __init__(self, gen_lr, disc_lr, beta1, beta2, lambda_l1, kernel, n_slope, layers, depth):
        super().__init__()
        self.generator = Unet(4,kernel, n_slope=n_slope, layers=layers, depth=depth)
        self.discriminator = Discriminator(n_slope)
        self.gen_optimizer = optim.Adam(self.generator.parameters(), lr=gen_lr, betas=(beta1, beta2))
        self.disc_optimizer = optim.Adam(self.discriminator.parameters(), lr = disc_lr, betas=(beta1, beta2))
        self.lambda_l1 = lambda_l1
        self.criterion_GAN = nn.BCEWithLogitsLoss()
        self.criterion_L1 = nn.L1Loss()

    def forward(self, L_img, AB_img):
        fake_ab = self.generator(L_img)
        pred_fake = self.discriminator(torch.cat((L_img, fake_ab), dim=1))
        pred_real = self.discriminator(torch.cat((L_img, AB_img), dim=1))
        return fake_ab, pred_fake, pred_real


sweep_config = {
    'method': 'bayes',
    'metric': {'name':'loss', 'goal':'minimize'},
    'parameters': {
        'gen_lr': {'min': 1e-5, 'max': 1e-3},
        'disc_lr': {'min': 1e-5, 'max': 1e-3},
        'beta1': {'min': 0.5, 'max': 0.9},
        'beta2': {'min': 0.9, 'max': 0.999},
        'lambda_l1': {'min': 0.1, 'max': 10.0},
        'epoch': {'min': 1, 'max': 50, 'distribution': 'int_uniform'},
        'kernel': {'values': [ 3, 5, 7]},
        'layers': {'values': [2,3,4,5]},
        'depth': {'values':[2,3,4,5]},
        'n_slope': {'min':0.01, 'max':0.4},
    },
}

def train_epoch(dataloader, gan_model, epoch):
    gan_model.generator.train()
    gan_model.discriminator.train()
    total_g_loss, total_d_loss = 0,0
    progress_bar = tqdm(dataloader, desc=f'Epoch {epoch}', leave=True)

    for L_img, AB_img in tqdm(dataloader, desc=f'Epoch {epoch}'):
        L_img, AB_img = L_img.to(device), AB_img.to(device)

        gan_model.gen_optimizer.zero_grad()
        fake_AB, pred_fake, pred_real = gan_model(L_img, AB_img)
        target_real = torch.ones_like(pred_real, device=device)
        target_fake = torch.zeros_like(pred_fake, device=device)

        loss_GAN = gan_model.criterion_GAN(pred_fake, target_fake)
        loss_L1 = gan_model.lambda_l1 * gan_model.criterion_L1(fake_AB, AB_img)
        loss_G = loss_GAN + loss_L1
        loss_G.backward()
        gan_model.gen_optimizer.step()

        gan_model.disc_optimizer.zero_grad()
        loss_D_real = gan_model.criterion_GAN(pred_real, target_real)
        loss_D_fake = gan_model.criterion_GAN(pred_fake.detach(), target_fake)
        loss_D = (loss_D_real + loss_D_fake) / 2
        loss_D.backward()
        gan_model.disc_optimizer.step()

        total_g_loss += loss_G.item()
        total_d_loss += loss_D.item()

        progress_bar.set_postfix({"Generator Loss":loss_G.item(), 'Discriminator Loss':loss_D.item()})
    return total_g_loss / len(dataloader), total_d_loss / len(dataloader)

def train(config=None):
    with wandb.init(config=config, mode='online'):
        config = wandb.config
        gan_model = GAN(config.gen_lr, config.disc_lr, beta1=config.beta1, beta2=config.beta2, lambda_l1=config.lambda_l1, kernel=config.kernel, layers=config.layers, depth=config.depth, n_slope=config.n_slope).to(device)
        wandb.watch(gan_model, log='all')
        for epoch in range(config.epoch):
            g_loss, d_loss = train_epoch(train_loader, gan_model, epoch)
            wandb.log({
                'epoch':epoch,
                'generator_loss':g_loss,
                'discriminator_loss':d_loss
            })
            torch.save(gan_model.generator.state_dict(), f'generator_epoch_{epoch + 1}.pth')
            torch.save(gan_model.discriminator.state_dict(), f'discriminator_epoch_{epoch + 1}.pth')
    torch.save(gan_model.generator.state_dict(),'generator_final.pth')
    torch.save(gan_model.discriminator.state_dict(), 'discriminator.pth')

batch_size = 16

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

wandb.login()
L_data, AB_data = load_data()
dataset = ColorizationDataset(L_data, AB_data)
train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)


sweep_id = wandb.sweep(sweep_config, project='colorization')
wandb.agent(sweep_id, function=train)
