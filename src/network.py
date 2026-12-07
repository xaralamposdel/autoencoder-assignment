import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1) # 32x32x64
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1) # 16x16x64
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1) # 16x16x128
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1) # 8x8x128
        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1) # 4x4x128

        self.conv6 = nn.Conv2d(128, 32, kernel_size=3, stride=2, padding=1) # 2x2x32 - Bottleneck
        
        self.net = nn.Sequential(
            self.conv1,
            nn.ReLU(),
            self.conv2,
            nn.ReLU(),
            self.conv3,
            nn.ReLU(),
            self.conv4,
            nn.ReLU(),
            self.conv5,
            nn.ReLU(),
            self.conv6
        )
    
    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.deconv1 = nn.ConvTranspose2d(32, 128, kernel_size=3, stride=2, padding=1, output_padding=1) # 4x4x128
        self.deconv2 = nn.ConvTranspose2d(128, 128, kernel_size=3, stride=2, padding=1, output_padding=1) # 8x8x128
        self.deconv3 = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1) # 16x16x64
        self.deconv4 = nn.ConvTranspose2d(64, 64, kernel_size=3, stride=1, padding=1) # 16x16x64
        self.deconv5 = nn.ConvTranspose2d(64, 3, kernel_size=3, stride=2, padding=1, output_padding=1) # 32x32x3
        
        self.net = nn.Sequential(
            self.deconv1,
            nn.ReLU(),
            self.deconv2,
            nn.ReLU(),
            self.deconv3,
            nn.ReLU(),
            self.deconv4,
            nn.ReLU(),
            self.deconv5
        )
    
    def forward(self, x):
        return self.net(x)
    

class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
