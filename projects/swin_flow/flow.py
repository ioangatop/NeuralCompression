"""Experimental fixed-mask Gaussian flow codec. See README for packet assumptions."""
import argparse
import struct
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.swin_transformer import SwinTransformerBlock
from torchvision.transforms import Compose, RandomCrop, ToTensor
from torchvision.utils import save_image
from PIL import Image


class Stage(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time = nn.Linear(1, width)
        self.blocks = nn.Sequential(*[
            SwinTransformerBlock(width, width // 16, [8, 8], [s, s])
            for s in (0, 4)
        ])

    def forward(self, x, t):
        x = x.movedim(1, -1) + self.time(t.reshape(-1, 1, 1, 1))
        return self.blocks(x).movedim(-1, 1)


class SwinUNet(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.patch = nn.Conv2d(3, d, 4, 4)
        self.enc = Stage(d)
        self.down = nn.Conv2d(d, 2*d, 2, 2)
        self.mid = Stage(2*d)
        self.up = nn.ConvTranspose2d(2*d, d, 2, 2)
        self.dec = Stage(d)
        self.out = nn.ConvTranspose2d(d, 3, 4, 4)

    def forward(self, x, t):
        h, w = x.shape[-2:]
        a = self.enc(self.patch(F.pad(x, (0, -w % 8, 0, -h % 8))), t)
        b = self.mid(self.down(a), t)
        return self.out(self.dec(a + self.up(b), t))[..., :h, :w]


@torch.no_grad()
def flow(model, x, steps, reverse=False):
    dt = (-1 if reverse else 1) / steps
    for i in range(steps):
        t = x.new_full((len(x),), float(reverse) + i * dt)
        x = x + dt * model(x, t)
    return x


# CPU mask is shared by encoder and decoder. Pin torch version on both sides.
HEADER = struct.Struct('>III')


def positions(h, w, n):
    return torch.randperm(3*h*w, generator=torch.Generator().manual_seed(7))[:n]


def encode(z, n):
    _, _, h, w = z.shape
    values = z.flatten().cpu()[positions(h, w, n)]
    codes = (values * 32).round().clamp(-128, 127).to(torch.int8)
    return HEADER.pack(h, w, len(codes)) + codes.numpy().tobytes()


def decode(packet, fill, device):
    h, w, n = HEADER.unpack_from(packet)
    if not (0 < h <= 4096 and 0 < w <= 4096 and n <= 3*h*w
            and len(packet) == HEADER.size + n):
        raise ValueError('invalid packet')
    z = torch.zeros(3*h*w)
    if fill == 'noise':
        z.normal_(generator=torch.Generator().manual_seed(42))
    if n:
        codes = torch.frombuffer(bytearray(packet[HEADER.size:]), dtype=torch.int8)
        z[positions(h, w, n)] = codes.float() / 32
    return z.reshape(1, 3, h, w).to(device)


def read(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train', 'encode', 'decode', 'control'])
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--weights', default='flow.pt')
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--iterations', type=int, default=10000)
    p.add_argument('--crop', type=int, default=128)
    p.add_argument('--bpp', type=float, default=0.03215)
    p.add_argument('--fill', choices=['zero', 'noise'], default='zero')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    torch.manual_seed(0)
    model = SwinUNet().to(a.device)
    if a.mode == 'train':
        files = sorted(f for f in a.source.rglob('*')
                       if f.suffix.lower() in {'.png', '.jpeg', '.jpg'})
        if not files:
            p.error('no training images')
        transform = Compose([RandomCrop(a.crop, pad_if_needed=True), ToTensor()])
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        for i in range(a.iterations):
            x = transform(read(files[torch.randint(len(files), ()).item()]))
            x = x[None].to(a.device) * 2 - 1
            z = torch.randn_like(x)
            t = torch.rand(1, device=a.device)
            loss = F.mse_loss(model(x.lerp(z, t), t), z - x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i % 100 == 0:
                print(i, loss.item())
        torch.save(model.state_dict(), a.output)
        return

    model.load_state_dict(torch.load(a.weights, map_location=a.device, weights_only=True))
    model.eval()
    if a.mode == 'decode':
        packet = a.source.read_bytes()
        start = time.perf_counter()
        z = decode(packet, a.fill, a.device)
    else:
        x = ToTensor()(read(a.source))[None].to(a.device) * 2 - 1
        pixels = x.numel() // 3
        z = flow(model, x, a.steps)
        if a.mode == 'encode':
            n = int(a.bpp * pixels / 8) - HEADER.size
            if n < 0:
                p.error('budget below header size')
            packet = encode(z, n)
            a.output.write_bytes(packet)
            print(len(packet), 'bytes', 8 * len(packet) / pixels, 'bpp')
            return
        start = time.perf_counter()
    y = flow(model, z, a.steps, reverse=True).cpu()
    print('decode ms', (time.perf_counter() - start) * 1000)
    if a.mode == 'control':
        print('raw roundtrip MSE', F.mse_loss(y, x.cpu()).item())
    save_image((y + 1) / 2, a.output)


if __name__ == '__main__':
    main()
