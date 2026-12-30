"""Measure intra-only coding of a sorted PNG sequence, one stream per run."""
import argparse
import csv
import time
from pathlib import Path

import torch
from torchvision.transforms import ToTensor
from torchvision.utils import save_image

from flow import HEADER, SwinUNet, decode, encode, flow, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument('frames', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--weights', default='flow.pt')
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--mbps', type=float, default=8)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    files = sorted(a.frames.glob('*.png'))
    n = int(a.mbps * 1e6 / (8*a.fps)) - HEADER.size
    if not files or n < 0:
        p.error('need PNG frames and a budget covering the header')
    a.output.mkdir(parents=True, exist_ok=False)
    m = SwinUNet().to(a.device).eval()
    m.load_state_dict(torch.load(a.weights, map_location=a.device, weights_only=True))
    previous = {}
    with (a.output/'stream.bin').open('wb') as stream, (a.output/'metrics.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'fill', 'bytes', 'decode_ms', 'rgb_psnr', 'delta_mae'])
        for i, path in enumerate(files):
            x = ToTensor()(read(path))[None]
            z = flow(m, (2*x-1).to(a.device), a.steps)
            packet = encode(z, n)
            stream.write(packet)
            del z
            for fill in ('zero', 'noise'):
                start = time.perf_counter()
                latent = decode(packet, fill, a.device)
                y = flow(m, latent, a.steps, reverse=True).cpu()
                ms = 1000 * (time.perf_counter() - start)
                y = ((y+1)*127.5).clamp(0,255).round()/255
                error = y-x
                delta = (error-previous[fill]).abs().mean().item() if i else ''
                previous[fill] = error
                psnr = -10*torch.log10(error.square().mean())
                writer.writerow([i, fill, len(packet), ms, psnr.item(), delta])
                save_image(y, a.output/f'{fill}_{i:06}.png')
        print('payload Mbps', stream.tell()*8*a.fps/len(files)/1e6)


if __name__ == '__main__':
    main()
