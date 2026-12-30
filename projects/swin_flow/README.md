# How much of a Gaussian flow endpoint can we discard?

Standalone PyTorch experiment. Use matching torch and torchvision builds with Pillow and NumPy. Run from projects/swin_flow. CPU is the fallback. Pass --device mps on Apple Silicon or --device cuda on NVIDIA. Use the same weights, step count and torch version on both ends.

```sh
python flow.py train /data/train flow.pt --crop 128 --iterations 10000
python flow.py control original.png full.png --steps 16
python flow.py encode original.png frame.bin --bpp 0.03215 --steps 16
python flow.py decode frame.bin zero.png --fill zero --steps 16
python flow.py decode frame.bin sample.png --fill noise --steps 16
python benchmark.py /data/heldout_png_frames results --fps 30 --mbps 8 --steps 4
```

Training takes random RGB crops, batch size one. Iterations are a starting point only. Train on separate material from evaluation. The model uses a 4-pixel patch stem, two resolutions, regular and shifted windows at each stage, additive time conditioning and one skip. Training regresses noise minus image along straight interpolations. Encoding integrates the learned velocity from image to noise with Euler. The control reverses the actual floating endpoint. Random training noise paired with an image is generally different from its integrated endpoint.

## Ablations

1. Sweep 1, 2, 4, 8, 16, 32 steps for the floating control. Check generated samples and endpoint statistics too. A zero velocity field would round-trip perfectly.
2. Use --bpp 25 for all coordinates at signed int8 precision (24 bpp plus header). Compare to control to isolate quantization and clipping.
3. Sweep fixed fractions via --bpp 12, 6, 2.4, 0.24 and 0.03215. Compare zero and seeded noise on the same packet. The objective has no incentive to prioritize retained coordinates.
4. Benchmark fixed-size zero-padded PNG sequences at 5, 8, 12 and 16 Mbps in fresh output directories. Compare to HEVC and AV1 encodes of identical frames at measured rates, matching color conversion, latency and keyframe constraints. Inspect text, motion, scene cuts and faces. Compare VMAF and visual quality alongside RGB PSNR.

## Wire format and limitations

Each packet starts with three big-endian uint32 fields (height, width, count), followed by count signed bytes scaled by 1/32. The mask is a prefix of a CPU torch permutation (seed 7) in flattened CHW order. Noise fill resets seed 42 per frame. A production format would standardize the RNG and signal model and solver settings. Use trusted inputs only.

stream.bin concatenates independent packets. Read 12 bytes then count bytes per frame. No inter prediction, entropy coding, audio, transport, or player. The metrics include the header and exclude shared weights. Decode timing includes mask generation, reverse solve and transfer to CPU, excluding disk and rendering. delta_mae measures mean absolute change in reconstruction error between successive frames, without motion compensation. Discard warmup frames when timing. The reference allocates a full permutation and runs full-frame attention windows. Start small before attempting 4K.
