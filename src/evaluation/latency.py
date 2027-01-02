"""Processing time of both arms for one image, on the GPU when there is one (MPS or CUDA) or on the CPU.

Weights and memory contents do not change the amount of computation, so the networks are built without
downloading weights and the memory bank is random. The bank has the size used on FantasyID: genuine captures of
one template x 48 x 72 positions x 1,536 channels at 384 x 576 pixels. Prints Markdown.
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import efficientnet_b0, wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor


def timed(call, repeats: int, device: torch.device) -> np.ndarray:
    def finish() -> None:
        if device.type != "cpu":  # GPU calls return before the work is done
            getattr(torch, device.type).synchronize()

    call()  # warm-up
    finish()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        finish()
        times.append(time.perf_counter() - start)
    return np.array(times)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=int, nargs="+", default=[33, 57, 99])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--search-repeats", type=int, default=3)
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"])
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else
                                          "cuda" if torch.cuda.is_available() else "cpu"))
    supervised = efficientnet_b0(weights=None)
    supervised.classifier[1] = nn.Linear(supervised.classifier[1].in_features, 1)
    supervised.to(device).eval()
    extractor = create_feature_extractor(wide_resnet50_2(weights=None),
                                         {"layer2": "layer2", "layer3": "layer3"}).to(device).eval()
    pool = nn.AvgPool2d(3, 1, 1)
    small, large = torch.rand(1, 3, 256, 384, device=device), torch.rand(1, 3, 384, 576, device=device)

    def features() -> torch.Tensor:
        out = extractor(large)
        layer2 = pool(out["layer2"])
        layer3 = F.interpolate(pool(out["layer3"]), size=layer2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([layer2, layer3], dim=1)

    count = lambda model: sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{platform.system()} {platform.machine()}, {device}, {torch.get_num_threads()} threads, torch {torch.__version__}, "
          f"{args.repeats} and {args.search_repeats} repeats")
    print(f"parameters (million): EfficientNet-B0 {count(supervised):.2f}, WideResNet-50-2 up to layer3 {count(extractor):.2f}")
    print("| Step | Median (ms) | Min (ms) | Max (ms) |\n| --- | --- | --- | --- |")

    def report(name: str, call, repeats: int) -> None:
        t = timed(call, repeats, device) * 1000
        print(f"| {name} | {np.median(t):.0f} | {t.min():.0f} | {t.max():.0f} |", flush=True)

    report("EfficientNet-B0, 256 x 384", lambda: supervised(small), args.repeats)
    report("WideResNet-50-2 features, 384 x 576", features, args.repeats)
    _, c, h, w = features().shape
    patches = torch.rand(h * w, c, device=device)
    for n in args.references:
        memory = torch.rand(n * h * w, c, device=device)
        report(f"Nearest neighbour, {n} reference images ({n * h * w:,} patches, {memory.numel() * 4 / 1e9:.2f} GB)",
               lambda: [torch.cdist(patches[j:j + 512], memory).min(dim=1) for j in range(0, len(patches), 512)], args.search_repeats)
        del memory


if __name__ == "__main__":
    main()
