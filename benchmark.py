"""Time the existing dual-polarization 32-QAM LMS kernels on shared inputs."""
import argparse
import csv
from importlib import import_module
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import jax
import jaxlib
import numpy as np

from numpy32qam import qam32_lms_equalizer_numpy

qam32_lms_equalizer = import_module("32qamcom").qam32_lms_equalizer
TRAIN = 10_000


def inputs(n, seed):
    rng = np.random.default_rng(seed)
    grid = np.arange(-5, 6, 2)
    points = (grid[None, :] + 1j * grid[:, None]).ravel()
    points = points[np.abs(points) ** 2 < 49]
    assert len(points) == 32
    const = (points / np.sqrt(np.mean(np.abs(points) ** 2))).astype(np.complex64)
    tx = rng.choice(const, size=(n, 2))
    angle = 0.15 * np.pi
    c, s = np.cos(angle), np.sin(angle)
    rx = tx @ np.array([[c, -s], [s, c]])
    rx += 0.01 * (rng.normal(size=tx.shape) + 1j * rng.normal(size=tx.shape))
    return rx.astype(np.complex64), tx, const


def measure(fn, args, repeats):
    def once():
        start = perf_counter()
        result = fn(*args, taps=5, train_len=TRAIN)
        if hasattr(result, "block_until_ready"):
            result.block_until_ready()
        return (perf_counter() - start) * 1000, result

    first_ms, result = once()
    times = []
    for _ in range(repeats):
        elapsed, result = once()
        times.append(elapsed)
    return first_ms, times, np.asarray(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", type=int, nargs="+", default=[16384, 32768, 131072])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("lms_benchmark.csv"))
    args = parser.parse_args()
    if min(args.symbols) <= TRAIN or args.repeats < 1 or args.seed < 0:
        parser.error("Use >10000 symbols, positive repeats and a nonnegative seed.")
    if args.output.exists():
        parser.error("Output exists. Choose a fresh --output path.")
    if jax.config.x64_enabled:
        parser.error("Run with JAX_ENABLE_X64=0 for the complex64 JAX kernel.")
    device = jax.devices(None if args.device == "auto" else args.device)[0]
    print("JAX device:", device.platform, device.device_kind)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for n in args.symbols:
            host = inputs(n, args.seed)
            resident = tuple(jax.device_put(x, device).block_until_ready() for x in host)
            nf, nt, ref = measure(qam32_lms_equalizer_numpy, host, args.repeats)
            jf, jt, out = measure(qam32_lms_equalizer, resident, args.repeats)
            if ref.shape != out.shape or not np.isfinite([ref, out]).all():
                raise ValueError("Incompatible or nonfinite equalizer outputs")
            delta = np.linalg.norm(out[TRAIN:] - ref[TRAIN:])
            rel = delta / max(np.linalg.norm(ref[TRAIN:]), 1e-12)
            ratio = median(nt) / median(jt)
            print(f"{n} symbols/pol | NumPy {median(nt):.3f} ms | "
                  f"JAX {median(jt):.3f} ms | ratio {ratio:.3f} | relative L2 {rel:.3g}")
            meta = dict(symbols_per_pol=n, seed=args.seed, train=TRAIN, taps=5,
                        backend=device.platform, device=device.device_kind,
                        cpu=platform.processor() or platform.machine(),
                        python=platform.python_version(), numpy=np.__version__,
                        jax=jax.__version__, jaxlib=jaxlib.__version__,
                        numpy_dtype=str(ref.dtype), jax_dtype=str(out.dtype),
                        numpy_first_ms=nf, jax_first_ms=jf,
                        numpy_median_ms=median(nt), jax_median_ms=median(jt),
                        median_ratio=ratio, relative_l2_dd=rel)
            for i, (a, b) in enumerate(zip(nt, jt), 1):
                row = dict(meta, trial=i, numpy_ms=a, jax_ms=b)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
