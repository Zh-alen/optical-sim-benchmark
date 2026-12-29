# JAX-Accelerated Optical Communications Simulator

This repository explores dual-polarization optical communication through
16-QAM, cross-32-QAM and PAM4 simulations. The benchmark asks how long two
implementations of the same 32-QAM adaptive equalization task take on a
given machine, and how closely their outputs agree.

## Results

- Accelerated a 32QAM LMS equalizer 26× over a NumPy loop baseline on CPU using JAX just-in-time compilation (131,072 symbols per polarization); benchmarked CPU and Tesla T4 GPU backends.
- In a separate full 32QAM simulation, [32qamcom.py](32qamcom.py) printed **30.41 dB final SNR on each polarization** on CPU with JAX 0.11.1. A separate run with JAX 0.12.2 returned the same values. These are absolute simulated SNRs for the 80 km link.

### LMS equalizer timings

Median of 10 timed trials per row after the first call. NumPy ran on CPU in both
sessions. Each ratio uses the NumPy median from the same session.

| Symbols per polarization | JAX backend | NumPy (ms) | JAX (ms) | NumPy / JAX | Relative L2 error |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 16,384 | CPU | 1,100.42 | 31.59 | 34.83× | 6.29e-7 |
| 32,768 | CPU | 1,453.89 | 94.19 | 15.44× | 5.84e-7 |
| 131,072 | CPU | 6,883.85 | 264.50 | **26.03×** | 6.96e-7 |
| 16,384 | Tesla T4 | 629.02 | 189.87 | 3.31× | 6.26e-7 |
| 32,768 | Tesla T4 | 1,357.11 | 379.63 | 3.57× | 5.82e-7 |
| 131,072 | Tesla T4 | 6,719.52 | 1,518.17 | 4.43× | 6.93e-7 |

**Why was the T4 slower than JAX on CPU?** Each LMS step needs the weights
updated by the previous symbol. The five-tap, two-polarization filter has
little independent work per step. That limits GPU parallelism and can make
execution overhead significant. This is a plausible explanation for these
measurements, pending profiling. Data transfers were outside the timed region.

The NumPy and JAX kernels use different internal precisions (complex128 and
complex64 respectively). The ratios describe these specific implementations.

[CPU trials](benchmark_results/cpu.csv) · [GPU trials](benchmark_results/gpu.csv) ·
[Hardware](benchmark_results/hardware.txt) ·
[Colab environment snapshot](benchmark_results/environment.txt) ·
[Benchmark commit](benchmark_results/commit.txt)

The timing runs used Python 3.13.18, JAX 0.11.1 and NumPy 2.4.6.
Use the core requirements below for installation. The Colab snapshot includes
runtime-specific packages and local paths.

## Quick start

Use Python 3.11 or 3.12 in a clean environment. From this checkout:

```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# On Windows PowerShell use .venv\Scripts\Activate.ps1 instead
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python benchmark.py --device cpu --symbols 16384 --repeats 2 --output smoke.csv
```

For NVIDIA GPUs, use a supported Linux environment and follow the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for your driver. For example, with a compatible CUDA 12 setup:

```sh
python -m pip install "jax[cuda12]>=0.8.1"
python -c "import jax; print(jax.devices())"
python benchmark.py --device gpu --output gpu.csv
```

An explicit GPU request should fail if the backend is unavailable.
Use a new output filename for each run. The script refuses to overwrite files.

## Reproduce a comparison

```sh
python benchmark.py --device cpu --output cpu.csv
python -m pip freeze > environment.txt
git rev-parse HEAD
```

Keep the CSV, environment, hardware model and commit together. For a CPU/GPU
comparison, run both commands with identical symbol counts, seed and repeat
count on the same host. Compare the JAX medians across the two CSVs.

### Workload

- The benchmark generates one shared pair of transmitted and received arrays
  per size. It mixes two polarizations by a fixed rotation of 0.15 pi radians
  and adds Gaussian noise with standard deviation 0.01 per real component.
- Both kernels receive identical complex64 samples and normalized cross-32-QAM
  points. They use five taps, 10,000 data-aided symbols and then decision-directed
  updates. The step sizes are 0.002 and 0.0005.
- Defaults are 16,384, 32,768 and 131,072 symbols per polarization, seed 42
  and ten timed calls per implementation. Choose sizes above 10,000 so that
  the decision-directed phase is exercised.

### Reading the CSV

| Field | Interpretation |
| --- | --- |
| numpy_first_ms, jax_first_ms | First calls, reported separately. JAX may include compilation. |
| numpy_ms, jax_ms | One trial per row, in milliseconds. JAX waits for completion. |
| median_ratio | Median NumPy time divided by median JAX time for this input size. |
| relative_l2_dd | Norm of the output difference after training divided by the NumPy reference norm. Lower means closer agreement. |
| numpy_dtype, jax_dtype | Output precision of the original implementations. |

Input generation, host-to-device transfer, plotting and file writes are outside
the timed region. The original NumPy kernel uses complex128 weights and
outputs, while the JAX kernel uses complex64. The ratio compares those
implementations as written. Precision, execution model and hardware can all
affect it. Inspect the output error before interpreting timings. A finite
error alone does not establish equivalence.

This benchmark covers the LMS equalizer only. It cannot establish full-link
speedup, a hardware-only speedup or an SNR improvement.

## Run the full examples

| Format | JAX | NumPy |
| --- | --- | --- |
| Cross-32-QAM | `python 32qamcom.py` | `python numpy32qam.py` |
| 16-QAM | `python 16qamcom.py` | `python numpy16qam.py` |
| DP-PAM4 | `python pam4com.py` | `python numpypam4.py` |

The 32-QAM examples include pulse shaping, polarization mixing, phase noise,
chromatic dispersion, additive noise, receiver filtering, LMS equalization
and decision-directed phase tracking. Inspect the plots in
`results_32qam/figure/` and `results_32qam_numpy/figure/`. Their main-script
timers include figure generation. The examples use different random-number
generators, so the same seed does not guarantee identical signals.

## Dependencies and attribution

The core requirements target the benchmark and both 32-QAM examples.
The 16-QAM and PAM4 JAX scripts also import the bundled `commplax/` tree.
It uses Equinox and jaxtyping and looks up installed `commplax` distribution
metadata in `commplax/__init__.py`. A local directory alone may therefore
raise `PackageNotFoundError`. These optional paths need a compatible Commplax
environment and have not been validated with the core requirements.
Interactive Marimo demos require marimo.

The bundled DSP code builds on [Commplax](https://github.com/remifan/commplax).
For example, the 16-QAM receiver uses its CMA kernel, MIMOCell and carrier
phase recovery utilities. The benchmark calls the LMS functions in
`32qamcom.py` and `numpy32qam.py` directly.
