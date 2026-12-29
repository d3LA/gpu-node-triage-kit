# Public captures

Real `nvidia-smi -q` output from H100 and H200 GPUs. Every other fixture in this kit is synthetic.

| File | GPU | Driver | State | Why it is here |
| --- | --- | --- | --- | --- |
| `h100_driver_590_load.txt` | 1x H100 | 590.48.01 | Under load, 629 W average | Margins in place of temperature limits, average and instant power |
| `h100_driver_595_two_gpus.txt` | 2x H100 | 595.112.07 | Idle | Two GPUs in one file |
| `h100_driver_620.txt` | 1x H100 | 620.70.06 | Idle, ECC off | Renamed margins, power limit in its own section, a temperature with decimals |
| `h200_driver_610.txt` | 1x H200 | 610.43.02 | Idle | The same new layout with ECC on |

Source: [utkuozdemir/nvidia_gpu_exporter](https://github.com/utkuozdemir/nvidia_gpu_exporter/tree/e6d77f15c2afcc9307ca1ef8c4a17cf48831d8ff/internal/captures) at commit `e6d77f1`, used under the MIT license in [`LICENSE`](LICENSE). That project masks serial numbers and UUIDs before it publishes a capture.

Each file is the `nvidia-smi -q` part of one capture, unchanged. Do not edit these files. A test that needs another value changes its own copy.

The files show how the output looks. They do not show that these GPUs were healthy.
