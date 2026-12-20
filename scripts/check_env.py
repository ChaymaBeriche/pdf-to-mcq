"""Check that PyTorch is installed with CUDA support and that the GPU computes."""

import platform
import sys

import torch


def main() -> None:
    print(f"Python version:  {platform.python_version()}")
    print(f"Interpreter:     {sys.executable}")
    print(f"torch version:   {torch.__version__}")
    print(f"Built with CUDA: {torch.version.cuda}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available:  {cuda_available}")
    if not cuda_available:
        sys.exit(
            "ERROR: CUDA is not available. Check that the NVIDIA driver works "
            "(run nvidia-smi) and that torch is a CUDA build, not a CPU-only one."
        )

    device = torch.device("cuda:0")
    vram_gb = torch.cuda.get_device_properties(device).total_memory / 1024**3
    print(f"GPU name:        {torch.cuda.get_device_name(device)}")
    print(f"Total VRAM:      {vram_gb:.2f} GB")

    # including_emulation=False: report native hardware support only.
    bf16_supported = torch.cuda.is_bf16_supported(including_emulation=False)
    print(f"bf16 supported:  {bf16_supported}")
    if not bf16_supported:
        sys.exit("ERROR: this GPU does not support bf16; skipping the bf16 test.")

    a = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    b = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    result = a @ b
    # Reading a value back forces the asynchronous GPU work to finish.
    finite = bool(torch.isfinite(result).all().item())
    print(
        f"bf16 matmul:     shape={tuple(result.shape)}, dtype={result.dtype}, "
        f"device={result.device}, all finite={finite}"
    )
    if not finite:
        sys.exit("ERROR: the bf16 matrix multiplication produced non-finite values.")


if __name__ == "__main__":
    main()
