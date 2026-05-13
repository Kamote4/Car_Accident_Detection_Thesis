import torch


def check_gpu():
    """
    Checks for CUDA availability and prints GPU information if available.
    """
    if torch.cuda.is_available():
        print("CUDA is available. PyTorch can use your GPU.")
        device_count = torch.cuda.device_count()
        print(f"Found {device_count} CUDA-enabled GPU(s).")
        for i in range(device_count):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("CUDA is not available. PyTorch is running on CPU.")
        print("To use a GPU, please install a CUDA-enabled version of PyTorch.")
        print(
            "Visit https://pytorch.org/get-started/locally/ for installation instructions."
        )


if __name__ == "__main__":
    check_gpu()
