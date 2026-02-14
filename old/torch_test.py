import torch

print("PyTorch version:", torch.__version__)

x = torch.tensor([1.0, 2.0, 3.0])
print("x:", x)
print("x shape:", x.shape)
print("x dtype:", x.dtype)
print("x device:", x.device)

if torch.cuda.is_available():
    x_gpu = x.to("cuda")
    print("x_gpu device:", x_gpu.device)

    y_gpu = x_gpu * 2
    print("y_gpu:", y_gpu)

    y_cpu = y_gpu.to("cpu")
    print("y_cpu:", y_cpu)
else:
    print("CUDA not available")