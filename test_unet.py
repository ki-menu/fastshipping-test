import torch
import torch.nn as nn

from unet import UNet


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = UNet(in_channels=3, out_channels=1, base_channels=64).to(device)
    print(f"Trainable params: {count_parameters(model):,}")

    # 1. Forward shape test
    for h, w in [(256, 256), (255, 255)]:
        x = torch.randn(2, 3, h, w, device=device)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 1, h, w), f"Unexpected shape: {y.shape}"
        print(f"Forward OK: {tuple(x.shape)} -> {tuple(y.shape)}")

    # 2. Backward step sanity check
    model.train()
    x = torch.randn(2, 3, 256, 256, device=device)
    target = torch.randint(0, 2, (2, 1, 256, 256), device=device).float()

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, target)
    loss.backward()
    optimizer.step()

    print(f"Backward OK: loss = {loss.item():.4f}")


if __name__ == "__main__":
    main()
