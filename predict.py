"""
MNIST Modeli Tahmin Yapma
"""

import argparse
import torch
from torchvision import datasets, transforms
from model import Model

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

def main():
    parser = argparse.ArgumentParser(description="MNIST tek örnek tahmini")
    parser.add_argument("--index", type=int, default=0, help="Test setindeki örnek indeksi")
    parser.add_argument(
        "--model-path",
        type=str,
        default="mnist_model.pt",
        help="Kaydedilmiş model dosya yolu",
    )
    args = parser.parse_args()

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    if args.index < 0 or args.index >= len(test_set):
        raise ValueError(f"index 0 ile {len(test_set) - 1} arasında olmalı.")

    model = Model().to(device)
    state_dict = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    image, label = test_set[args.index]
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image)
        prediction = logits.argmax(dim=1).item()

    print(f"Cihaz: {device}")
    print(f"Örnek indeksi: {args.index}")
    print(f"Gerçek etiket: {label}")
    print(f"Tahmin: {prediction}")


if __name__ == "__main__":
    main()
