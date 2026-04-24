"""
El Yazısı Rakam Tanıma - MNIST
"""

import csv
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from model import Model

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Cihaz: {device}")

# Veri dönüşümleri: tensor + normalize (MNIST ortalaması/std)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# MNIST veri setini indir ve %80 egitim / %20 test olarak bol
full_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_set, test_set = random_split(
    full_dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42),
)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)


def show_random_predictions(model, dataset, sample_count=20):
    """Test setinden rastgele ornekleri gorsellestirir."""
    model.eval()
    sample_count = min(sample_count, len(dataset))
    indices = torch.randperm(len(dataset))[:sample_count]

    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    axes = axes.flatten()

    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, label = dataset[idx.item()]
            input_image = image.unsqueeze(0).to(device)
            output = model(input_image)
            prediction = output.argmax(dim=1).item()

            # Normalize geri alinir ki goruntu dogru tonlarda gorunsun.
            image_for_plot = image.squeeze(0) * 0.3081 + 0.1307
            axes[i].imshow(image_for_plot, cmap="gray")
            axes[i].axis("off")
            axes[i].set_title(
                f"G:{label}  T:{prediction}",
                color="green" if prediction == label else "red",
            )

    plt.suptitle("Rastgele 20 Ornek - Gercek (G) ve Tahmin (T)", fontsize=14)
    plt.tight_layout()
    plt.show()


model = Model().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Eğitim
epochs = 5
print("\n--- Eğitim ---")
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}")

# Test (doğruluk)
model.eval()
correct = 0
total = 0
all_results = []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        for true_label, pred_label in zip(labels, predicted):
            true_value = true_label.item()
            pred_value = pred_label.item()
            all_results.append(
                (true_value, pred_value, int(true_value == pred_value))
            )

accuracy = 100 * correct / total
print(f"\n--- Sonuç ---\nTest doğruluğu: %{accuracy:.2f} ({correct}/{total})")

# Tum test tahminlerini CSV dosyasina yaz
with open("results.csv", "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["sample_index", "true_label", "predicted_label", "is_correct"])
    for sample_index, (true_label, pred_label, is_correct) in enumerate(all_results):
        writer.writerow([sample_index, true_label, pred_label, is_correct])

print("Tum test sonuclari 'results.csv' dosyasina yazildi.")

# Modeli kaydet (isteğe bağlı)
torch.save(model.state_dict(), "mnist_model.pt")
print("Model 'mnist_model.pt' olarak kaydedildi.")

# Rastgele 20 ornegi gorsellestir
show_random_predictions(model, test_set, sample_count=20)
