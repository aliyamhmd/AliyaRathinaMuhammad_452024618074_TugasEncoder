import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os

class AutoencoderSederhana(nn.Module):
    def __init__(self, dimensi_latent):
        super(AutoencoderSederhana, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, dimensi_latent)
        )
        self.decoder = nn.Sequential(
            nn.Linear(dimensi_latent, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        fitur_latent = self.encoder(x)
        gambar_hasil = self.decoder(fitur_latent)
        return gambar_hasil.view(-1, 1, 28, 28)

print("  RECONSTRUCT AUTOENCODER ")
nama_model = input("Masukkan nama file model (contoh: model_fashion_dim32.pth): ")
indeks_teks = input("Masukkan indeks gambar yang mau dicoba (0-9999): ")
indeks_gambar = int(indeks_teks)

transform = transforms.Compose([transforms.ToTensor()])
test_data = datasets.FashionMNIST(root='./data', train=False, transform=transform, download=True)

gambar_asli, label = test_data[indeks_gambar]
gambar_input = gambar_asli.unsqueeze(0)

model = AutoencoderSederhana(dimensi_latent=32)
if "dim2" in nama_model:
    dim_terdeteksi = 2
elif "dim8" in nama_model:
    dim_terdeteksi = 8
else:
    dim_terdeteksi = 32

print(f"-> Sistem mendeteksi model menggunakan Dimensi Laten: {dim_terdeteksi}")
model = AutoencoderSederhana(dimensi_latent=dim_terdeteksi)

if os.path.exists(nama_model):
    model.load_state_dict(torch.load(nama_model, map_location=torch.device('cpu')))
    model.eval()
    
    with torch.no_grad():
        gambar_rekonstruksi = model(gambar_input)
    asli_np = gambar_asli.squeeze().numpy()
    rek_np = gambar_rekonstruksi.squeeze().numpy()
    
    plt.imsave("original.png", asli_np, cmap="gray")
    plt.imsave("reconstructed.png", rek_np, cmap="gray")
    
    plt.subplot(1, 2, 1)
    plt.imshow(asli_np, cmap="gray")
    plt.title("Gambar Asli")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(rek_np, cmap="gray")
    plt.title("Hasil Rekonstruksi")
    plt.axis("off")
    
    plt.savefig("comparison.png")
    print("\n[BERHASIL] Gambar original.png, reconstructed.png, dan comparison.png sudah disimpan!")
else:
    print(f"\n[EROR] File {nama_model} tidak ditemukan di folder ini!")