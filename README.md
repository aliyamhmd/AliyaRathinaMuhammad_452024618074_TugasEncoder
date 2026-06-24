# Tugas Rekonstruksi Citra dengan Autoencoder terhadap data Fashion-MNIST

Repositori ini berisi kode dan model untuk melakukan reduksi dimensi serta rekonstruksi citra menggunakan arsitektur Autoencoder berbasis PyTorch.

## 1. Identitas Mahasiswa
* **Nama Lengkap:** Aliya Rathina Muhammad
* **NIM:** 452024618074
* **Mata Kuliah:** Pembelajaran Mesin 2

## 2. Spesifikasi Versi Python & Library
Proyek ini dibangun dan diuji menggunakan spesifikasi perangkat lunak berikut:
* **Bahasa Pemrograman:** Python
* **Library Utama:**
  * `torch` 
  * `torchvision` 
  * `matplotlib`

## 3. Cara Menjalankan Training di Kaggle
Proses pelatihan model dilakukan secara *cloud* menggunakan Kaggle Notebook dengan langkah-langkah berikut:
1. Buka akun Kaggle Anda, buat Notebook baru, dan unggah file `tugas-autoencoder.ipynb`.
2. Pastikan pengaturan *Environment* menggunakan opsi standar (bisa menggunakan CPU atau GPU T4 x2 untuk proses yang lebih cepat).
3. Jalankan sel (*cell*) secara berurutan mulai dari *Load Dataset*, dilanjutkan ke sel arsitektur model *Build Model Autoencoder*.
4. Jalankan masing-masing sel pelatihan secara terpisah: `train model 2 dimensi`, `train model 8 dimensi`, dan `train model 32 dimensi`.
5. Jalankan sel terakhir untuk mengunduh grafik loss dan file bobot model `.pth` yang telah selesai dilatih ke komputer lokal Anda.

## 4. Cara Menjalankan Rekonstruksi dari Terminal
Untuk melakukan pengujian rekonstruksi gambar secara interaktif di komputer lokal, ikuti prosedur berikut:
1. Satukan file script `Reconstruct.py` dan ketiga file model `.pth` hasil unduhan dari Kaggle ke dalam satu folder lokal yang sama.
2. Buka aplikasi Terminal (di Mac/Linux) atau Command Prompt / PowerShell (di Windows).
3. Arahkan direktori terminal ke dalam folder tempat file proyek disimpan menggunakan perintah navigasi `cd`.
4. Jalankan script utama dan ikuti instruksi interaktif yang muncul di layar.

## 5. Contoh Perintah Terminal
Berikut adalah daftar contoh perintah (*command line*) yang digunakan selama operasional proyek:

* **Menginstal library yang dibutuhkan:**
  `pip install torch torchvision matplotlib`

* **command untuk membuka direktori program yg ingin dijalankan:**
  `cd AliyaRathinaMuhammad_TugasEncoder/notebook`
 
* **command untuk menjalankan program:**
  `python Reconstruct.py`

## 6. Daftar File Output yang Dihasilkan
Setelah program berhasil dieksekusi melalui terminal, sistem akan otomatis menghasilkan atau memperbarui beberapa file di dalam folder direktori Anda:

File Model:

`model_fashion_dim2.pth` — untuk variasi 2 dimensi.

`model_fashion_dim8.pth` — untuk variasi 8 dimensi.

`model_fashion_dim32.pth` — untuk variasi 32 dimensi.

File Citra Output:

`original.png` — gambar asli.

`reconstructed.png` — gambar hasil rekonstruksi.

`comparison.png` — Gambar perbandingan antara gambar asli dan hasil rekonstruksi.