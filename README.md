# esc50-efficientat-cpu

Klasifikasi suara lingkungan (50 kelas, dataset ESC-50) yang dilatih dan dijalankan sepenuhnya di CPU, memakai model audio mungil **EfficientAT** (MobileNetV3 untuk audio, pretrained di AudioSet). Model ini dibandingkan dengan **CNN kecil yang dilatih dari nol**.

## Tujuan

Mengukur seberapa jauh model audio berukuran 0,7 sampai 4,3 juta parameter bisa dipakai untuk klasifikasi suara lingkungan tanpa GPU, dilihat dari tiga hal:

1. Akurasi pada protokol resmi ESC-50 (cross-validation 5 fold).
2. Waktu inferensi per klip 5 detik di CPU.
3. Kelas mana yang paling sering tertukar (confusion matrix).

## Hasil utama

Cross-validation 5 fold penuh (setiap fold berisi 400 klip test). Akurasi yang dilaporkan adalah akurasi **epoch terakhir** di tiap fold, bukan epoch terbaik, supaya tidak ada pemilihan model berdasarkan data test.

| Model | Parameter | Akurasi 5 fold (rata-rata ± std) | Macro F1 | CPU 1 thread (ms/klip) | CPU 4 thread (ms/klip) | Waktu latih per fold (4 thread) |
|---|---|---|---|---|---|---|
| EfficientAT **mn04** (pretrained AudioSet) | 0,74 juta | **93,95 ± 1,26%** | 0,939 | 12,8 | 10,4 | ± 9 menit (20 epoch) |
| EfficientAT **mn10** (pretrained AudioSet) | 4,27 juta | **96,55 ± 1,35%** | 0,965 | 23,5 | 15,6 | ± 18 menit (20 epoch) |
| CNN kecil (dari nol) | 0,72 juta | **82,05 ± 1,82%** | 0,820 | 24,9 | 9,0 | ± 29 menit (40 epoch) |

Akurasi per fold:

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| mn04 | 94,50% | 95,75% | 93,25% | 94,25% | 92,00% |
| mn10 | 95,50% | 98,75% | 95,50% | 97,50% | 95,50% |
| CNN kecil | 80,00% | 82,50% | 80,25% | 85,00% | 82,50% |

Catatan pengukuran:

- CPU: Intel Xeon @ 2,10 GHz (mesin cloud 4 vCPU), PyTorch 2.16.
- Waktu inferensi = median 100 kali jalan, batch 1, klip 5 detik, **sudah termasuk** ekstraksi mel spectrogram. Angka mentah ada di `results/benchmark_cpu.json`.
- Semua model memproses 5 detik audio jauh lebih cepat dari waktu nyata (sekitar 200 sampai 550 kali lebih cepat).

### Kesimpulan singkat

- **Pretraining menentukan.** Dengan jumlah parameter yang hampir sama (0,74 juta vs 0,72 juta), mn04 pretrained unggul hampir 12 poin dari CNN kecil yang dilatih dari nol, dan butuh epoch lebih sedikit.
- **mn10 paling akurat** (96,55%), dengan biaya 5,8 kali parameter mn04 dan sekitar 1,8 kali waktu inferensi di 1 thread.
- **mn04 paling efisien di 1 thread** (12,8 ms per klip), cocok untuk perangkat dengan satu inti CPU.
- CNN kecil tetap paling cepat di 4 thread karena konvolusi biasa lebih mudah diparalelkan daripada depthwise convolution, tetapi akurasinya jauh tertinggal.

## Confusion matrix

Gabungan prediksi dari kelima fold (2.000 klip). Diagonal gelap berarti benar.

**EfficientAT mn10**

![Confusion matrix mn10](figures/confusion_mn10.png)

**EfficientAT mn04**

![Confusion matrix mn04](figures/confusion_mn04.png)

**CNN kecil dari nol**

![Confusion matrix CNN kecil](figures/confusion_cnn.png)

Kelas yang paling sulit (akurasi per kelas terendah, dari `results/summary.json`):

| Model | Kelas tersulit | Pasangan paling sering tertukar |
|---|---|---|
| mn10 | helicopter (80%), washing_machine (80%), mouse_click (87,5%) | mouse_click → keyboard_typing, airplane → wind, engine → chainsaw (masing-masing 3 klip) |
| mn04 | helicopter (70%), washing_machine (70%), wind (72,5%) | wind → sea_waves, laughing → crying_baby, helicopter → washing_machine (masing-masing 5 klip) |
| CNN kecil | helicopter (50%), airplane (55%), water_drops (62,5%) | airplane → helicopter (7), water_drops → clock_tick (6), washing_machine → engine (4) |

Pola umumnya: suara mesin berdengung yang mirip (helikopter, pesawat, mesin cuci, mesin) dan suara klik pendek (mouse, keyboard) paling sering tertukar.

### Kurva akurasi per epoch

![Akurasi per epoch](figures/akurasi_per_epoch.png)

## Metode

- **Data:** ESC-50, 2.000 klip berdurasi 5 detik, 50 kelas, 5 fold resmi. Audio di-resample dari 44,1 kHz ke 32 kHz.
- **Fitur:** log-mel spectrogram 128 band, window 25 ms, hop 10 ms (preprocessing asli EfficientAT, `efficientat/preprocess.py`).
- **Augmentasi:** pergeseran waktu acak (±0,5 detik), gain acak (±12 dB), mixup pada spectrogram (alpha 0,3), dan sedikit variasi batas frekuensi mel saat latih.
- **EfficientAT mn04 / mn10:** bobot pretrained AudioSet (`mn04_as_mAP_432.pt`, `mn10_as_mAP_471.pt`), lapisan output 527 kelas diganti 50 kelas. Fine-tune 20 epoch, batch 32, AdamW, lr puncak 3e-4 (mn04) dan 2e-4 (mn10), warmup 2 epoch lalu cosine.
- **CNN kecil:** stem konvolusi stride 2, lalu 4 blok (2 × conv 3×3 + BatchNorm + ReLU + max-pool) dengan lebar 32-64-128-160, global average pooling, dropout 0,3. Dilatih dari nol 40 epoch, lr puncak 1e-3, weight decay 1e-4.
- **Evaluasi:** akurasi epoch terakhir pada fold test, rata-rata dan standar deviasi dari 5 fold, plus macro F1 dari gabungan prediksi.

Semua hyperparameter tersimpan per run di `results/runs/<model>_fold<k>.json`, termasuk riwayat loss dan akurasi tiap epoch.

## Cara menjalankan

```bash
# 1. Siapkan environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Unduh dataset ESC-50 dan bobot pretrained EfficientAT dari GitHub
bash scripts/download_data.sh

# 3. Latih satu model pada satu fold
python -m src.train --model mn10 --fold 5      # pilihan model: mn04, mn10, cnn

# 4. Atau jalankan seluruh cross-validation 5 fold untuk ketiga model (sekitar 4,5 jam di 4 vCPU)
bash scripts/run_all.sh

# 5. Ukur waktu inferensi per klip di CPU
python -m src.benchmark --threads 1 4

# 6. Buat tabel ringkasan, confusion matrix, dan kurva akurasi
python -m src.report
```

Saat pertama dijalankan, skrip latih membuat cache audio 32 kHz di `data/esc50_32k.npy` (sekitar 640 MB) supaya epoch berikutnya cepat.

## Struktur repo

```
efficientat/          kode model EfficientAT (MobileNetV3 audio) dan preprocessing mel, disalin dari repo asli
src/data.py           memuat ESC-50, resample 32 kHz, cache, augmentasi waveform
src/cnn_small.py      CNN kecil pembanding
src/models.py         pembuat model (mn04, mn10, cnn)
src/train.py          training dan evaluasi satu fold
src/benchmark.py      pengukuran waktu inferensi di CPU
src/report.py         ringkasan 5 fold, confusion matrix, kurva akurasi
scripts/              skrip unduh data dan menjalankan semua fold
results/              ringkasan (summary.json), benchmark, log dan prediksi tiap run
figures/              gambar confusion matrix dan kurva akurasi
```

File data mentah ESC-50, bobot pretrained, dan bobot hasil fine-tune tidak disimpan di repo. Semuanya bisa dibuat ulang dengan skrip di atas.

## Lisensi data dan model

- **Dataset ESC-50** oleh Karol J. Piczak, lisensi **Creative Commons Attribution-NonCommercial (CC BY-NC 3.0)**. Hanya boleh untuk keperluan non-komersial, dan sumber wajib dicantumkan: K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM Multimedia 2015. Sumber: https://github.com/karolpiczak/ESC-50
- **EfficientAT** (kode dan bobot pretrained) oleh Florian Schmid dkk., lisensi **MIT**. Kode di folder `efficientat/` disalin dari https://github.com/fschmid56/EfficientAT dengan perubahan kecil: memuat bobot dari folder lokal `weights/`, dan penyesuaian `torch.stft` serta autocast agar jalan di PyTorch versi baru. Teks lisensi asli ada di `efficientat/LICENSE`.
- Karena data latih berlisensi non-komersial, model hasil fine-tune di repo ini sebaiknya juga hanya dipakai untuk riset dan pembelajaran.

Referensi model: F. Schmid, K. Koutini, G. Widmer, "Efficient Large-Scale Audio Tagging via Transformer-to-CNN Knowledge Distillation", ICASSP 2023.
