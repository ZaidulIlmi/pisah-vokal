# pisah-vokal

Program Python untuk memisahkan lagu menjadi **vokal** (suara manusia) dan **musik** (instrumen) memakai model AI Demucs dari Meta. Berjalan offline di komputer sendiri, tanpa API dan tanpa batas.

## Cara pakai

**Paling mudah:** klik dua kali `jalankan.bat`, pilih file lagu, lalu klik **Pisahkan Suara & Musik**.

**Lewat terminal:**

```
.venv\Scripts\python pemisah.py lagu.mp3
.venv\Scripts\python pemisah.py lagu.mp3 -o folder_hasil
.venv\Scripts\python pemisah.py lagu.mp3 -m htdemucs_ft   # lebih bersih, ~4x lebih lambat
```

Hasilnya ada di folder `hasil_pemisahan` (di samping file lagu):

- `<nama>_vokal.wav`
- `<nama>_musik.wav`

## Catatan

- Format yang didukung: WAV, MP3, FLAC, OGG, AIFF. (M4A/AAC belum; ubah dulu ke MP3/WAV.)
- Saat pertama kali dijalankan, model (~80 MB) diunduh otomatis.
- Jalan di CPU; lagu berdurasi 3–4 menit biasanya selesai dalam beberapa menit.

## Instalasi ulang

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
