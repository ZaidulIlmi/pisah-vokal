"""
Pemisah Suara dan Musik
=======================
Memisahkan lagu menjadi dua file:
  - <nama>_vokal.wav   : suara manusia (vokal)
  - <nama>_musik.wav   : musik/instrumen tanpa vokal

Menggunakan model AI Demucs (htdemucs) dari Meta.

Cara pakai:
  python pemisah.py                      -> membuka tampilan (GUI)
  python pemisah.py lagu.mp3             -> mode terminal
  python pemisah.py lagu.mp3 -o hasil    -> simpan ke folder "hasil"
"""

import argparse
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", module="huggingface_hub")
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

MODEL_DEFAULT = "htdemucs"
FORMAT_DIDUKUNG = (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif")

_model_cache = {}


def muat_model(nama=MODEL_DEFAULT):
    """Memuat model Demucs (diunduh otomatis saat pertama kali, ~80 MB)."""
    if nama not in _model_cache:
        from demucs.pretrained import get_model

        model = get_model(nama)
        model.eval()
        _model_cache[nama] = model
    return _model_cache[nama]


def baca_audio(path, sr_target):
    """Membaca file audio menjadi tensor [2, sampel] pada sample rate model."""
    import torch
    import julius

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [sampel, kanal]
    wav = torch.from_numpy(data.T.copy())  # [kanal, sampel]

    if wav.shape[0] == 1:          # mono -> stereo
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:         # lebih dari 2 kanal -> ambil 2 pertama
        wav = wav[:2]

    if sr != sr_target:
        wav = julius.resample_frac(wav, sr, sr_target)
    return wav


def pisahkan(path_input, folder_output=None, nama_model=MODEL_DEFAULT,
             tampilkan_progress=True, log=print):
    """
    Memisahkan vokal dan musik dari sebuah file audio.
    Mengembalikan (path_vokal, path_musik).
    """
    import torch
    from demucs.apply import apply_model

    path_input = Path(path_input)
    if not path_input.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path_input}")

    folder_output = Path(folder_output) if folder_output else path_input.parent / "hasil_pemisahan"
    folder_output.mkdir(parents=True, exist_ok=True)

    log("Memuat model AI (pertama kali akan mengunduh ~80 MB)...")
    model = muat_model(nama_model)

    log(f"Membaca audio: {path_input.name}")
    wav = baca_audio(path_input, model.samplerate)

    # Normalisasi seperti yang dilakukan Demucs
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav_norm = (wav - mean) / std

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Memisahkan suara dan musik (perangkat: {device.upper()})... "
        "ini bisa memakan waktu beberapa menit.")

    with torch.no_grad():
        sumber = apply_model(
            model, wav_norm[None], device=device, shifts=1, split=True,
            overlap=0.25, progress=tampilkan_progress, num_workers=0,
        )[0]
    sumber = sumber * std + mean  # [jumlah_sumber, 2, sampel]

    idx_vokal = model.sources.index("vocals")
    vokal = sumber[idx_vokal]
    musik = sumber.sum(0) - vokal  # gabungan drum + bass + lainnya

    path_vokal = folder_output / f"{path_input.stem}_vokal.wav"
    path_musik = folder_output / f"{path_input.stem}_musik.wav"

    def simpan(tensor, path):
        arr = tensor.cpu().numpy().T
        peak = np.abs(arr).max()
        if peak > 1.0:             # cegah clipping
            arr = arr / peak
        sf.write(str(path), arr, model.samplerate, subtype="PCM_16")

    log("Menyimpan hasil...")
    simpan(vokal, path_vokal)
    simpan(musik, path_musik)

    log(f"Selesai!\n  Vokal : {path_vokal}\n  Musik : {path_musik}")
    return path_vokal, path_musik


# ----------------------------------------------------------------------------
# Tampilan GUI (Tkinter)
# ----------------------------------------------------------------------------
def jalankan_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext

    root = tk.Tk()
    root.title("Pemisah Suara dan Musik")
    root.geometry("620x420")

    var_file = tk.StringVar()
    var_out = tk.StringVar()

    def pilih_file():
        f = filedialog.askopenfilename(
            title="Pilih file lagu",
            filetypes=[("Audio", " ".join("*" + e for e in FORMAT_DIDUKUNG)),
                       ("Semua file", "*.*")])
        if f:
            var_file.set(f)
            if not var_out.get():
                var_out.set(str(Path(f).parent / "hasil_pemisahan"))

    def pilih_folder():
        d = filedialog.askdirectory(title="Pilih folder hasil")
        if d:
            var_out.set(d)

    def tulis_log(teks):
        root.after(0, lambda: (log_box.insert(tk.END, teks + "\n"), log_box.see(tk.END)))

    def proses():
        if not var_file.get():
            messagebox.showwarning("Peringatan", "Pilih file lagu terlebih dahulu.")
            return
        tombol.config(state=tk.DISABLED)

        def kerja():
            try:
                v, m = pisahkan(var_file.get(), var_out.get() or None, tampilkan_progress=False, log=tulis_log)
                root.after(0, lambda: messagebox.showinfo(
                    "Selesai", f"Berhasil!\n\nVokal:\n{v}\n\nMusik:\n{m}"))
            except Exception as e:
                tulis_log(f"ERROR: {e}")
                root.after(0, lambda: messagebox.showerror("Error", str(e)))
            finally:
                root.after(0, lambda: tombol.config(state=tk.NORMAL))

        threading.Thread(target=kerja, daemon=True).start()

    pad = {"padx": 8, "pady": 4}
    tk.Label(root, text="File lagu:").grid(row=0, column=0, sticky="w", **pad)
    tk.Entry(root, textvariable=var_file, width=55).grid(row=0, column=1, **pad)
    tk.Button(root, text="Pilih...", command=pilih_file).grid(row=0, column=2, **pad)

    tk.Label(root, text="Folder hasil:").grid(row=1, column=0, sticky="w", **pad)
    tk.Entry(root, textvariable=var_out, width=55).grid(row=1, column=1, **pad)
    tk.Button(root, text="Pilih...", command=pilih_folder).grid(row=1, column=2, **pad)

    tombol = tk.Button(root, text="Pisahkan Suara & Musik", bg="#2e7d32", fg="white",
                       font=("Segoe UI", 11, "bold"), command=proses)
    tombol.grid(row=2, column=0, columnspan=3, pady=10)

    log_box = scrolledtext.ScrolledText(root, height=14, width=74)
    log_box.grid(row=3, column=0, columnspan=3, padx=8, pady=4)
    tulis_log("Pilih file lagu lalu klik tombol 'Pisahkan Suara & Musik'.")

    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Memisahkan vokal dan musik dari lagu.")
    parser.add_argument("input", nargs="?", help="File audio (wav/mp3/flac/ogg). Kosongkan untuk membuka GUI.")
    parser.add_argument("-o", "--output", help="Folder hasil (default: hasil_pemisahan di samping file)")
    parser.add_argument("-m", "--model", default=MODEL_DEFAULT,
                        help="Model Demucs: htdemucs (default), htdemucs_ft (lebih bagus, lebih lambat), mdx_extra")
    args = parser.parse_args()

    if args.input is None:
        jalankan_gui()
    else:
        try:
            pisahkan(args.input, args.output, args.model)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
