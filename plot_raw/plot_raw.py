import mne
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import argparse

# --- АРГУМЕНТЫ ---
parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default=r"E:\lack\ds005385", help="Путь к данным ds005385")
parser.add_argument("--subject", default="001")
parser.add_argument("--session", default="1")
parser.add_argument("--task", default="EyesClosed")
parser.add_argument("--acq", default="pre")
args = parser.parse_args()

BIDS_ROOT = args.data_dir
SUBJECT = args.subject
SESSION = args.session
TASK = args.task
ACQ = args.acq

print(f"Ищем данные в: {BIDS_ROOT}")

# --- 1. ЯВНЫЙ ПОИСК ПО BIDS ---
pattern = os.path.join(
    BIDS_ROOT,
    f"sub-{SUBJECT}",
    f"ses-{SESSION}",
    "eeg",
    f"sub-{SUBJECT}_ses-{SESSION}_task-{TASK}_acq-{ACQ}_eeg.*"
)
eeg_files = glob.glob(pattern)

if len(eeg_files) != 1:
    raise Exception(f"Ожидался 1 файл, найдено {len(eeg_files)}: {eeg_files}")

eeg_file = eeg_files[0]
print(f"Выбран файл: {eeg_file}")

# --- 2. ЗАГРУЗКА ---
if eeg_file.endswith(".edf"):
    raw = mne.io.read_raw_edf(eeg_file, preload=True, verbose="ERROR")
elif eeg_file.endswith(".vhdr"):
    raw = mne.io.read_raw_brainvision(eeg_file, preload=True, verbose="ERROR")
elif eeg_file.endswith(".set"):
    raw = mne.io.read_raw_eeglab(eeg_file, preload=True, verbose="ERROR")
elif eeg_file.endswith(".bdf"):
    raw = mne.io.read_raw_bdf(eeg_file, preload=True, verbose="ERROR")
else:
    raise Exception(f"Формат не поддерживается: {eeg_file}")

# --- 3. ФИЛЬТРАЦИЯ ---
print("Применяем фильтр (0.5 - 40 Гц)...")
raw.filter(0.5, 40.0, fir_design='firwin', verbose="ERROR")

print(f"Данные загружены. Каналов: {len(raw.ch_names)}, Частота: {raw.info['sfreq']} Гц")

# --- 4. КАНАЛЫ ПО ИМЕНАМ ---
channels = ["Fz", "Cz", "Pz", "Oz", "F3", "F4"]
available = [ch for ch in channels if ch in raw.ch_names]
if not available:
    raise Exception(f"Каналы не найдены. Доступные: {raw.ch_names[:20]}")
raw.pick(available)

# --- 5. ОТРЕЗКА ---
tmin, tmax = 10.0, 20.0
if tmax > raw.times[-1]:
    tmax = raw.times[-1]
    tmin = max(0, tmax - 10)

data, times = raw[:, int(tmin * raw.info["sfreq"]):int(tmax * raw.info["sfreq"])]

# --- 6. ОТРИСОВКА ---
fig, ax = plt.subplots(figsize=(14, 7))
scale = 1e6
offset = 0

for i, ch_name in enumerate(raw.ch_names):
    ch_data = data[i] * scale
    step = max(np.ptp(ch_data) * 1.2, 50)
    ax.plot(times, ch_data + offset, linewidth=0.8, label=ch_name)
    offset += step

ax.set_xlabel("Время (сек)")
ax.set_ylabel("Амплитуда (мкВ) + смещение каналов")
ax.set_title(f"ds005385 | sub-{SUBJECT} | ses-{SESSION} | task-{TASK} | acq-{ACQ}")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize="small")
plt.tight_layout()

# --- 7. СОХРАНЕНИЕ ---
png_name = f"raw_sub-{SUBJECT}_ses-{SESSION}_task-{TASK}_acq-{ACQ}.png"
plt.savefig(png_name, dpi=150)
print(f"Успех! График сохранен в файл: {png_name}")
plt.show()