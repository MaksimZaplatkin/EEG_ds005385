import mne
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

# --- НАСТРОЙКИ ---
BIDS_ROOT = r"C:\Users\Максим\source\repos\download_data\download_data\ds005385" 
SUBJECT = "001"

print(f"Ищем данные в: {BIDS_ROOT}")

# --- 1. ПОИСК ФАЙЛА ЭЭГ ---
eeg_files = []
for ext in ['*.edf', '*.vhdr', '*.set', '*.bdf', '*.con']:
    search_path = os.path.join(BIDS_ROOT, f"sub-{SUBJECT}", "**", ext)
    eeg_files.extend(glob.glob(search_path, recursive=True))

if not eeg_files:
    raise Exception("Файлы не найдены.")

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

# --- НОВОЕ: ФИЛЬТРАЦИЯ ---
# Убираем медленный дрейф (ниже 0.5 Гц) и высокочастотный шум (выше 40 Гц)
print("Применяем фильтр (0.5 - 40 Гц)...")
raw.filter(0.5, 40.0, fir_design='firwin', verbose="ERROR")

print(f"Данные загружены. Каналов: {len(raw.ch_names)}, Частота: {raw.info['sfreq']} Гц")

# --- 3. ВЫБОР КАНАЛОВ И ОТРЕЗКА ---
channels = ["Fz", "Cz", "Pz", "Oz", "F3", "F4"]
available = [ch for ch in channels if ch in raw.ch_names]
if not available:
    available = raw.ch_names[:6] 
raw.pick(available)

tmin, tmax = 10.0, 20.0 
if tmax > raw.times[-1]:
    tmax = raw.times[-1]
    tmin = max(0, tmax - 10)

data, times = raw[:, int(tmin * raw.info["sfreq"]):int(tmax * raw.info["sfreq"])]

# --- 4. ОТРИСОВКА ---
fig, ax = plt.subplots(figsize=(14, 7))
scale = 1e6 
offset = 0

for i, ch_name in enumerate(raw.ch_names):
    ch_data = data[i] * scale
    
    # НОВОЕ: Делаем отступ более компактным (чтобы график не растягивался)
    step = max(np.ptp(ch_data) * 1.2, 50) 
    
    ax.plot(times, ch_data + offset, linewidth=0.8, label=ch_name)
    offset += step

ax.set_xlabel("Время (сек)")
ax.set_ylabel("Амплитуда (мкВ) + смещение каналов")
ax.set_title(f"ds005385 | sub-{SUBJECT} | {os.path.basename(eeg_file)}")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize="small")
plt.tight_layout()

# --- 5. СОХРАНЕНИЕ ---
png_name = f"raw_sub-{SUBJECT}_filtered.png"  # Назвал по-новому, чтобы не перезаписать старый
plt.savefig(png_name, dpi=150)
print(f"Успех! График сохранен в файл: {png_name}")
plt.show()