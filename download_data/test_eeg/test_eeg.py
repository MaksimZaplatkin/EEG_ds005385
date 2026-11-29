import openneuro
import os
#import matplotlib
#matplotlib.use('TkAgg')  # Принудительно используем Tkinter (встроен в Python)
#import matplotlib.pyplot as plt
#import mne
#import os

# Путь к папке с файлами субъекта
#data_dir = r"./ds003478_data/sub-001/eeg"

# Ищем файл .set
#set_files = [f for f in os.listdir(data_dir) if f.endswith('.set')]

#if set_files:
#    file_path = os.path.join(data_dir, set_files[0])
#    raw = mne.io.read_raw_eeglab(file_path, preload=True)
#    
    # Фильтрация (убираем дрейф и высокочастотный шум)
#    raw.filter(0.5, 40., fir_design='firwin')
    
    # Построение графика (первые 10 секунд, 10 каналов)
#    raw.plot(duration=10, n_channels=10, scalings='auto', title="ЭЭГ 001", block=True)
#    input("Нажмите Enter в консоли, чтобы закрыть график...")
#else:
#    print("Файлы не найдены. Проверьте путь.")







#import mne
#import matplotlib
#matplotlib.use('TkAgg') # Для Windows, чтобы окно не зависало
#import matplotlib.pyplot as plt

# 1. Путь к файлу (замените, если папка называется иначе)
#file_path = "./BCICIV_2a_gdf/A01T.gdf"

#print("Загружаю данные...")
# preload=True загружает данные в память, verbose=False убирает лишний текст
#raw = mne.io.read_raw_gdf(file_path, preload=True, verbose=False)

#print(f"Каналы: {raw.ch_names}")
#print(f"Частота: {raw.info['sfreq']} Гц")
#print(f"Длительность: {raw.times[-1]:.2f} сек")

# В датасете BCI Competition IV есть специальные коды событий.
# Например, 769 = воображение левой руки, 770 = правой, 771 = обеих ног, 772 = языка.
# MNE автоматически находит их в файле. Посмотрим, что там есть:
#events, event_id = mne.events_from_annotations(raw, verbose=False)
#print(f"Найдено событий: {len(events)}")
#print(f"Типы событий: {event_id}")

# 2. Построение графика (сырые данные)
# Берем первые 10 секунд, чтобы просто увидеть, как выглядит сигнал
#raw.plot(duration=10, n_channels=10, scalings=100e-6, title="BCI IV 2a - Сырые данные", block=True)







import mne
import matplotlib
matplotlib.use('TkAgg') # Чтобы окна не зависали в Windows
import matplotlib.pyplot as plt
import numpy as np

# 1. Путь к файлу (замените, если папка называется иначе)
file_path = "./BCICIV_2a_gdf/A01T.gdf"

print("Загружаю данные...")
raw = mne.io.read_raw_gdf(file_path, preload=True, verbose=False)

# 2. Переименовываем каналы, чтобы избежать дубликатов (ошибка из вашего лога)
# В файлах .gdf BCI Competition каналы часто называются одинаково (например, 'EEG')
mapping = {}
for i, ch in enumerate(raw.ch_names):
    if 'EEG' in ch:
        mapping[ch] = f"EEG-{i}"
raw.rename_channels(mapping)

# 3. Фильтрация (убираем шум, чтобы графики были красивее)
raw.filter(1.0, 30.0, fir_design='firwin', verbose=False)

# 4. Поиск событий
events, event_id_all = mne.events_from_annotations(raw, verbose=False)
print(f"Найдено событий: {len(events)}")
print(f"Типы событий (коды): {event_id_all}")

# 5. Умный выбор событий (Логика: ищем коды 769 и 770, если их нет — берем первые попавшиеся двигательные)
# В BCI IV 2a: 769=Левая рука, 770=Правая рука. 
# Но иногда MNE переименовывает их в '769' или 'Left Hand' и т.д.
left_code = None
right_code = None

for key, val in event_id_all.items():
    if '769' in str(key) or 'Left' in str(key):
        left_code = val
    if '770' in str(key) or 'Right' in str(key):
        right_code = val

# Если коды не найдены, выводим предупреждение и берем первые два доступных события
if left_code is None or right_code is None:
    print("Внимание: стандартные коды 769/770 не найдены. Использую первые два доступных события для демонстрации.")
    available_codes = list(event_id_all.values())
    if len(available_codes) >= 2:
        left_code = available_codes[0]
        right_code = available_codes[1]
    else:
        print("Ошибка: в файле слишком мало событий.")
        exit()

# Формируем словарь для нарезки
selected_event_id = {'Left Hand': left_code, 'Right Hand': right_code}
print(f"Буду нарезать по кодам: {selected_event_id}")

# 6. Нарезка на эпохи (от -1 сек до +3 сек от события)
print("Нарезаю данные на эпохи...")
try:
    epochs = mne.Epochs(raw, events, event_id=selected_event_id, 
                        tmin=-1.0, tmax=3.0, baseline=None, preload=True, verbose=False)
    print(f"Успешно создано {len(epochs)} эпох.")
except Exception as e:
    print(f"Ошибка при нарезке: {e}")
    exit()

# 7. Усреднение (строим ERP - Вызванные потенциалы)
evoked_left = epochs['Left Hand'].average()
evoked_right = epochs['Right Hand'].average()

# ... (начало вашего кода до визуализации оставляем без изменений) ...

# 8. Визуализация конкретных моторных каналов
# В BCI IV 2a каналы C3, Cz, C4 обычно находятся на позициях 7, 9, 11 (индексы 6, 8, 10)
# Давайте выберем их принудительно по индексу
motor_channel_indices = [6, 8, 10] # C3, Cz, C4
motor_channel_names = [raw.ch_names[i] for i in motor_channel_indices]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Левая рука
mne.viz.plot_evoked(evoked_left, picks=motor_channel_indices, axes=axes[0], show=False, 
                    titles={'Left Hand': 'Воображение ЛЕВОЙ руки (C3, Cz, C4)'})
# Правая рука
mne.viz.plot_evoked(evoked_right, picks=motor_channel_indices, axes=axes[1], show=False, 
                    titles={'Right Hand': 'Воображение ПРАВОЙ руки (C3, Cz, C4)'})

plt.tight_layout()
plt.show()

input("Нажмите Enter в консоли, чтобы завершить...")
