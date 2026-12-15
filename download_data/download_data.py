"""
download_data.py
Скачивает одного субъекта из OpenNeuro ds005385 (Dortmund Vital Study)
сразу на диск D:.
Использование: python download_data.py
"""

import os
import openneuro

# --- НАСТРОЙКИ ---
DATASET_ID = "ds005385"
SUBJECT = "001"                     # номер субъекта: "001", "002", ...
TARGET_DIR = r"E:\lack\ds005385"         

def main():
    # Проверяем, не скачано ли уже
    subject_dir = os.path.join(TARGET_DIR, f"sub-{SUBJECT}")
    if os.path.exists(subject_dir) and any(os.scandir(subject_dir)):
        print(f"Папка {subject_dir} уже существует и не пуста. Пропускаю скачивание.")
        print("Если хотите перекачать — удалите папку вручную.")
        return

    print(f"Скачивание {DATASET_ID}, только sub-{SUBJECT}...")
    print(f"Целевая папка: {TARGET_DIR}")

    openneuro.download(
        dataset=DATASET_ID,
        target_dir=TARGET_DIR,
        include=[f"sub-{SUBJECT}"],   # только этот субъект
    )

    print(f"Готово. Данные лежат в: {subject_dir}")

if __name__ == "__main__":
    main()