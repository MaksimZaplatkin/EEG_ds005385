"""
download_data.py
Скачивает весь датасет ds005385 (Dortmund Vital Study) на указанный диск.
Использование: python download_data.py
"""

import os
import openneuro

# --- НАСТРОЙКИ ---
DATASET_ID = "ds005385"
TARGET_DIR = r"E:\lack\ds005385"   # куда качать (проверь, что есть место!)

def main():
    os.makedirs(TARGET_DIR, exist_ok=True)

    print(f"Скачивание ВСЕГО датасета {DATASET_ID}...")
    print(f"Целевая папка: {TARGET_DIR}")
    print("Внимание: ~74 ГБ. Убедись, что места достаточно.")
    print("Скачивание может занять несколько часов.\n")

    openneuro.download(
        dataset=DATASET_ID,
        target_dir=TARGET_DIR,
        # include не указываем — качается всё
    )

    print(f"\nГотово. Данные лежат в: {TARGET_DIR}")

if __name__ == "__main__":
    main()