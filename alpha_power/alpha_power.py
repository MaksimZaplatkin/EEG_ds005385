"""
alpha_power.py
Считает альфа-мощность (8-12 Гц) на Oz/POz для групп 20-30 и 60-70 лет
из ds005385 и строит боксплот (log10 + Mann-Whitney).
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu


def find_eeg_file(bids_root, subject, session="1", task="EyesClosed", acq="pre"):
    """Явный поиск файла данных по BIDS-структуре (только .edf/.vhdr/.set/.bdf)."""
    eeg_dir = os.path.join(bids_root, f"sub-{subject}", f"ses-{session}", "eeg")
    exts = ("edf", "vhdr", "set", "bdf")
    files = []
    for ext in exts:
        pattern = os.path.join(
            eeg_dir,
            f"sub-{subject}_ses-{session}_task-{task}_acq-{acq}_eeg.{ext}",
        )
        files.extend(glob.glob(pattern))
    if len(files) != 1:
        return None
    return files[0]


def read_raw_any(path):
    """Читает файл по расширению."""
    if path.endswith(".edf"):
        return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if path.endswith(".vhdr"):
        return mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
    if path.endswith(".set"):
        return mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    if path.endswith(".bdf"):
        return mne.io.read_raw_bdf(path, preload=True, verbose="ERROR")
    raise ValueError(f"Неподдерживаемый формат: {path}")


def compute_alpha_power(raw, channels=("Oz", "POz"), fmin=8.0, fmax=12.0):
    """Средняя альфа-мощность на выбранных каналах через Welch PSD."""
    raw = raw.copy()
    raw.filter(0.5, 40.0, fir_design="firwin", verbose="ERROR")

    available = [ch for ch in channels if ch in raw.ch_names]
    if not available:
        return None
    raw.pick(available)

    psd = raw.compute_psd(method="welch", fmin=fmin, fmax=fmax, verbose="ERROR")
    data = psd.get_data()          # shape: (n_channels, n_freqs)
    freqs = psd.freqs
    mask = (freqs >= fmin) & (freqs <= fmax)
    return float(data[:, mask].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"E:\lack\ds005385", help="Путь к ds005385")
    parser.add_argument("--session", default="1")
    parser.add_argument("--task", default="EyesClosed")
    parser.add_argument("--acq", default="pre")
    parser.add_argument("--out-csv", default="alpha_power_results.csv")
    parser.add_argument("--out-png", default="alpha_power_boxplot.png")
    args = parser.parse_args()

    bids_root = args.data_dir

    # --- 1. participants.tsv ---
    participants_path = os.path.join(bids_root, "participants.tsv")
    if not os.path.exists(participants_path):
        raise FileNotFoundError(f"Не найден {participants_path}")

    participants = pd.read_csv(participants_path, sep="\t")
    print("Колонки participants.tsv:", list(participants.columns))

    if "age" not in participants.columns:
        raise KeyError("В participants.tsv нет колонки 'age'")

    # --- 2. Группы 20-30 и 60-70 ---
    participants["age"] = pd.to_numeric(participants["age"], errors="coerce")
    groups = {
        "20-30": participants[(participants["age"] >= 20) & (participants["age"] <= 30)],
        "60-70": participants[(participants["age"] >= 60) & (participants["age"] <= 70)],
    }
    print(f"Найдено: 20-30 -> {len(groups['20-30'])}, 60-70 -> {len(groups['60-70'])}")

    # --- 3. Считаем альфа-мощность ---
    rows = []
    for group_name, df in groups.items():
        for _, row in df.iterrows():
            subj = str(row["participant_id"]).replace("sub-", "")
            eeg_file = find_eeg_file(bids_root, subj, args.session, args.task, args.acq)
            if eeg_file is None:
                print(f"  sub-{subj}: файл не найден, пропускаю")
                continue
            try:
                raw = read_raw_any(eeg_file)
                alpha = compute_alpha_power(raw)
                if alpha is None:
                    print(f"  sub-{subj}: каналы Oz/POz не найдены, пропускаю")
                    continue
                rows.append({
                    "subject": subj,
                    "age": row["age"],
                    "group": group_name,
                    "alpha_power": alpha,
                })
                print(f"  sub-{subj}: age={row['age']}, alpha={alpha:.3e}")
            except Exception as e:
                print(f"  sub-{subj}: ошибка {e}")

    if not rows:
        raise RuntimeError("Ни одного субъекта не обработано. Проверь путь и аргументы.")

    results = pd.DataFrame(rows)
    results.to_csv(args.out_csv, index=False)
    print(f"Сохранено: {args.out_csv} ({len(results)} строк)")

        # --- 4. БОКСПЛОТ ---
    # --- 4. БОКСПЛОТ ---
    results["alpha_log10"] = np.log10(results["alpha_power"] + 1e-20)
    
    g1 = results[results["group"] == "20-30"]["alpha_log10"].values
    g2 = results[results["group"] == "60-70"]["alpha_log10"].values

    stat, pval = mannwhitneyu(g1, g2, alternative="two-sided")
    print(f"Mann-Whitney U: stat={stat:.1f}, p={pval:.3e}")
    print(f"Медиана 20-30: {np.median(g1):.2f} (log10), 60-70: {np.median(g2):.2f} (log10)")

    n1, n2 = len(g1), len(g2)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot([g1, g2], tick_labels=[f"20–30\n(N={n1})", f"60–70\n(N={n2})"])
    ax.set_ylabel("log₁₀ альфа-мощности (В²/Гц), Oz/POz")
    ax.set_xlabel("Возрастная группа")
    ax.set_title(
        f"Альфа-мощность по возрастным группам (ds005385, EyesClosed pre)\n"
        f"Mann–Whitney p={pval:.3e}"
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)
    print(f"Сохранено: {args.out_png}")
    plt.show()


if __name__ == "__main__":
    main()