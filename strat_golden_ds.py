
import json
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split


# ============================================================
# Настройки
# ============================================================

input_path = Path("info/merged.json")
output_dir = Path("info/strat_golden_ds/consistency_positive")

output_dir.mkdir(parents=True, exist_ok=True)

CONTROL_SIZE = 0.2177
RANDOM_STATE = 42

TARGET_FIELD = "final_status"


# ============================================================
# Загрузка датасета
# ============================================================

with input_path.open("r", encoding="utf-8") as file:
    data = json.load(file)


# ============================================================
# Отбор примеров: 0 < consistency <= 1
# ============================================================

filtered_data = [
    record
    for record in data
    if 0 < record["consistency"] <= 1
]

print(f"Всего исходных примеров: {len(data)}")
print(f"Примеров с 0 < consistency <= 1: {len(filtered_data)}")


# ============================================================
# Сохранение полного датасета
# ============================================================

full_path = output_dir / "full.json"

with full_path.open("w", encoding="utf-8") as file:
    json.dump(
        filtered_data,
        file,
        ensure_ascii=False,
        indent=2,
    )

print(f"\nfull: {len(filtered_data)} записей")


# ============================================================
# Формирование страт
# ============================================================

strata = []

for record in filtered_data:
    target = record["data"][TARGET_FIELD]

    if target not in {"yes", "no"}:
        raise ValueError(f"Неизвестная целевая метка: {target}")

    strata.append(target)


strata_counts = Counter(strata)

print("\nРаспределение целевых меток:")

for label, count in sorted(strata_counts.items()):
    print(f"  {label}: {count} ({count / len(filtered_data):.2%})")

if len(strata_counts) < 2 or min(strata_counts.values()) < 2:
    raise ValueError(
        f"Недостаточно примеров для стратификации: {strata_counts}"
    )


# ============================================================
# Стратифицированное разделение
# ============================================================

train_data, control_data = train_test_split(
    filtered_data,
    test_size=CONTROL_SIZE,
    random_state=RANDOM_STATE,
    stratify=strata,
)


# ============================================================
# Сохранение train и control
# ============================================================

for name, records in {
    "train": train_data,
    "control": control_data,
}.items():

    output_path = output_dir / f"{name}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n{name}: {len(records)} записей")


# ============================================================
# Отчёт по распределениям
# ============================================================

def print_distribution(records, title):
    total = len(records)

    print(f"\n{title}")
    print("=" * 60)

    targets = Counter(
        record["data"][TARGET_FIELD]
        for record in records
    )

    print("\nЦелевые метки:")

    for label, count in sorted(targets.items()):
        print(f"  {label}: {count} ({count / total:.2%})")

    qualities = [float(record["quality"]) for record in records]

    print("\nКачество:")
    print(f"  Минимум: {min(qualities):.4f}")
    print(f"  Максимум: {max(qualities):.4f}")
    print(f"  Среднее: {sum(qualities) / total:.4f}")

    consistencies = [
        float(record["consistency"])
        for record in records
    ]

    print("\nСогласованность:")
    print(f"  Минимум: {min(consistencies):.4f}")
    print(f"  Максимум: {max(consistencies):.4f}")
    print(f"  Среднее: {sum(consistencies) / total:.4f}")


print_distribution(filtered_data, "FULL")
print_distribution(train_data, "TRAIN")
print_distribution(control_data, "CONTROL")


# ============================================================
# Проверка разделения
# ============================================================

train_ids = {record["filename"] for record in train_data}
control_ids = {record["filename"] for record in control_data}
full_ids = {record["filename"] for record in filtered_data}

assert train_ids.isdisjoint(control_ids)
assert train_ids | control_ids == full_ids

print("\nРазделение успешно.")
print("Пересечений нет.")
print(f"Результаты сохранены: {output_dir}")
