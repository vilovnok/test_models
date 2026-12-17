
import json
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split


# ============================================================
# Настройки
# ============================================================

input_path = Path("info/merged.json")
output_dir = Path("info/strat_ds")

output_dir.mkdir(parents=True, exist_ok=True)

CONTROL_SIZE = 500
RANDOM_STATE = 42

TARGET_FIELD = "final_status"


# ============================================================
# Загрузка датасета
# ============================================================

with input_path.open("r", encoding="utf-8") as file:
    data = json.load(file)

if len(data) != 2508:
    raise ValueError(
        f"Ожидалось 2508 записей, получено {len(data)}"
    )


# ============================================================
# Проверка структуры
# ============================================================

for index, record in enumerate(data):
    if TARGET_FIELD not in record.get("data", {}):
        raise ValueError(
            f"В записи {index} отсутствует data.{TARGET_FIELD}"
        )

    if record.get("quality") is None:
        raise ValueError(
            f"В записи {index} отсутствует quality"
        )

    if record.get("consistency") is None:
        raise ValueError(
            f"В записи {index} отсутствует consistency"
        )


# ============================================================
# Формирование страт
# ============================================================

def get_consistency_group(value):
    if value == 1:
        return "consistency_1"

    if 0 < value < 1:
        return "consistency_partial"

    if value == 0:
        return "consistency_0"

    raise ValueError(f"Некорректная согласованность: {value}")


strata = []

for record in data:
    target = record["data"][TARGET_FIELD]
    consistency = record["consistency"]

    if target not in {"yes", "no"}:
        raise ValueError(f"Неизвестная целевая метка: {target}")

    consistency_group = get_consistency_group(consistency)

    strata.append(f"{target}_{consistency_group}")


# Проверяем достаточность количества объектов в каждой страте.
strata_counts = Counter(strata)

rare_strata = {
    name: count
    for name, count in strata_counts.items()
    if count < 2
}

if rare_strata:
    raise ValueError(
        f"Недостаточно примеров для стратификации: {rare_strata}"
    )


# ============================================================
# Стратифицированное разделение
# ============================================================

train_data, control_data = train_test_split(
    data,
    test_size=CONTROL_SIZE,
    random_state=RANDOM_STATE,
    stratify=strata,
)

assert len(train_data) == 2008
assert len(control_data) == 500


# ============================================================
# Сохранение выборок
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

    print(f"{name}: {len(records)} записей")


# ============================================================
# Отчёт по распределениям
# ============================================================

def print_distribution(records, title):
    print(f"\n{title}")
    print("=" * 60)

    total = len(records)

    # Целевые метки.
    print("\nЦелевые метки:")

    targets = Counter(
        record["data"][TARGET_FIELD]
        for record in records
    )

    for label, count in sorted(targets.items()):
        print(f"  {label}: {count} ({count / total:.2%})")

    # Согласованность.
    print("\nСогласованность:")

    consistency = Counter(
        get_consistency_group(record["consistency"])
        for record in records
    )

    for group, count in sorted(consistency.items()):
        print(f"  {group}: {count} ({count / total:.2%})")

    # Качество.
    qualities = [
        float(record["quality"])
        for record in records
    ]

    print("\nКачество:")
    print(f"  Минимум: {min(qualities):.4f}")
    print(f"  Максимум: {max(qualities):.4f}")
    print(f"  Среднее: {sum(qualities) / total:.4f}")


print_distribution(data, "ИСХОДНЫЙ ДАТАСЕТ")
print_distribution(train_data, "TRAIN")
print_distribution(control_data, "CONTROL")


# ============================================================
# Проверка отсутствия пересечений
# ============================================================

def get_record_ids(records):
    return {
        record["filename"]
        for record in records
    }


train_ids = get_record_ids(train_data)
control_ids = get_record_ids(control_data)

assert train_ids.isdisjoint(control_ids), (
    "Обнаружено пересечение между train и control!"
)

assert len(train_data) + len(control_data) == len(data)

print("\nРазделение успешно.")
print("Пересечений между выборками нет.")
print(f"Результат сохранён в: {output_dir}")
