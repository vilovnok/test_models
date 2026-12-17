
import json
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split


# ============================================================
# Настройки
# ============================================================

input_path = Path("info/merged.json")
output_dir = Path("info/strat_group_ds")

output_dir.mkdir(parents=True, exist_ok=True)

CONTROL_SIZE = 0.2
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
# Разделение на два сегмента
# ============================================================

datasets = {
    "consistency_1": [],
    "consistency_not_1": [],
}

for record in data:
    consistency = record["consistency"]

    if consistency == 1:
        datasets["consistency_1"].append(record)
    else:
        datasets["consistency_not_1"].append(record)


# ============================================================
# Формирование страт
# ============================================================

def get_stratum(record):
    target = record["data"][TARGET_FIELD]

    if target not in {"yes", "no"}:
        raise ValueError(f"Неизвестная целевая метка: {target}")

    return target


# ============================================================
# Стратифицированное разделение каждого сегмента
# ============================================================

def split_dataset(records, random_state):
    strata = [get_stratum(record) for record in records]

    counts = Counter(strata)

    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError(
            f"Недостаточно примеров для стратификации: {counts}"
        )

    train, control = train_test_split(
        records,
        test_size=CONTROL_SIZE,
        random_state=random_state,
        stratify=strata,
    )

    return train, control


# ============================================================
# Отчёт по распределениям
# ============================================================

def print_distribution(records, title):
    total = len(records)

    print(f"\n{title}")
    print("=" * 60)
    print(f"Всего примеров: {total}")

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

    consistency = Counter(
        "consistency_1" if record["consistency"] == 1
        else "consistency_not_1"
        for record in records
    )

    print("\nСогласованность:")

    for group, count in sorted(consistency.items()):
        print(f"  {group}: {count} ({count / total:.2%})")


# ============================================================
# Выполнение разделения и сохранение
# ============================================================

all_ids = set()

for dataset_name, records in datasets.items():

    print(f"\n\nСЕГМЕНТ: {dataset_name}")

    train_data, control_data = split_dataset(
        records,
        random_state=RANDOM_STATE,
    )

    # Проверка размеров и отсутствия пересечений.
    train_ids = {record["filename"] for record in train_data}
    control_ids = {record["filename"] for record in control_data}

    assert train_ids.isdisjoint(control_ids)
    assert train_ids | control_ids == {
        record["filename"] for record in records
    }

    assert not (all_ids & (train_ids | control_ids))
    all_ids.update(train_ids | control_ids)

    # Сохранение в отдельную директорию сегмента.
    segment_dir = output_dir / dataset_name
    segment_dir.mkdir(parents=True, exist_ok=True)

    for name, subset in {
        "train": train_data,
        "control": control_data,
    }.items():

        output_path = segment_dir / f"{name}.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                subset,
                file,
                ensure_ascii=False,
                indent=2,
            )

        print(f"\nСохранено {name}: {len(subset)}")

        print_distribution(subset, f"{dataset_name} / {name}")

    print_distribution(records, f"{dataset_name} / FULL")


# ============================================================
# Итоговая проверка
# ============================================================

assert len(all_ids) == len(data)

print("\n" + "=" * 60)
print("РАЗДЕЛЕНИЕ ЗАВЕРШЕНО")
print(f"Всего исходных записей: {len(data)}")
print(f"Всего распределено: {len(all_ids)}")
print("Пересечений между сегментами и выборками нет.")
print(f"Результаты: {output_dir}")
