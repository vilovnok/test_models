import json
from pathlib import Path

input_path = Path("info/merged.json")
output_dir = Path("info/sep_ds")
output_dir.mkdir(parents=True, exist_ok=True)

with input_path.open("r", encoding="utf-8") as file:
    data = json.load(file)

datasets = {
    "consistency_1": [],
    "consistency_partial": [],
    "consistency_0": [],
}

for record in data:
    consistency = record.get("consistency")
    
    if consistency is None:
        continue

    if consistency == 1:
        datasets["consistency_1"].append(record)
    elif 0 < consistency < 1:
        datasets["consistency_partial"].append(record)
    elif consistency == 0:
        datasets["consistency_0"].append(record)

for name, records in datasets.items():
    output_path = output_dir / f"{name}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    print(f"{name}: {len(records)} записей")