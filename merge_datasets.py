
import json
import logging
from pathlib import Path
from collections import defaultdict
from typing import Any


INPUT_PATH = Path("info/input.json")
OUTPUT_PATH = Path("info/output.json")

MERGED_PATH = Path("info/merged.json")
UNMATCHED_PATH = Path("info/unmatched.json")


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)


def main() -> None:
    input_data = load_json(INPUT_PATH)
    output_data = load_json(OUTPUT_PATH)

    # Поддерживаем как один объект, так и список объектов.
    if isinstance(input_data, dict):
        input_data = [input_data]

    if not isinstance(output_data, list):
        raise ValueError("output.json должен содержать список объектов")

    # Группируем разметки по имени файла.
    output_by_filename = defaultdict(list)

    for item in output_data:
        filename = item.get("file_name")

        if filename:
            output_by_filename[filename].append(item)

    merged = []
    unmatched = []

    for input_item in input_data:
        filename = input_item.get("filename")

        if not filename:
            unmatched.append(input_item)
            continue

        candidates = output_by_filename.get(filename, [])

        if not candidates:
            unmatched.append(input_item)
            continue

        # Выбираем разметку с максимальным quality.
        best_match = max(
            candidates,
            key=lambda item: float(item.get("quality") or 0),
        )

        result = best_match.get("result") or {}
        source_data = input_item.get("data") or {}

        merged_item = {
            "data": {
                **source_data,
                "docs_relevance": result.get("docs_relevance"),
                "answer_label": result.get("answer_label"),
                "answer_label_style": result.get("answer_label_style"),
                "final_status": result.get("final_status"),
                "final_reason": result.get("final_reason"),
            },
            "filename": filename,
            "quality": best_match.get("quality"),
            "consistency": best_match.get("consistency"),
            "status": best_match.get("status"),
        }

        merged.append(merged_item)

    save_json(MERGED_PATH, merged)
    save_json(UNMATCHED_PATH, unmatched)

    logging.info("Всего объектов input: %d", len(input_data))
    logging.info("Найдено совпадений: %d", len(merged))
    logging.info("Не найдено совпадений: %d", len(unmatched))
    logging.info("Сохранён объединённый датасет: %s", MERGED_PATH)
    logging.info("Сохранены объекты без пары: %s", UNMATCHED_PATH)


if __name__ == "__main__":
    main()
