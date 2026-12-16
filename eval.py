import re
import time
import requests
import argparse
import json
import logging
import re
import threading

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from classifier.llm import GigaChatClient
from classifier.prompts.yes_or_no_prompt import build_system_prompt


# ---------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------

SYS_PROMPT = build_system_prompt()
INPUT_PATH = Path("./info/merged.json")
RESULTS_DIR = Path("./result/run")

CRITERIA = (
    "docs_relevance",
    "answer_label",
    "answer_label_style",
)

ALL_LABELS = (*CRITERIA, "final_status")
CHECKPOINT_EVERY = 10

_thread_local = threading.local()


# ---------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------

MAX_RETRIES = 10
RETRY_DELAY = 2
MAX_RESPONSE_RETRIES = 3

DEFAULT_MODEL = "DeepSeek-V4.1-Flash"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_TOP_P = 1.0


def invoke_with_retries(
    client: GigaChatClient,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Выполняет запрос с повторными попытками при временных ошибках."""

    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.invoke(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

        except requests.RequestException as error:
            response = getattr(error, "response", None)
            status_code = (
                response.status_code
                if response is not None
                else None
            )

            retryable = (
                status_code is None
                or status_code == 429
                or status_code >= 500
            )

            if not retryable or attempt == MAX_RETRIES:
                raise

            delay = RETRY_DELAY * (attempt + 1)

            logging.warning(
                "Ошибка API: %s. Повтор %s/%s через %s сек.",
                error,
                attempt + 1,
                MAX_RETRIES,
                delay,
            )

            time.sleep(delay)

    raise RuntimeError("Не удалось выполнить запрос.")


def utc_now() -> str:
    """Возвращает текущее время в UTC."""
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    """Загружает JSON-файл."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json_atomic(path: Path, data: Any) -> None:
    """Атомарно сохраняет JSON-файл."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temp_path.replace(path)


def normalize_label(value: Any) -> str:
    """
    Приводит значения разметки к единому формату:
    'да' / 'нет'.

    None и null интерпретируются как 'нет'.
    Поддерживаемые варианты:
    да, нет, yes, no, 1, 0, None.
    """

    if value is None:
        return "нет"

    if isinstance(value, bool):
        return "да" if value else "нет"

    if isinstance(value, (int, float)):
        if value == 1:
            return "да"
        if value == 0:
            return "нет"

    if isinstance(value, str):
        normalized = value.strip().lower()

        mapping = {
            "да": "да",
            "нет": "нет",
            "yes": "да",
            "no": "нет",
            "1": "да",
            "0": "нет",
            "null": "нет",
            "none": "нет",
        }

        if normalized in mapping:
            return mapping[normalized]

    raise ValueError(f"Неизвестное значение метки: {value!r}")


def calculate_final_status(labels: dict[str, Any]) -> str:
    """
    Вычисляет итоговый статус.

    'да' — только если все три критерия имеют значение 'да'.
    В остальных случаях — 'нет'.
    """
    if all(labels.get(name) == "да" for name in CRITERIA):
        return "да"

    return "нет"


def get_client(
    provider: str,
    model: str,
    temperature: float,
    top_p: float,
) -> GigaChatClient:
    """Возвращает отдельный экземпляр клиента для каждого потока."""

    config = (provider, model, temperature, top_p)

    if (
        not hasattr(_thread_local, "client")
        or getattr(_thread_local, "config", None) != config
    ):
        _thread_local.client = GigaChatClient(
            provider=provider,
            model=model,
            temperature=temperature,
            top_p=top_p,
        )
        _thread_local.config = config

    return _thread_local.client


# ---------------------------------------------------------------------
# Формирование запроса и обработка ответа модели
# ---------------------------------------------------------------------

def format_documents(documents: str) -> str:
    """Форматирует документы RAG, сохраняя их границы и объединяя
    внутренние переносы строк в одну строку.
    """

    if not documents:
        return ""

    # Разделяем документы по маркерам Текст {номер}:
    parts = re.split(r"Текст\s+(\d+):", documents)

    formatted_documents = []

    # parts имеет структуру:
    # [текст до первого документа, номер, содержимое, номер, содержимое, ...]
    for i in range(1, len(parts), 2):
        document_number = parts[i]
        document_content = parts[i + 1]

        # Убираем переносы строк внутри документа.
        document_content = re.sub(r"\s*\n+\s*", " ", document_content)

        # Убираем лишние пробелы.
        document_content = re.sub(r" {2,}", " ", document_content).strip()

        formatted_documents.append(
            f"Документ {document_number}: {document_content}"
        )

    # return "\n\n".join(formatted_documents)
    return "\n\n---\n\n".join(formatted_documents)


def build_user_prompt(data: dict[str, Any]) -> str:
    """Формирует пользовательский запрос из входных данных."""

    required_fields = (
        "faqs_markup_formatted",
        "client_question",
        "gc_answer",
    )

    missing_fields = [
        field
        for field in required_fields
        if field not in data
    ]

    if missing_fields:
        raise ValueError(
            f"Отсутствуют обязательные поля: {missing_fields}"
        )

    documents = format_documents(data["faqs_markup_formatted"]) or ""
    client_question = data["client_question"] or ""
    gc_answer = data["gc_answer"] or ""

    return (
        f"Вопрос клиента: {client_question}\n\n"
        f"Ответ ассистента: {gc_answer}\n\n\n"
        f"Документы из RAG системы:\n\n"
        f"{documents}"
    )


def extract_json(response: Any) -> dict[str, Any]:
    """
    Извлекает JSON-объект из ответа модели.

    Поддерживает:
    - строковый JSON;
    - JSON внутри Markdown code fence;
    - уже распарсенный dict.
    """

    if isinstance(response, dict):
        parsed = response

    elif isinstance(response, str):
        content = response.strip()

        # Удаляем Markdown-обрамление, если оно присутствует.
        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )
        content = re.sub(r"\s*```$", "", content)

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")

            if start == -1 or end == -1 or end < start:
                raise ValueError(
                    "В ответе модели не найден JSON-объект."
                )

            parsed = json.loads(content[start:end + 1])

    else:
        raise TypeError(
            f"Неожиданный тип ответа модели: {type(response).__name__}"
        )

    if not isinstance(parsed, dict):
        raise ValueError("Ответ модели должен быть JSON-объектом.")

    return parsed


def validate_prediction(
    parsed: dict[str, Any],
) -> dict[str, Any]:
    """
    Проверяет структуру ответа и нормализует оценки.

    Обязательные поля:
    docs_relevance, answer_label, answer_label_style, reason.
    """

    missing_fields = [
        field
        for field in (*CRITERIA, "reason")
        if field not in parsed
    ]

    if missing_fields:
        raise ValueError(
            f"В ответе модели отсутствуют поля: {missing_fields}"
        )

    prediction = {}

    for criterion in CRITERIA:
        label = normalize_label(parsed[criterion])

        if label is None:
            raise ValueError(
                f"Некорректная оценка для {criterion}: "
                f"{parsed[criterion]!r}"
            )

        prediction[criterion] = label

    reason = parsed["reason"]

    if not isinstance(reason, dict):
        raise ValueError("Поле reason должно быть JSON-объектом.")

    missing_reasons = [
        criterion
        for criterion in CRITERIA
        if criterion not in reason
        or not isinstance(reason[criterion], str)
    ]

    if missing_reasons:
        raise ValueError(
            f"Некорректные обоснования: {missing_reasons}"
        )

    prediction["final_status"] = calculate_final_status(prediction)
    prediction["reason"] = {
        criterion: reason[criterion]
        for criterion in CRITERIA
    }

    return prediction


# ---------------------------------------------------------------------
# Обработка одного примера
# ---------------------------------------------------------------------


def process_record(
    index: int,
    record: dict[str, Any],
    system_prompt: str,
    provider: str,
    model: str,
    temperature: float,
    top_p: float,
) -> dict[str, Any]:
    """
    Выполняет классификацию одного примера.

    Повторяет генерацию при некорректном JSON или структуре ответа.
    Временные ошибки API обрабатываются отдельно в invoke_with_retries().

    Возвращает входные данные, golden-разметку,
    prediction и результат полного сравнения.
    """

    record_data = record.get("data")

    if not isinstance(record_data, dict):
        raise ValueError(
            f"Пример {index}: поле data отсутствует или некорректно."
        )

    input_data = {
        "faqs_markup_formatted": record_data.get(
            "faqs_markup_formatted"
        ),
        "client_question": record_data.get("client_question"),
        "gc_answer": record_data.get("gc_answer"),
    }

    golden = {
        criterion: normalize_label(record_data.get(criterion))
        for criterion in CRITERIA
    }

    golden["final_status"] = normalize_label(
        record_data.get("final_status")
    )

    try:
        user_prompt = build_user_prompt(input_data)

        client = get_client(
            provider=provider,
            model=model,
            temperature=temperature,
            top_p=top_p,
        )

        # Количество повторных генераций при некорректном ответе.
        MAX_RESPONSE_RETRIES = 3

        prediction = None
        last_error = None

        for attempt in range(MAX_RESPONSE_RETRIES + 1):
            try:
                # Запрос к модели.
                # Внутри функции отдельно обрабатываются ошибки API.
                response = invoke_with_retries(
                    client=client,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )

                # Извлечение JSON.
                parsed = extract_json(response)

                # Проверка структуры и значений.
                prediction = validate_prediction(parsed)

                # Ответ корректный — завершаем цикл.
                break

            except (ValueError, TypeError, json.JSONDecodeError) as error:
                last_error = error

                if attempt == MAX_RESPONSE_RETRIES:
                    raise ValueError(
                        f"Пример {index}: не удалось получить "
                        f"корректный ответ после "
                        f"{MAX_RESPONSE_RETRIES + 1} генераций. "
                        f"Последняя ошибка: {last_error}"
                    ) from error

                logging.warning(
                    "Пример %s: некорректный ответ модели. "
                    "Повторная генерация %s/%s. Ошибка: %s",
                    index,
                    attempt + 1,
                    MAX_RESPONSE_RETRIES,
                    error,
                )

                time.sleep(RETRY_DELAY)

        if prediction is None:
            raise RuntimeError(
                f"Пример {index}: prediction не получен."
            )

        # Полное совпадение проверяем по трём критериям
        # и final_status, если все golden-метки доступны.
        comparable_labels = [
            name
            for name in ALL_LABELS
            if golden[name] is not None
        ]

        full_match = all(
            prediction[name] == golden[name]
            for name in ALL_LABELS
        )

        final_status_match = (
            prediction["final_status"] == golden["final_status"]
        )

        return {
            "index": index,
            "data": input_data,
            "compaired": {
                "golden": golden,
                "prediction": prediction,
                "full_match": full_match,
                "final_status_match": final_status_match,
            },
        }

    except Exception as error:
        logging.exception(
            "Ошибка обработки примера %s",
            index,
        )

        return {
            "index": index,
            "data": input_data,
            "compaired": {
                "golden": golden,
                "prediction": None,
                "full_match": False,
                "final_status_match": False,
            },
            "error": str(error),
        }


# ---------------------------------------------------------------------
# Классификационные метрики
# ---------------------------------------------------------------------

def calculate_binary_metrics(
    golden_values: list[str],
    prediction_values: list[str | None],
) -> dict[str, Any]:
    """
    Рассчитывает TP, FP, FN, TN, precision, recall и F1.

    Положительный класс — 'да'.
    Отрицательный класс — 'нет'.

    Примеры с отсутствующей golden-меткой не учитываются.
    Ошибка предсказания при наличии golden-метки
    учитывается как неверная классификация.
    """

    tp = fp = fn = tn = 0
    unscored = 0

    for golden, prediction in zip(
        golden_values,
        prediction_values,
    ):
        if golden is None:
            unscored += 1
            continue

        # Ошибка модели не исключает пример из метрик:
        # при неизвестном prediction он считается FN,
        # если golden='да', и FP, если golden='нет'.
        if prediction is None:
            if golden == "да":
                fn += 1
            else:
                fp += 1
            continue

        if golden == "да" and prediction == "да":
            tp += 1
        elif golden == "нет" and prediction == "да":
            fp += 1
        elif golden == "да" and prediction == "нет":
            fn += 1
        elif golden == "нет" and prediction == "нет":
            tn += 1

    total = tp + fp + fn + tn

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else None
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0
        else None
    )

    accuracy = (
        (tp + tn) / total
        if total > 0
        else None
    )

    return {
        "total": total,
        "unscored": unscored,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }



def calculate_metrics(
    evaluation: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Рассчитывает:
    - классификационные метрики по каждому критерию;
    - отдельное совпадение final_status;
    - полное совпадение всех меток;
    - распределение итоговых результатов.
    """

    metrics = {}

    # -------------------------------------------------
    # Метрики по каждому критерию и final_status
    # -------------------------------------------------

    for criterion in ALL_LABELS:
        golden_values = []
        prediction_values = []

        for item in evaluation:
            compared = item["compaired"]

            golden_values.append(
                compared["golden"][criterion]
            )

            prediction = compared["prediction"]

            prediction_values.append(
                prediction[criterion]
                if prediction is not None
                else None
            )

        metrics[criterion] = calculate_binary_metrics(
            golden_values,
            prediction_values,
        )

    # -------------------------------------------------
    # Совпадение final_status
    # -------------------------------------------------

    final_status_correct = 0
    final_status_incorrect = 0

    golden_status_distribution = {
        "да": 0,
        "нет": 0,
    }

    prediction_status_distribution = {
        "да": 0,
        "нет": 0,
    }

    for item in evaluation:
        compared = item["compaired"]

        golden_status = compared["golden"]["final_status"]
        prediction = compared["prediction"]

        if golden_status in golden_status_distribution:
            golden_status_distribution[golden_status] += 1

        if prediction is None:
            final_status_incorrect += 1
            continue

        predicted_status = prediction["final_status"]

        if predicted_status in prediction_status_distribution:
            prediction_status_distribution[predicted_status] += 1

        if predicted_status == golden_status:
            final_status_correct += 1
        else:
            final_status_incorrect += 1

    final_status_total = len(evaluation)

    final_status_accuracy = (
        final_status_correct / final_status_total
        if final_status_total > 0
        else None
    )

    metrics["final_status_match"] = {
        "total": final_status_total,
        "correct": final_status_correct,
        "incorrect": final_status_incorrect,
        "accuracy": final_status_accuracy,
        "golden_distribution": golden_status_distribution,
        "prediction_distribution": prediction_status_distribution,
    }

    # -------------------------------------------------
    # Полное совпадение всех четырёх меток
    # -------------------------------------------------

    overall_total = len(evaluation)

    overall_correct = sum(
        1
        for item in evaluation
        if item["compaired"]["prediction"] is not None
        and all(
            item["compaired"]["prediction"][criterion]
            == item["compaired"]["golden"][criterion]
            for criterion in ALL_LABELS
        )
    )

    overall_incorrect = overall_total - overall_correct

    overall_accuracy = (
        overall_correct / overall_total
        if overall_total > 0
        else None
    )

    metrics["overall"] = {
        "total": overall_total,
        "correct": overall_correct,
        "incorrect": overall_incorrect,
        "accuracy": overall_accuracy,
    }

    return metrics


# ---------------------------------------------------------------------
# Запуск оценки
# ---------------------------------------------------------------------

def run_evaluation(
    workers: int,
    input_path: Path = INPUT_PATH,
    provider: str = "sigma",
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
) -> Path:
    """Запускает оценку всего датасета и сохраняет результаты."""

    started_at = utc_now()

    run_id = (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid4().hex[:8]
    )

    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Run ID: %s", run_id)
    logging.info("Загрузка входных данных: %s", input_path)

    records = load_json(input_path)

    if not isinstance(records, list):
        raise ValueError(
            "Входной JSON должен содержать массив объектов."
        )

    system_prompt = SYS_PROMPT

    total_examples = len(records)

    logging.info("Всего примеров: %s", total_examples)
    logging.info("Количество workers: %s", workers)

    evaluation = [None] * total_examples
    completed = 0
    failed_examples = 0

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="llm-worker",
    ) as executor:

        futures = {
            executor.submit(
                process_record,
                index,
                record,
                system_prompt,
                provider,
                model,
                temperature,
                top_p,
            ): index
            for index, record in enumerate(records)
        }

        for future in as_completed(futures):
            index = futures[future]

            try:
                result = future.result()

            except Exception as error:
                # Защита от ошибок, возникших за пределами
                # внутреннего try/except process_record.
                logging.exception(
                    "Критическая ошибка примера %s",
                    index,
                )

                record_data = records[index].get("data", {})

                golden = {
                    criterion: normalize_label(
                        record_data.get(criterion)
                    )
                    for criterion in CRITERIA
                }

                golden["final_status"] = normalize_label(
                    record_data.get("final_status")
                )

                result = {
                    "index": index,
                    "data": {
                        "faqs_markup_formatted": record_data.get(
                            "faqs_markup_formatted"
                        ),
                        "client_question": record_data.get(
                            "client_question"
                        ),
                        "gc_answer": record_data.get("gc_answer"),
                    },
                    "compaired": {
                        "golden": golden,
                        "prediction": None,
                        "full_match": False,
                    },
                    "error": str(error),
                }

            evaluation[index] = result

            completed += 1

            if result.get("error"):
                failed_examples += 1

            if completed % CHECKPOINT_EVERY == 0:
                logging.info(
                    "Обработано %s/%s | ошибок: %s",
                    completed,
                    total_examples,
                    failed_examples,
                )

    finished_at = utc_now()

    metrics = calculate_metrics(evaluation)

    # Убираем служебный индекс из итогового evaluation.
    for item in evaluation:
        item.pop("index", None)

    model_name = getattr(
        __import__("classifier.llm", fromlist=["MODEL"]),
        "MODEL",
        "unknown",
    )

    result = {
        "model": model,
        "provider": provider,
        "temperature": temperature,
        "top_p": top_p,
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_examples": total_examples,
        "failed_examples": failed_examples,
        "workers": workers,
        "metrics": metrics,
        "evaluation": evaluation,
    }

    output_path = run_dir / "result.json"

    save_json_atomic(output_path, result)

    logging.info("Оценка завершена.")
    logging.info("Результаты сохранены: %s", output_path)
    logging.info(
        "Overall accuracy: %s",
        metrics["overall"]["accuracy"],
    )
    logging.info(
        "Ошибок обработки: %s/%s",
        failed_examples,
        total_examples,
    )

    return output_path


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оценка качества RAG-ответов GigaChat."
    )

    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=1,
        help="Количество параллельных потоков (по умолчанию: 1).",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Путь к входному JSON-файлу.",
    )

    parser.add_argument(
        "--provider",
        type=str,
        default="sigma",
        choices=["direct", "aihf", "sigma", "device", "vsellm"],
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
    )


    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers должен быть не меньше 1.")

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(threadName)s | %(message)s"
        ),
    )

    output_path = run_evaluation(
        workers=args.workers,
        input_path=args.input,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print(f"\nРезультаты сохранены: {output_path}")


if __name__ == "__main__":
    main()



# python evaluate.py \
#     --workers 40 \
#     --provider sigma \
#     --model DeepSeek-V4.1-Flash \
#     --temperature 0.1 \
#     --top-p 1.0