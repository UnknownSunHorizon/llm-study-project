"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code, CODE_TYPES, canonical_name, find_codes, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

from assistant.infra.config import vocabulary

from assistant.graphrag.search import local_search, global_search

# https://huggingface.co/docs/hugs/guides/function-calling + Лонгрид (Неделя 7)
def _tool(name: str, description: str, **properties) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }
        }
    }

_QUESTION = {"type": "string", "description": "Вопрос пользователя"}
_PART = {"type": "string", "description": "Номер детали вида P-1042 или P-1042B"}


# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.

WAREHOUSES: tuple[str, ...] = ("Москва", "Санкт-Петербург", "Казань", "Новосибирск")
_WAREHOUSE = {"type": "string", "enum": list(WAREHOUSES), "description": "Склад"}
TOOL_SCHEMAS: list[dict] = [
    _tool("search_knowledge", "Факты графа знаний о деталях, моделях, ошибках и регламентах.",
          question=_QUESTION),
    _tool("summarize_topic", "Обзорный ответ по всей базе знаний через сводки сообществ.",
          question=_QUESTION),
    _tool("check_stock", "Остаток детали на складе и признак discontinued.",
          part_id=_PART,
          warehouse=_WAREHOUSE),
    _tool("get_price", "Цена детали в рублях и признак discontinued.",
          part_id=_PART),
    _tool("create_service_order", "Создать сервисный заказ на деталь, вернёт order_id.",
          part_id=_PART,
          warehouse=_WAREHOUSE,
          qty={"type": "integer",
               "minimum": 1,
               "description": "Количество, больше нуля"},
          model={"type": "string",
                 "description": "Модель оборудования, например GS-510"})
]

def _text(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None

# Ещё одна проверка, что текст валиден
def _part(value) -> str | None:
    code = normalize_code(value) if isinstance(value, str) else None
    return code if code and code_type(code) == "Part" else None

# Ещё одна проверка, что текст валиден
def _warehouse(value) -> str | None:
    name = value.strip().lower() if isinstance(value, str) else ""
    return next((w for w in WAREHOUSES if w.lower() == name), None)

# Не нашел наиболее подходяшей встроенной
def _qty(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None

_CHECKS = {"question": _text,
           "part_id": _part,
           "warehouse": _warehouse,
           "qty": _qty,
           "model": _text}

_ERRORS = {
    "question": "Пустой вопрос",
    "part_id": "Некорректный номер детали, ожидается P-1042 или P-1042B",
    "warehouse": "Неизвестный склад, допустимые: " + ", ".join(WAREHOUSES),
    "qty": "Количество должно быть целым больше нуля",
    "model": "Не указана модель оборудования"
}

def _clean(arguments: dict) -> tuple[dict, dict | None]:
    # Ещё одна перепроверка, до обращения к сервисам
    clean: dict = {}
    for key, value in arguments.items():
        got = _CHECKS[key](value)
        if got is None:
            return {}, {"error": f"{_ERRORS[key]}: {value!r}"}
        clean[key] = got
    return clean, None

def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    # TODO: пять функций поверх local_search, global_search и клиента ERP

    # Лонгрид (7 неделя) + домашнее задание tool registry

    def call(fn, *args) -> dict:
        try:
            return fn(*args)
        except ErpNotFound as exc:
            return {"error": f"В ERP не найдено: {exc}"}
        except ErpRejected as exc:
            return {"error": f"ERP отказала: {exc}"}
        ## except ErpUnavailable

    def search_knowledge(question: str) -> dict:
        args, err = _clean({"question": question})
        if err:
            return err
        answer = local_search(args["question"], kb, llm)
        return {"answer": answer.text, "facts": answer.facts,
                "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        args, err = _clean({"question": question})
        if err:
            return err
        answer = global_search(args["question"], kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        a, err = _clean({"part_id": part_id, "warehouse": warehouse})
        return err or call(erp.get_stock, a["part_id"], a["warehouse"])

    def get_price(part_id: str) -> dict:
        a, err = _clean({"part_id": part_id})
        return err or call(erp.get_price, a["part_id"])

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        a, err = _clean({"part_id": part_id, "warehouse": warehouse, "qty": qty, "model": model})
        return err or call(erp.create_order, a["part_id"], a["warehouse"], a["qty"], a["model"])

    tools = (search_knowledge, summarize_topic, check_stock, get_price, create_service_order)
    return {fn.__name__: fn for fn in tools}

    #raise NotImplementedError("Реализуйте build_tools")

