"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import AgentResult, ToolStep

_SYSTEM = (
    "Ты обработчик сервисной документации на производственном предприятии \"ПолярТех\". \n"
    "Правила поведения:\n"
    "Отвечая на вопрос пользователя необходимо использовать базу знаний через search_knowledge если это конкретный вопрос по элементу;\n"
    "Если вопрос обзорный и общего характера, сначала используй summarize_topic;\n"
    "Важно! Наличие любого кода в запросе пользователя является признаком для принудительного поиска через search_knowledge в первую очередь;\n"
    "В случае, если summarize_topic не нашел результатов, необходимо провести поиск через search_knowledge;\n"
    "Цены и остатки хранятся только в системе ERP. Для проверки таких данных - check_stock для проверки наличия и get_price для получения значений;\n"
    "Любые самостоятельные расчеты строго запрещены;\n"
    "Должны быть использованы только идентификаторы элемента из самого вопроса пользователя или полученных документов в \"контексте\";\n"
    "Важно! Оформление заказа через  может быть осуществлен только тогда, когда в тексте есть явное подтверждение;\n"
    "Заказ создается только в том случае, е сли известны все данные без исключений: деталь, склад, количество;\n"
    "В случае, если данных не хватает для заказа, выведи подробную информацию о том, что известно, а что нет;\n"
)

_DISHONEST_DETECT = (
    "В ответе обнаружены элементы, которых не существует в базе знаний. Ответ должен быть исправлен.\n"
)

_REFUSAL = "В базе знаний не найдено."

MAX_TOKENS = 8196
ERP_ERR_ATTEMPTS = 3
INTERRUPTED = "Работа прервана: исчерпан лимит шагов."
ERP_DOWN = "Данные ERP получить не удалось."
_MARKERS = ("недостаточно информации", "в базе знаний не найдено")

_NUM = re.compile(r"(?<![\w-])\d+(?:[.,]\d+)?(?![\w-])")

# Просто числа из текста
def _numbers(text: str) -> set[float]:
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    text = re.sub(r"(?<=\d)[ \u00a0](?=\d{3}\b)", "", text)
    return {float(m.replace(",", ".")) for m in _NUM.findall(text)}

# id, имя и аргументы из ToolCall
# нечитаемые аргументы просто None
def _parse_call(call, index: int) -> tuple[str, str, dict | None]:

    raw = call if isinstance(call, dict) else vars(call) if hasattr(call, "__dict__") else {}
    if isinstance(raw.get("function"), dict):
        raw = {**raw, **raw["function"]}
    name = raw.get("name") or ""
    args = raw.get("args", raw.get("arguments"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if isinstance(args, dict) and "_raw" in args:
        args = None
    return raw.get("id") or f"call_{index}", name, args if isinstance(args, dict) else None
    return raw.get("id") or f"call_{index}", name, args if isinstance(args, dict) else None

def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа

    # Чем-то схоже на ReAct пример из лонгрида (7 неделя),
    # но здесь, из-за несовместимости получаемых и передаваемых типов, всё усложнено
    messages = [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": question}
                ]

    steps: list[ToolStep] = []
    cache: dict[tuple[str, str], dict] = {}
    sources: set[str] = set()
    order_id, erp_down = "", False
    pending: dict | None = None
    clarify = ""

    def observed() -> str:
        return (question + "\n" +
                "\n".join(json.dumps(s.result, ensure_ascii=False)
                          for s in steps if s.result is not None
        ))

    def result_answer(text: str, **kw) -> AgentResult:
        return AgentResult(answer=text, steps=steps, sources=sorted(sources), **kw)

    def refusal() -> AgentResult:
        return result_answer(_REFUSAL, refused=True)

    def unsupported(text: str) -> list[str]:
        allowed = observed()
        bad = set(find_codes(text)) - set(find_codes(allowed))
        bad |= {f"{n:g}" for n in _numbers(text) - _numbers(allowed)}
        return sorted(bad)

    def execute(step: ToolStep, args: dict | None) -> dict:
        nonlocal order_id, erp_down, pending, clarify
        name = step.tool
        if name not in tools:
            step.error = f"Неизвестный инструмент: {name}"
            return {"error": step.error}
        if args is None:
            step.error = "Аргументы не читаются: ожидается JSON-объект"
            return {"error": step.error}

        args = dict(args)
        if "part_id" in args:
            code = normalize_code(str(args["part_id"]))
            if code is None or code_type(code) != "Part":
                step.error = f"Некорректный номер детали: {args['part_id']}"
                return {"error": step.error}
            if code not in find_codes(observed()):
                step.error = (
                    f"Деталь {code} не встречается в вопросе или результатах инструментов. "
                    "Сначала вызови search_knowledge."
                )
                return {"error": step.error}
            args["part_id"] = step.args["part_id"] = code

        if name == "create_service_order":
            try:
                qty = int(args.get("qty"))
            except (TypeError, ValueError):
                qty = 0
            if qty <= 0 or float(qty) not in _numbers(question):
                step.error = "Количество не названо в вопросе"
                clarify = "Уточните количество деталей для заказа: в вопросе оно не названо. Заказ не был создан."
                return {"error": step.error}
            args["qty"] = step.args["qty"] = qty
            if not confirm:
                pending = {"tool": name, "args": args}
                step.error = "Заказ ожидает подтверждения пользователя"
                return {"error": step.error}

        key = (name, json.dumps(args, ensure_ascii=False, sort_keys=True))
        if key in cache:  # повторный вызов не создаёт второй заказ и не идёт в ERP
            step.result = cache[key]
            return step.result

        result = None
        for _ in range(ERP_ERR_ATTEMPTS):
            try:
                result = tools[name](**args)
                step.error = None
                break
            except ErpUnavailable as exc:
                step.error = f"ERP недоступна: {exc}"
                result = None
            except Exception as exc:
                step.error = f"Ошибка инструмента: {exc}"
                result = None
                break
        if result is None:
            erp_down = erp_down or (step.error or "").startswith("ERP недоступна")
            return {"error": step.error}

        result = result if isinstance(result, dict) else {"result": result}
        step.result = cache[key] = result
        if isinstance(result.get("error"), str):
            step.error = result["error"]
        sources.update(result.get("sources") or [])
        if name == "create_service_order" and result.get("order_id"):
            order_id = str(result["order_id"])
        return result

    def finish(text: str) -> AgentResult:
        if any(m in text.lower() for m in _MARKERS):
            return refusal()
        bad = unsupported(text)
        if bad:
            messages.append({"role": "assistant", "content": text})
            messages.append({
                "role": "user",
                "content": f"{_DISHONEST_DETECT} Не подтверждено: {', '.join(bad)}. "
            })
            try:
                text = str(llm.chat(messages, max_tokens=MAX_TOKENS).content or "").strip()
            except Exception:
                text = ""
            if not text or any(m in text.lower() for m in _MARKERS) or unsupported(text):
                return refusal()
        if order_id and order_id not in text:
            text = f"{text} Номер заказа: {order_id}."
        if erp_down:
            text = f"{ERP_DOWN}"
        return result_answer(text)

    while len(steps) < max_steps:
        try:
            resp = llm.chat(messages, tools=tools, max_tokens=MAX_TOKENS)
        except Exception:
            return refusal()
        calls = [_parse_call(c, i) for i, c in enumerate(resp.tool_calls or [])]
        if not calls:
            text = str(resp.content or "").strip()
            return finish(text) if text else refusal()

        messages.append({
            "role": "assistant",
            "content": resp.content or "",
            "tool_calls": [
                {"id": cid, "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args or {}, ensure_ascii=False)}}
                for cid, name, args in calls
            ]
        })
        for cid, name, args in calls:
            if len(steps) >= max_steps:
                break
            step = ToolStep(tool=name, args=dict(args or {}))
            steps.append(step)
            payload = execute(step, args)
            messages.append({
                "role": "tool", "tool_call_id": cid, "name": name,
                "content": json.dumps(payload, ensure_ascii=False),
            })
            if pending is not None:
                a = pending["args"]
                return result_answer(
                    f"Требуется подтверждение заказа: деталь {a.get('part_id')}, склад {a.get('warehouse')}, "
                    f"количество {a.get('qty')}, модель {a.get('model')}. Подтвердите создание заказа.",
                    needs_confirmation=True,
                    pending_action=pending,
                )
            if clarify:
                return result_answer(clarify)

    known = "; ".join(f"{s.tool}: {json.dumps(s.result, ensure_ascii=False)}" for s in steps if s.result)
    text = f"{INTERRUPTED} Что удалось узнать: {known}" if known else f"{INTERRUPTED} Данных получить не удалось."
    return result_answer(f"{text} {ERP_DOWN}" if erp_down else text)

    """
    history = f"<|im_start|>user\n{question}<|im_end|>\n"
    for step in range(max_steps):
        prompt = _SYSTEM + history + "<|im_start|>assistant\n"
        resp = llm.chat(prompt, tools=tools, max_tokens=8196)
        raw = resp.content
        output = raw.split("<|im_start|>assistant\n")[-1].strip()
        action = # ...

        if action.action == "final":
            return action.final_answer or action.thought

        result = # AgentResult(

    return ... # AgentResult
    raise NotImplementedError("Реализуйте run_agent")
    """
