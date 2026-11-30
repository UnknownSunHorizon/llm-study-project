"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""
import json
import re
from collections import deque

# Без дублирования текстовых инструкций
from assistant.graphrag.extraction import _ENTITY_HINTS, _LINKS, _RELATION_HINTS
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

MAX_TOKENS = 4096
FACTS_LIMIT = 8192
REFUSAL = "Не найдено данных для ответа."

# LaterTODO: Prompt engineering qwen
_MARKERS = ("недостаточно информации", "в базе знаний не найдено", "не могу ответить на вопрос")

_RULES = (
    "Ответь на вопрос, используя ТОЛЬКО информацию из контекста.\n"
    "Если в контексте нет ответа, выведи \"Недостаточно информации\".\n"
)

_CHAIN = "Если в контексте есть цепочка REPLACED_BY и вопрос про замену,назови последний элемент в цепочке по логике.\n"
_MAP = "Верни только JSON: {\"answer\": \"ответ по контексту\", \"score\": 0-10}, где score — полезность контекста.\n"
_REDUCE = "Контекст - обобщенные выводы по выборкам, объедини их в один связный ответ.\n"

def get_neighbors_with_special_paths(g, start_node, max_depth, special_val="REPLACED_BY"):
    # Быстро написанный BFS через deque
    # Если есть "REPLACED_BY" - идёт в глубину
    visited_depth = {start_node: 0}
    queue = deque([(start_node, 0)])

    while queue:
        current, depth = queue.popleft()
        for neighbor in g.neighbors(current):
            edge_data = g.get_edge_data(current, neighbor)
            is_special = edge_data.get("attr") == special_val

            new_depth = depth if is_special else depth + 1

            if new_depth <= max_depth and new_depth < visited_depth.get(neighbor, float("inf")):
                visited_depth[neighbor] = new_depth

                if is_special:
                    queue.appendleft((neighbor, new_depth))
                else:
                    queue.append((neighbor, new_depth))

    #visited_depth.pop(start_node, None)
    return list(visited_depth.keys())



def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники

    #print("==local_search:==")
    #print(question)
    #print("nodes:")
    #print(kb.graph.nodes)
    #print("edges:")
    #print(kb.graph.edges(data=True))
    #for rel in kb.graph.edges(data=True):
    #    print(rel)

    # Print используются для проверки сразу всей dev выборки скопом.
    # Без вызова доп. библиотек для нормального логгера, так как это запрещено
    # В последней версии должны быть закомментированы

    g = kb.graph
    #valid_codes = [f"{normalize_code(c)}" for c in find_codes(question)]
    valid_codes = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    names: list[str] = [f"{t}:{n}" for t, n in find_names(question, kb.vocabulary)]
    #print(valid_codes)

    #print("ref1")
    if any(c not in g.nodes for c in valid_codes) and (not names):
        return _refusal()

    req_nodes = set(names+valid_codes)
    #print(req_nodes)

    search_depth = 2
    if len(req_nodes) >= 2:
        search_depth = 3
    
    for start_node in (names+valid_codes):
        req_nodes.update(get_neighbors_with_special_paths(
            kb.graph,
            start_node,
            search_depth,
            "REPLACED_BY"
        )) # get_neighbors.. уже добавляет изначальный узел в список

    facts: dict[tuple, tuple[str, list]] = {}
    for node in req_nodes:
        for subj, obj, data in kb.graph.edges(node, data=True):
            facts[(subj, data["type"], obj)] = (f"{subj} -{data['type']}-> {obj}", data["sources"])

    #print(facts)
    #print("ref4")
    lines = []
    kept = []
    size = 0
    # Отображение фактов бралось по схеме из лонгрида (Неделя 7: Архитектура RAG)
    for i, (fact, src) in enumerate(facts.values(), 1):
        line = f"{i}. {fact}"
        if size + len(line) + 1 > FACTS_LIMIT:
            break
        lines.append(line)
        kept.append((fact, src))
        size += len(line) + 1
    if not lines:
        return _refusal()

    #print("CONTEXT:", "\n".join(lines))

    text = _ask(llm, ["\n".join(lines)], question, _CHAIN)

    #print("ANSWER: ", text)
    return _answer(text, {c for _, src in kept for c in src}, [f for f, _ in kept])
    #raise NotImplementedError("Реализуйте local_search")


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение



    #print("global_search:")
    #print(question)
    #print(kb.graph.edges)

    partials, chunks = [], set()
    for community in kb.communities:
        # Даже если процесс индексации где-то поломан, то работоспособность сохранится без лишних вызовов модели
        if not (community.summary or "").strip():
            continue
        got = _partial(_ask(llm, [community.summary], question, _MAP, MAP_SCHEMA))
        if got and got[1] > 0:
            partials.append(got[0])
            for n in community.nodes:
                chunks.update(kb.graph.nodes[n].get("sources", []) if n in kb.graph else [])
    if not partials:
        return _refusal()

    print()
    return _answer(_ask(llm, partials, question, _REDUCE), chunks, partials)

    #raise NotImplementedError("Реализуйте global_search")

def _refusal() -> Answer:
    return Answer(text=REFUSAL, refused=True)


def _ask(llm: LLMClient, blocks: list[str], question: str, extra: str = "", schema: dict | None = None) -> str:
    graph_schema = (
            "ENTITY_TYPES:\n"
            + "\n".join(f"- {t} - {tv}" for t, tv in _ENTITY_HINTS.items())
            + "\n\nRELATION_SIGNATURES:\n"
            + "\n".join(f"- {r} - {rv}" for r, rv in _RELATION_HINTS.items())
            + "\n\nНаправление каждой связи (subject -> object):\n"
            + _LINKS.strip()
    )

    # Отображение фактов бралось по схеме из лонгрида (Неделя 7: Архитектура RAG)
    prompt = (
        f"{_RULES}\n{graph_schema}\n{extra}\n"
        + "КОНТЕКСТ:\n---\n"
        + "\n---\n".join(blocks)
        + f"\n---\n\nВОПРОС: {question}\nОТВЕТ:"
    )
    #print(prompt)
    try:
        reply = llm.chat([{"role": "user", "content": prompt}], json_schema=schema, max_tokens=MAX_TOKENS)
        return str(reply.content or "").strip()
    except Exception:  # не должно падать ни при каком сообщении
        return ""

# Отображение фактов бралось по схеме из лонгрида (Неделя 7: Архитектура RAG)
def _answer(text: str, chunks, facts: list[str]) -> Answer:
    if not text or any(m in text.lower() for m in _MARKERS):
        return _refusal()
    return Answer(text=text, sources=sorted({str(c).split("#")[0] for c in chunks if c}), facts=facts)


def _partial(content: str) -> tuple[str, int] | None:
    # По аналогии, как в extraction.py
    raw = content[content.find("{") : content.rfind("}") + 1]
    try:
        data = json.loads(raw)
    except ValueError:
        try:
            data = json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
        except ValueError:
            return None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str) or not data["answer"].strip():
        return None
    try:
        return data["answer"].strip(), int(data["score"])
    except (KeyError, TypeError, ValueError):
        return None