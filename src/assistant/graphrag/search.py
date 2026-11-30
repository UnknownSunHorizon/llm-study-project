"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""
import json
import re

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

MAX_TOKENS = 1024
FACTS_LIMIT = 8192
REFUSAL = "Не найдено данных для ответа."

# LaterTODO: Prompt engineering qwen
_MARKERS = ("недостаточно информации", "в базе знаний не найдено", "не могу ответить на вопрос")

_RULES = (
    "Ответь на вопрос, используя ТОЛЬКО информацию из контекста.\n"
    "Если в контексте нет ответа, выведи \"Недостаточно информации\".\n"
)
_CHAIN = "Если в контексте есть цепочка REPLACED_BY, назови последний элемент в цепочке.\n"
_MAP = "Верни только JSON: {\"answer\": \"ответ по контексту\", \"score\": 0-10}, где score — полезность контекста.\n"
_REDUCE = "Контекст - обобщенные выводы по выборкам, объедини их в один связный ответ.\n"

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

    print("==local_search:==")
    print(question)
    #print(kb.graph.nodes)
    #print(kb.graph.edges)

    # Print используются для проверки сразу всей dev выборки скопом.
    # Без вызова доп. библиотек для нормального логгера, так как это запрещено
    # В последней версии должны быть закомментированы

    g = kb.graph
    #valid_codes = [f"{normalize_code(c)}" for c in find_codes(question)]
    valid_codes = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    print(valid_codes)

    print("ref1")
    if any(c not in g for c in valid_codes):
        return _refusal()  # Ни одного кода из вопроса пользователя нет в базе


    print("ref2")
    names = [f"{t}:{n}" for t, n in find_names(question, kb.vocabulary)]
    anchors = [a for a in dict.fromkeys(valid_codes + names) if a in g]
    if not anchors:
        return _refusal()

    facts: dict[tuple, tuple[str, list]] = {}

    def link(u: str, v: str) -> None:
        for a, b in ((u, v), (v, u)):
            d = g.get_edge_data(a, b)
            if d and d.get("type"):
                src = d["sources"] or [*g.nodes[a].get("sources", []), *g.nodes[b].get("sources", [])]

                # type name, name и т.д., если в пред. модулях была ошибка
                name_a, name_b = g.nodes[a].get("name", a), g.nodes[b].get("name", b)

                # Отображения связи так, как было при извлечении.
                # LaterTODO: Prompt engineering для qwen
                facts[(a, d["type"], b)] = (f"{name_a} -{d['type']}-> {name_b}", src)

    def chain(part: str) -> None:
        seen = {part}
        while (next_node := next((v for v in g.successors(part)
                                  if v not in seen
                                  and g.edges[part, v].get("type") == "REPLACED_BY"),
                                 None)):
            link(part, next_node)
            seen.add(next_node)
            part = next_node


    print("ref3")
    if len(anchors) == 1:
        frontier = [anchors[0]]
        seen = {anchors[0]}
        for _ in range(2):
            nxt = []
            for u in frontier:
                for v in sorted(set(g.successors(u)) | set(g.predecessors(u))):
                    link(u, v)
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
    else:
        undirected, on_paths = g.to_undirected(as_view=True), set()
        for i, a in enumerate(anchors):
            for b in anchors[i + 1:]:
                for path in nx.all_simple_paths(undirected, a, b, cutoff=3):
                    on_paths.update(path)
                    for u, v in zip(path, path[1:]):
                        link(u, v)
        for n in sorted(on_paths):
            if g.nodes[n].get("type") == "Part":
                chain(n)


    print("ref4")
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

    text = _ask(llm, ["\n".join(lines)], question, _CHAIN)

    print("ANSWER: ", text)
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
    return _answer(_ask(llm, partials, question, _REDUCE), chunks, partials)

    #raise NotImplementedError("Реализуйте global_search")

def _refusal() -> Answer:
    return Answer(text=REFUSAL, refused=True)


def _ask(llm: LLMClient, blocks: list[str], question: str, extra: str = "", schema: dict | None = None) -> str:
    prompt = (
        f"{_RULES}{extra}\nКОНТЕКСТ:\n---\n"
        + "\n---\n".join(blocks)
        + f"\n---\n\nВОПРОС: {question}\nОТВЕТ:"
    )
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