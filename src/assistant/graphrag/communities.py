"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient, SEED
from assistant.infra.schemas import Community, ENTITY_TYPES

MAX_WORDS = 150
MAX_TOKENS = 512  # С учетом "слов"
TOP = 5
NAMES = 6

_SYSTEM = (
    "Ты технический аналитик по сервисной документации, анализирующий сообщества графа. Пиши на русском языке один связный абзац"
    " на 4-6 предложений, не более 150 слов. Используй только данные пользователя."
    " Числа уже были посчитаны: их необходимо переписывать их как есть, не проводя расчетов."  # TDEBT: В контекст заложено нежелаемое поведение?
    "Никаких вводных фраз, пояснений, комментариев и markdown"
    "Вес связи - это число чанков, которые подтвердили эту связь."
)

_TASK = (
    "Напиши один абзац (4-6 предложений, до 150 слов) о сообществе: какие сущности в него входят,"
    " как они связаны и что встречается чаще всего. Только данные, числа не должны изменяться или расчитываться."
)


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку

    # При попытке снятия направления через .to_undirected() учитывается только одна связь
    plain = nx.Graph()
    plain.add_nodes_from(sorted(graph.nodes()))
    for (u, v, wt) in sorted(graph.edges.data("weight")):
        if u == v:
            continue
        if plain.has_edge(u, v):
            plain[u][v]["weight"] += wt
        else:
            plain.add_edge(u, v, weight=wt)

    if plain.number_of_nodes() == 0:
        return []
    if plain.size(weight="weight") <= 0:
        # Каждый изолированный узел является своим сообществом, а отсутствие веса не позволит сделать расчет
        groups: list[set[str]] = [{node} for node in plain.nodes()]
    else:
        groups = nx.community.louvain_communities(plain, weight="weight", resolution=1.0, seed=SEED)
    ordered = sorted(groups, key=lambda nodes: (-len(nodes), min(nodes)))
    return [Community(community_id=index, nodes=sorted(nodes)) for index, nodes in enumerate(ordered)]

    #raise NotImplementedError("Реализуйте detect_communities")


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку

    facts = _facts(community, graph)
    if not facts:
        return f"Сообщество #{community.community_id} не содержит узлов."
    response = llm.chat([{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": f"{facts}\n\n{_TASK}"}],
                        max_tokens=MAX_TOKENS)
    return _limit_words(response.content.strip(), 150) or facts.splitlines()[0]

    #raise NotImplementedError("Реализуйте summarize_community")


def _facts(community: Community, graph: nx.DiGraph) -> str:
    nodes = sorted({node for node in community.nodes if node in graph})
    if not nodes:
        return ""
    names = {node: graph.nodes[node]["name"] for node in nodes}
    kinds: dict[str, set[str]] = {}
    for node in nodes:
        kinds.setdefault(graph.nodes[node]["type"], set()).add(node)
        # TDEBT: В теории такого не может произойти, но здесь нет проверки, присутствует ли узел в оригинальном графе

    strength: Counter[str] = Counter()
    count: Counter[str] = Counter()
    weight: Counter[str] = Counter()
    edges: list[tuple[float, str]] = []
    for u, v, data in graph.subgraph(set(nodes)).edges(data=True):
        kind, wt = data["type"], data["weight"]
        count[kind] += 1
        weight[kind] += wt
        strength[u] += wt
        strength[v] += wt
        edges.append((wt, f"{names[u]} --{kind}--> {names[v]}"))

    hot = sorted(nodes, key=lambda node: (-strength[node], node))
    lines = [f"Сообщество #{community.community_id}: {len(nodes)} узлов, {len(edges)} связей, "
             f"суммарный вес связей {sum(weight.values())}."]

    for kind, members in sorted(kinds.items()):
        shown = [names[node] for node in hot if node in members][:NAMES]
        rest = len(members) - len(shown)
        lines.append(f"{kind} ({len(members)}): {', '.join(shown)}" + (f" и ещё {rest}" if rest else ""))

    if edges:
        order = sorted(weight, key=lambda k: (-weight[k], k))
        lines.append("Связи (тип: рёбер, вес): "
                     + "; ".join(f"{k}: {count[k]}, {weight[k]}" for k in order))
        lines.append("Чаще всего в связях (сумма весов): "
                     + "; ".join(f"{names[node]}: {strength[node]}" for node in hot[:TOP]))
        top_edges = sorted(edges, key=lambda row: (-row[0], row[1]))[:TOP]
        lines.append("Самые частые факты (вес): "
                     + "; ".join(f"{label}: {w}" for w, label in top_edges))

    #print("\n".join(lines))
    return "\n".join(lines)


def _limit_words(text: str, limit: int = MAX_WORDS) -> str:
    """
    Ограничение длины, где не больше limit слов в ответах, по возможности по границу предложения.
    """
    words = text.split()
    if len(words) <= limit:
        return text
    cut = " ".join(words[:limit])
    end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    return cut[: end + 1] if end > len(cut) // 2 else cut.rstrip(",;:") + "..."
