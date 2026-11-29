"""Сборка графа знаний из результатов извлечения. Требование FR-2."""
import networkx as nx

from assistant.infra.schemas import ExtractionResult, Entity

def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен

    graph = nx.DiGraph()
    graph.graph["conflicts"] = 0

    replaced = set()

    for res in results:
        ent_from_rel = [e for r in res.relations for e in (r.subject, r.object)]
        for ent in [*res.entities, *ent_from_rel]:
            if not graph.has_node(ent.node_id):
                graph.add_node(ent.node_id, type=ent.type, name=ent.name, sources=set())
            graph.nodes[ent.node_id]["sources"].add(res.chunk_id)

        for rel in res.relations:
            if not rel.matches_schema():
                continue
            subj, obj = rel.subject.node_id, rel.object.node_id
            if not graph.has_edge(subj, obj):
                graph.add_edge(subj, obj, type=rel.type, weight=0, sources=set())
                if rel.type == "REPLACED_BY":
                    replaced.add((subj, obj))
            edge = graph.edges[subj, obj]
            edge["sources"].add(res.chunk_id)
            edge["weight"] = len(edge["sources"])

    #replaced = {(subj, obj) for subj, obj, data in graph.edges(data=True) if data["type"] == "REPLACED_BY"}
    for subj, obj in sorted(replaced):
        # Сравнение и удаление только при наличии связи в оба направления
        if (obj, subj) not in replaced or not graph.has_edge(subj, obj):
            continue
        graph.graph["conflicts"] += 1
        w_uv = graph.edges[subj, obj]["weight"]
        w_vu = graph.edges[obj, subj]["weight"]
        if w_uv > w_vu:
            graph.remove_edge(obj, subj)
        elif w_vu > w_uv:
            graph.remove_edge(subj, obj)
        else:
            graph.remove_edge(subj, obj)
            graph.remove_edge(obj, subj)

    return graph
    #raise NotImplementedError("Реализуйте build_graph")