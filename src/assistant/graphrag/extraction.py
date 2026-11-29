"""Извлечение сущностей и связей из чанка. Требование FR-1."""

# Code Style взят на манеру изначального кода из репозитория

import json
import re

from assistant.infra.grounding import (canonical_name,
                                       find_codes,
                                       normalize_code,
                                       load_vocabulary,
                                       CODE_TYPES)

from assistant.infra.llm import LLMClient

from assistant.infra.schemas import (ENTITY_TYPES,
                                    EXTRACTION_SCHEMA,
                                    RELATION_SIGNATURES,
                                    Chunk,
                                    Entity,
                                    ExtractionResult,
                                    Relation)

from assistant.infra.config import vocabulary

# LaterTODO: сделать как .ENV переменные, если расширять
ATTEMPTS = 2  # основной запрос и одна повторная попытка
MAX_TOKENS = 3072

_SYSTEM = (
    "Ты обработчик сервисной документации на производственном предприятии."
)

_TASK = (
    "Необходимо построить граф знаний по фрагментам документации оборудования. \n"
    "Извлеки из данного документа сущности и связи между ними. \n"
    "Извлекай только то, что прямо сказано во фрагменте: ничего не додумывай. \n"
    #"Make no mistakes." # :)
)

_ENTITY_HINTS = {
    "ENTITY_TYPES":"",
    "ProductLine": "название линейки продуктов",
    "Model": "код модели оборудования",
    "Component": "название узла строчными буквами",
    "Part": "номер детали внутри продукта, которую можно заменить",
    "ErrorCode": "код ошибки",
    "Procedure": "номер регламента для процедуры обслуживания",
    "Supplier": "название поставщика, важен для понимания, откуда взяты детали на замену",
}

_RELATION_HINTS = {
    "RELATION_SIGNATURES":"",
    "BELONGS_TO": "модель входит в линейку продуктов",
    "HAS_PART": "в модели установлена деталь",
    "IS_A": "деталь является узлом этого вида",
    "INDICATES": "ошибка указывает на отказ узла",
    "FIXED_BY": "ошибка устраняется по регламенту",
    "REPLACED_BY": "деталь снята с производства и заменена: в таком случае subject — старая деталь, object — новая",
    "SUPPLIED_BY": "деталь поставляет поставщик",
    "FAILED": "в отчёте о ремонте зафиксирован отказ узла",
}

_LINKS = """
Тип связи	От кого к кому	Смысл
BELONGS_TO  Model -> ProductLine    модель входит в линейку
HAS_PART    Model -> Part   в модели установлена деталь
IS_A    Part -> Component   деталь является узлом этого вида
INDICATES   ErrorCode -> Component  ошибка указывает на отказ узла
FIXED_BY    ErrorCode -> Procedure  ошибка устраняется по регламенту
REPLACED_BY Part -> Part    деталь снята с производства и заменена
SUPPLIED_BY Part -> Supplier    деталь поставляет поставщик
FAILED  Model -> Component  в отчёте о ремонте зафиксирован отказ узла
"""

_MISTAKES = """
Типичные ошибки, которых необходимо избегать при ответе:
- Неправильное понимание порядка замены деталей.
- Нарушение всей структуры, сущности могут быть связаны только разрешенными связями, которые явно описаны здесь.
- HAS_PART ведёт от модели к артикулу детали, IS_A — от артикула к компоненту.
- Код, которого нет во фрагменте, и название не из словаря в ответ не попадают.
- Коды при переносе из документа не приведены к единому виду.
"""

_FORMAT = """
Вывод должен быть строго в формате JSON: 
{
    "entities": {
        "items": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string", 
                    "enum": list(ENTITY_TYPES)
                }, 
                "name": {
                    "type": "string"
                }
            }
        }
    },
    "relations": {
        "items": {
            "type": "object",
            "properties": {
                "subject_type": {
                    "type": "string", 
                    "enum": list(ENTITY_TYPES)
                },
                "subject": {
                    "type": "string"
                },
                "type": {
                    "type": "string", 
                    "enum": list(RELATION_SIGNATURES)
                },
                "object_type": {
                    "type": "string", 
                    "enum": list(ENTITY_TYPES)
                },
                "object": {
                    "type": "string"
                },
            }
        }
    }
}
Коды пиши как во фрагменте, основываясь на информации из документов, названия - точно как в словаре.
Никаких пояснений, комментариев и markdown. Если данных нет или это плановые работы: {"entities": [], "relations": []}."""

_EXAMPLES: list[tuple[str, str]] = [
    (
        str(
"""Отчёт о выезде R-2025-002
Дата выезда: 04.09.2025. Город: Екатеринбург. Объект: магазин «Зелёная корзина».

Оборудование: чиллер GS 510. На панели горел код E16, давление вне допуска.

Диагностика показала отказ узла: реле давления. Узел заменён, оборудование запущено, температура вышла на режим за 30 минут.

Инженер: Абдуллин Р. Т."""),
        str(
"""{
    "entities": [
        {"type": "Model", "name": "GS-510"},
        {"type": "ErrorCode", "name": "E-16"},
        {"type": "Component", "name": "реле давления"},
    ],
    "relations": [        
        {
            "subject_type": "Model",
            "subject": "GS-510",
            "type": "FAILED",
            "object_type": "Component",
            "object": "реле давления"
        },
        {
            "subject_type": "ErrorCode",
            "subject": "E-16",
            "type": "INDICATES",
            "object_type": "Component",
            "object": "реле давления"
        },
        {
            "subject_type": "Model",
            "subject": "GS-510",
            "type": "FAILED",
            "object_type": "Component",
            "object": "реле давления"
        },
    ],
}
""")
    ),
    (
    str(
"""Моноблок BZ-110 входит в линейку «Бриз» компании «ПолярТех». Руководство описывает назначение оборудования, состав узлов и коды ошибок панели управления.
Состав узлов
В BZ-110 установлены следующие узлы.

компрессор – деталь P-2010, поставщик «КомпрессорМаш»
вентилятор конденсатора – деталь P-2014, поставщик «ВентПром»
"""),
    str(
"""{
    "entities": [
        {"type": "Model", "name": "BZ-110"},
        {"type": "ProductLine", "name":"Бриз"}
        {"type": "Component", "name": "компрессор"},
        {"type": "Part", "name": "P-2010"},
        {"type": "Supplier", "name": "КомпрессорМаш"},
        {"type": "Component", "name": "вентилятор конденсатора"},
        {"type": "Part", "name": "P-2014"},
        {"type": "Supplier", "name": "ВентПром"},
    ],
    "relations": [        
        {
            "subject_type": "Model",
            "subject": "BZ-110",
            "type": "HAS_PART",
            "object_type": "Part",
            "object": "P-2010"
        },
        {
            "subject_type": "Part",
            "subject": "P-2010",
            "type": "IS_A",
            "object_type": "Component",
            "object": "компрессор"
        },
        {
            "subject_type": "Part",
            "subject": "P-2010",
            "type": "SUPPLIED_BY",
            "object_type": "Supplier",
            "object": "КомпрессорМаш"
        },
        {
            "subject_type": "Model",
            "subject": "BZ-110",
            "type": "HAS_PART",
            "object_type": "Part",
            "object": "P-2014"
        },
        {
            "subject_type": "Part",
            "subject": "P-2014",
            "type": "IS_A",
            "object_type": "Component",
            "object": "вентилятор конденсатора"
        },
        {
            "subject_type": "Part",
            "subject": "P-2014",
            "type": "SUPPLIED_BY",
            "object_type": "Supplier",
            "object": "ВентПром"
        },
    ],
}
""")
    ),
]


def build_context(document: str) -> list[dict]:
    schema = (
        "ENTITY_TYPES:\n"
        + "\n".join(f"- {t} - {tv}" for t, tv in _ENTITY_HINTS.items())
        + "\n\nRELATION_SIGNATURES:\n"
        + "\n".join(f"- {r} - {rv}" for r, rv in _RELATION_HINTS.items())
        + "\n\nНаправление каждой связи (subject -> object):\n"
        + _LINKS.strip()
    )

    """
    fmt = ""
    """
    fmt = (
        _FORMAT.replace("list(ENTITY_TYPES)", json.dumps(ENTITY_TYPES, ensure_ascii=False))
        .replace("list(RELATION_SIGNATURES)", json.dumps(RELATION_SIGNATURES, ensure_ascii=False))
        .strip()
    )
    #"""

    messages = [
        {
            "role": "system",
            "content": "\n\n".join(
                [_SYSTEM.strip(), "ЗАДАЧА:\n" + _TASK.strip(), schema, _MISTAKES.strip()]
            )
        }
    ]

    for src, dst in _EXAMPLES:
        messages.append({"role": "user", "content": f'Фрагмент документа:\n{src.strip()}\n'})
        messages.append({"role": "assistant", "content": dst.strip()})

    messages.append(
        {
            "role": "user",
            "content": fmt + "\n\n" + f"Фрагмент документа:\n{document.strip()}\n"
        }
    )
    return messages

def parse_extraction(content: str) -> dict:
    empty = {"entities": [],
             "relations": []}
    if not isinstance(content, str):
        return empty
    start, end = content.find("{"), content.rfind("}") # Увиличивает шансы на нормальный парсинг
    # Даже если будут начальные фразы "Хороший вопрос!", "Да" и т.п.
    if start < 0 or end < start:
        return empty
    raw = content[start : end + 1]
    try:
        data = json.loads(raw)
    except ValueError:
        try:
            data = json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
        except ValueError:
            return empty
    if not isinstance(data, dict):
        return empty

    def s(v) -> str:
        return v.strip() if isinstance(v, str) else ""

    entities: dict[tuple[str, str], dict] = {}
    items = data.get("entities")
    for e in items if isinstance(items, list) else []:
        if not isinstance(e, dict):
            continue
        t, n = s(e.get("type")), s(e.get("name"))
        if t in ENTITY_TYPES and n:
            entities.setdefault((t, n), {"type": t, "name": n})

    relations: dict[tuple, dict] = {}
    items = data.get("relations")
    for r in items if isinstance(items, list) else []:
        if not isinstance(r, dict):
            continue
        t = s(r.get("type"))
        ends = RELATION_SIGNATURES.get(t)
        if ends is None or ends != (s(r.get("subject_type")), s(r.get("object_type"))):
            continue
        subj, obj = s(r.get("subject")), s(r.get("object"))
        if subj and obj:
            relations.setdefault(
                (ends[0], subj, t, ends[1], obj),
                {"subject_type": ends[0],
                 "subject": subj,
                 "type": t,
                 "object_type": ends[1],
                 "object": obj}
            )

    return {"entities": list(entities.values()),
            "relations": list(relations.values())}

def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """

    #print(chunk.chunk_id)
    #print(chunk.doc_id)

    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id, [], [], 0)
    vocab = vocabulary()
    codes = set(find_codes(chunk.text))
    messages = build_context(chunk.text)
    parsed = {"entities": [], "relations": []}

    # Учитывая, что может быть только один повторный запрос на фрагмент, ошибки в найденных сущностях не являются поводом для перезапуска
    # Только грубые ошибки в форматировании
    for _ in range(ATTEMPTS):
        try:
            content = str(llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_TOKENS).content or "")
        except Exception: # Вместо поднятия исключения на уровень - просто пустой ответ
            content = ""
        parsed = parse_extraction(content)
        empty_ok = (re.search(r'"entities"\s*:\s*\[\s*\]', content)
                    and re.search(r'"relations"\s*:\s*\[\s*\]', content))
        if parsed["entities"] or parsed["relations"] or empty_ok:
            break
        messages += [{"role": "user", "content": "В предыдущем ответе была ошибка, необходимо исправление, проведение парсинга заново и возврат только полного JSON ответа."}]  # приходится изменять историю сообщений, иначе ответ кешируется

    """
    print("==RAW==")
    print(result.dropped)
    print(chunk.text)
    print("entities:")
    print(parsed["entities"])
    print("relations:")
    print(parsed["relations"])
    print("==REAL ENTITIES==")
    print(codes)
    #"""

    # Разделение создания entities и relation от их очистки по контексту из-за того, что в relation могут оказатся валидные сущности
    entities: dict[tuple[str, str], Entity] = {}

    # Проход по связям, добавление сущностей из них
    seen = set()
    for rel in parsed["relations"]:

        s_type = rel["subject_type"]
        s_name = canonical_name(s_type, rel["subject"], vocab)

        o_type = rel["object_type"]
        o_name = canonical_name(o_type, rel["object"], vocab)

        if s_name is not None:
            entities[(s_type, s_name)] = Entity(s_type, s_name)

        if o_name is not None:
            entities[(o_type, o_name)] = Entity(o_type, o_name)

        if s_name is None or o_name is None:
            result.dropped += 1
            continue

        s = entities.get((s_type, s_name))
        o = entities.get((o_type, o_name))
        key = (s.node_id, rel["type"], o.node_id)
        if key not in seen:
            seen.add(key)
            rel_obj = Relation(s, rel["type"], o)
            if rel_obj.matches_schema():
                result.relations.append(rel_obj)
            else:
                result.dropped += 1

    #print(result.dropped)

    # Проход по сущностям
    for e in parsed["entities"]:
        e_type = e["type"]
        e_name = canonical_name(e_type, e["name"], vocab)
        if e_name is not None:
            entities[(e_type, e_name)] = Entity(e_type, e_name)
        else:
            result.dropped += 1

    def entity_validation(ent: Entity):
        if ent.type in CODE_TYPES:
            return ent.name in codes
        return canonical_name(ent.type, ent.name, vocab) is not None

    pre_len = len(entities)
    result.entities = list(filter(entity_validation, entities.values()))
    result.dropped += pre_len - len(result.entities)

    def relations_validation(rel: Relation) -> bool:
        return (rel.object in result.entities) and (rel.subject in result.entities)

    pre_len = len(result.relations)
    result.relations = list(filter(relations_validation, result.relations))
    result.dropped += pre_len - len(result.relations)

    """
    print("==RES==")
    print("cleaned:")
    print(result.entities)
    print(result.relations)
    #"""
    #return ExtractionResult()
    return result

    #raise NotImplementedError("Реализуйте extract_chunk")