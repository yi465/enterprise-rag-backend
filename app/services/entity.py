"""从问题中抽取“在 XX 分公司/中心”的实体名，用于多版本制度文档的检索过滤。

例：
- “在福州分公司，新员工试用期一般为几个月？” → 福州分公司
- “一线城市出差住宿标准是多少？” → None（不过滤，保持原来的全库检索）
"""
import re

_ENTITY_RE = re.compile(
    r"在\s*([\u4e00-\u9fa5]{2,10}?(?:分公司|研发中心|交付中心|销售中心|运营中心|服务中心))"
)


def extract_entity(question: str) -> str | None:
    m = _ENTITY_RE.search(question or "")
    return m.group(1) if m else None
