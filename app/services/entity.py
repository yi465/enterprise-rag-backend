"""从问题/检索 query 中抽取“XX 分公司/中心”的实体名，用于多版本制度文档的检索过滤。

例：
- “在福州分公司，新员工试用期一般为几个月？” → 福州分公司
- “福州分公司 密码多久更换一次” → 福州分公司（Agent 改写后的 query 可能不带“在”）
- “我们在福州分公司开会” → 福州分公司（优先按“在…”匹配，不会把“我们在”带进去）
- “一线城市出差住宿标准是多少？” → None（不过滤，保持全库检索）
"""
import re

_SUFFIX = r"(?:分公司|研发中心|交付中心|销售中心|运营中心|服务中心)"
# 优先：带“在”的写法，“在”本身不进捕获组
_IN_RE = re.compile(r"在\s*([\u4e00-\u9fa5]{2,10}?" + _SUFFIX + r")")
# 兜底：不带“在”，但要求实体出现在开头或标点/空白之后，避免把前面的修饰词带进来
_BARE_RE = re.compile(r"(?:^|[\s，。！？、；：,.;:!?])" + r"([\u4e00-\u9fa5]{2,10}?" + _SUFFIX + r")")


def extract_entity(question: str) -> str | None:
    text = question or ""
    m = _IN_RE.search(text) or _BARE_RE.search(text)
    return m.group(1) if m else None
