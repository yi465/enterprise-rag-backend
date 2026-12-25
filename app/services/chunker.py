"""把长文本切成一段段（chunk），相邻段之间保留 overlap 个字避免把话切断。"""


def extract_title(text: str, fallback: str = "") -> str:
    """取文档第一行非空标题（去掉 markdown 的 # 号）；取不到就用文件名兜底。"""
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            title = line.lstrip("#").strip()
            return (title or fallback)[:80]
    return fallback


def add_chunk_headers(pieces: list[str], title: str) -> list[str]:
    """给每个 chunk 加上【标题】头（用于 embedding 与存储）。

    目的：同一制度有很多分公司版本、正文只差数字时，让每个 chunk 带上“哪个分公司”的信号，
    向量检索和模型看到的上下文都能区分版本。
    """
    if not title:
        return pieces
    header = f"【{title}】\n"
    return [header + p for p in pieces]


def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")

    chunks: list[str] = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # 尽量在句号/换行等位置收尾，避免把一句话切一半
            for sep in ("\n\n", "\n", "。", "！", "？", ".", " "):
                pos = text.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    end = pos + 1
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - overlap)  # 保证每次都往前走，不会死循环
    return chunks
