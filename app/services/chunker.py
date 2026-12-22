"""把长文本切成一段段（chunk），相邻段之间保留 overlap 个字避免把话切断。"""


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
