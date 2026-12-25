"""LangChain 最小示例（在项目容器里运行）。

对照你原来的原生 SDK 写法：
- 原生 SDK：自己拼 messages 列表 → client.chat.completions.create(...) → 取 .choices[0].message.content
- LangChain：ChatPromptTemplate 管提示词，ChatOpenAI 管模型，StrOutputParser 管解析，
             再用 | 管道（LCEL）把三步串成一条链。

运行：docker compose exec -T api python scripts/langchain_demo.py
"""
from app.config import settings  # 读 .env 里的 DEEPSEEK_API_KEY / BASE_URL / MODEL
from app.db import SessionLocal  # 你项目里的数据库会话
from app.services.embedding import embed_query  # 你项目里：问题 → 向量
from app.services.vector_store import search_chunks  # 你项目里：向量 → TopK 片段
from langchain_core.output_parsers import StrOutputParser  # 输出解析器：AIMessage → str
from langchain_core.prompts import ChatPromptTemplate  # 提示词模板
from langchain_openai import ChatOpenAI  # LangChain 包装的 OpenAI 兼容客户端


def main() -> None:
    # ① 模型：base_url 指向 DeepSeek，LangChain 会用 OpenAI 兼容协议调它
    llm = ChatOpenAI(
        model=settings.deepseek_model,  # 模型名，如 deepseek-flash
        api_key=settings.deepseek_api_key,  # 服务端 .env 里的 key（不要写死）
        base_url=settings.deepseek_base_url,  # https://api.deepseek.com
        temperature=0.2,  # 低温度：稳定、少发挥
        timeout=20,  # 超时 20 秒
    )

    # ② 提示词模板：{context} / {question} 是占位符，invoke 时用字典填
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是企业文档问答助手。只能根据给出的参考资料回答，资料不足就回答“根据现有资料无法回答该问题”。"),
            ("user", "【参考资料】\n{context}\n\n【问题】\n{question}"),
        ]
    )

    # ③ 输出解析器：把模型返回的 AIMessage 对象变成普通字符串
    parser = StrOutputParser()

    # ④ LCEL 管道：prompt → llm → parser，数据从左往右流动；等价于原来的 answer_question 流程
    chain = prompt | llm | parser

    # ⑤ 用你项目已有的检索拿到参考资料（这就是 LangChain 里 Retriever 的角色）
    question = "一线城市出差住宿标准是多少？"  # 测试问题
    db = SessionLocal()  # 开一个数据库会话
    try:
        hits = search_chunks(db, embed_query(question), top_k=3, min_score=0.35)  # 复用 vector_store
    finally:
        db.close()  # 用完关掉会话

    # 把检索到的片段拼成一段文字，编号 [1][2]...（和你 rag.py 的做法一样）
    context = "\n\n".join(f"[{i + 1}] {h['filename']}：{h['content']}" for i, h in enumerate(hits))

    # ⑥ 调用链：传变量，拿到最终字符串
    answer = chain.invoke({"context": context, "question": question})

    print("问题:", question)  # 打印问题
    print("检索到片段数:", len(hits))  # 打印片段数
    print("答案:", answer)  # 打印 LangChain 生成的答案


if __name__ == "__main__":
    main()  # 直接运行本文件时执行 main()
