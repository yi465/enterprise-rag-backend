FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app

# pip 用清华源，国内构建更稳
COPY requirements.txt .
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
