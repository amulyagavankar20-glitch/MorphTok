FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bot ./bot
EXPOSE 8000
# Pass settings with: docker run --env-file .env -p 8000:8000 hinglish-bot
CMD ["uvicorn", "bot.app:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
