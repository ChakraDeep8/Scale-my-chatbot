FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY chatbot ./chatbot
COPY config ./config
COPY knowledge ./knowledge
ENV CHATBOT_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000
# SESSION_SECRET and ADMIN_TOKEN must be passed at runtime (docker run -e / --env-file), never baked in.
CMD ["uvicorn", "chatbot.api:app", "--host", "0.0.0.0", "--port", "8000"]
