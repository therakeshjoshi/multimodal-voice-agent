FROM python:3.11-slim

WORKDIR /app

# system deps for opencv and audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# install python deps first (cached layer unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

# pre-download silero models so first container start is fast
RUN python -c "\
import torch; \
torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', onnx=False); \
torch.hub.load(repo_or_dir='snakers4/silero-models', model='silero_tts', language='en', speaker='v3_en'); \
print('Models cached.')"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
