FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DIEMDANH_DATA_DIR=/app/data \
    PORT=7860

WORKDIR /app

# Cài đặt thư viện Python (dùng opencv-python-headless gọn nhẹ, không cần libGL trên Linux Cloud)
COPY requirements-cloud.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-cloud.txt

# Copy mã nguồn & mô hình AI (YuNet, SFace, Intent Classifier)
COPY app.py db.py detector.py recognizer.py rag.py duc_nlp.py ./
COPY models ./models
COPY static ./static

# Copy dữ liệu mẫu sạch (2 lớp 120 SV, 16 buổi đã lưu, không chứa token cá nhân)
COPY demo_data /app/data
RUN mkdir -p /app/data/uploads && chmod -R 777 /app/data

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*'"]
