FROM python:3.12-slim AS dependencies
ENV PYTHONUNBUFFERED=1 FP_ROOT=/data
WORKDIR /srv
COPY backend/requirements.txt /srv/backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt && useradd --create-home --uid 10001 floorplan && install -d -m 700 -o floorplan /data

FROM dependencies AS api
COPY backend /srv/backend
USER floorplan
CMD ["waitress-serve","--listen=0.0.0.0:5000","--threads=4","--max-request-body-size=16842752","--call","backend.app:create_app"]

FROM dependencies AS worker
RUN pip install --no-cache-dir --timeout 180 --retries 8 torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
COPY backend /srv/backend
USER floorplan
CMD ["python","-m","backend.worker"]
