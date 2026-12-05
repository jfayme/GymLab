# GymLab website (Railway). Serves the overview, reports, results, world viewer, play console and
# agent API. No model fitting happens here; the image carries only the web dependencies
# (requirements-web.txt) and runs the repository code in place (PYTHONPATH), because the code
# finds configs/, reports/ and docs/ relative to the repository root.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MALLOC_ARENA_MAX=2 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH=/app \
    GYMLAB_DATA=/app/data \
    GYMLAB_SYNTHETIC_DESCRIPTORS=auto \
    GYMLAB_PHOSPHINES=/app/data/descriptors/phosphines_v0.csv
# The kraken-derived phosphine table is git-ignored and never in this image (D-021). It is
# installed once on the data volume (python -m gymlab.web.upload_phosphines; D-070). "auto":
# worlds use the real descriptors once it is there, seeded synthetic ones until then (D-062).

WORKDIR /app

COPY requirements-web.txt .
RUN pip install -r requirements-web.txt

# Three.js r159 for the viewer (MIT), pinned and checked against its SHA-256; never committed.
RUN mkdir -p external/threejs && python -c "import hashlib, urllib.request; \
url = 'https://cdn.jsdelivr.net/npm/three@0.159.0/build/three.min.js'; \
data = urllib.request.urlopen(url, timeout=60).read(); \
assert hashlib.sha256(data).hexdigest() == '7b1c5d75b28d9de15042e2b374f83566d8c7146697af8fdeb4558b0fb528a585', 'three.js checksum'; \
open('external/threejs/three-0.159.0.min.js', 'wb').write(data)"

COPY . .
RUN mkdir -p /app/data && chmod +x scripts/web_start.sh

EXPOSE 8000
CMD ["sh", "scripts/web_start.sh"]
