#!/bin/sh
# GymLab website on Railway: one gunicorn worker with two threads (episodes live in SQLite under
# $GYMLAB_DATA; mount a Railway volume there to keep them across deploys). Periodic worker
# recycling bounds long-lived RSS growth while keeping all state safely on disk.
set -e
exec gunicorn "gymlab.web.app:create_app()" --workers 1 --threads 2 \
  --max-requests 250 --max-requests-jitter 50 \
  --bind "0.0.0.0:${PORT:-8000}" --timeout 120 --access-logfile - --error-logfile -
