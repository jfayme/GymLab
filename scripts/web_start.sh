#!/bin/sh
# GymLab website on Railway: one gunicorn worker with four threads (episodes live in SQLite under
# $GYMLAB_DATA; mount a Railway volume there to keep them across deploys).
set -e
exec gunicorn "gymlab.web.app:create_app()" --workers 1 --threads 4 \
  --bind "0.0.0.0:${PORT:-8000}" --timeout 120 --access-logfile - --error-logfile -
