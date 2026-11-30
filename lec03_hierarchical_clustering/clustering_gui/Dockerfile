# Render web service for the 094700 Lecture 3 hierarchical-clustering app.
# Public-mode: no per-user state on the server, no exports/ disk writes.
# Render sets PORT; the shell-form CMD expands ${PORT:-10000}.
FROM python:3.12-slim

RUN useradd -c "Default user" --uid 1000 -m -s /bin/bash user \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /home/user/app

COPY --chown=user:user requirements.txt /home/user/app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /home/user/app/requirements.txt gunicorn

COPY --chown=user:user . /home/user/app

USER user
ENV HOME=/home/user \
    PUBLIC_MODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONUNBUFFERED=1 \
    PORT=10000 \
    PATH="/home/user/.local/bin:${PATH}"

EXPOSE 10000

# Shell form so ${PORT} is expanded. One worker: a free Render instance has
# 512 MB RAM, and numpy/scipy/sklearn/matplotlib already take a large share.
CMD gunicorn app:server -b 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 120
