---
title: Voicebooth
sdk: docker
app_port: 8000
---
# Voicebooth
Chatterbox Turbo (ONNX) text-to-speech web app: type a script, play it, download the WAV.

## Deploy on Koyeb
1. Push these files to a GitHub repository (they sit at the repository root).
2. Koyeb → Create Web Service → GitHub → choose the repository.
3. Builder: **Dockerfile**.
4. Instance: at least **4 GB RAM** (the 512 MB free instance cannot load the models).
5. Exposed port: **8000**, HTTP, path `/`. Health check: HTTP `/health`; allow a generous grace period.
6. Environment variables: `APP_PASSWORD` (strongly recommended, keep it as a secret).
   Optional: `MAX_CHARS` (server limit; the page also caps at 2000), `THREADS`.
7. Deploy, then open your `*.koyeb.app` URL.

## Run locally
    docker build -t voicebooth .
    docker run -p 8000:8000 -e APP_PASSWORD=change-me voicebooth

## Notes
- Model weights download during the Docker build; do not commit them.
- Run one instance and one worker: jobs and audio live in memory and vanish on restart.
- Output is **not watermarked**. Only clone voices with the speaker's permission.
- Model: ResembleAI/chatterbox-turbo-ONNX (MIT).
