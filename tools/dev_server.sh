#!/usr/bin/env bash
# Start the DEV inference server with the token from .env (Expo Go testing only).
cd "$(dirname "$0")/.." && set -a && . ./.env && set +a && exec .venv/bin/python tools/dev_inference_server.py --token "$EXPO_PUBLIC_DEV_INFERENCE_TOKEN"
