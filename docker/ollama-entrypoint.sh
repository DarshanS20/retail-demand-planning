#!/bin/sh
set -eu

model="${OLLAMA_MODEL:-qwen2.5:7b}"

OLLAMA_HOST=0.0.0.0:11434 ollama serve &
server_pid=$!

cleanup() {
    kill "$server_pid" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

until OLLAMA_HOST=127.0.0.1:11434 ollama list >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Ollama server exited before it became ready." >&2
        exit 1
    fi
    sleep 1
done

echo "Ensuring Ollama model is available: $model"
OLLAMA_HOST=127.0.0.1:11434 ollama pull "$model"
guard_model="${OLLAMA_GUARD_MODEL:-qwen2.5:1.5b}"
if [ "$guard_model" != "$model" ]; then
    echo "Ensuring prompt guard model is available: $guard_model"
    OLLAMA_HOST=127.0.0.1:11434 ollama pull "$guard_model"
fi
touch /tmp/ollama-ready

wait "$server_pid"
