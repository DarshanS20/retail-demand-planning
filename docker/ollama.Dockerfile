FROM ollama/ollama

COPY docker/ollama-entrypoint.sh /usr/local/bin/ollama-entrypoint.sh

ENTRYPOINT ["/bin/sh", "/usr/local/bin/ollama-entrypoint.sh"]
