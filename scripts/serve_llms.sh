#!/usr/bin/env bash
# Free, local LLM serving for RiskLens with llama.cpp.
# GGUF weights are pulled from Docker Hub's `ai/` model namespace (OCI artifacts),
# so no Hugging Face account or API key is needed.
#
#   scripts/serve_llms.sh pull     # ~9.5 GB: Qwen3-4B, Gemma 4 12B QAT, EmbeddingGemma
#   scripts/serve_llms.sh serve    # assistant :8081, judge :8082, embeddings :8083
#
# Any OpenAI-compatible server works instead (Ollama, Groq, vLLM): set
# RISKLENS_LLM_URL / RISKLENS_JUDGE_URL / RISKLENS_EMBED_URL.
set -euo pipefail
MODELS=${MODELS:-$HOME/models}
LLAMA=${LLAMA_SERVER:-llama-server}
THREADS=${THREADS:-$(nproc)}

pull() {  # pull <repo> <tag> <file>
  local repo=$1 tag=$2 out=$MODELS/$3
  [[ -s $out ]] && { echo "have $out"; return; }
  local tok man dg
  tok=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$repo:pull" | python3 -c "import sys,json;print(json.load(sys.stdin)['token'])")
  man=$(curl -s -H "Authorization: Bearer $tok" -H "Accept: application/vnd.oci.image.manifest.v1+json" \
        "https://registry-1.docker.io/v2/$repo/manifests/$tag")
  dg=$(echo "$man" | python3 -c "import sys,json;m=json.load(sys.stdin);print(max(m['layers'],key=lambda l:l['size'])['digest'])")
  echo "pulling $repo:$tag"
  curl -L -H "Authorization: Bearer $tok" "https://registry-1.docker.io/v2/$repo/blobs/$dg" -o "$out"
}

case ${1:-serve} in
  pull)
    mkdir -p "$MODELS"
    pull ai/qwen3 4b-instruct-2507-q4_K_M qwen3-4b-instruct-2507-q4_k_m.gguf
    pull ai/gemma4 12b-qat gemma4-12b-qat.gguf
    pull ai/embeddinggemma q8_0 embeddinggemma-300m-q8_0.gguf
    ;;
  serve)
    # serve [assistant] [judge] [embed]; default all three. --cache-ram 0 turns off
    # llama-server's host prompt cache (default 8 GB), which otherwise grows until OOM.
    # On a 16 GB machine
    # serve the assistant and embeddings first, then the judge on its own
    # (scripts/run_eval.sh does this), so the 12B judge never shares RAM.
    shift || true
    roles=${*:-assistant judge embed}
    for r in $roles; do case $r in
      assistant) $LLAMA -m "$MODELS/qwen3-4b-instruct-2507-q4_k_m.gguf" --alias qwen3-4b-instruct-2507-q4_k_m \
          --port 8081 -c 8192 -np 1 --cache-ram 0 -t "$THREADS" --jinja > /tmp/risklens_assistant.log 2>&1 & ;;
      judge) $LLAMA -m "$MODELS/gemma4-12b-qat.gguf" --alias gemma4-12b-qat \
          --port 8082 -c 6144 -np 1 --cache-ram 0 -t "$THREADS" --jinja --reasoning-budget 0 > /tmp/risklens_judge.log 2>&1 & ;;
      embed) $LLAMA -m "$MODELS/embeddinggemma-300m-q8_0.gguf" --alias embeddinggemma-300m \
          --port 8083 --embeddings -c 2048 -np 1 --cache-ram 0 -t "$THREADS" > /tmp/risklens_embed.log 2>&1 & ;;
    esac; done
    echo "serving: $roles (assistant :8081, judge :8082, embeddings :8083; logs in /tmp/risklens_*.log)"
    ;;
  stop)
    pkill -f "llama-server.*--port ${2:-808}" || true
    ;;
esac
