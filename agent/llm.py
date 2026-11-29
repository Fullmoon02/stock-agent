"""로컬 LLM (Ollama) 연결.

LLM_BACKEND
- ollama : Ollama 서버에 연결 (기본값). 연결이 안 되면 규칙 기반으로 동작
- none   : LLM 없이 규칙 기반으로만 동작 (테스트용)
OLLAMA_MODEL (기본 qwen2.5:1.5b), OLLAMA_HOST (기본 http://localhost:11434)
"""
import json
import os
import urllib.request

DEFAULT_MODEL = "qwen2.5:1.5b"  # Colab CPU에서도 돌아가는 크기, 도구 호출 지원


class OllamaLLM:
    def __init__(self, model=None, host=None, timeout=180):
        self.model = model or os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def _post(self, path, body):
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def available(self):
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=3) as r:
                names = [m["name"] for m in json.loads(r.read())["models"]]
        except Exception:
            return False
        return any(n == self.model or n.split(":")[0] == self.model for n in names)

    def chat(self, messages, tools=None, max_tokens=256):
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": 0, "num_predict": max_tokens}}
        if tools:
            body["tools"] = tools
        msg = self._post("/api/chat", body)["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            calls.append({"name": c["function"]["name"], "arguments": args})
        return {"content": msg.get("content") or "", "tool_calls": calls}


def make_llm():
    if os.environ.get("LLM_BACKEND", "ollama") == "none":
        return None
    llm = OllamaLLM()
    if not llm.available():
        print(f"[LLM] Ollama 서버나 모델({llm.model})을 찾지 못해 규칙 기반으로 동작합니다.")
        return None
    print(f"[LLM] Ollama {llm.model} 사용")
    return llm
