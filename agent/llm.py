"""로컬 LLM (Ollama) 연결.

LLM_BACKEND
- ollama : Ollama 서버에 연결 (기본값). 연결이 안 되면 규칙 기반으로 동작
- none   : LLM 없이 규칙 기반으로만 동작 (테스트용)
OLLAMA_MODEL (기본 qwen2.5:1.5b), OLLAMA_HOST (기본 http://localhost:11434)

이 프로젝트는 LLM을 세 군데에서 쓴다.
1. 요청 해석: 행동 도구 하나 고르기 (parser.py, Function Calling)
2. 원인 조사: 다음에 쓸 조사 도구 고르기 (graph.py llm_choose, Function Calling)
3. 문장 생성: 조사 근거 요약, 잡담 답변 (graph.py, 도구 없이)
모두 chat() 하나로 부르고, 실패하면 호출한 쪽이 규칙 기반으로 대신한다.

외부 라이브러리 없이 표준 라이브러리(urllib)로 Ollama REST API를 부른다.
"""
import json
import os
import urllib.request

DEFAULT_MODEL = "qwen2.5:1.5b"  # Colab CPU에서도 돌아가는 크기, 도구 호출 지원


class OllamaLLM:
    """Ollama /api/chat 을 부르는 얇은 클라이언트."""

    def __init__(self, model=None, host=None, timeout=180):
        self.model = model or os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout  # CPU에서 첫 호출은 오래 걸리므로 넉넉히

    def _post(self, path, body):
        """JSON 본문으로 POST하고 JSON 응답을 돌려준다."""
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def available(self):
        """서버가 켜져 있고 모델이 받아져 있는지. 'qwen2.5'처럼 태그 없이 적어도 찾는다."""
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=3) as r:
                names = [m["name"] for m in json.loads(r.read())["models"]]
        except Exception:
            return False
        return any(n == self.model or n.split(":")[0] == self.model for n in names)

    def chat(self, messages, tools=None, max_tokens=256):
        """대화 한 번. tools를 주면 모델이 도구 호출을 고를 수 있다.

        반환: {"content": 모델이 쓴 문장, "tool_calls": [{"name": 도구 이름, "arguments": dict}, ...]}
        temperature 0으로 같은 입력에 같은 결과가 나오게 한다 (시연 재현성).
        """
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": 0, "num_predict": max_tokens}}
        if tools:
            body["tools"] = tools
        msg = self._post("/api/chat", body)["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or {}
            # 모델·버전에 따라 인자가 JSON 문자열로 오기도 한다
            if isinstance(args, str):
                args = json.loads(args or "{}")
            calls.append({"name": c["function"]["name"], "arguments": args})
        return {"content": msg.get("content") or "", "tool_calls": calls}


def make_llm():
    """설정에 맞는 LLM을 만든다. 쓸 수 없으면 None (이후 전부 규칙 기반으로 동작)."""
    if os.environ.get("LLM_BACKEND", "ollama") == "none":
        return None
    llm = OllamaLLM()
    if not llm.available():
        print(f"[LLM] Ollama 서버나 모델({llm.model})을 찾지 못해 규칙 기반으로 동작합니다.")
        return None
    # 첫 호출은 모델을 메모리에 올리느라 오래 걸린다 (로컬에서 약 1분). 시작할 때 미리 한 번 불러 둔다
    import time
    t = time.time()
    try:
        llm.chat([{"role": "user", "content": "안녕"}], max_tokens=1)
    except Exception as e:
        print(f"[LLM] 미리 불러오기 실패: {e}")
    print(f"[LLM] Ollama {llm.model} 사용 (모델 준비 {time.time() - t:.1f}초)")
    return llm
