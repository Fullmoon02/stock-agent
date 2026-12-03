"""충동매매를 막는 모의 매매 비서의 에이전트 패키지.

data(더미 데이터·시계) → rag(공시 검색) / ledger(가상 장부) → tools(도구) → parser(요청 해석)
→ graph(LangGraph) → session(화면·테스트 진입점) 순서로 쌓여 있다. llm은 Ollama 연결.
"""
