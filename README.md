# 모의 매매 비서 에이전트

충동매매를 막아 주는 개인투자자용 AI 에이전트입니다. 모든 주문은 모의 계좌에서만, 사용자 승인 뒤에만 실행됩니다.

## 사용 기술
- 도구 호출: 주문, 시세 조회, 비중·손익 계산
- RAG: OpenDART 공시, 매매 일지
- LangGraph: 위험 점검 분기, 주문 전 사람 승인(interrupt)

## 실행 방법
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # 키 입력
python app.py            # Gradio 실행
```

## 주의
- 실계좌 주문 기능은 없습니다. 투자 추천이 아닌 정보 제공용입니다.
- API 키는 `.env`에만 두고 커밋하지 않습니다.
