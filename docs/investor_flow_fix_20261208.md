# 투자자 수급(개인·외국인·기관) 복구 — 2026-12-08

## 증상
🧠 규칙 기반 진단 → 💰 수급 흐름: `50점 · 보통 / 수급 데이터 부족 — 관망`, 펼치면 `Toss API HTTP ?`.
재시도 버튼을 눌러도 같은 화면.

## 원인 (모두 재현)
| # | 결함 | 증거 |
|---|------|------|
| 1 | 토스 `wts-info-api`/`wts-cert-api` 가 `deviceId` 쿠키 없는 요청을 `400 {"error":{"code":"invalid-client-state"}}` 로 거절 | 같은 헤더로 쿠키 없음 → 400, `deviceId=WTS-<32hex>` 하나만 추가 → 200. `/api/v3/init`·SESSION·XSRF 쿠키만으로는 여전히 400 |
| 2 | 사유가 `HTTP ?` 로 표시 | `e.response.status_code if e.response else "?"` — `requests.Response` 는 4xx/5xx 에서 bool 값이 False |
| 3 | 네이버 폴백 3개 전멸 | `frgn.naver` → 표 없는 stock.naver.com 리다이렉트, `investor.naver` 404, `m.stock.naver.com/api/stock/{code}/investor` 404. 또 frgn.naver 표 2~4열은 종가·전일비·등락률이라 살아 있었어도 오값 |
| 4 | 재시도가 실패만 되풀이 | `@ttl_cache(120)` 가 `{"ok": False}` 도 저장, 메인 분석과 `/api/investor-flow` 가 같은 키 |
| 5 | 비동기 재조회 성공 후에도 점수 막대 그대로 | `loadInvestorFlowAsync` 가 아코디언 내용만 그리고 `renderDiagnosis` 를 다시 부르지 않음 |

1번은 수급만의 문제가 아니었다. 같은 세션을 쓰는 **토스 AI 요약(국내·미국), 미국 랭킹 productCode 맵**도 빈 값이었다
(수정 전 실측: AI 요약 `''`, 랭킹 0개 → 수정 후 "삼성전자 D램 가격 인상", AAPL 요약, 랭킹 100개).

## 변경
- `market_briefing/toss_client.py` — `TossSession`: 토스 호스트 요청에 deviceId 쿠키 보장, 오류 코드가 정확히
  `invalid-client-state` 일 때만 값을 바꿔 1회 재시도(상장폐지 종목의 `bad-request` 등은 재시도 안 함).
  `api/index.py` 의 `_toss_session` 이 이것으로 바뀌어 모든 토스 호출에 적용.
- `market_briefing/investor_flow.py` — 토스 trading-trend(주문 화면 '개인·외국인·기관' 패널과 같은 API) 1차,
  네이버 `m.stock.naver.com/api/stock/{code}/trend` 2차. 최신 일자 값(기존 키 그대로) + `history`(20일) +
  `cumulative`(5·20일) + `source`/`source_label`/`provisional`(장중 잠정)/`has_breakdown`. 실패 사유는 원천별 문자열.
- `api/index.py` — `fetch_investor_flow` 는 위 모듈을 부르는 얇은 래퍼, 실패 결과는 캐시하지 않음,
  `/api/toss-debug` 도 같은 세션 사용.
- 화면 — 개인·외국인·기관 순서(토스와 동일), 최근 10거래일 표 + 5·20일 누적, 원천 표시(네이버 대체 시 안내),
  장중 잠정 표시, 실패 사유 표시(HTML 이스케이프), 비동기 성공 시 진단 전체 재계산.

토스와 네이버는 집계 범위가 다르다. NXT 에서도 거래되는 삼성전자는 12/08 개인 순매수 토스 +1,567,249 / 네이버 +1,119,988
(거래량 1,800만 / 1,147만), NXT 미거래 KODEX 200·삼성전자우는 거의 같다. 그래서 원천을 항상 표시한다.

## 검증
- `tests/test_investor_flow.py` 18개(가짜 세션, 노드로 실제 화면 함수 실행) + 전체 1024개 통과.
- 실서버: `/api/investor-flow?ticker=005930.KS` 10거래일 값이 토스 화면과 일치, 5일 누적 손계산 일치.

## 후속 — 점수 척도 (측정 후 수정, 같은 날)
- 화면 `수급 흐름` 점수 `50 + clamp(net/4000, ±35)` 와 문구 임계 `max(5%, 50,000주)` 의 주식 수 척도 왜곡과
  서버 ±5 보정의 근거를 352종목·2년으로 쟀다 → `docs/investor_flow_score_audit_20261208.md`.
- 결과: 왜곡은 확인(KOSPI 대형 21.6% 포화, 소형주 '모두 중립' 78~83%), 수급 지표의 이후 1·5·20일 수익 연관은 없음.
- 변경: 점수는 거래량 대비 비율로, 종합 등급에선 제외(참고 표시), 문구 하한은 거래량의 15%, 서버 ±5 보정은 기본 꺼짐.
  되돌리기 `STOCKORACLE_FLOW_DIM_MODE=legacy`, `STOCKORACLE_FLOW_SCORE_ADJUST=1`.

## 손대지 않은 것
- 토스 stock-info 응답엔 업종 필드가 더 이상 없다 → 국내 업종은 기존 설계대로 기본 목록·네이버 값 사용.
