# UI/UX 고도화 보고서 (2026-12-25)

대상 브랜치: `claude/inspiring-gauss-s4xo1o` · 운영 배포는 하지 않았습니다.

디자인 시안 3종과 평가는 [design/DESIGN_EVALUATION.md](design/DESIGN_EVALUATION.md)에 있습니다.
점수는 작성자의 판단이며 사용자 조사 결과가 아닙니다.

## 0. 작업 전 구조와 기준선

```
브라우저 (api/index.py 안의 HTML·CSS·JS 단일 페이지, lightweight-charts 4.1.3 CDN)
   │  /api/*
Vercel Python 함수 api/index.py  ← vercel.json: 모든 경로 rewrite, 60초, 1024MB, 매시 /api/cron
   ├─ 수집: yfinance(Yahoo), 네이버 증권, 토스증권, 한국경제, 뉴스 RSS
   ├─ 분석: market_briefing/ (지표·패턴·박스·돌파·스캔·예측·시장 위험·세션 달력)
   ├─ 모델: models/ (LightGBM, 확률 보정, 근거 JSON)
   └─ 상태: /tmp 캐시, 선택적 외부 저장소(환경변수)
```

- 주요 경로: `/api/stock` `/api/price` `/api/chart` `/api/scan` `/api/session` `/api/market/*`
  `/api/kr/*` `/api/us/*` `/api/company` `/api/peer-outlook` `/api/trade-signal` `/api/cron`
- 화면: 홈(시장 현황·주간 예측·업종 흐름·뉴스), 종목 분석 6개 탭, 7단계 스캔, 장기·개장 급등 추천, 시장 위험 서랍.
- 기준선: `pytest` 1418 통과(수집 오류 파일 1개 제외), 첫 화면 HTML 675KB(gzip 178KB), 분석 응답 약 700KB.

작업 전 화면에서 고칠 점으로 본 것: 검색이 좌측 메뉴 안에 있음, 라이트 모드 없음, 가격 차트가 탭 아래쪽에 있음,
스캔 표 오른쪽 열이 화면 밖, 국내·미국 전환 없음, 클릭 전용 요소가 많음, 9px 대의 작은 글자.
유지하기로 한 것: 모든 탭·추천·스캔·알림·텔레그램 기능, API 응답 구조, 상승·하락 색 규칙, 좌측 메뉴.

## 1. 전후 비교

같은 API 응답을 기록해 두고 이전 코드와 새 코드에 똑같이 재생해 찍었습니다.
이 환경에서 막힌 출처(네이버·토스 등) 자리는 양쪽 모두 "미수신"으로 보입니다.

| 화면 | 이미지 |
|---|---|
| 데스크톱 홈 | [compare-desktop-home.jpg](design/screenshots/compare-desktop-home.jpg) |
| 데스크톱 차트 탭 | [compare-desktop-chart.jpg](design/screenshots/compare-desktop-chart.jpg) |
| 데스크톱 스캔 결과 | [compare-desktop-scan.jpg](design/screenshots/compare-desktop-scan.jpg) |
| 모바일 홈 | [compare-mobile-home.jpg](design/screenshots/compare-mobile-home.jpg) |
| 모바일 차트 탭 | [compare-mobile-chart.jpg](design/screenshots/compare-mobile-chart.jpg) |
| 라이트 테마 차트 | [light-desktop-chart.jpg](design/screenshots/light-desktop-chart.jpg) |
| 라이트 테마 예측 | [light-desktop-forecast.jpg](design/screenshots/light-desktop-forecast.jpg) |
| 태블릿 홈 | [tablet-home.jpg](design/screenshots/tablet-home.jpg) |

| 항목 | 이전 | 이후 |
|---|---|---|
| 테마 | 다크만 | 다크·라이트 (선택 저장) |
| 색상 | 파일 곳곳의 고정값 | `:root` 변수(디자인 토큰) |
| 검색 | 좌측 메뉴 안. 모바일은 메뉴를 열어야 함 | 모든 화면의 상단 바, `/` 단축키 |
| 국내·미국 전환 | 별도 전환 없음 | 상단 버튼 |
| 장 상태 | 화면별로 흩어짐 | 상단에 현재 상태와 다음 세션 시각(KST) |
| 모바일 이동 | 햄버거 메뉴 | 하단 탭바 추가 |
| 차트 탭 첫 화면 | 지표 카드·세션 차트·지지저항 표 뒤에 가격 차트 | 가격 차트 → RSI·MACD → 세션 차트 → 지지·저항 → 지표 시그널 → 피봇 |
| 스캔 표(1440px) | 예상 기간·도달 확률 열이 화면 밖 | 12열 모두 표시 |
| 키보드 | 클릭 전용 요소 다수 | Tab·Enter·화살표로 조작, 본문 바로가기, 포커스 표시 |

## 2. 변경·추가한 기능과 파일

### 추가
- 다크·라이트 테마. 차트와 레이더도 다시 그립니다(데이터 재요청 없음).
- 상단 바: 통합 검색, 국내/미국 전환, 장 상태, 테마 버튼.
- 미국 모드 홈: S&P 500·다우·나스닥·VIX와 미국 추천·스캔 바로가기. 국내 전용 영역은 숨깁니다.
- 좌측 메뉴의 "시장 위험 진단" 항목, 모바일 하단 탭바, 처음 사용 안내(닫으면 저장).
- 긴 탭(차트·예측·진단)의 구역 바로가기.
- 스캔 결과 표의 검색·열 정렬(세 번 누르면 원래 순서), 머리글·종목명 고정.
- 600px 이하에서는 차트의 선 이름표(이동평균, 지지·저항 반응 횟수, 돌파 가격선 이름)를 숨기고
  값과 색 범례만 보여 줍니다. 그 폭에서는 선 이름이 차트에 없으며, 지지·저항은 아래 표와 예측 탭에서 확인합니다.
- `/api/stock` 의 `evidence=0` 선택 인자(아래 4절).
- 상승·하락 확률 아래 "종목별 방향 구분력 낮음" 문구(보정 기울기가 0.2 미만일 때).

### 변경 파일
| 파일 | 내용 |
|---|---|
| `api/index.py` | 화면(HTML·CSS·JS), `evidence=0`, 시각에 시간대 표시 |
| `market_briefing/scan_engine.py`, `market_immune.py` | `generated_at` 에 시간대 표시 |
| `tests/test_ai_diagnosis_patterns.py`, `test_prediction_outlook.py`, `test_prediction_price_display.py`, `test_scan_engine_rendering.py` | 색상값·글자 크기를 고정 검사하던 줄을 변수·새 크기 기준으로 갱신 |
| `docs/design/*`, 이 문서, `README.md` | 문서 |

`requirements.txt`, `vercel.json` 은 바꾸지 않았고 새 의존성도 없습니다.

## 3. 기존 기능 보존 확인

- **자동 테스트**: 이전 코드 `1418 passed`, 새 코드 `1418 passed`(경고 8건, 하위 테스트 6건도 같음).
  두 번 모두 `tests/test_volume_price_divergence.py` 는 제외했습니다(6절).
- **색상 치환**: 치환 전후를 데스크톱·모바일에서 픽셀 비교했습니다. 차이는 재시도 카운트다운 글자와
  네이티브 체크박스 색뿐이었습니다(디자인 변경을 적용하기 전 단계).
- **브라우저 동작 검사**: Chromium 1440×900·390×844, 32개 항목 통과. 테마 전환·저장, 시장 전환,
  검색, 탭 이동, 스캔 정렬·검색, 키보드 조작, 모바일 메뉴·탭바, 가로 넘침, 스크립트 오류를 확인했습니다.
- **실데이터 확인**: `cdn.jsdelivr.net`·`finance.naver.com` 을 허용한 뒤, 녹화 재생 없이 실제 CDN 의 차트
  라이브러리(4.1.3)와 실제 시세로 홈·삼성전자·AAPL 을 열었습니다. 스크립트 오류와 실패한 브라우저 요청은
  없었습니다. 네이버 모바일·실시간 시세, 토스, 뉴스 등은 여전히 차단되어 해당 항목은 대체 출처나 "미수신"입니다.
- **문법**: Python 파싱, 인라인 스크립트 4개 `node --check`, CSS 중괄호 짝, 고정 마크업의 id 중복 없음.
- 제거한 화면 기능은 없습니다. 검색 입력과 분석 버튼은 좌측 메뉴에서 상단 바로 옮겼습니다.
- 2026-10-26 에 요청으로 삭제한 월간 가격 예측 요약은 되살리지 않았습니다.

## 4. 분석·예측 알고리즘

**계산식·가중치·임계값·모델은 바꾸지 않았습니다.** 바꿀 만한 새 근거를 만들지 못했습니다.

확인한 것:
- **미래 값 참조**: 005930.KS·000660.KS·AAPL·NVDA 2년 일봉에서, 끝을 1·5·21·60·120봉 잘라 계산한
  지표 42열이 전체로 계산한 값과 일치했습니다. 4종목 표본이며 지표 계산(`add_indicators`)만 대상입니다.
- 같은 4종목에서 중복 날짜·역순·OHLC 순서 위반은 없었습니다.
- 정확도 수치는 새로 만들지 않았습니다. 기존 감사
  ([prediction_layer_audit_20261008.md](prediction_layer_audit_20261008.md))에 따르면 변동성 범위의
  포함률은 명목값에 가깝고, 방향 확률은 AUC 약 0.51 로 무작위 수준입니다.

화면 표시만 바뀐 것: 위의 "방향 구분력 낮음" 문구, 도달 기간이 같은 날이면 "N거래일" 로 표기,
흐리게 표시하던 매수 구간의 투명도 0.4 → 0.72, 11px 미만 글자 확대.

## 5. 성능

| 항목 | 이전 | 이후 | 비고 |
|---|---|---|---|
| 화면에서 받는 분석 응답(AAPL, 압축 전) | 702KB | 502KB | `evidence=0` |
| 같은 응답(gzip) | 149KB | 127KB | 약 15% 감소 |
| 첫 화면 HTML(압축 전) | 675KB | 731KB | 라이트 테마·상단 바·스크립트 추가 |
| 첫 화면 HTML(gzip) | 178KB | 191KB | 약 8% 증가 |

- `technique_validation`(약 200KB, 종목과 무관)은 화면이 읽지 않아 화면 요청에서만 뺍니다.
  인자 없이 부르는 API 응답은 이전과 같습니다.
- 서버 처리 시간 개선은 주장하지 않습니다. 운영 환경의 응답 시간은 재지 않았습니다.

## 6. 발견한 문제와 처리

### 고친 것
| 문제 | 영향 | 처리 |
|---|---|---|
| 스캔·업종 비교 등의 생성 시각에 시간대가 없음 | UTC 서버에서는 브라우저가 9시간 어긋나게 표시 | 시간대를 붙여 보냄 |
| 스크리너·스캔·추천 카드가 종목명 등을 그대로 HTML 에 삽입 | 외부 자료에 태그가 섞이면 실행될 수 있음 | 이스케이프, `onclick` 의 코드는 허용 문자만 |
| 매수 구간 표의 마지막 열이 잘림 | "예상 기간"이 안 보임 | 열 너비 조정, 중간 폭에서는 2열 배치 |
| 닫힌 알림 시트·시장 서랍의 그림자와 포커스 | 화면 밖 버튼으로 Tab 이동 | 닫힌 동안 `visibility:hidden` |
| 분석을 시작한 뒤 검색 추천 목록이 다시 열림 | 결과를 가림 | 입력창에 있을 때만 표시 |

### 남은 것
1. `tests/test_volume_price_divergence.py` 는 `VPD_BASELINE_DAYS` 등 git 이력에 없는 이름을 불러와
   수집 단계에서 실패합니다. 작업 전부터 같습니다. 관련 기능이 누락된 것인지 확인이 필요합니다.
2. `/api/screener` 는 이 환경에서 120초 넘게 응답하지 않았습니다(토스 접속 차단). 메뉴에서 연결되지 않는
   화면입니다. 운영에서는 `maxDuration` 60초에 끊길 수 있으나 확인하지 못했습니다.
3. HTML 은 `no-store` 입니다(기존 테스트가 고정). `no-cache` + ETag 로 바꾸면 재방문 때 약 190KB 를
   아낄 수 있습니다.
4. CSP 에 `'unsafe-inline'`·`'unsafe-eval'` 이 남아 있습니다. 없애려면 인라인 스크립트를 분리해야 합니다.
5. 상단의 "상승 확률"이라는 이름은 감사 결과에 비해 강합니다. 이름을 바꿀지는 결정이 필요합니다.
6. `api/index.py` 한 파일이 3만 3천 줄입니다. 화면·분석·라우팅 분리는 구조 변경이라 승인 후 진행해야 합니다.
7. 시안에 있던 "차트 위 1개월 80% 예측 범위"는 적용하지 않았습니다. 2026-10-26 에 삭제한 월간 예측 요약과
   같은 값이라 다시 넣으려면 확인이 필요합니다. 그래서 "예측 기간·신뢰 수준" 요구는 시나리오별 예상 기간과
   터치 가능성 표시까지만 충족합니다.
8. `.gitignore` 가 없어 `__pycache__` 가 저장소에 들어 있고, 실행하면 `datasets/` 가 생깁니다.

## 7. 확인하지 못한 것

| 항목 | 사유 |
|---|---|
| Vercel 미리보기·운영 배포, 예약 작업 | 배포하지 않음 |
| 네이버 모바일·실시간 시세, 토스, 뉴스, KRX 공시가 들어온 화면 | `m.stock.naver.com`, `polling.finance.naver.com`, `wts-*.tossinvest.com`, `news.google.com`, `kind.krx.co.kr` 등이 차단 |
| Safari·Firefox, 실제 휴대전화·태블릿 | Chromium 에뮬레이션만 사용 |
| 화면 읽기 프로그램, 색 대비 전수 측정, Lighthouse | 실행하지 않음 |
| 텔레그램 전송, 알림, 개장 급등 화면의 장중 동작 | 외부 설정·장중 시간이 필요 |

## 8. Vercel 배포·운영 안내

- 설정 변경 없이 배포할 수 있도록 `vercel.json`·`requirements.txt` 를 그대로 두었습니다.
- 먼저 미리보기 배포에서 국내·미국 각 1종목 분석, 스캔, 라이트 테마를 확인하세요.
- Hobby 요금제는 매시 예약(`0 * * * *`)이 있으면 배포가 실패합니다.
  환경변수와 점검 목록은 [operations_20261223.md](operations_20261223.md)를 보세요.
- 화면이 읽는 저장값은 `so_theme`, `so_market`, `so_quickstart`(브라우저 `localStorage`)입니다.
- 되돌리기: 이 브랜치의 커밋을 되돌리면 됩니다. 데이터 형식 변경이 없어 별도 이전 작업은 없습니다.
