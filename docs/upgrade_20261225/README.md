# StockOracle 고도화 (2026-12-25)

상태: 기본 화면은 **C 예측**(2026-12-25 사용자 선택). 프로젝트 전체의 최종 승인은 아직이다.

## 산출물 위치

| # | 산출물 | 위치 |
|---|---|---|
| 1~3 | 외부 저장소 분석, 비교표, 적용·보류·제외 | `external_analysis.md` |
| 4 | 수정 소스 | 아래 "변경 내용" |
| 5~7 | 테마 3종, 화면, 평가표, 개선 전후 | `design_evaluation.md` (테마 코드: `web/ui.js`, `web/ui.css`) |
| 8 | 예측 알고리즘 시험·검증 | `validation.md` |
| 9~12 | 시험 결과, 변경 이력, 배포 안내, 남은 과제 | 이 문서 |

## 변경 내용

### 새 기능
- 화면 테마 3종과 화면 선택. 처음 방문하면 C 예측이 열리고, 직접 고른 화면은 유지된다. C 에서는 차트의 VWAP·매물대·피봇·MACD 가 처음에 꺼져 있다(체크하면 켜진다).
- C 화면: 예측 핵심 수치 줄, 스크롤하면 남는 예측 요약, 홈 맨 위의 주간 예측, 진단 탭 2열.
- 관심 종목(국내·미국, 브라우저 저장, `/api/quotes`).
- 시장 국면 패널(`/api/market/timing`).
- 차트의 일목균형표 겹쳐 보기(기본 꺼짐).
- 스캔 화면의 거래량-가격 괴리 표.
- `TELEGRAM_SEND_SECRET` 을 설정하면 텔레그램 전송에 암호를 요구한다.

### 고친 결함
- `ttl_cache` 가 시세 함수가 아니라 숫자 파서를 감싸 캐시가 오염됐다.
- 가격 알림이 저장 형식(`005930.KS`)을 걸러 동작하지 않았다.
- 동시 요청이 같은 자료를 중복 수집했고 캐시가 끝없이 늘었다.
- CSP 의 `'unsafe-eval'`, 오류 응답의 내부 메시지 노출을 없앴고 차트 라이브러리에 SRI 를 넣었다.
- HF 토큰이 없어도 뉴스 제목을 외부 추론 API 로 보내려 했다.
- 거래량-가격 괴리 함수가 없어 테스트 파일이 실패했다.
- 모바일에서 종목 결과를 보는 중에도 하단 메뉴가 "홈"으로 표시됐다.
- 시장 위험 화면의 "새로고침"이 두 줄로 깨졌고, 기업정보의 가로 스크롤 표를 키보드로 넘길 수 없었다.
- 저장소에 올라간 `__pycache__` 123개를 추적에서 뺐다.

### 파일
| 구분 | 파일 |
|---|---|
| 새 파일 | `web/ui.js`, `web/ui.css`, `market_briefing/{market_timing,ichimoku,singleflight,watch_quotes,web_assets}.py`, `models/market_timing_evidence.json`, `scripts/{backtest_market_timing,backtest_ichimoku,compare_ewma_volatility}.py`, `docs/backtests/{ewma_volatility_comparison,ichimoku_disparity}_20261225.json`, `tests/test_upgrade_20261225.py`, `.gitignore`, `docs/upgrade_20261225/` |
| 수정 | `api/index.py`, `market_briefing/{chart_data,confidence_engine,scan_engine}.py`, `vercel.json`(`includeFiles` 에 `web/**`), `tests/{test_scan_engine_rendering,test_scan_pipeline_audit_20261112}.py`, `docs/volume_price_divergence_scan_20260930.md` |

기존 테스트 중 바꾼 것은 하나다. 스캔 표 머리글 순서 검사는 새 표가 생겨 주 스캔 표만 읽도록 범위를 좁혔다(기대값은 같다).

## 시험 결과

| 항목 | 개선 전 | 개선 후 |
|---|---|---|
| pytest | 1,545 통과 + 수집 실패 파일 1개 | 1,586 통과 |
| 구문 검사 | — | `py_compile -W error::SyntaxWarning`, `node --check` 통과 |
| Vercel 점검 스크립트 | — | `scripts/check_vercel_size.py` 통과(모델·포함 파일 확인) |
| 새 의존성 | — | 없음 |

성능·접근성 측정값은 `design_evaluation.md` 4절.

## Vercel 배포 안내

1. 이 브랜치를 Vercel 프로젝트가 배포하는 브랜치에 병합한다. 빌드 명령은 필요 없다. `vercel.json` 이 경로와 포함 파일을 정한다.
2. **cron 확인.** `vercel.json` 은 매시(`0 * * * *`) 실행한다(원본부터 있던 설정). Vercel 문서상 Hobby 요금제는 하루 1회만 허용하고 더 잦은 식은 배포가 실패한다. Hobby 라면 `0 0 * * *` 같은 하루 1회 식으로 바꾼다. → [Cron Jobs 요금제별 제한](https://vercel.com/docs/cron-jobs/usage-and-pricing)
3. 환경 변수(모두 선택, 없으면 해당 기능만 꺼진다):

| 변수 | 용도 |
|---|---|
| `CRON_SECRET` | cron 경로를 Vercel 만 호출하게 한다. 설정 권장 |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | 텔레그램 전송 |
| `TELEGRAM_SEND_SECRET` | 전송 버튼에 암호 요구(새로 추가). 공개 배포라면 설정 권장 |
| `DART_API_KEY` | 국내 공시 자료 |
| `HF_API_TOKEN` | 뉴스 감성 모델 |
| `STOCKORACLE_LEARNING_GITHUB_TOKEN` | 학습 상태 저장 |

4. 배포 뒤 확인: `/` 첫 화면, 화면 선택, `/api/market/timing`, `/api/quotes?symbols=005930.KS,AAPL`, 삼성전자·AAPL 분석, 스캔 실행.

### 되돌리기
- 화면만(개인): 화면 선택에서 "기존".
- 모든 방문자의 기본값: `api/index.py` 의 `l='horizon'` 을 `l='classic'` 으로 바꾼다.
- 배포 전체: Vercel 의 이전 배포로 Instant Rollback, 또는 커밋을 `git revert`.

## 남은 과제와 확인하지 못한 것

- 실제 Vercel 에 배포해 보지 않았다. 의존성을 포함한 함수 용량과 콜드 스타트는 측정하지 않았다.
- Chromium 에서만 확인했다. Firefox·Safari·실기기는 확인하지 않았다.
- 장중 동작(진행 중 막대, 실시간 시세)은 휴장일 작업이라 단위 테스트로만 확인했다.
- 일부 외부 원천(토스증권, KIND, 업종 원본 등)은 작업 환경의 네트워크 정책으로 막혀 확인하지 못했다.
- 방향 예측의 구분력이 약하다(AUC 0.53). 다음 작업은 새 자료(수급·실적 일정)를 시점 기준으로 모아 검증하는 것이 우선이다.
- 탭 안쪽 화면의 재구성, 결과 표시 시간 단축.
- 시장 국면 감사 때 지수 캐시가 없어 국면별 예측 성능은 확인하지 못했다.
