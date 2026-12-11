#!/usr/bin/env python
"""Publish the measured prediction audit as Korean Markdown and machine tables."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
from pathlib import Path

from audit_prediction_system import SPLITS, stats

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def number(value, digits=2):
    return '—' if value is None else f'{value:,.{digits}f}'


def table(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '| ' + ' | '.join(['---']*len(head)) + ' |',
                     *['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows]])


ANALYSIS = """이 작업의 목표는 지표를 늘려 매수 신호를 더 자주 만드는 것이 아니라, 같은 자료에서 같은 판단을 내리고 그 판단이 무엇을 의미하는지 검증할 수 있게 만드는 것이다. 입력 시점, 지표 계산, 구조 확인, 위험 게이트, 체결 모형, 사용자 화면을 서로 연결된 하나의 시스템으로 검토했다. ‘가격이 선을 넘었다’, ‘후속 봉도 선을 지켰다’, ‘이후 수익이 좋았다’는 서로 다른 명제다. 첫 두 명제가 참이어도 세 번째가 보장되지는 않는다. 이번 변경은 이 구분을 유지한다.

**PR: 문제 재정의.** 먼저 ‘더 정확한 매수·매도’라는 요청을 계산 정확성, 인과성, 판단 충돌, 거래 가능성, 수익성, 이해 가능성으로 분해했다. 선택 이유는 수익률만으로 모든 수정의 필요성을 판단하면 입력 오류나 손절선의 후퇴 같은 명백한 결함도 놓치기 때문이다. 적용 순서는 데이터와 계산의 계약을 먼저 고정하고, 이후 같은 체결 조건에서 전략을 비교하는 방식이다. 관찰된 통찰은 신호 조건의 충족과 검증된 투자 우위가 다르다는 점이다. 가정은 완료 일봉의 OHLCV를 관측할 수 있다는 것이며, 제약은 해당 공급자의 일부 과거 봉 자체에 가격 순서 오류가 있다는 점이다. 따라서 잘못된 봉을 임의로 고쳐 성과를 높이는 대안은 제외했다.

**MDA: 다차원 검토.** 시간 차원에서는 당일 진행 봉, 완료 일봉, 완료 주봉, 다음 시가를 구분했다. 계층 차원에서는 API의 공통 지표, 개별 전략, 통합 판단, 화면 표시를 추적했다. 인과 차원에서는 피벗이 실제로 알려지는 시점과 신호 발생 시점을 비교했고, 공간 차원에서는 국내·미국 시장의 날짜와 통화·호가를 분리했다. 선택 이유는 한 함수의 공식이 맞더라도 다른 계층에서 서로 다른 가격이나 시점을 쓰면 전체 판단이 틀릴 수 있기 때문이다. 통찰은 기존 통합 지도에 여러 방법의 손절이 섞이고 보유 단가 재분석 뒤에도 과거 지도가 남는 문제가 사용자 혼선을 키운다는 것이다. 시장별 분류는 지수 자료로 따로 수행하며, 시가총액별 안정성은 과거 시가총액 자료가 없어 검증하지 않는다. 중요도에 임의의 숫자를 부여해 정밀해 보이는 종합 점수로 만들지는 않았다.

**IA: 반증 중심 검토.** 지표가 여러 개 동의하면 더 잘 맞을 것이라는 가설을 기본 전제로 삼지 않았다. 같은 가격에서 파생된 평균선·MACD·ADX는 서로 연관될 수 있고, 거래량 관련 지표도 독립 표본이 아니다. 선택 이유는 확인 편향과 다중 탐색의 우연을 줄이기 위해서다. 구조를 필수 조건으로 고정하고 서로 다른 정보군의 필터를 추가하거나 제거한 뒤, 개발 구간에서 정한 후보를 뒤의 구간에 적용했다. 역방향 가설은 지지 회복 이후 매수와 돌파 실패 이후 역발상 매수로 분리했다. 통찰은 확인 지연이 거짓 신호 일부를 줄여도 이미 오른 가격에 들어가 손익비가 나빠질 수 있다는 것이다. 이번 최종 구간은 과거 프로젝트에서도 사용한 역사 구간이므로 완전히 새로운 미사용 표본이라고 부를 수 없다. 관찰된 성과를 다음 달의 성공 확률로 해석하는 대안도 제외했다.

**CS: 복잡성 대비 효과.** 마지막으로 수정 효과를 입력 방어, 계산 공통화, 상태 일관성, 표시 계약, 검증 도구로 나눴다. 선택 이유는 추가 지표보다 단일 가격 계약과 중복 계산 제거가 유지보수에 직접 도움이 되기 때문이다. 적용은 동일한 RSI 변환의 공통화, 동일 시점 수평선 계산의 재사용, 보유 계획의 시점 고정, 기본 화면과 상세 화면 분리 순서로 진행했다. 목표·손절 계산을 다른 전략과 강제로 평균 내는 방식은 구조적 의미를 잃으므로 사용하지 않았다. 다만 출력 계약을 계산하는 연산이 추가되었으며, 실제 측정에서 전체 계산이 더 빨라졌다고 주장할 수는 없다. 모든 변경을 ‘수익률 향상’으로 묶지 않고, 수정의 목적과 측정된 결과를 각각 공개한다.

종합하면 가격 자료의 무결성을 통과한 경우에만 조건부 분석을 제공하고, 매도 사유가 있으면 매수 카드도 보류로 맞추며, 확인된 사실과 조건부 목표를 구분해야 한다. 지표 수, 높은 점수, 많은 거래 횟수는 독립적인 개선 근거가 아니다. 점검한 공식·분기·호출 관계의 전수 색인은 별도 압축 JSON에 보존하지만, 외부 데이터 공급·모든 종목·모든 미래 상황의 정상 작동까지 증명한 것은 아니다."""


IDEAS = [
    ("가격·날짜 계약", "채택", "가격 배열과 날짜 배열의 길이를 먼저 확인하고 중복·역순·미래 날짜를 거부한다. 한 열의 결측만 지우면 서로 다른 날짜의 고가와 종가가 짝지어질 수 있으므로 행을 압축해 신호를 만들지 않는다. 이 원칙은 차트, 피벗, 돌파 확인 기간, 체결 지연을 함께 보호한다. 공급자 오류가 있는 종목을 통째로 제외한 이번 검증은 표본이 줄어드는 비용을 감수한 선택이다. 향후에는 대체 공급자와 일치하는 봉만 별도 근거와 함께 복구하고, 오류 이후 충분한 워밍업을 확보한 구간을 다시 검증하는 방법을 연구할 수 있다."),
    ("RSI 경계값의 공통화", "채택", "평균 상승폭을 상승폭과 하락폭의 합으로 나누면 상승만 있는 경우 100, 하락만 있는 경우 0을 자연스럽게 얻는다. 둘 다 0인 관측 구간은 중립 50으로 처리하고 관측되지 않은 워밍업은 결측으로 남긴다. API, 돌파 분석, 동적 RSI, ML 특징 생성이 같은 변환 함수를 쓰도록 했다. 기존 EWM 초기값을 유지해 정상 구간과 학습·추론의 호환성을 보호했다. 첫 14개 값의 단순평균을 시드로 쓰는 공급자와 완전히 같다는 주장은 제거하며, 시드까지 바꾸려면 별도의 모델 재학습과 시계열 검증이 필요하다."),
    ("보유 계획의 시점 고정", "채택", "보유자의 초기 손절과 목표는 매수 시점에 알 수 있었던 구조와 변동성을 사용해야 한다. 오늘의 변동성이 커졌다는 이유로 과거 계획을 다시 계산하면 손실 허용 폭이 뒤늦게 늘어날 수 있다. 매수일이 있는 경우 초기 계획을 고정하고 이후에는 추적 손절만 위로 올리도록 했다. 시작일이 없거나 필요한 과거 봉을 확보하지 못했다면 과거의 추적선을 복원했다고 말하지 않는다. 현재 기준 참고 계획이라는 한계를 표시한다. 실제 보유 수량과 이미 부분 매도한 수량이 없으므로 개인 계좌의 실제 잔량 관리까지 자동화한 것으로 해석해서는 안 된다."),
    ("추적 손절의 단방향 이동", "채택", "최고 종가에서 해당 시점 ATR의 배수를 뺀 후보를 매일 만들고, 활성화 이후의 누적 최댓값을 유지한다. 이전에 올린 손절선은 나중에 ATR이 커져도 내리지 않는다. 이렇게 해야 현재 시세 점검과 종가 후 계산, 다음 거래일의 손절 기준이 같은 경로를 따른다. 다만 오늘 종가로 계산한 새 추적선은 오늘 장중에 이미 존재했던 주문이 아니다. 백테스트에서는 다음 봉부터 적용한다. 갭 하락 시에는 지정한 손절가보다 낮은 시가에서 체결될 수 있으며, 일봉만으로 호가 잔량이나 체결 순서를 복원할 수 없다는 제약도 함께 남긴다."),
    ("추세군의 중복 반영 억제", "연구 전용", "EMA·MACD·ADX·주봉 추세가 모두 같은 가격 변화에서 나오면 네 표가 일치했다고 해서 네 개의 독립 근거가 생긴 것은 아니다. 조합 연구에서는 일·주봉 방향을 추세 정보군 하나로 묶고, RSI와 MACD도 모멘텀군의 내부 교차 확인으로 다뤘다. 기존 운영 점수를 임의로 재배분하지는 않았다. 개발 구간의 상관과 성과만으로 새 가중치를 선택하면 우연히 맞은 설정을 채택할 위험이 있기 때문이다. 정보군별 상한을 두거나 특정 군을 제거한 뒤 남는 효과를 비교하는 방식은 다음의 미사용 기간에서 다시 검증할 후보로 남겼다."),
    ("필수 조건과 보조 조건의 분리", "연구 전용", "가격 구조는 진입 사건을 정의하고, 거래량과 추세는 그 사건을 검증하며, 위험 관리는 진입 가능 여부를 제한하는 역할로 나눴다. 단순 합산이면 좋은 추세 점수가 손익비 부족이나 유동성 부족을 덮을 수 있다. 따라서 연구용 가중 조합에도 거래량과 위험 게이트를 먼저 적용한 뒤 점수를 사용했다. 운영 조건의 순서 변경은 실제 성과가 확인되기 전에는 자동 채택하지 않는다. 필터를 추가할수록 거래 수가 줄어 표본 오차가 커지므로 수익률뿐 아니라 거래 횟수와 거절 사유도 함께 확인해야 한다."),
    ("상승장과 횡보장의 선택적 활성화", "연구 전용", "강한 추세에서는 저항 돌파와 거래량 확인이 유용할 수 있고, 횡보에서는 이미 상승한 가격을 뒤늦게 추격하는 결과가 될 수 있다. 이를 검토하기 위해 지수의 과거 이동평균과 변동성으로 시장을 분류하고, 별도의 선택적 필터 조합을 비교했다. 이 분류는 해당 날짜까지의 정보만 사용한다. 시장 상태를 잘 분류했다고 바로 수익성이 높아지는 것은 아니므로 운영 가중치 변경으로 연결하지 않는다. 상승·하락·횡보와 고·저변동성의 교차 표본 중 거래가 적은 칸은 안정성을 판단하기 어렵다는 점을 명시한다."),
    ("거래량의 역할 재검증", "연구 전용", "돌파 거래량은 현재 봉을 포함한 평균으로 나누면 급증 정도가 축소되므로 직전 완료 봉들의 평균을 기준으로 비교한다. 원래의 돌파 엔진은 이 원칙을 이미 지키므로 유지했다. 연구에서는 상대 거래량 1.0·1.5·2.0배, 선의 접촉 2·3회, 고정·ATR 진입 밴드를 사전에 정한 12개 설정으로 비교했다. 거래량 기준이 높아지면 거짓 신호가 줄 수 있지만 늦은 진입과 거래 감소도 생긴다. 주식 분할 전후 거래량의 조정 방식과 시간대별 누적 거래량은 별도 문제이므로 일봉 실험을 장중 거래량 모델의 검증으로 확장하지 않는다."),
    ("지지 회복과 돌파 실패를 비대칭으로 평가", "연구 전용", "하방 이탈 뒤 지지 회복은 매수 후보가 될 수 있지만, 상방 돌파 실패의 반대 조건을 그대로 매수에 쓰면 하락 추세를 거슬러 들어갈 수 있다. 두 경우를 서로 다른 가설과 거래 목록으로 만들고 같은 비용·청산으로 비교했다. 주가가 떨어졌다는 이유만으로 저가 매수로 해석하지 않으며, 반등이 일어났다는 사후 사실을 과거 신호에 소급하지 않는다. 공매도는 차입 가능성과 비용 자료가 없어 이 실험에 포함하지 않았다. 역방향 조건이 논리적으로 그럴듯하다는 이유만으로 정상 운영 신호를 뒤집는 변경은 적용하지 않았다."),
    ("단일 가격 지도와 조건부 가격", "채택", "기본 지도에는 돌파 기준, 검토 구간, 목표, 지지, 경고, 손절을 공통 계획에서 가져와 표시한다. 보유 단가를 입력하면 보유 기준 계획을 사용하고, 아직 진입 전이라면 목표와 손절에 조건이 충족된 뒤라는 표시를 붙인다. 다른 방법의 가격은 상세 비교에 보존해 기존 기능을 유지했다. 서로 가까운 지지와 손절도 의미가 다르면 억지로 한 가격으로 평균 내지 않는다. 같은 현재가에 대한 등락률과 가격 범위 양 끝의 비율을 함께 보여 주어 가격의 거리와 행동 조건을 즉시 비교할 수 있게 했다."),
    ("통합 판단과 개별 카드의 충돌 해결", "채택", "개별 돌파 규칙이 충족되어도 상위 통합 판단이 대기 또는 위험이면 기본 매수 상태를 추가 확인 또는 보류로 표시한다. 동시에 매도 조건이 있으면 매수 카드의 적극·보수 진입 가능 표시도 해제한다. 기존의 개별 신호와 점수는 상세 분석에 남겨 어떤 조건이 충돌했는지 확인할 수 있게 했다. 이 처리는 경고 신호를 수익 예측으로 승격하는 변경이 아니라 사용자에게 동시에 매수와 매도를 권하는 듯한 표시를 막는 계약이다. 위험이 사라지는 조건도 가격과 완료 봉의 확인 순서로 설명하며 근거 없는 확률 숫자를 만들지 않는다."),
    ("성능 평가의 재현성과 보류 기준", "채택", "수정 전 소스와 입력 CSV의 해시, 비용 가정, 표본 제외 사유, 신호와 체결 시점, 성과 집계 기준을 함께 남긴다. 개발·검증·평가 구간을 시간순으로 분리하고 이전 두 해의 완료 거래로만 다음 해 후보를 고르는 워크포워드를 수행한다. 그러나 과거에 여러 번 본 평가 구간은 진정한 새 홀드아웃이 아니므로 통계적 우위를 선언하지 않는다. 평균 수익이나 MDD 한 항목이 좋아져도 낮은 노출 비중, 적은 표본, 다른 항목의 악화를 함께 확인한다. 신규 전략은 연구 결과를 보존한 상태로 보류하고, 앞으로 새로 관측될 기간에서 확인하기 전까지 운영 규칙에 추가하지 않는다."),
]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit-dir',type=Path,default=ROOT/'tmp/prediction_review_20261211')
    args=parser.parse_args();base=args.audit_dir
    before,after=(read(base/name/'summary.json') for name in ('before_verified','after_verified'))
    before_manifest,after_manifest=(read(base/name/'protocol_manifest.json') for name in ('before_verified','after_verified'))
    evidence=ROOT/'docs/backtests/prediction_review_20261211';evidence.mkdir(parents=True,exist_ok=True)
    for name,data in (('before',before),('after',after)):
        (evidence/f'{name}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,source in (('provider_manifest.json',base/'verified_cache/provider_manifest.json'),
                        ('excluded_before.json',base/'before_verified/protocol_manifest.json'),
                        ('excluded_after.json',base/'after_verified/protocol_manifest.json'),
                        ('runtime_smoke.json',base/'runtime_smoke.json'),('benchmark.json',base/'benchmark.json'),
                        ('coverage.json',base/'coverage.json')):
        shutil.copy2(source,evidence/name)
    columns=['version','strategy','market','split','trades','win_rate_pct','expectancy_pct','profit_factor',
             'average_win_pct','average_loss_pct','payoff_ratio','cumulative_pct','cagr_pct','mdd_pct','sharpe']
    with (evidence/'performance.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
        for version,data in (('before',before),('after',after)):
            for strategy,markets in data['performance'].items():
                for market,splits in markets.items():
                    for split,values in splits.items():
                        writer.writerow({'version':version,'strategy':strategy,'market':market,'split':split,
                                         **{k:values.get(k) for k in columns[4:]}})
    paired={x['symbol']:x['source_sha256'] for x in before['symbols']}=={x['symbol']:x['source_sha256'] for x in after['symbols']}
    assert paired,'Before/after data differ'
    inventory=read(ROOT/'docs/backtests/prediction_system_inventory_20261211.json.gz')
    coverage=read(base/'coverage.json')['totals']['percent_covered']
    final_passed=int(re.search(r'(\d+) passed', (base/'final_tests.log').read_text(encoding='utf-8-sig')).group(1))
    runtime=read(base/'runtime_smoke.json');bench=read(base/'benchmark.json')
    excluded=after_manifest['failures'];kr=[x['symbol'] for x in after['symbols'] if x['market']=='KRX']

    primary=[]
    for market in ('KRX','US'):
        for version,data in (('수정 전',before),('수정 후',after)):
            v=data['performance']['service_plan'][market]['evaluation']
            primary.append([market,version,v['trades'],number(v['win_rate_pct']),number(v['expectancy_pct'],3),
                            number(v['profit_factor'],3),number(v['cumulative_pct']),number(v['cagr_pct']),
                            number(v['mdd_pct']),number(v['sharpe'],3)])
    passive=[]
    for market in ('KRX','US'):
        v=after['performance']['buy_hold'][market]['evaluation']
        passive.append([market,number(v['cumulative_pct']),number(v['cagr_pct']),number(v['mdd_pct']),number(v['sharpe'],3)])
    common=[]
    for market in ('KRX','US'):
        for version,data in (('수정 전',before),('수정 후',after)):
            v=data['performance']['service'][market]['evaluation']
            common.append([market,version,v['trades'],number(v['expectancy_pct'],3),number(v['profit_factor'],3)])
    combos=[]
    for market in ('KRX','US'):
        for size in range(2,7):
            choices=[]
            for name,markets in after['performance'].items():
                if name.startswith('structure+') and len(name.split('+'))==size:
                    dev=markets[market]['development']
                    if dev.get('trades',0)>=30:
                        choices.append((dev.get('sharpe') if dev.get('sharpe') is not None else -999,name))
            name=max(choices)[1] if choices else None
            v=after['performance'][name][market]['evaluation'] if name else {}
            combos.append([market,size,name or '개발 거래 30건 미달',v.get('trades',0),number(v.get('expectancy_pct'),3),number(v.get('profit_factor'),3)])
    singles=[]
    inverse=[]
    for name,markets in after['performance'].items():
        if name.startswith('single_') or name.startswith('inverse_'):
            for market in ('KRX','US'):
                v=markets[market]['evaluation']
                (inverse if name.startswith('inverse_') else singles).append([name,market,v['trades'],number(v.get('expectancy_pct'),3),number(v.get('profit_factor'),3)])
    detection=[]
    for market in ('KRX','US'):
        for direction in ('up','down'):
            v=after['detection'][f'{market}:{direction}:evaluation']
            pct=lambda k:number(v[k]*100 if v[k] is not None else None)
            detection.append([market,direction,v['events'],pct('precision'),pct('recall'),pct('accuracy'),
                              pct('false_break_precision'),pct('false_break_recall'),number(v['mean_delay_bars'])])
    markets=[]
    for key,v in after['regimes'].items():
        if key.startswith('service_plan:'):
            markets.append([*key.split(':')[1:],v['trades'],number(v.get('expectancy_pct'),3),number(v.get('profit_factor'),3),
                            '표본 적음' if v['trades']<30 else '기술 통계'])
    sensitivity=[]
    for folder in sorted((base/'sensitivity').glob('*')):
        if not folder.is_dir():continue
        rows=[read(p) for p in folder.glob('*.json.gz')]
        for market in ('KRX','US'):
            chosen=[t for item in rows if item['market']==market for t in item['strategies'].get('service_plan',[])
                    if '2024-01-01'<=t['signal_date']<='2026-12-10']
            v=stats(chosen)
            sensitivity.append([folder.name,market,v['trades'],number(v.get('expectancy_pct'),3),number(v.get('profit_factor'),3)])
    (evidence/'sensitivity.json').write_text(json.dumps(sensitivity,ensure_ascii=False,indent=2),encoding='utf-8')
    walks=[[key,row['chosen_from_prior_two_years'] or '30건 미달',row['test']['trades'],
            number(row['test'].get('expectancy_pct'),3),number(row['test'].get('profit_factor'),3)] for key,row in after['walk_forward'].items()]
    ideas='\n\n'.join(f'{i}. **{title} — {status}.** {body}' for i,(title,status,body) in enumerate(IDEAS,1))
    assert len(ANALYSIS)>=1500 and len(ideas)>=3000
    changed=['api/index.py','market_briefing/breakout_signals.py','market_briefing/trade_signals.py',
             'market_briefing/trade_config.py','market_briefing/forecast_merge.py','market_briefing/indicator_math.py',
             'market_briefing/ml_features.py','market_briefing/dynamic_rsi.py','scripts/backtest_trade_signals.py',
             'scripts/audit_prediction_system.py','scripts/report_prediction_review.py','tests/test_prediction_review_20261211.py',
             'tests/test_trade_signals.py','tests/test_forecast_merge.py']
    report=f"""# StockOracle 예측·매매 분석 전면 점검 및 수정 결과

작성 기준: 2026-12-11, Asia/Seoul. 대상은 사용자의 **작업 중인 소스 전체**이며 Git HEAD로 되돌려 비교하지 않았다. 수정 전 206개 소스·설정 파일과 해시를 `tmp/prediction_review_20261211/baseline_source` 및 `baseline_manifest.json`에 보존했다. [사실] 표지는 실행·소스에서 확인한 내용, [데이터 불확실]은 자료나 검증이 부족한 내용이다. 별도의 통계적 사후 확률을 산출한 표지는 아니다.

## 1. 기존 스크립트 전체 분석 결과

**요약.** 계산·입력·판단·표시의 결함을 수정했고 기존 기능은 상세 화면까지 유지했다. 새 조합 전략은 운영에 채택하지 않았다. 실제 비교에서 전반적인 수익성 개선은 확인되지 않았다. 미국의 계획 기반 평가 구간 성과는 수정 후에도 음수이며 일부 항목은 수정 전보다 나쁘다.

**문제 재정의와 분석 프레임워크.**

{ANALYSIS}

**시스템 지도.** `yfinance/국내 보조 시세 → fetch_stock_data → add_indicators → analyze_score·개별 전략·가격 예측 → _attach_trade_signal → breakout_signals.scan → trade_signals.evaluate → forecast_merge.merge → 예측 화면`. 보유 단가 재분석은 `POST /api/trade-signal`을 사용한다. 차트 표시와 가격 지도는 동일 응답의 값을 읽으며 자동 주문은 없다.

[사실] API와 분석 모듈 {len(inventory)}개 파일, 중첩 함수를 포함한 {sum(len(x['functions']) for x in inventory):,}개 함수의 계산 대입문·조건·호출·import를 전수 색인했다. 목록은 [압축 함수·공식·분기 색인](backtests/prediction_system_inventory_20261211.json.gz)에 있다. 이 색인은 수학적 정확성을 자동 증명하는 자료가 아니다. 핵심 예측·매매 경로는 직접 수정·실행했고, 나머지 기능은 기존 테스트와 소스 의존성 검토로 호환성을 확인했다.

## 2. 발견된 오류 및 구조적 문제점

| 항목 | 발생 원인 | 수정·처리 | 확인 근거 |
| --- | --- | --- | --- |
| 상승만 있는 RSI가 결측 | 평균 하락 0을 NaN으로 바꾼 뒤 나눗셈 | `100×gain/(gain+loss)`, 정체 50, 워밍업 결측 유지 | 상승·하락·정체, API/ML/동적 RSI 교차 테스트 |
| 잘못된 날짜·길이의 묵시적 허용 | 최단 배열 길이로 절단, 날짜 검증 없음 | 길이·중복·역순·미래 날짜 검증, 판단 보류 | 재현 테스트 |
| 잘못된 봉을 지워 기간 압축 | 가격 결측 행을 버린 뒤 그대로 신호 산출 | 삭제가 발생한 입력은 신호 보류, 작은 외피 오차만 보정 | 결측·외피 오류 테스트 |
| 피벗이 다른 날짜의 가격을 혼합 | 고가·저가·종가의 결측을 열별로 제거 | 같은 인덱스의 유효한 H/L/C만 계산 | 이전 열 결측 재현 테스트 |
| 추적 손절이 다시 내려감 | 최신 ATR로 최고가 전체를 다시 계산 | 시점별 후보의 누적 최댓값 | 변동성 급증 재현 테스트 |
| 보유 목표·위험폭이 매일 변함 | 과거 진입에 현재 ATR 사용 | 매수일 자료로 초기 계획 고정 | 목표·손절 불변 테스트 |
| 매수일 없이 과거 고점 사용 | 최근 20봉을 임의의 보유 구간으로 사용 | 이력 없음 표시, 오늘 기준 참고 계획 | 보유일 누락·미래일 테스트 |
| 매수·매도 카드 동시 적극 표시 | 최종 신호와 매수 카드가 별도로 결정 | 매도 조건이면 신규 매수 카드도 보류 | 실데이터 충돌 {before['diagnostics'].get('buy_sell_collision',0)} → {after['diagnostics'].get('buy_sell_collision',0)}회 |
| 보유 계획 무효화 청산 불일치 | 백테스트에만 종가 무효화 조건 존재 | 서비스에도 보유 계획 취소 트리거 추가 | 관련 전체 회귀 테스트 |
| 설정 파일 오류로 분석 중단 가능 | 리스트 등 잘못된 구조에 `.items/.get` 호출 | 형식과 범위·상하한 관계 검증 후 경고·복귀 | 설정 오류 테스트 |
| 백테스트 평가액 불일치 | 만기 매도 슬리피지 전에 일별 수익 기록, 마지막 수익률에서 비용 단순 차감 | 청산 후 자본 평가, 일별 복리와 거래 순수익 일치 | 기존 시뮬레이터 회귀 테스트 |
| 첫날 손실의 MDD 누락 | 누적 최고값에 초기 현금 1이 없음 | 초기 자본을 포함한 최고값 | 첫날 -10% 재현 |
| 세 영역의 가격 혼합 | 서로 다른 방법의 목표·손절을 한 목록에 나열 | 공통 `guide` 기본 지도, 기존 값은 상세 비교 | Node 렌더링·브라우저 확인 |

공급자 자료에서 검출한 큰 OHLC 오류는 임의 보정하지 않았다. 국내 종목의 대규모 제외는 전략 수정으로 해결한 문제가 아니라 **검증 범위의 한계**다. 공급자 표본에도 같은 오류가 있다는 관찰만으로 모든 원인을 특정하지 않았다.

## 3. 기존 분석 기법별 장단점

| 기법·기능 | 실제 계산·역할 | 장점 | 한계·상호작용·이번 처리 |
| --- | --- | --- | --- |
| MA/EMA | 이동 평균, EMA20/50·MA5/20/60/120 등 | 추세 위치 요약 | 후행·횡보 손실, MACD·ADX와 가격 근거 중첩; 유지 |
| MACD·TRIX | EMA12−EMA26와 9 EMA, 3중 EMA 기울기 | 모멘텀 변화 | 독립 증거가 아니며 지연; 유지 |
| RSI·Stochastic·동적 RSI | 상승/하락 평활, 14봉 범위 위치, 과거 분포·확정 다이버전스 | 과열·회복 구분 | 추세장에서 과매수 지속 가능; RSI 경계값 수정 |
| ADX/DI·Aroon | 방향 이동 평활, 최근 극점의 경과 시간 | 방향과 강도 구분 | 시드·조회 창 차이 존재; 일괄 재시드·재가중은 제외 |
| 볼린저·ATR | 20봉 평균±2표준편차, TR의 1/14 EWM | 변동성·위험 폭 | 상단 접촉은 매도 확정이 아니며 압축은 방향을 말하지 않음 |
| OBV·상승 거래량 비중·VWAP20·RVOL | 누적 방향 거래량, 상승일 거래량, 20봉 거래량 가중 전형가, 직전 평균 대비 거래량 | 가격 외 참여 정보 | 일봉 VWAP20은 장중 세션 VWAP이 아님; 거래량 조정·시간대 영향 |
| PSAR | 추세 방향·가속계수·극값 | 추세 전환 추적 | 횡보 잦은 반전; 유지 |
| 캔들 패턴 | 몸통·꼬리·이전 봉 조합 | 사건 설명 | 고정 신뢰도 숫자를 실측 성공률로 보지 않음; 점수 가산 없이 유지 |
| 기하 패턴·수평선 | 확정 피벗·선형 구조·중복 제거·반응 가격 군집 | 지지·저항·무효화 설명 | 피벗 확정 지연, ATR 허용 폭 의존; 접두 불변 확인 |
| 클래식/Fibonacci/Camarilla 피벗 | P=(H+L+C)/3, 범위 배수·가격 반사 | 간단한 조건부 기준 | 구현은 세 종류뿐; Woody/DeMark는 구현됐다고 간주하지 않음. 기존 -2 기준봉은 유지 |
| 피보나치·스윙 목표 | 되돌림·확장과 최근 구조 가격 | 가격 후보 정리 | 임의 비율·조회 창 민감도; 독립 진입 신호 아님 |
| 박스·Darvas·박스 실행·박스 거래량 | 확정 상·하단, 단계·돌파·재시험, 거래량 게이트 | 가격 행동 연결 | 박스 창·확정 지연, 돌파 엔진과 역할 중복; 기존 기능 보존 |
| HybridTurtle·BIS/BQS/FWS/NCS·DualScore | 돌파 품질·추세·시장 상태·추격 제한의 복합 규칙 | 다수 조건의 일관된 압축 | 높은 점수가 검증 확률은 아님; 새 가중치 채택 없음 |
| VCP·모멘텀 지속·리더 반전·Arty SMMA/프랙탈 | 가격 수축·급등 지속·주도주 전환·장기 평균과 확인 프랙탈 | 다양한 진입 가설 | 파라미터·표본 선택·확정 지연; 정상 경로 유지, 모든 변형을 새로 전수 백테스트한 것은 아님 |
| 파동·Hurst | 확정 스윙의 N파·과거 신호 통계, 추세 지속 성향 | 구조 설명·참고 | 종목·기간에 민감, 미래 파동 확정 아님 |
| 가격 예측·도달 추정 | 로그수익률/ATR 변동성 혼합, σ√H, 약한 방향 기울기·브라운 최대값 도달 모형 | 기간·범위 설명 | 점프·비정규 꼬리·비정상성, 터치와 청산 수익은 다름 |
| 범위 변동성 연구 | Parkinson/Garman-Klass/Rogers-Satchell/Yang-Zhang | OHLC 정보 활용 | 갭·드리프트·정상성 가정 차이; 모든 추정기를 운영에 합산하지 않음 |
| ML·보정·주간 지수 예측 | LightGBM 등의 특징·클래스/보정, Ridge 잔차와 시점별 지수 자료 | 비선형/체제 정보 가능 | 당시 모델·학습 마감·점검 승인 필요; 이번에 재학습하지 않음 |
| 뉴스·수급·GARP·업종·매력도·거시 신뢰도 | 외부 시점 자료·펀더멘털·상대 비교 | 가격 밖의 맥락 | 과거 시점 자료가 없어 수익 백테스트 미실행, 현재 값을 과거에 재사용하지 않음 |
| 단기 진입·스캔·캐시·세션 | 별도 장중 자료·추천·기한·시장 달력 | 운영 편의·응답 안정성 | 본 일봉 연구를 장중 실증으로 오해하지 않음; 회귀 테스트로 호환 확인 |

핵심 돌파 공식은 `완료 종가 > 과거 저항 상단 + 0.10 ATR`, 이탈은 반대 방향의 지지 하단 비교다. 선은 사건 봉 이전의 확정 피벗만으로 만들고, 0.5 ATR 묶음·최소 2회 접촉을 사용한다. RVOL은 해당 봉 거래량을 직전 20봉 평균으로 나눈다. 확인·실패는 알게 된 후속 봉에 기록한다. 초기 돌파 손절은 선−0.6 ATR, 지지 손절은 지지−0.35 ATR, 목표는 구조 가격·측정 폭·위험 배수 순으로 산출하며 분할은 34/33/33%다.

## 4. 2~6개 복합 분석 탐색 및 검증

총 6개 정보군은 `structure`(확정 구조), `volume`, `trend`(일·완료 주봉), `momentum`(RSI/MACD 교차), `compression`(돌파 전 압축), `risk`(진입 위치·유동성·손익비)다. 2개 5건, 3개 10건, 4개 10건, 5개 5건, 6개 1건으로 **31개**를 실행했다. 구조가 없어 방향성 진입 사건을 정의하지 않는 26개 부분집합은 탐색 전에 제외했다. 이는 모든 개별 지표 조합을 수학적으로 완전 탐색한 것이 아니다.

조건 결합은 필수 구조+단계별 AND 게이트다. 별도로 필수 거래량·위험 게이트 뒤 정보군 가중치 20/20/15/15/30을 쓰는 조합, 추세 상태에 따라 필터를 선택하는 조합, 거래량 민감도를 평가했다. 완성 조합과 하나의 군을 뺀 5개 조합은 같은 프레임에서 제거 효과를 비교할 수 있다. 가격 파생군의 상관 표는 `after.json:family_correlations`에 있으며 독립성은 가정하지 않았다.

아래는 각 개수에서 **개발 구간 거래 30건 이상·개발 Sharpe 순으로만** 정한 대표 후보의 뒤쪽 평가다. 최종 성과를 보고 대표를 고르지 않았다. 거래가 적으면 우수 후보로 선언하지 않는다.

{table(['시장','기법 수','개발에서 선택한 조합','평가 거래','거래당 순수익 %','PF'],combos)}

**개선 아이디어와 채택 상태.** 아래 아이디어는 관찰된 결함과 검증 결과에 연결한 실행·연구 항목이며, 수익을 보장하는 기법 목록이 아니다.

{ideas}

**독립 진입 규칙 비교(동일 -2/+2 ATR·20봉 청산).**

{table(['단일 규칙','시장','평가 거래','거래당 순수익 %','PF'],singles)}

**실제 12개 파라미터 조합 민감도.** 평가 가능한 국내 10종목과 사전 고정 미국 14종목(AAPL/MSFT/TSLA/NVDA/AMD/XOM/JPM/JNJ/PFE/BAC/PLTR/COIN/GME/ZM), 총 24종목에서 288개 설정·종목 실행을 수행했다. 순수익과 PF의 변화를 기술한 표이며 최고 설정을 운영에 적용하지 않았다.

{table(['설정 RVOL/접촉/밴드','시장','평가 거래','거래당 순수익 %','PF'],sensitivity)}

**워크포워드.** 해마다 직전 2년의 종료가 확인된 거래가 30건 이상인 조합 가운데 평균 순수익으로 고르고 다음 해에만 적용했다. 개발·검증·평가 경계를 넘어 종료되는 거래와 미완결 거래는 성과에서 제외한다.

{table(['시장:평가 연도','이전 두 해로 선택','거래','거래당 순수익 %','PF'],walks)}

## 5. 역발상·역방향·반증 분석

‘매수 조건이 맞아도 손실’은 오류와 동일하지 않다. 다음 시가 갭, 저항 근처의 늦은 확인, 하락 체제, 저유동성, 일봉 내 손절·목표 순서 모호성, 가격 파생 지표의 중복 동의로 설명할 수 있다. 이번 자료에서 원인을 인과적으로 추정한 것은 아니며 조건별 성과 차이만 관찰했다. ‘매도 뒤 상승’도 위험 회피 규칙의 목적과 방향 예측의 목적이 달라 발생할 수 있다.

아래 역발상 두 전략을 독립된 **현물 매수**로 실행했다. 하락 조건을 공매도로 대칭 복제하지 않았으며 차입 자료가 없는 공매도 성과를 만들지 않았다.

{table(['역방향 가설','시장','평가 거래','거래당 순수익 %','PF'],inverse)}

실패 봉·꼬리 돌파·이탈 회복은 사건 시점에만 기록했다. 후속 확인이 있었다고 나중의 실패를 지우거나, 실패를 알게 된 날짜를 최초 돌파 날짜로 소급하지 않는다. [사실] 무작위 합성 경로의 접두 불변 테스트와 기존 리페인팅·데이터 무결성 테스트가 통과했다. [데이터 불확실] 모든 라이브 공급자 수정 이력이나 모든 과거 모델 버전의 리페인팅까지 확인한 것은 아니다.

## 6. 최종 채택 및 제외 기법

채택은 입력·수학·시점·체결 평가·상태 일관성의 결함 수정, 중복 수평선 계산 재사용, 공통 화면 계약이다. 기존 개별 전략과 점수·기능을 삭제하지 않았다. 새 조합·역방향 전략·동적 가중치 변경은 운영 채택하지 않았다. 이유는 다중 탐색, 적은 국내 표본, 재사용된 평가 기간, 불안정하거나 음수인 성과 때문에 일반적인 실전 우위가 확인되지 않았기 때문이다. 이는 모든 후보가 무가치함을 증명한 결론도 아니다.

## 7. 돌파·이탈 및 매매 알고리즘 개선

완료 봉 구조 확인과 현재 시세를 분리했다. 확인 전·확인 완료·실패·만료 상태를 유지하고, 거래량·진입 범위·손익비·유동성·실적 임박·하락 구조의 위험 조건을 확인한다. 매도 사유가 있으면 매수 표시도 보류로 맞춘다. 보유 계획은 매수일에 고정하고, 매수일을 알 수 없으면 과거 추적선을 복원하지 않는다. 손절·익절·무효화·지지 이탈의 역할은 별도 가격과 조건으로 설명한다.

같은 봉에서 목표와 손절이 함께 닿으면 손절을 먼저 적용한다. 신호는 완료 종가에서 발생하고 매매는 다음 시가부터 가능하다. 갭 하락 손절은 시가로 처리하며, 목표 지정가보다 높은 시가에서는 시가 매도를 허용한다. 일봉 순서를 보수적으로 처리한 모형일 뿐 실제 체결 보장은 아니다. 현재 시세가 35% 넘게 어긋나거나 자료가 10일 넘게 오래되면 보류한다. 기존 추정 점수를 성공 확률로 바꾸지 않는다.

## 8. 예측 탭 세 영역 개선

통합 지도는 현재가·저항·돌파 확인·진입 구간·1/2차 목표·지지·이탈 경고·계획 취소·유효 손절과 양 끝 등락률을 공통 `guide`에서 읽는다. 이미 돌파한 저항은 지지 전환 확인으로 설명한다. 매수 점검은 녹색/노란색/주황색/빨간색/흰색의 상태와 같은 뜻의 텍스트를 표시한다. 매도 점검은 보유 유지/주의/익절/매도/손절/자료 부족을 구분하고 추가 하락·재진입 확인 조건을 함께 보여 준다.

통합 판단이 대기·위험이면 개별 돌파 조건이 충족되어도 기본 매수 카드도 그 상태를 따른다. 기존 공격·보수 진입, 점수, 3단 분할 목표, 사건 기록, 다른 분석의 가격은 상세 영역에 남겼다. 보유 단가 POST 응답에서는 최신 보유 계획의 지도가 표시되며 이전 공통 지도가 덮어쓰지 못한다. [사실] 합성 UI 자료를 사용한 1440px/390px Chromium 확인에서 가로 넘침이 없었고 브라우저 오류도 없었다. 전체 웹앱의 모든 화면을 수동으로 클릭한 검증은 아니다.

## 9. 수정 전후 백테스트 비교

원래 348종목(KRX 80/US 268)을 모두 시도했고, 새로 Yahoo Finance/yfinance `auto_adjust=True`로 OHLCV와 지수 2개를 다시 받았다. 수집 기록은 [공급자·조회 범위·해시](backtests/prediction_review_20261211/provider_manifest.json)에 있다. 국내 70종목은 큰 OHLC 순서 오류로 제외되어 실제 비교는 **278종목(KRX 10/US 268)**이다. 사용 가능한 국내 종목은 {', '.join(kr)}이다. 전체 제외 목록은 [실행·제외 기록](backtests/prediction_review_20261211/excluded_after.json)에 있다. 양쪽의 입력 해시 일치는 `{paired}`다. 백테스트는 전 기간 무결성 정책으로 제외한 것이며, 서비스는 입력된 최근 1년의 봉을 검증하므로 제외 종목이 현재에도 모두 분석 불가능하다는 뜻은 아니다.

기간은 2015년 이후 일봉, 250봉 워밍업, 개발 2016~2020/검증 2021~2023/평가 2024~2026-12-10이다. 2026-12-11 봉은 미완료 가능성을 피하려고 제외했다. 일봉의 신호와 완료 주봉의 추세를 사용하며 장중 전략의 수익 백테스트는 수행하지 않았다. 비용은 고정 실험 가정으로 왕복 KRX 0.20%, US 0.10%, 각 체결 슬리피지 0.10%다. 현재 법정 세율이나 특정 증권사 실제 수수료라는 주장은 아니다.

**실제 목표·분할·손절·추적 계획, 최대 60봉.** 수익률·CAGR·MDD는 종목별 동일 초기 자본의 독립 슬리브를 평균한 현금 포함 포트폴리오다. 종목마다 동시에 한 포지션만 허용하고 현금 이자는 0으로 가정했다. 샤프는 일별 수익률의 평균/표준편차×√252이며 무위험 수익은 0이다. CAGR은 평가 구간 달력 연수를 사용하고 MDD에는 초기 현금 1을 포함한다. 승률·기대수익·PF는 종료 거래 기준이므로 포트폴리오 누적 수익과 같은 지표가 아니다.

{table(['시장','버전','거래','승률 %','거래당 순수익 %','PF','누적 %','CAGR %','MDD %','Sharpe'],primary)}

미국에서는 수익성 우위를 확인하지 못했고 수정 후 일부 지표가 악화됐다. 국내 결과는 10종목·작은 거래 수에 한정되므로 일반화할 수 없다. 수학·안전 계약의 결함 수정은 이 결과와 별도로 필요하지만 수익 개선이라고 부르지 않는다. 포트폴리오는 대부분 현금으로 남으므로 작은 MDD가 높은 예측력을 뜻하지 않는다.

**같은 청산으로 진입 신호만 비교.**

{table(['시장','버전','거래','거래당 순수익 %','PF'],common)}

**동일 종목의 매수 후 보유 비교.** 거래 노출 기간이 다르므로 기대수익이나 MDD 하나로 우열을 판정하지 않는다. 수정주가의 수동 보유 대용치이며 실제 세금·배당·분할 주식 수의 계좌 장부를 복원한 결과는 아니다.

{table(['시장','누적 %','CAGR %','MDD %','Sharpe'],passive)}

**돌파·이탈 판정 정의.** 모든 과거 선 돌파 사건을 모집단으로 두고 10봉 안에 사건 종가 대비 유리한 2 ATR을 불리한 1 ATR보다 먼저 닿으면 성공, 그 외는 실패로 정의했다. 양쪽을 같은 봉에서 닿으면 실패 우선이다. 평가 기간이 부족하거나 구간 경계를 넘으면 제외한다. 이 성공 정의는 최대 60봉 매매 승리와 다르다. 후속 확인을 양성 탐지로, 실패/회복 사건을 거짓 돌파 탐지로 평가했다. 매수 신호 정밀도·재현율은 원인 구조 사건별로 별도 저장하며 공통 파일에서 확인할 수 있다. 매도 신호는 하방 확인의 탐지 성능을 평가한 것이며 모든 가능한 보유 청산의 재현율은 정의하지 않았다.

{table(['시장','방향','사건','정밀도 %','재현율 %','분류 정확도 %','거짓 신호 정밀도 %','거짓 신호 재현율 %','확인 지연 봉'],detection)}

전체 48개 연구·기준 전략의 세 구간 성과, 평균 이익/손실·손익비·거래당 기대수익은 [성과 CSV](backtests/prediction_review_20261211/performance.csv) 및 [수정 후 JSON](backtests/prediction_review_20261211/after.json)에 있다. 불충분한 표본과 다중 비교를 고려한 통계적 유의성을 주장하지 않았으며, 결과로 운영 파라미터를 재최적화하지 않았다.

## 10. 시장 상황별 성능과 위험

시장 상태는 SPY/KOSPI 지수의 해당 날짜까지의 200일선 위치(±2%)와 20봉 기울기로 분류했다. 고·저변동성은 지수 20봉 실현 변동성을 직전 252봉의 상·하 사분위와 비교했다. 종목의 일봉 추세를 전체 시장 상태라고 부르지 않는다. 아래는 수정 후 계획 거래의 평가 구간이며 30건 미만의 칸은 안정성을 판단하기 어렵다.

{table(['시장','지수 추세','지수 변동성','거래','거래당 순수익 %','PF','해석'],markets)}

생존 편향, 현재 유니버스 선택 편향, OHLC 오류로 인한 제외 편향, 공급자 사후 수정, 현재 수정주가로 과거 호가 단위를 적용하는 오차가 남아 있다. 과거 시가총액 구간별 성과, 뉴스/수급/재무의 당시 가용성, 호가 잔량·거래정지·체결 대기·부분 미체결은 검증하지 못했다. 비용 2배 결과는 `service_plan_cost2`에 보존했다. 거래량 급증/급감과 급등락은 후보 필터·반증 사례로 점검했지만 모든 조합의 별도 미시구조 스트레스 성과를 산출한 것은 아니다.

## 11. 변경 함수·알고리즘·코드

{chr(10).join('- `'+path+'`' for path in changed)}

핵심 함수는 `rsi_from_averages`, `prepare_bars`, `indicators`, `calc_pivot_points`, `build_plan`, `parse_position`, `sell_analysis`, `evaluate`, `build_guide`, `apply_overrides`, `load_config`, `merge`, 화면 `_fxMapHtml/_fxEntryHtml/_fxExitHtml`, 기존 `simulate/portfolio_stats`다. 데이터·모델 스키마를 삭제하지 않았고 새 의존성은 추가하지 않았다. RSI의 잘못된 경계값 수정은 학습과 추론 양쪽에 반영했으나 기존 모델을 새로 학습하거나 검증 승인하지 않았다.

## 12. 최종 검증, PDCA, 결론, 남은 한계

[사실] 수정 전 테스트 1,186개, 최종 테스트 {final_passed:,}개와 subtest 6개가 통과했다. 핵심 5개 모듈에 대한 집중 테스트 문장 커버리지는 {coverage:.2f}%다. 전체 프로젝트의 커버리지 수치는 아니다. Python 컴파일과 인라인 JavaScript 문법 검사를 별도 수행한다. `ruff/pyright`는 설치되어 있지 않아 실행하지 않았으며 통과했다고 표시하지 않는다. 최초 커버리지 실행은 모듈 이름 범위 설정에서 NumPy 계측 오류로 실패했으며, 디렉터리 범위 계측으로 바꾼 뒤 집중 테스트가 통과했다. 그 계측 오류의 근본 원인은 별도로 분리 검증하지 않았다. 일반 전체 테스트에서는 이 오류가 발생하지 않았다.

실제 `dev_server.py` 홈 응답은 HTTP {runtime['home']['status']}, 실제 AAPL 분석 API는 HTTP {runtime['live_stock'].get('http_status','실패')}, 거래 분석 상태 `{runtime['live_stock'].get('trade_status')}`, 완료 일봉 `{runtime['live_stock'].get('completed_bar')}`였다. API 소요 {runtime['live_stock'].get('seconds',0):.2f}초는 외부 조회를 포함한 한 번의 관찰이며 응답 시간 보장이 아니다. 네트워크 없는 AAPL 252봉 계산 9회 중앙값은 수정 전 {bench['before']['median_ms']:.2f}ms, 수정 후 {bench['after']['median_ms']:.2f}ms였다. **전체 계산 속도 개선은 확인되지 않았고 추가 표시 계약의 연산 비용이 있다.** 서버리스 운영 환경의 지연·메모리 상한을 직접 검증한 것은 아니다.

| PDCA | 수행 내용 |
| --- | --- |
| 계획 | 수정 전 소스 보존, 인과·자료·체결·성공 정의 고정 |
| 실행 | 결함 재현과 수정, 348종목 시도·278종목 비교, 31조합·역방향·12설정 연구 |
| 점검 | 같은 입력 해시, 비용·다음 시가·보수적 동봉 처리, 전체 테스트·커버리지·브라우저·라이브 API |
| 조치 | 검증되지 않은 새 전략 보류, 계산·시점·상태·표시 결함 수정 유지, 제외 자료와 성과 악화 공개 |

| 검토 관점 | 결론 |
| --- | --- |
| 분야 전문가 | 지표 경계값·시점·위험 계산을 바로잡고 기존 정상 기능을 유지 |
| 회의론자 | 많은 지표의 동의나 높은 점수는 실제 성공 확률이 아님 |
| 대안 검토 | 역방향 회복 가설을 독립 연구로 유지 |
| 반대 검토 | 추가 확인의 지연과 낮은 거래 수는 별도 비용 |
| 위험·맹점 | 국내 대규모 제외·생존 편향·현재 수정주가·과거 시점 자료 부족 |
| 사실 확인 | 실측 소스·해시·거래·실행 로그와 미실행 범위를 분리 |
| 최종 판단 | 수익성 개선을 주장하지 않고 신규 전략의 운영 채택을 보류 |

추가 탐색은 독립 공급자의 국내 OHLC 재검증, 현재 이후의 새 홀드아웃, 노출을 맞춘 기준 전략 비교, 호가/거래정지/슬리피지 자료, 당시 재무·뉴스·수급·모델 버전 확보가 우선이다. 과거 성과는 미래 성과를 보장하지 않는다. 배포·실제 주문은 수행하지 않았다.

## 13. 실행 가능한 전체 수정본

기존 다중 파일 구조를 유지한 **전체 실행 소스 ZIP**은 `tmp/prediction_review_20261211/deliverables/StockOracle_prediction_review_20261211.zip`이다. API 전체 스크립트, 모든 런타임 모듈, 모델 파일, 요구 패키지, 개발 서버, 테스트, 연구 도구, 보고서가 포함된다. 일부 함수 예시만 제공한 것이 아니다. 실제 비밀 `.env`, 쿠키, Git 내부 파일은 포함하지 않는다. 원본 데이터·기준 소스·측정 결과는 별도 `StockOracle_prediction_evidence_20261211.zip`으로 제공한다.

```powershell
python -m pip install -r requirements.txt
python dev_server.py
```

```powershell
python -m pip install pytest coverage
python -m pytest tests -q
python scripts/audit_prediction_system.py --cache <입력CSV폴더> --output <결과폴더> --extras
python scripts/audit_prediction_system.py --cache <입력CSV폴더> --output <결과폴더> --summarize
```

원래 Git 작업 트리의 사용자 변경은 유지했고 커밋·강제 초기화·배포를 하지 않았다. 수정 전 상태와의 패치는 실행본 ZIP의 `prediction_review_changes.patch`에 포함한다. 되돌릴 때는 다른 사용자 변경을 덮어쓰는 Git 초기화 대신 보존된 기준 파일과 패치를 확인해야 한다.

## 인용자료 및 최신성 한계 — APA

StockCharts. (n.d.). *Relative strength index (RSI).* ChartSchool. Retrieved December 11, 2026, from https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/relative-strength-index-rsi

Backtrader. (n.d.). *Orders: Creation/Execution.* Retrieved December 11, 2026, from https://www.backtrader.com/docu/order-creation-execution/order-creation-execution/

scikit-learn developers. (n.d.). *TimeSeriesSplit.* Retrieved December 11, 2026, from https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2015). *The probability of backtest overfitting.* https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253

Yahoo Finance. (2026). *Adjusted daily OHLCV for the attempted universe and market indices* [Data set, retrieved via yfinance {runtime['packages']['yfinance']}]. Retrieval dates, query boundaries and SHA-256 values are recorded in `provider_manifest.json`. 공급자·라이브러리·세율·거래소 규정은 변경될 수 있다. 본 결과는 보존한 조회 응답과 2026-12-10까지의 평가 범위에 한정된다.

StockOracle project. (2026). *Working-tree source and executed prediction audit* [Computer software and experiment records]. Baseline manifests, final source, regression logs and metric JSON/CSV accompany this report.

## 부록: 전수 색인 모듈

{table(['소스 파일','줄 수','함수 수'],[[x['path'],x['lines'],len(x['functions'])] for x in inventory])}
"""
    target=ROOT/'docs/prediction_system_review_20261211.md'
    target.write_text(report,encoding='utf-8')
    print(target, 'characters',len(report),'analysis',len(ANALYSIS),'ideas',len(ideas))


if __name__=='__main__':
    main()
