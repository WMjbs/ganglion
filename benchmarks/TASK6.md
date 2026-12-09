# 작업 지시서 6: 기반 단계 마감 재측정 (전체 문제, 주장 없는 망, 세 변수 곱)

이 문서는 코딩 에이전트(또는 사람 기여자)가 혼자 읽고 수행할 수 있게 쓴 지시서다.
목적은 `docs/design.md` §6.2의 완료 기준 4, **독립 재측정에서 D(버그 의심) 0건**을 확인하는 것이다.

## 배경 (2026-12-09 변경, 5차 이후)
- **모든 "해 없음"을 Z3로 다시 확인한다.** OR-Tools 9.15의 CP-SAT가 해 있는 모델을 INFEASIBLE이라고 답하는 경우를 찾았다(§5.3).
  기호적 검증의 증명 줄 끝에 `every 'no input' confirmed by Z3 (개수, 초)`가 붙는다. `z3-solver`가 `.venv`에 설치되어 있어야 한다.
- **국소 증명기**(cutpoint.py): 큰 문제의 주장을 작은 창 모델에서 먼저 증명한다. 5차의 D 3건(textile, water, invoice)은 이것으로 해결됐다.
- **세 변수 곱** `a*b*c`를 쓸 수 있다(§2.5). 예: `benchmarks/problems/parcel_volume_tariff/parcel_volume_tariff_v4.gn`.
- **주장이 없는 망**: 망 JSON에 `claims`가 없거나 가중치가 바뀌어 무효이면, 검증기가 표본에서 주장을 추측해 증명한다(§5.4).
  증명 줄 앞에 `N claims guessed from samples;`가 붙는다.
- 검증 결과는 셋 중 하나다: `VERIFIED`, 반례, `UNKNOWN`(시간 초과나 경계를 못 구함). **오류(트레이스백)는 나오면 안 된다.**
- 명세는 `docs/spec.md` 하나에 모았다.

먼저 읽을 파일: `docs/spec.md`, `benchmarks/RESULTS.md`의 5차 섹션과 "5차 후속 조치", `docs/design.md` §5.3~5.4.

## 할 일
1. **전체 재측정**: `benchmarks/problems/*/*.gn` 중 프로그램이 있는 **모든 파일**에 대해 아래를 하나씩 차례로 실행하고 벽시계 시간을 잰다.
   첫 줄이 `// NEEDS:`이고 프로그램 전체가 주석인 옛 파일은 건너뛴다(목록에 "건너뜀"으로 적는다).
   ```bash
   .venv/Scripts/python -m ganglion compile <파일> --plain
   .venv/Scripts/python -m ganglion compile <파일>
   .venv/Scripts/python -m ganglion verify  <파일>
   ```
   뉴런 수와 층 수, `verify` 결과 줄을 적는다. 결과 줄에는 claims proved/dropped 개수와 Z3 확인 개수가 들어 있다.
2. **주장 없는 망**: 경우의 수가 10⁶을 넘는 파일마다 아래처럼 주장을 뗀 망을 검증한다.
   ```bash
   .venv/Scripts/python -m ganglion compile <파일> -o net.json
   # net.json에서 "claims" 키를 지운다 (JSON으로 읽어 지우고 다시 쓴다)
   .venv/Scripts/python -m ganglion verify <파일> --net net.json
   ```
   결과 줄의 `guessed` 개수, proved/dropped 개수, 시간을 적는다. 각 망은 쓴 뒤 지운다.
3. **세 변수 곱 새 문제 2개**: 세 변수 곱과 나눗셈이 함께 들어가고, 경우의 수가 10⁹ 이상인 현실 문제다.
   - 예: 가로×세로×높이 부피로 냉장 보관료를 매기고 반올림, 전력(W)×시간(h)×단가 / 1000, 인원×박수×1인 1박 요금의 할인.
   - 폴더 `benchmarks/problems/<이름>/`에 `problem.md`(한국어 3~8줄)와 `<이름>.gn`을 둔다.
   - 1번, 2번과 같은 방법으로 측정한다.
   - 문제마다 `run` 4~6스텝을 넣어 손계산과 맞춘다. 경계: 나누어떨어질 때, 1 모자랄 때, 포화, 0.
4. **시나리오 재확인**: 5차 섹션에 적힌 `run` 명령을 모두 다시 돌려 `network agrees`인지 확인한다.
   `parcel_volume_tariff_v4.gn`에는 5스텝을 새로 만든다.
5. **버그 의심(D)**: 아래는 모두 D로 분류하고 재현 명령을 적는다.
   - 검증 실패(반례)
   - `dropped`가 0이 아님
   - `run`의 불일치
   - 예외/트레이스백
   - 기본 시간(300초) 안의 `UNKNOWN`
   - 600초 넘게 끝나지 않는 명령

   소스 코드(`ganglion/`)는 **고치지 않는다**. 발견만 보고한다.
6. `benchmarks/RESULTS.md` **맨 아래에** `## 6차: 기반 단계 마감 (TASK6)` 섹션을 추가한다. 기존 내용은 고치지 않는다.

## RESULTS.md 6차 섹션 형식
```markdown
| 문제 | 경우의 수 | 기존(--plain) 뉴런 / 층 | 최적화 뉴런 / 층 | 검증 결과 | claims (proved / dropped) | Z3 확인 | 시간(compile --plain / compile / verify) | 주장 없는 망: 추측 / 결과 / 시간 | 시나리오 |
|---|---|---|---|---|---|---|---|---|---|
```
표 아래에 다음을 적는다.
- D 목록. 없으면 "**D 0건**".
- 가장 느린 검증 3개와 그 시간.
- 5차보다 뉴런이 늘어난 문제(있으면).
- 측정한 커밋 해시와 OR-Tools·Z3 버전.

새 문제의 시나리오 확인은 5차처럼 `<details>` 블록으로 남긴다.

## 주의
- 명령은 동시에 돌리지 않는다. CP-SAT가 코어를 모두 쓰기 때문에 시간이 부풀려진다.
- 측정 중에 `ganglion/`이 바뀌면(git status로 확인) 그 사실과 시점을 적는다.
- git commit/push는 하지 않는다. 파일만 남긴다.
