# 작업 지시서 2: 언어 확장 후 B/B' 문제 다시 풀기

이 문서는 코딩 에이전트(또는 사람 기여자)가 혼자 읽고 수행할 수 있게 쓴 지시서다.
1차 작업(`TASK.md`, 결과 `RESULTS.md`)에서 언어가 부족해 풀지 못한 문제(B)와 우회해서 푼 문제(B')를
**새로 추가된 문법으로 현실 그대로** 다시 쓰고 결과를 잰다.

## 배경
1차 벤치마크에서 많이 나온 부족 기능은 `arith`(6), `int-state`(4), `var-compare`(4), `int-output-expr`(2)였다.
이번에 네 가지를 모두 넣었다. 목적은 **새 기능이 실제 문제에서 맞게, 쓸 만한 크기로 동작하는지** 보는 것이다.
잘 되는 것을 보여주는 게 아니다. 깨지는 곳, 아직 표현 못 하는 곳, 너무 큰 망을 찾는 것이 성과다.

먼저 읽을 파일:
- `benchmarks/TASK.md`: 1차 지시서 (분류 기준 A/B/B'/C/D가 여기 있다)
- `benchmarks/RESULTS.md`: 1차 결과
- 대상 문제 폴더 6개 (아래)

## 새 문법 (이번에 추가된 것)
```gn
ganglion counter_demo
input  a     : int[-3..5]
input  b     : int[0..4]
input  go    : bool
state  n     : int[0..7] = 0            // int 상태: 이제 된다 (기본값 = 처음 값)
output o     : int[-2..9] = 1
rule go && 2*a + b >= n + 3 -> n = n + 1, o = a - b + 2   // 선형 조건, 식 대입
rule a > b                  -> n = n - 2, o = 2*a        // 변수끼리 비교
rule -a == b - 1            -> n = 0
else                        -> o = n                     // 상태를 출력으로 복사
```
- **선형식**: `정수 * 변수`, `변수 * 정수`, `+`, `-`, 정수 상수. 변수끼리 곱하기(`a*b`), 나누기, 괄호는 **안 된다**.
- 선형식에는 **int 변수만** 쓸 수 있다(bool/enum은 안 됨). 출력은 읽을 수 없다(입력과 상태만).
- **조건**: `선형식 비교연산자 선형식` (`<`, `<=`, `>`, `>=`, `==`, `!=`).
- **대입**: int 출력/상태에 선형식을 대입할 수 있다. 결과가 선언 범위를 벗어나면 **범위 끝으로 잘린다(포화)**.
  예: `n : int[0..7]`에서 `n = n + 1`은 7에서 멈추고, `n = n - 2`는 0 아래로 안 내려간다.
  포화가 문제의 뜻과 다르면(예: 넘치면 오류 상태로 가야 함) 규칙으로 직접 처리한다.
- 항상 참/거짓인 비교(`x - x >= 0`)나 절대 같을 수 없는 비교(`2*x == 3`)는 오류로 거부된다.
- 상태를 대입하지 않으면 값이 그대로 유지된다(int 상태도 같다).
- 지금은 최적화 컴파일러가 새 문법을 다루지 못해서, 새 문법을 쓰면 `verify`(최적화)도 기존 컴파일러 결과를 쓴다.
  그래서 두 열의 뉴런 수가 같게 나와도 정상이다.

## 대상 문제 (6개)
| 문제 | 1차 분류 | 1차에서 부족했던 기능 |
|---|---|---|
| `adaptive_retransmit` | B | int-state, arith, var-compare |
| `parcel_volume_tariff` | B | arith, var-compare, int-output-expr |
| `fleet_load_balance` | B | arith, var-compare |
| `live_balance_quota` | B | int-state, arith, var-compare, int-output-expr |
| `pin_attempt_lock` | B' | int-state, arith |
| `sample_staleness` | B' | int-state, arith |

## 할 일
1. 문제마다 `problem.md`와 기존 `.gn` 스케치(주석)를 읽고, **현실 그대로** 새 문법으로 쓴다.
   - 새 파일 이름: `benchmarks/problems/<이름>/<이름>_v2.gn`. 기존 파일은 **지우거나 고치지 않는다**.
   - 스케치에 있던 `let` 같은 미지원 문법은 식을 풀어서 직접 쓴다(예: `remaining_a`를 `capacity_a - loaded_a`로).
   - 범위는 problem.md의 현실 값을 그대로 쓴다. 범위를 줄여서 쉽게 만들지 않는다.
     너무 커서 안 되면 그 사실을 C로 기록하고, 범위를 줄인 버전(`<이름>_v2_small.gn`)을 **따로** 만들어 함께 잰다.
   - 그래도 표현이 안 되는 부분(변수끼리 곱, 나누기, 배열, 실수 등)은 `// NEEDS: ...` 주석으로 적고, 가능한 만큼만 표현한다.
2. 문제마다 아래를 실행하고 결과를 기록한다(각 명령의 시간을 잰다, **5분 넘으면 중단**하고 C로 기록).
   ```bash
   .venv/Scripts/python -m ganglion check   benchmarks/problems/<이름>/<이름>_v2.gn
   .venv/Scripts/python -m ganglion verify  benchmarks/problems/<이름>/<이름>_v2.gn --plain
   .venv/Scripts/python -m ganglion verify  benchmarks/problems/<이름>/<이름>_v2.gn
   .venv/Scripts/python -m ganglion plan    benchmarks/problems/<이름>/<이름>_v2.gn
   ```
   - 경우의 수가 크면 `verify`는 자동으로 기호적 검증(CP-SAT)을 쓴다. 출력의 `VERIFIED (symbolic)` / `VERIFIED` /
     `TESTED ONLY` / `FAILED`를 그대로 옮긴다.
   - `run` 명령으로 문제당 시나리오 4~6스텝을 돌린다. **포화(범위 끝에서 멈춤)가 일어나는 스텝을 적어도 하나** 넣는다.
     모든 스텝에서 `network agrees`가 나와야 한다. 규칙이 problem.md의 의도대로 동작하는지 손으로 확인한다.
   - B' 문제(`pin_attempt_lock`, `sample_staleness`)는 1차의 enum 우회 버전과 뉴런 수를 비교한다.
3. 1차에 A였던 문제 중 **변수끼리 비교나 산술식으로 더 자연스럽게 쓸 수 있는 것**이 있으면 이름만 적는다(다시 풀지는 않는다).
4. `benchmarks/RESULTS.md` **맨 아래에** `## 2차: 언어 확장 후 (TASK2)` 섹션을 추가해 결과를 정리한다. 기존 내용은 고치지 않는다.

## RESULTS.md 2차 섹션 형식
```markdown
| 문제 | 1차 분류 | 2차 분류 | 남은 부족 기능 | 경우의 수 | 기존 뉴런 | 최적화 뉴런 | 층 | 검증 | 컴파일 시간 | 시나리오 |
|---|---|---|---|---|---|---|---|---|---|---|
```
표 아래에 다음을 적는다.
- D(버그 의심)가 있으면 **맨 위에 따로 크게**: 재현 명령, 출력 전체, 무엇이 틀렸는지.
- 2차 분류별 개수.
- 아직 부족한 기능을 많이 나온 순서대로.
- 뉴런 수가 유난히 큰 문제와, 망의 어느 부분이 크다고 보이는지(`plan` 출력의 층 구성 참고).
- B' 문제: enum 우회 버전 대비 뉴런 수.
- 포화 의미가 문제의 뜻과 어긋났던 경우가 있으면 적는다.

## 하지 말 것
- `ganglion/`, `tests/`, `docs/`, `examples/` 안의 파일은 **수정하지 않는다**. 버그를 찾아도 고치지 말고 D로 기록만 한다.
- 기존 `benchmarks/problems/` 파일과 `RESULTS.md`의 기존 내용을 고치지 않는다(새 파일과 새 섹션만 추가).
- 새 패키지를 설치하거나 인터넷에서 자료를 가져오지 않는다. 파이썬은 `.venv/Scripts/python`만 쓴다.
- 커밋하거나 푸시하지 않는다. 작업 결과는 파일로만 남긴다(사람이 검토한 뒤 올린다).
- 결과를 좋게 보이려고 문제를 단순화하지 않는다. 현실 그대로 적고, 안 되면 안 된다고 적는다.
