# Ganglion

> *ganglion(신경절)* — 뇌를 거치지 않고 **신호 → 반사 동작**을 처리하는 작은 신경세포 뭉치.

> **English summary** — *(the rest of this README and the docs are in Korean)*
>
> **Focus (2026-12-11)**: Ganglion is a small language and toolset for **proved control logic** — rule modules,
> wiring with safety asserts, and properties over time (response guarantees with the exact worst wait).
> Networks are one output format (chosen for input-independent timing or swappable weight tables), next to plain C.
> Why: a side-by-side study against if/else C + CBMC ([benchmarks/s3](benchmarks/s3/README.md)) showed the proofs,
> not the network form, are what sets it apart. The description below is the original network-centred one.
>
> **Technical report (2026-12-12)**: [docs/report/report.md](docs/report/report.md) — the language, what is proved,
> certificates and the independent checker, and the comparison with CBMC, NuSMV and Kind 2; every claim re-runs with
> `python docs/report/reproduce.py`.
>
> Ganglion turns rule logic ("if the score is ≥ 90 then A, …", "when the timer fires, switch the light") into a
> small **integer-weight ReLU network that behaves exactly like the rules**: no training, no approximation.
> An AI writes the rules (`.gn` language) and may hand-design weights; a compiler produces weights automatically;
> a verifier **proves** the network equals the rules on every input (exhaustively, or symbolically with CP-SAT for
> spaces of 10^8+ cases, every "no such input" answer re-checked by Z3), and counterexamples go back to the AI.
>
> - **Exact by construction and by proof**: integer weights, exact arithmetic, one step checked for every
>   (input, state) pair, so any number of steps is correct by induction.
> - **Small networks**: an optimizing compiler applies rewrite rules that were first discovered by an AI (Claude)
>   hand-designing networks, then generalized (inhibitor neurons, folding bool guards with large weights,
>   moving thresholds like `soc < 95 − 15·[done]`, telescoping rule regions, "one-hot member = 1 − the others").
>   Across 900 random rule programs it never produced a wrong network and used about 1/5 of the neurons of the plain compiler.
> - **Lower bounds**: kink counting and output rank give proven minimum sizes; exhaustive search proves some sizes impossible.
> - **Arithmetic** (new): linear conditions (`2*a + b >= n + 3`, `a > b`), assigned expressions (`count = count + 1`,
>   saturating at the declared range) and int states (counters, timers). Compiled exactly with a one-neuron
>   `bit · v` product; proved symbolically even for ranges up to 10^6. The optimizing compiler handles it too
>   (linear literals, `cube · clamp(v)` product neurons): e.g. a parking counter 33 → 12 neurons, a PIN lock 28 → 10.
>   Wide products and divisions are built bit by bit; the compiler attaches lemmas (bits, partial products, quotient)
>   that the verifier proves one at a time before using them (cut points), so a 1.8×10^13-case problem with a
>   3×10^8-range product feeding a rounding division is proved in ~8 s instead of timing out.
>   With proofs no longer tied to interval-friendly shapes, the circuits use one layer per bit, and the optimizing
>   compiler lifts products/divisions into a front network: that problem went from 989 to 188 neurons (still proved).
> - **Two solvers**: OR-Tools 9.15's CP-SAT was caught calling satisfiable models INFEASIBLE when big coefficients
>   meet big domains (smallest case: 3 variables, 2 constraints; fixed in 10.0.0rc1). Since a proof here *is* an
>   INFEASIBLE answer, every one of them is asked again of Z3 (exact integers, no shared code) - see docs/design.md 5.3.
> - **Networks without lemmas** (hand-made, shrunk): the verifier runs the network on samples, guesses the lemmas
>   (bits, partial products, quotients as one unit or a difference of two) and proves them before use, as above.
>   All 13 benchmark problems over 10^6 cases prove with their lemmas stripped (≤ 100 s) - docs/design.md 5.4.
>
> | example | plain compiler | optimizing compiler | Claude's hand design |
> |---|---|---|---|
> | grade | 13 | 8 | 8 |
> | traffic_light | 30 | 5 | 8 (proven minimum found by search: 4) |
> | thermostat | 37 | 4 | 4 |
> | enemy_ai | 36 | 6 | 6 |
> | irrigation | 37 | 11 | 12 |
> | irrigation_fine (~4×10^8 cases, symbolic proof) | 39 | 12 | 13 |
> | ev_charger (~1.5×10^6 cases) | 45 | 15 | 15 |
>
> The working loop is: *give a new problem → an AI beats the compiler by hand → turn the trick into a general
> rewrite rule → the compiler catches up.* New problems, smaller hand designs and new rules are all welcome.
> Quick start: `pip install "ganglion[symbolic] @ git+https://github.com/WMjbs/ganglion"`, then
> `ganglion build examples/quickstart/fan.gn` (rules -> proved C + a certificate; `--author codex` lets an AI write
> the weights) and `ganglion recheck build/fan/fan.cert.json` - see "5분 따라 하기" below.

**문제를 주면 AI가 신경망의 크기를 정하고 가중치를 만들어, 그 신경망이 원래 로직대로 동작하게 하는 프로젝트.**
학습(gradient descent) 없이 가중치를 만들고, 결과가 원래 로직과 **정확히 같은지 검증**까지 한다.

```
문제 설명 ──[AI]──▶ 규칙(.gn) ──[컴파일러]──▶ 신경망 가중치 ──[검증기]──▶ ✅ / ❌ 반례
                         ▲                                              │
                         └──────────── 반례를 AI에게 돌려줌 ◀──────────────┘
```

대상: 조건문이 이어지는 로직, "신호가 오면 어떤 동작" 같은 상태 기계/제어 로직처럼 **정답이 분명한 문제**.

## 5분 따라 하기

**1. 설치** (Python 3.10+, C 예제에는 gcc)
```bash
pip install "ganglion[symbolic] @ git+https://github.com/WMjbs/ganglion"
```
- `[symbolic]`은 OR-Tools와 Z3다. 경우의 수가 10⁶을 넘는 규칙을 증명할 때 필요하다.
- 작은 규칙만 쓴다면 `[symbolic]`을 빼도 된다(numpy만 필요). 이때 큰 규칙을 빌드하면 무엇을 설치하라고 알려 준다.

**2. 규칙 쓰기**: [examples/quickstart/fan.gn](examples/quickstart/fan.gn)
```gn
ganglion fan

input  temp   : int[0..100]
input  reset  : bool
state  locked : bool = false
output speed  : {off, low, high} = off
output alarm  : bool = false

rule reset               -> locked = false
rule locked || temp > 90 -> locked = true, speed = high, alarm = true
rule temp >= 60          -> speed = high
rule temp >= 40          -> speed = low
```
- 규칙은 위에서부터 보고, **처음 참인 규칙 하나만** 발동한다.
- 그 규칙이 정하지 않은 출력은 기본값이 되고, 상태는 그대로 유지된다.

**3. 빌드**: 가중치 → 증명 → C
```bash
ganglion build fan.gn -o build/fan
#   exhaustive: VERIFIED: matches the rules on all 404 cases
#   PROVED: fan - certificate build/fan/fan.cert.json
```
- `build/fan/fan.h`에 벡터 배치가 적혀 있다.
  - 입력 `x[3]` = temp, reset, locked
  - 출력 `y[5]` = speed=off, speed=low, speed=high, alarm, locked'
- 상태(locked)는 입력 끝에 넣고, 출력 끝에서 다음 값을 받는다.

**4. C에서 쓰기**: [examples/quickstart/main.c](examples/quickstart/main.c)
```bash
gcc -std=c99 -I build/fan main.c build/fan/fan.c -o demo && ./demo
# temp  95 reset 0 -> speed high alarm 1 locked 1  (rules agree)
# temp  50 reset 0 -> speed high alarm 1 locked 1  (rules agree)   <- 잠김 유지
# temp  50 reset 1 -> speed off alarm 0 locked 0  (rules agree)    <- 리셋 규칙만 발동, speed는 기본값
```
- `fan_net`은 증명된 망, `fan_rules`는 같은 규칙의 if/else다.

**5. AI에게 가중치 맡기기, 다시 확인하기**
```bash
ganglion build fan.gn --author codex -o build/fan_ai   # Codex CLI (claude-code, api, cmd:명령 도 가능)
ganglion recheck build/fan_ai/fan.cert.json             # 해시, 증명, 출력 재생성까지 처음부터
```
- AI가 쓴 가중치는 증명될 때까지 반례를 받아 고친다. 증명되지 않으면 아무것도 나오지 않는다.

## 실제 응용: 리튬이온 배터리 관리기 ([examples/bms](examples/bms/))

- **구성**: 신경망 모듈 13개(뉴런 91개)다. 충전 전략 하나는 AI(Codex)가 가중치를 쓰는 열린 모듈이다.
- **안전 조건 9개를 증명했다**: 4.20 V 이상에서 충전 금지, 영하 충전 금지, 고장 시 차단 등. 충전 전략의 가중치가 **무엇이든** 성립한다.
- **시뮬레이션**: 5시간 하루 시나리오(단락, 저전압, 영하 차고, 햇볕 과열)에서 규칙과 망의 불일치 0, 안전 위반 0이다.
  - C 실행 파일 하나에 충전 전략 8개(무작위 가중치 포함)를 가중치 표로 바꿔 끼워도 위반은 0이다.
- **Cortex-M0+**: 한 틱에 855 사이클이고, 입력과 무관하게 같다(133 MHz에서 6.4 µs).

## 교차 검사: 3층 엘리베이터 ([examples/elevator](examples/elevator/))

- **작성**: Codex가 자연어 문제만 보고 규칙 모듈 7개와 assert 13개를 썼다.
- **검사**: Claude가 답을 보기 전에 숨긴 assert 12개와 폐루프 시뮬레이션을 써 두었다.
- **결과**: assert 25개를 모두 증명했고, 시뮬레이션 44,000틱에서 문제가 0이었다. 첫 답 그대로다.
- **돌연변이 3개는 모두 잡혔다.**
- **시간에 걸친 성질도 증명한다** (`ganglion loop`, .gnv):
  - 세상 모형(승강로, 문)을 규칙 모듈로 써서 제어기와 닫힌 고리로 묶고, 도달 가능한 모든 상태를 훑는다.
  - "문은 3틱 이상 열린다"를 증명했고, "호출은 처리된다"는 최악 대기를 정확히 계산한다.
  - 시뮬레이션이 44,000틱 동안 놓친 **굶주림**을 찾았다. 서 있는 층의 버튼을 4틱마다 누르면 다른 층 호출이 영원히 기다린다.
- **반례만 돌려주자 Codex가 고쳤다** (2차): 굶주림이 사라졌고, 호출 처리를 추가 조건 없이 증명했다(최악 대기 22틱). 숨긴 검사도 모두 다시 통과했다.
- **상태가 많으면 `ganglion loop --symbolic`**: 상태를 나열하지 않고 IC3/PDR(Z3 Spacer)로 모든 시간에 대해 증명한다.
  k개 클라이언트 중재기에서 명시적 탐색은 k=10이 한계지만, 기호적 검사기는 k=16(도달 상태 약 50만)까지 정확한 최악 대기와 함께 증명했다
  ([benchmarks/s3](benchmarks/s3/README.md) §3). `respond`에는 `within`이 필요하다.

## 눈으로 보기: `view` (어떤 규칙·시스템이든 인터랙티브 페이지로)
```bash
python -m ganglion view examples/thermostat.gn                                          # → thermostat_view.html
python -m ganglion view examples/bms/bms.gns --world examples/bms/pack_world.js -o bms.html # 세계 모델로 폐회로
```
- 페이지는 HTML 한 장이고 외부 파일이 필요 없다. 브라우저가 **증명된 가중치 그대로** 정수(BigInt)로 계산한다.
  - 같은 틱을 규칙(인터프리터)으로도 계산해서 "규칙 = 망"을 매 틱 표시한다.
  - 엔진이 Python과 틱 단위로 같은지는 node로 검사한다([tests/test_view.py](tests/test_view.py)).
- 선언에서 자동으로 만드는 것:
  - 입력 위젯: int는 슬라이더, bool은 토글과 "한 틱만" 버튼, 열거형은 버튼.
  - 배선도: 모듈마다 입력·상태·출력을 실시간으로 표시.
  - 시간 그래프.
  - assert 표시등: 증명 범위 배지와 위반 횟수.
  - 열린 모듈의 가중치 파일 교체: 교체하면 "이 가중치에 대해 증명"된 assert는 증명이 없어졌다고 표시한다.
- 세계 모델(`--world`, JS 한 파일)은 선택 사항이다. `controls`, `init`, `sense`, `step`, `panel`을 정의하면 폐회로가 된다. 예: [pack_world.js](examples/bms/pack_world.js).
- 주소 끝에 `#ticks=200`을 붙이면 200틱을 돈 상태로 열린다.

## 한 번에: `build` (규칙 → 증명된 C + 증명 기록)
```bash
python -m ganglion build examples/thermostat.gn                  # 컴파일러가 가중치 → 증명 → build/thermostat/
python -m ganglion build examples/thermostat.gn --author codex    # AI(Codex)가 가중치, 반례 고리로 증명될 때까지
python -m ganglion build examples/reflex/reflex.gns --table      # 시스템: 모듈 증명 + assert 증명 + 가중치 표
python -m ganglion recheck build/thermostat/thermostat.cert.json # 누구나 다시 확인
```
- **증명된 것만 나온다.** 모듈 하나, assert 하나라도 증명되지 않으면 출력도 기록도 없다.
- 나오는 것:
  - `NAME.c` / `NAME.h`: 망 함수와, 참고용 if/else 규칙 함수. 헤더에 입출력 벡터의 칸마다 뜻이 적혀 있다.
  - 가중치 JSON.
  - `--table`이면 가중치 표(.gnt)와 고정 실행기 `gn_exec.c/h`.
  - `NAME.cert.json`(증명 기록).
- 증명 기록에 남는 것:
  - 무엇을 어떻게 증명했는지: 전수 몇 경우, 기호적 증명, clamp, assert의 범위("뇌의 어떤 가중치에도").
  - 가중치를 누가 썼는지: compiler / given / ai:codex, 라운드 수.
  - 모든 소스·가중치·출력 파일의 SHA-256.
- `recheck`가 하는 일:
  - 해시를 대조한다.
  - 증명을 처음부터 다시 한다.
  - 출력을 가중치에서 다시 만들어 바이트 단위로 비교한다.
  - 그래서 배포된 C가 "증명된 망 옆에 있는 파일"이 아니라 **바로 그 망**임을 확인한다. 공백 하나만 바뀌어도 거부한다.

## 사용법 (v0.1)
```bash
python -m ganglion check   examples/thermostat.gn            # 문법·타입 검사
python -m ganglion compile examples/thermostat.gn -o net.json # 규칙 → 정수 가중치 신경망 (최적화 규칙 적용, --plain이면 기본 방식)
python -m ganglion compile examples/ev_charger.gn --search 120 # + 전역 큐브 선택 (CP-SAT, 입력 셀 위에서 정확)
python -m ganglion verify  examples/thermostat.gn            # 모든 경우에서 규칙과 같은지 검증
python -m ganglion verify  examples/thermostat.gn --net net.json  # 외부(AI 등)가 만든 망 검증
python -m ganglion verify  examples/irrigation_fine.gn --symbolic # 전수 확인 없이 CP-SAT로 증명 (약 4억 가지 경우)
python -m ganglion run     examples/traffic_light.gn "tick=true" "pedestrian=true"  # 스텝 실행
python -m ganglion plan    examples/enemy_ai.gn                # 탐색 전: 권장 층 수, 증명된 뉴런 하한
python -m ganglion prove   examples/traffic_light.gn --neurons 4 --max-weight 2   # 작은 문제: n개로 되나? 전수 확인
python -m ganglion shrink  examples/traffic_light.gn --net examples/ai_nets/traffic_light.json -o min.json  # 크기 줄이기 (--budget 초: 탐색 전체 시간, 기본 600)
python -m unittest discover -s tests                         # 테스트
```

`shrink`와 기호적 검증은 OR-Tools가 필요하고, 기호적 검증은 Z3도 필요하다(CP-SAT의 모든 "해 없음"을 Z3로 다시 확인한다, [docs/design.md](docs/design.md) 5.3). 경우의 수가 `--limit`(기본 10⁶)를 넘으면 `verify`는 자동으로 기호적 검증을 쓴다. 프로젝트 안의 가상환경 `.venv`에 설치되어 있다:
`.venv/Scripts/python -m ganglion shrink ...` (Windows). 새로 만들 때: `python -m venv .venv && .venv/Scripts/python -m pip install numpy ortools z3-solver`

| 예제 | 단계 | 망 크기 (입력 → 은닉 → 출력) | 검증 |
|---|---|---|---|
| [grade.gn](examples/grade.gn) | 상태 없는 조건문 체인 | 2 → 9 → 4 → 5 (ReLU 13개) | 202/202 ✅ |
| [traffic_light.gn](examples/traffic_light.gn) | 신호 → 동작 + 상태 | 6 → 7 → 7 → 8 → 8 → 4 (ReLU 30개) | 24/24 ✅ |
| [thermostat.gn](examples/thermostat.gn) | 정수 비교 + 상태 + 히스테리시스 | 5 → 10 → 11 → 8 → 8 → 6 (ReLU 37개) | 306/306 ✅ |

가중치는 모두 **정수**다. 부동소수점 오차가 없어서 검증이 정확하다.

### 산술 (선형 조건, 식 대입, 정수 상태)
```gn
state  count    : int[0..20] = 0
rule car_in && !car_out && count < capacity -> count = count + 1, gate = open, free = capacity - count - 1
```
[examples/parking.gn](examples/parking.gn) 참고. 대입한 식이 선언 범위를 벗어나면 범위 끝으로 잘린다(포화).
변수끼리 곱(`w*h`, `3*k*h`, `l*w*h`)과 상수 내림 나눗셈(`(a + 99) / 100`)도 쓸 수 있다. 최적화 컴파일러는 이것들을 앞단 망으로 떼어 내 처리한다.
자세한 규칙은 [docs/design.md §2.5](docs/design.md). 최적화 컴파일러도 산술을 다룬다(§3.6의 12, 주차장 33 → 12 뉴런).

## AI가 크기와 가중치를 직접 정한 결과 (백엔드 B)
API 없이, 대화 중인 Claude가 AI 역할을 맡아 [examples/ai_nets/](examples/ai_nets/)의 가중치를 직접 설계했다.
각 JSON의 `idea` 필드에 설계 아이디어가 적혀 있다.

| 예제 | 컴파일러 (A) | Claude 설계 (B) | 검증 |
|---|---|---|---|
| grade | 은닉층 2개, ReLU 13개 | 은닉층 1개, **ReLU 8개** | 202/202 ✅ |
| traffic_light | 은닉층 4개, ReLU 30개 | 은닉층 1개, **ReLU 8개** | 24/24 ✅ |
| thermostat | 은닉층 4개, ReLU 37개 | 은닉층 1개, **ReLU 4개** | 306/306 ✅ |

- grade 망은 처음에 **검증 실패**했다(출력층 부호 실수, 202개 중 20개 틀림). Claude가 반례를 보고 고친 뒤 통과했다.
  즉 "AI가 만들고 → 검증기가 반례를 주고 → AI가 고치는" 루프가 실제로 돌았다.
- [examples/ai_nets/enemy_ai.json](examples/ai_nets/enemy_ai.json): 적 AI. 컴파일러 36개 → Claude 설계 2층 9개 → "억제 뉴런" 요령으로 **2층 6개**(3 + 3). 두 번 모두 한 번에 검증 통과.
- [examples/ai_nets/irrigation.json](examples/ai_nets/irrigation.json): 정원 물주기. 컴파일러 37개 → Claude 설계 2층 17개(9 + 8) → 손 축소로 **2층 12개**(6 + 6). 두 번 모두 한 번에 검증 통과(9,696가지 경우).
  줄인 요령: ① 비를 큰 가중치(+100)로 다른 뉴런에 접어 넣어 비 중계 뉴런 제거, ② `ReLU(m − 14 − 100·물주는중)` 하나로 "습도 15 미만 또는 물주는 중"을 검사해 낮 예외 두 개를 하나로, ③ "약하게" = (T − Td) − (P − Pd)처럼 다른 출력용 뉴런을 뺄셈으로 재사용.

## 최적화 컴파일러 (AI의 요령 → 컴파일 규칙)
Claude가 손 설계에서 찾은 요령(억제 뉴런, bool을 큰 가중치로 접기, 이동 임계값 `m < 50 + 10·물주는중`, OR 접기, 뺄셈 재사용, `off = 1 − high − low`)을
일반 규칙으로 만들어 컴파일러에 넣었다. 이제 **컴파일러가 처음부터 AI 손 설계와 같은 크기의 망을 낸다.**

| 예제 | 기존 컴파일러 | 최적화 컴파일러 | Claude 손 설계 |
|---|---|---|---|
| grade | 13 | **8** | 8 |
| traffic_light | 30 | **5** | 8 |
| thermostat | 37 | **4** | 4 |
| enemy_ai | 36 | **6** | 6 |
| irrigation | 37 | **11** | 12 |
| irrigation_fine | 39 | **12** | 13 |
| ev_charger (약 148만 가지) | 45 | **15** | 15 |

무작위 규칙 프로그램 900개에서 틀린 망 0개, 뉴런 수 약 1/5.
**ev_charger**(전기차 충전기: 이력 `soc ≥ 95 − 15·[완충]`, 자정을 넘는 심야 구간, 요금 대기 중 상태 유지)는 규칙을 만든 뒤 처음 본 문제였고,
처음엔 AI 손 설계(15개)가 컴파일러(29~30개)를 이겼다. AI의 요령 두 가지("긴급 구간 떼기", "자정을 넘는 구간 = 낮 구간과의 뺄셈")를
"규칙별 큐브/망원 꼴"과 "one-hot 나머지 꼴"로 일반화해 넣자 컴파일러도 15개를 낸다. 덤으로 irrigation(11), irrigation_fine(12), traffic_light(5)은 손 설계보다 작아졌다. 규칙 목록은 [docs/design.md §3.6](docs/design.md).

## 크기 줄이기 체계화 (v0.3, `ganglion shrink`)
절차: **① 후보 수집**(컴파일러 망 + AI 제안 망) → **② 안전한 축소**(상수·중복·불필요 뉴런 제거, 선형 층 병합) → **②a 전수 확인**(입력 범위가 작은 문제: 1층 뉴런을 전부 나열, 출력 가중치는 아무 실수) → **③ 정확 탐색**(CP-SAT + 반례 반복, 가중치 한도 1→2→4→…→100) → **④ AI 씨앗 풀 탐색**(AI 망의 뉴런과 그 변형들 중 최소 조합을 풀이기가 고름) → **⑤ 2층 풀 탐색**(`plan`이 2층을 권할 때. 2층 = 0/1 신호의 AND/NOT + 억제 뉴런).
탐색 전에 `plan`이 증명된 하한을 계산하고, 하한에 닿으면 바로 멈춘다([docs/theory.md](docs/theory.md)).
출력층 가중치 범위는 `--max-out-weight`(기본 2)로 정한다. 1이면 −1/0/1만 쓰고 빠르지만, 신호등 4개 해처럼 −2가 필요한 해를 놓친다.
자세한 설명은 [docs/design.md §4](docs/design.md).

| 예제 | 컴파일러 | ② 안전한 축소 | AI(Claude) 설계 | ③ 정확 탐색 | ④ AI 씨앗 풀 탐색 | 최종 | 증명된 하한 (은닉 1층) |
|---|---|---|---|---|---|---|---|
| grade | 13 | 13 | 8 | 3~7개 시간 초과 | 7개 이하 시간 초과 | **8** (AI) | **8 미만 불가 (꺾임 세기, 모든 실수 가중치) → 최적** |
| traffic_light | 30 | 28 | 8 | 5개 (수 분) | 5개 (수 초) | **4** (`prove`, 전수 확인) | 3개 불가(\|W1\|≤3, 출력 가중치 무관), 4개 불가(\|W1\|≤1) |
| thermostat | 37 | 25 | 4 | 2~3개 시간 초과 | 풀 안에 3개 이하 없음 | **4** (AI) | **4 미만 불가 (꺾임 세기) → 최적** |
| enemy_ai | 36 | 24 | **6 (2층)** | 2~10개 시간 초과 | 2층 풀 안에 5개 이하 없음 | **6** (AI) | 마지막 층 ≥ 3 (출력 랭크) → 2층 3개는 최적 |
| irrigation | 37 | 35 | 17 → **12 (2층)** | 건너뜀 | 1층·2층 풀 모두 11개 이하 판정 못 함 (180초) | **12** (AI) | 마지막 층 ≥ 3, 은닉 1층이면 ≥ 4 |

(숫자는 ReLU 뉴런 수. 시간 한도: 크기마다 60초, enemy_ai는 90초.)

배운 점:
- **AI와 풀이기는 서로를 보완한다.** 입력 범위가 넓은 문제(점수 0~100, 체력 0~100)는 풀이기가 시간 안에 못 풀었고, AI의 "조건을 임계값 하나로 접기" 같은 아이디어가 이겼다.
  비트 입력만 있는 문제(신호등)는 풀이기가 AI보다 작은 망(8 → 5)을 찾았다.
- 풀이기가 찾은 망을 읽어 보면 AI가 놓친 요령이 보인다. 예를 들어 신호등에서는 "나머지는 `1 − 다른 경우`로", "노랑 = 초록 − 초록 유지"라는 뺄셈을 썼다.
- 신호등은 결국 **4개**로 줄었다. 1층 가중치 크기 ≤ 2인 뉴런 41,889종을 **전부** 나열하고 선형대수로 걸러서 찾았다(`prove`).
  0/1이 아닌 뉴런(빨강이면 1+tick)과 출력 가중치 −2를 쓰는 해라서, 출력 가중치를 ±1로 묶은 앞의 탐색은 놓쳤다.
  찾은 망: [examples/min_nets/traffic_light.json](examples/min_nets/traffic_light.json)
- **AI 씨앗 풀 탐색**은 AI 설계를 출발점으로 삼아 정확 탐색보다 훨씬 빠르다. 신호등은 수 분 걸리던 것이 수 초로 줄었다.
  다만 "풀 안에 없음"은 그 풀 안에서만의 결론이다. 일반적인 증명이 아니다.
- "시간 초과"는 증명이 아니다. 표의 하한은 풀이기가 **불가능을 증명한 것만** 적었다.

- 자연어 → 규칙 예시: [examples/enemy_ai.gn](examples/enemy_ai.gn) (게임 적 AI, 12,726가지 경우 검증 ✅), [examples/irrigation.gn](examples/irrigation.gn) (정원 물주기, 정수 입력 2개 + 상태, 9,696가지 경우 검증 ✅)
- **기호적 검증**: 전수 확인이 불가능한 큰 문제도 CP-SAT로 "다른 출력을 내는 입력이 없음"을 증명한다.
  [examples/irrigation_fine.gn](examples/irrigation_fine.gn)(약 4.1억 가지): AI 망 13개 0.1초, 컴파일러 망 39개 30초에 증명. 자세한 내용은 [docs/design.md §5.1](docs/design.md).
  큰 곱·나눗셈은 컴파일러가 붙인 **보조정리**(비트, 부분곱, 몫 등)를 검증기가 하나씩 먼저 증명하고 쌓아서 푼다. 증명 못 한 보조정리는 버리므로 결과의 엄밀성은 그대로다. 보조정리가 없는 망(손 설계, shrink 결과)은 검증기가 표본에서 보조정리를 추측해 같은 방식으로 증명한다([docs/design.md §5.4](docs/design.md)).
  예: 증거금 전체 범위판(1.8·10¹³가지, 989뉴런) 900초에도 답 없음 → 8초에 증명 ([docs/design.md §5.2](docs/design.md)).
  이 증명 방식 덕분에 곱·나눗셈 회로를 더 작은 모양(비트당 1층)으로 바꿀 수 있었고, 최적화 컴파일러도 곱·나눗셈을 앞단 망으로 떼어 내 처리한다:
  같은 문제 989 → **188뉴런**(증명 30~70초), 배송 요금 전체 범위판 644 → 173.
- AI용 기계 판독 피드백: `python -m ganglion verify FILE.gn --net NET.json --json`

## 시스템: AI가 가중치를 쓰고, Ganglion이 증명한다 (2026-12)
- **신경절 연결** (`.gns`): 기능마다 작은 망(센서, 안전, 제어 …)을 두고 배선으로 묶는다.
  `python -m ganglion system prove examples/reflex/reflex.gns`는 모듈마다 증명하고, 시스템 `assert`도 증명한다.
- **열린 모듈**: 규칙 없이 입출력 타입만 있는 모듈(뇌)이다. AI가 가중치를 쓰고, 출력은 정확한 클램프로 타입 안에 묶인다.
  안전 assert는 "**그 모듈의 아무 가중치에서나**" 증명된다.
- **반례 고리**: `python -m ganglion fix FILE.gn`은 Codex가 가중치를 쓰고 Ganglion이 증명하는 과정을 반복한다.
  Codex 18회 실행의 첫 답 15개가 증명됐다. 틀린 답은 0개, 판정 불가 3개는 2라운드에 증명됐다([benchmarks/ai/RELIABILITY.md](benchmarks/ai/RELIABILITY.md)).
- **가중치 표 + 고정 실행기**: `python -m ganglion system table SYS.gns -o DIR`은 증명된 모듈만 `.gnt` 표로 쓰고,
  [ganglion/runtime/gn_exec.c](ganglion/runtime/gn_exec.c)(검사하는 실행기, 입력과 무관한 시간)로 도는 C를 쓴다.
  한 번 빌드한 바이너리에 뇌 표만 바꿔 끼운다. 무작위 표를 넣어도 안전 assert는 깨지지 않았다([examples/reflex/swap.py](examples/reflex/swap.py)).
  Cortex-M0+에서는 구운 망보다 9~29배 느리다. 이것이 교체 가능성의 비용이다([docs/design.md §6.7](docs/design.md)).

## 문서
- [docs/research.md](docs/research.md) — 기존 연구 현황과 이 프로젝트가 노리는 빈자리
- [docs/spec.md](docs/spec.md) — 명세: 규칙 언어, 망·보조정리 형식, 컴파일 한도, 검증 방법과 신뢰 기반
- [docs/design.md](docs/design.md) — 전체 구조, 규칙 언어 초안, 가중치 생성 규칙, 검증 방법
- [docs/theory.md](docs/theory.md) — 층 수·뉴런 수에 관한 기존 정리와, Ganglion이 직접 쓰는 하한 증명(꺾임 세기)

## 기록
