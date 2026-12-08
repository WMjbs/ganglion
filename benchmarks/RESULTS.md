# Ganglion 벤치마크 결과

> 작성: Codex (`benchmarks/TASK.md` 수행). 아래 "후속 조치"는 Claude가 결과를 검토하고 덧붙였다.

## 후속 조치 (D 3건 해결)
- **원인**: 최적화 규칙(합치기, OR 접기, 다시 쓰기)을 큐브와 리터럴을 Python 집합 순서로 훑으며 탐욕적으로 적용했다.
  집합 순서는 `PYTHONHASHSEED`에 따라 바뀌므로 먼저 적용되는 규칙이 달라졌고, 그 결과 망의 크기가 달라졌다. 망은 매번 정확했다(검증 통과).
- **수정**: 모든 순회를 정렬된 순서로 바꿔 결과를 결정적으로 만들었다. 탐욕 규칙은 순서에 민감하므로, 빌드가 빠른 문제(3초 미만)는
  고정된 순서 4가지를 시도해 가장 작은 망을 고른다. 테스트 `test_deterministic_across_hash_seeds`가 해시 시드 0/1/2에서 같은 망이 나오는지 확인한다.
- **속도**: `rewrite`를 작업 대기열 방식으로 바꾸고 큐브 정규화를 캐시해서 `stage_lighting` 최적화 컴파일이 77.8초 → 약 16초가 됐다.
- **수정 후 최적화 뉴런 수** (바뀐 것만):

| 문제 | 수정 전 (Codex 측정) | 수정 후 |
|---|---|---|
| conveyor_interlock | 5 또는 24 (시드에 따라) | **5** |
| badge_airlock | 13 또는 17 | **5** |
| dock_dispatch | 19 (층 구성이 시드에 따라 다름) | **19** (8 + 11) |
| alarm_panel | 22 | **20** |
| credit_limit_policy | 17 | **15** |

## D · 버그 의심 3건 (해결됨: 위 "후속 조치" 참고, 아래는 Codex의 원래 기록)

### conveyor_interlock

최적화 망의 은닉 뉴런이 5개 또는 24개였다. 두 망 모두 384조합 전수 검증을 통과했다. 아래 PowerShell 명령은 지정한 해시 시드별 결과를 재현한다.

```powershell
try {
    foreach ($seed in 0, 1) {
        $env:PYTHONHASHSEED = [string]$seed
        .venv/Scripts/python -m ganglion verify benchmarks/problems/conveyor_interlock/conveyor_interlock.gn
    }
} finally {
    Remove-Item Env:PYTHONHASHSEED -ErrorAction SilentlyContinue
}
```

```text
[PYTHONHASHSEED=0, 0.372초, 종료 코드 0]
shape 13 -> 5 -> 7  |  1 hidden layers, 5 ReLU neurons, 50 non-zero params, max |w| = 2
VERIFIED: matches the rules on all 384 cases

[PYTHONHASHSEED=1, 0.943초, 종료 코드 0]
shape 13 -> 24 -> 7  |  1 hidden layers, 24 ReLU neurons, 205 non-zero params, max |w| = 3
VERIFIED: matches the rules on all 384 cases
```

<details>
<summary>최초 측정의 명령과 전체 출력</summary>

```text
$ .venv/Scripts/python -m ganglion verify benchmarks/problems/conveyor_interlock/conveyor_interlock.gn
[0.413초, 종료 코드 0]
shape 13 -> 5 -> 7  |  1 hidden layers, 5 ReLU neurons, 50 non-zero params, max |w| = 2
VERIFIED: matches the rules on all 384 cases

$ .venv/Scripts/python -m ganglion plan benchmarks/problems/conveyor_interlock/conveyor_interlock.gn
[0.404초, 종료 코드 0]
depth advice : 1 hidden layer(s) - only bits/enums: every rule case is one AND neuron
lower bound  : last hidden layer needs >= 3 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 3 neurons (proven) - output rank
upper bound  : compiler gives 5 neurons [5] (plain compiler: 31 in 3 hidden layers)

$ .venv/Scripts/python -m ganglion compile benchmarks/problems/conveyor_interlock/conveyor_interlock.gn
[0.866초, 종료 코드 0]
shape 13 -> 24 -> 7  |  1 hidden layers, 24 ReLU neurons, 200 non-zero params, max |w| = 4
```

</details>

### badge_airlock

최적화 망의 은닉 뉴런이 13개 또는 17개였다. 두 망 모두 1,024조합 전수 검증을 통과했다. 아래 PowerShell 명령은 지정한 해시 시드별 결과를 재현한다.

```powershell
try {
    foreach ($seed in 0, 1, 2, 3) {
        $env:PYTHONHASHSEED = [string]$seed
        .venv/Scripts/python -m ganglion verify benchmarks/problems/badge_airlock/badge_airlock.gn
    }
} finally {
    Remove-Item Env:PYTHONHASHSEED -ErrorAction SilentlyContinue
}
```

```text
[PYTHONHASHSEED=0, 0.874초, 종료 코드 0]
shape 12 -> 17 -> 6  |  1 hidden layers, 17 ReLU neurons, 160 non-zero params, max |w| = 4
VERIFIED: matches the rules on all 1024 cases

[PYTHONHASHSEED=1, 0.892초, 종료 코드 0]
shape 12 -> 17 -> 6  |  1 hidden layers, 17 ReLU neurons, 160 non-zero params, max |w| = 4
VERIFIED: matches the rules on all 1024 cases

[PYTHONHASHSEED=2, 0.880초, 종료 코드 0]
shape 12 -> 17 -> 6  |  1 hidden layers, 17 ReLU neurons, 160 non-zero params, max |w| = 4
VERIFIED: matches the rules on all 1024 cases

[PYTHONHASHSEED=3, 0.527초, 종료 코드 0]
shape 12 -> 13 -> 6  |  1 hidden layers, 13 ReLU neurons, 126 non-zero params, max |w| = 4
VERIFIED: matches the rules on all 1024 cases
```

<details>
<summary>최초 측정의 명령과 전체 출력</summary>

```text
$ .venv/Scripts/python -m ganglion verify benchmarks/problems/badge_airlock/badge_airlock.gn
[0.802초, 종료 코드 0]
shape 12 -> 17 -> 6  |  1 hidden layers, 17 ReLU neurons, 160 non-zero params, max |w| = 4
VERIFIED: matches the rules on all 1024 cases

$ .venv/Scripts/python -m ganglion plan benchmarks/problems/badge_airlock/badge_airlock.gn
[0.572초, 종료 코드 0]
depth advice : 1 hidden layer(s) - only bits/enums: every rule case is one AND neuron
lower bound  : last hidden layer needs >= 3 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 3 neurons (proven) - output rank
upper bound  : compiler gives 13 neurons [13] (plain compiler: 22 in 3 hidden layers)

$ .venv/Scripts/python -m ganglion compile benchmarks/problems/badge_airlock/badge_airlock.gn
[0.843초, 종료 코드 0]
shape 12 -> 17 -> 6  |  1 hidden layers, 17 ReLU neurons, 160 non-zero params, max |w| = 4
```

</details>

### dock_dispatch

두 최적화 망은 각각 19뉴런이다. 은닉층 구성은 8 + 11과 9 + 10이고, 0이 아닌 매개변수는 각각 76개와 89개다. 두 망 모두 2,351,712조합에 대한 기호적 검증을 통과했다. 아래 PowerShell 명령은 지정한 해시 시드별 결과를 재현한다.

```powershell
try {
    foreach ($seed in 0, 1, 2) {
        $env:PYTHONHASHSEED = [string]$seed
        .venv/Scripts/python -m ganglion verify benchmarks/problems/dock_dispatch/dock_dispatch.gn
    }
} finally {
    Remove-Item Env:PYTHONHASHSEED -ErrorAction SilentlyContinue
}
```

```text
[PYTHONHASHSEED=0, 1.665초, 종료 코드 0]
shape 10 -> 8 -> 11 -> 7  |  2 hidden layers, 19 ReLU neurons, 76 non-zero params, max |w| = 1441
VERIFIED (symbolic): no input among all 2351712 cases makes the network differ from the rules - CP-SAT proof, 0.0s

[PYTHONHASHSEED=1, 1.677초, 종료 코드 0]
shape 10 -> 8 -> 11 -> 7  |  2 hidden layers, 19 ReLU neurons, 76 non-zero params, max |w| = 1441
VERIFIED (symbolic): no input among all 2351712 cases makes the network differ from the rules - CP-SAT proof, 0.0s

[PYTHONHASHSEED=2, 1.817초, 종료 코드 0]
shape 10 -> 9 -> 10 -> 7  |  2 hidden layers, 19 ReLU neurons, 89 non-zero params, max |w| = 1441
VERIFIED (symbolic): no input among all 2351712 cases makes the network differ from the rules - CP-SAT proof, 0.0s
```

<details>
<summary>최초 측정의 명령과 전체 출력</summary>

```text
$ .venv/Scripts/python -m ganglion verify benchmarks/problems/dock_dispatch/dock_dispatch.gn
[2.037초, 종료 코드 0]
shape 10 -> 8 -> 11 -> 7  |  2 hidden layers, 19 ReLU neurons, 76 non-zero params, max |w| = 1441
VERIFIED (symbolic): no input among all 2351712 cases makes the network differ from the rules - CP-SAT proof, 0.0s

$ .venv/Scripts/python -m ganglion plan benchmarks/problems/dock_dispatch/dock_dispatch.gn
[14.752초, 종료 코드 0]
depth advice : 2 hidden layer(s) - rule at line 19 combines thresholds on open_docks, wait_min (own condition + earlier rules failing); two integer thresholds cannot be folded into one neuron
lower bound  : last hidden layer needs >= 6 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 6 neurons (proven) - output rank
upper bound  : compiler gives 19 neurons [8, 11] (plain compiler: 59 in 5 hidden layers)

$ .venv/Scripts/python -m ganglion compile benchmarks/problems/dock_dispatch/dock_dispatch.gn
[1.813초, 종료 코드 0]
shape 10 -> 9 -> 10 -> 7  |  2 hidden layers, 19 ReLU neurons, 89 non-zero params, max |w| = 1441
```

</details>

## 문제별 결과

8개 분야에 두 문제씩 총 16개를 만들었다.

| 문제 | 분야 | 분류 | 필요한 기능 | 경우의 수 | 기존 뉴런 | 최적화 뉴런 | 층 | 검증 | 컴파일 시간 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [museum_guide](problems/museum_guide/problem.md) | 게임/NPC | A | — | 96 | 35 | 9 | 3 / 1 | 양쪽 VERIFIED (전수) | 0.205 / 1.251 |
| [tournament_queue](problems/tournament_queue/problem.md) | 게임/NPC | A | — | 27,648 | 75 | 24 | 5 / 2 | 양쪽 VERIFIED (전수) | 0.203 / 11.666 |
| [conveyor_interlock](problems/conveyor_interlock/problem.md) | 기기 제어 | D | — | 384 | 31 | 5 | 3 / 1 | 양쪽 VERIFIED (전수) | 0.206 / 0.866 |
| [stage_lighting](problems/stage_lighting/problem.md) | 기기 제어 | A | — | 11,520 | 76 | 34 | 3 / 1 | 양쪽 VERIFIED (전수) | 0.216 / 77.779 |
| [purchase_approval](problems/purchase_approval/problem.md) | 업무 규칙 | A | — | 24,024 | 14 | 12 | 2 / 2 | 양쪽 VERIFIED (전수) | 0.227 / 1.503 |
| [parcel_volume_tariff](problems/parcel_volume_tariff/problem.md) | 업무 규칙 | B | `arith`, `var-compare`, `int-output-expr` | — | — | — | — | — | — |
| [serial_link_session](problems/serial_link_session/problem.md) | 통신/프로토콜 | A | — | 192 | 45 | 13 | 3 / 1 | 양쪽 VERIFIED (전수) | 0.214 / 0.483 |
| [adaptive_retransmit](problems/adaptive_retransmit/problem.md) | 통신/프로토콜 | B | `int-state`, `arith`, `var-compare` | — | — | — | — | — | — |
| [badge_airlock](problems/badge_airlock/problem.md) | 보안/접근 권한 | D | — | 1,024 | 22 | 17 | 3 / 1 | 양쪽 VERIFIED (전수) | 0.210 / 0.843 |
| [pin_attempt_lock](problems/pin_attempt_lock/problem.md) | 보안/접근 권한 | B' | `int-state`, `arith` | 16 | 30 | 7 | 3 / 1 | 양쪽 VERIFIED (전수) | 0.203 / 0.350 |
| [dock_dispatch](problems/dock_dispatch/problem.md) | 교통/물류 | D | — | 2,351,712 | 59 | 19 | 5 / 2 | 양쪽 VERIFIED (기호적) | 0.229 / 1.813 |
| [fleet_load_balance](problems/fleet_load_balance/problem.md) | 교통/물류 | B | `arith`, `var-compare` | — | — | — | — | — | — |
| [alarm_panel](problems/alarm_panel/problem.md) | 의료·안전 경보 | A | — | 256 | 72 | 22 | 4 / 1 | 양쪽 VERIFIED (전수) | 0.209 / 0.435 |
| [sample_staleness](problems/sample_staleness/problem.md) | 의료·안전 경보 | B' | `int-state`, `arith` | 8 | 22 | 3 | 3 / 1 | 양쪽 VERIFIED (전수) | 0.209 / 0.264 |
| [credit_limit_policy](problems/credit_limit_policy/problem.md) | 금융 | A | — | 98,717,400 | 47 | 17 | 4 / 2 | 양쪽 VERIFIED (기호적) | 0.210 / 2.872 |
| [live_balance_quota](problems/live_balance_quota/problem.md) | 금융 | B | `int-state`, `arith`, `var-compare`, `int-output-expr` | — | — | — | — | — | — |

- **분류별 개수** A 7개, B 4개, B' 2개, C 0개, D 3개.
- **언어 기능 빈도** B와 B'의 원안을 합산했다. 1위 `arith` 6건, 공동 2위 `int-state` 4건과 `var-compare` 4건, 4위 `int-output-expr` 2건.
- **규모 조건을 만족한 문제 4개** `tournament_queue` 입력 11개, `stage_lighting` 입력 9개·규칙 24개, `badge_airlock`와 `dock_dispatch` 각각 입력 8개.

- **C 단계와 5분 시간 초과** 없음. 가장 오래 걸린 명령은 `stage_lighting`의 `plan`으로 81.432초였다. 이 문제의 별도 컴파일은 기존 0.216초, 최적화 77.779초였다.

경우의 수는 입력과 상태의 전체 조합 수다. 뉴런 수와 은닉층 수는 `verify`의 망 요약을 사용했다. 층과 컴파일 시간은 각각 기존 / 최적화 순이다. 컴파일 시간은 별도 `compile --plain`과 `compile` 프로세스로 측정했으며, 최적화 열은 Ganglion의 기본 경로를 사용했다.

두 B'는 enum으로 정수 상태 0~3을 일대일 대응했다. PIN 실패 카운터는 16개, 검체 누락 타이머는 8개 입력·상태 조합에서 독립적인 정수 전이와도 일치했다. 우회판의 기존 / 최적화 비용은 PIN 30 / 7뉴런, 검체 타이머 22 / 3뉴런이다. B의 네 원안은 가변 밀리초 타이머, 부피 요금, 차량별 잔여량, 원 단위 계정 잔액을 그대로 유지한 스케치다.

## 명령별 실행 시간

Windows에서 `.venv/Scripts/python -m ganglion`으로 새 프로세스를 시작해 종료까지 걸린 벽시계 시간을 초 단위로 기록했다. 기존 Python 3.10.15를 가상환경의 기본 인터프리터로 임시 연결했고 기존 NumPy 2.2.6과 OR-Tools 9.15.6755를 사용했다. 최대 두 문제를 병렬 실행했고 주 측정의 해시 시드는 고정하지 않았다. 명령당 제한은 300초다. 측정 후 가상환경 설정 파일은 원래 내용으로 복원했다. 우회판에는 `*_enum.gn`을 사용했다.

| 문제 | 입력 / 상태 / 출력 / 규칙 | check | verify --plain | verify | plan | run | 기대값과 일치한 스텝 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| museum_guide | 4 / 1 / 1 / 9 | 0.211 | 0.226 | 1.336 | 1.406 | 1.311 | 5/5 |
| tournament_queue | 11 / 1 / 1 / 12 | 0.200 | 0.681 | 8.143 | 8.379 | 7.685 | 5/5 |
| conveyor_interlock | 6 / 1 / 2 / 8 | 0.209 | 0.227 | 0.413 | 0.404 | 0.362 | 5/5 |
| stage_lighting | 9 / 1 / 3 / 24 | 0.205 | 0.443 | 72.790 | 81.432 | 66.967 | 5/5 |
| purchase_approval | 5 / 0 / 1 / 7 | 0.216 | 0.464 | 1.725 | 1.714 | 1.455 | 5/5 |
| serial_link_session | 4 / 1 / 1 / 12 | 0.221 | 0.223 | 0.503 | 0.505 | 0.498 | 5/5 |
| badge_airlock | 8 / 1 / 2 / 7 | 0.233 | 0.244 | 0.802 | 0.572 | 0.930 | 5/5 |
| pin_attempt_lock | 1 / 1 / 2 / 7 | 0.207 | 0.202 | 0.340 | 0.334 | 0.348 | 5/5 |
| dock_dispatch | 8 / 0 / 2 / 9 | 0.243 | 0.723 | 2.037 | 14.752 | 1.926 | 5/5 |
| alarm_panel | 4 / 2 / 3 / 14 | 0.213 | 0.219 | 0.430 | 0.465 | 0.445 | 5/5 |
| sample_staleness | 1 / 1 / 1 / 4 | 0.212 | 0.213 | 0.242 | 0.269 | 0.253 | 5/5 |
| credit_limit_policy | 6 / 0 / 2 / 9 | 0.244 | 1.075 | 2.969 | 16.060 | 2.686 | 5/5 |

## plan과 별도 compile 결과

하한은 `plan` 출력이다. 층 폭은 은닉층 뉴런 수를 나열했다. 마지막 열은 별도 최적화 `compile`에서 관측한 값이다.

| 문제 | 권장 은닉층 수 | 마지막 층 하한 | 1층 망 하한 | plan의 망 층 폭 (합계) | 최적화 compile 층 폭 / 0이 아닌 매개변수 |
| --- | --- | --- | --- | --- | --- |
| museum_guide | 1 | 8 | 8 | 9 (9개) | 9 / 62개 |
| tournament_queue | 1 | 11 | 11 | 11 + 13 (24개) | 11 + 13 / 127개 |
| conveyor_interlock | 1 | 3 | 3 | 5 (5개) | 24 / 200개 |
| stage_lighting | 1 | 13 | 13 | 34 (34개) | 34 / 405개 |
| purchase_approval | 1 | 6 | 6 | 6 + 6 (12개) | 6 + 6 / 52개 |
| serial_link_session | 1 | 10 | 10 | 13 (13개) | 13 / 92개 |
| badge_airlock | 1 | 3 | 3 | 13 (13개) | 17 / 160개 |
| pin_attempt_lock | 1 | 4 | 4 | 7 (7개) | 7 / 35개 |
| dock_dispatch | 2 | 6 | 6 | 8 + 11 (19개) | 9 + 10 / 89개 |
| alarm_panel | 1 | 6 | 6 | 22 (22개) | 22 / 131개 |
| sample_staleness | 1 | 3 | 3 | 3 (3개) | 3 / 17개 |
| credit_limit_policy | 2 | 3 | 4 | 9 + 8 (17개) | 9 + 8 / 70개 |

## run 시나리오

각 시나리오는 선언된 초기 상태에서 시작했다. 사전에 정한 출력과 다음 상태, 그리고 망과 규칙의 일치 여부를 `run` 출력과 대조했다. 12/12개 시나리오가 전 스텝에서 일치했다. 재현하려면 `run <파일>` 뒤에 아래 `in[...]` 안의 내용을 스텝별로 따옴표로 묶어 전달하면 된다.

<details>
<summary>museum_guide · 수락 → 관람객 이탈 → 해설 완료와 동시 질문 → 질의응답 → 퇴장</summary>

```text
step 1: in[open_now=true, guest_present=true, event=accept, question=false] state[phase=welcome]
   -> out[action=narrate] next[phase=exhibit]  network agrees
step 2: in[open_now=true, guest_present=false, event=none, question=false] state[phase=exhibit]
   -> out[action=wait] next[phase=exhibit]  network agrees
step 3: in[open_now=true, guest_present=true, event=clip_done, question=true] state[phase=exhibit]
   -> out[action=offer_questions] next[phase=discussion]  network agrees
step 4: in[open_now=true, guest_present=true, event=none, question=true] state[phase=discussion]
   -> out[action=answer] next[phase=discussion]  network agrees
step 5: in[open_now=true, guest_present=true, event=leave, question=true] state[phase=discussion]
   -> out[action=farewell] next[phase=welcome]  network agrees
```

</details>

<details>
<summary>tournament_queue · 공식전 심판 대기 → 로비 잠금 → 경기 시작 → 결과 확정과 동시 서버 이상 → 동시 취소·정비</summary>

```text
step 1: in[cancelled=false, maintenance=false, roster_valid=true, all_ready=true, server_ready=true, referee_ready=false, host_start=true, result_final=false, format=official, team_count=2, latency_band=normal] state[phase=gathering]
   -> out[action=wait_referee] next[phase=gathering]  network agrees
step 2: in[cancelled=false, maintenance=false, roster_valid=true, all_ready=true, server_ready=true, referee_ready=true, host_start=true, result_final=false, format=official, team_count=2, latency_band=normal] state[phase=gathering]
   -> out[action=await_start] next[phase=locked]  network agrees
step 3: in[cancelled=false, maintenance=false, roster_valid=true, all_ready=true, server_ready=true, referee_ready=true, host_start=true, result_final=false, format=official, team_count=2, latency_band=normal] state[phase=locked]
   -> out[action=launch] next[phase=playing]  network agrees
step 4: in[cancelled=false, maintenance=false, roster_valid=true, all_ready=true, server_ready=false, referee_ready=true, host_start=false, result_final=true, format=official, team_count=2, latency_band=normal] state[phase=playing]
   -> out[action=finalize] next[phase=gathering]  network agrees
step 5: in[cancelled=true, maintenance=true, roster_valid=true, all_ready=true, server_ready=true, referee_ready=true, host_start=true, result_final=false, format=official, team_count=2, latency_band=normal] state[phase=gathering]
   -> out[action=cancel] next[phase=gathering]  network agrees
```

</details>

<details>
<summary>conveyor_interlock · 운전 시작 → 보호문 개방 → 고장 잠금 유지 → 리셋과 동시 운전 요청 → 정비 저속</summary>

```text
step 1: in[emergency=false, guard_closed=true, overload=false, reset_fault=false, mode=production, command=start] state[phase=stopped]
   -> out[motor=normal, latched_alarm=false] next[phase=running]  network agrees
step 2: in[emergency=false, guard_closed=false, overload=false, reset_fault=false, mode=production, command=none] state[phase=running]
   -> out[motor=off, latched_alarm=true] next[phase=faulted]  network agrees
step 3: in[emergency=false, guard_closed=true, overload=false, reset_fault=false, mode=production, command=start] state[phase=faulted]
   -> out[motor=off, latched_alarm=true] next[phase=faulted]  network agrees
step 4: in[emergency=false, guard_closed=true, overload=false, reset_fault=true, mode=production, command=start] state[phase=faulted]
   -> out[motor=off, latched_alarm=false] next[phase=stopped]  network agrees
step 5: in[emergency=false, guard_closed=true, overload=false, reset_fault=false, mode=service, command=jog] state[phase=stopped]
   -> out[motor=slow, latched_alarm=false] next[phase=stopped]  network agrees
```

</details>

<details>
<summary>stage_lighting · 듀엣 큐 → 정비와 동시 암전 → 화재와 동시 암전 해제 → 정상 해제 → 휴식 중 문 열림</summary>

```text
step 1: in[fire_alarm=false, power_bad=false, link_ok=true, manual_blackout=false, release_blackout=false, service_key=false, door_open=false, session=live, cue=duet] state[latched_blackout=false]
   -> out[house=0, stage=split, alert=false] next[latched_blackout=false]  network agrees
step 2: in[fire_alarm=false, power_bad=false, link_ok=true, manual_blackout=true, release_blackout=false, service_key=true, door_open=true, session=live, cue=duet] state[latched_blackout=false]
   -> out[house=5, stage=dark, alert=false] next[latched_blackout=true]  network agrees
step 3: in[fire_alarm=true, power_bad=false, link_ok=true, manual_blackout=false, release_blackout=true, service_key=false, door_open=true, session=live, cue=interval] state[latched_blackout=true]
   -> out[house=100, stage=safe, alert=true] next[latched_blackout=true]  network agrees
step 4: in[fire_alarm=false, power_bad=false, link_ok=true, manual_blackout=false, release_blackout=true, service_key=false, door_open=true, session=live, cue=interval] state[latched_blackout=true]
   -> out[house=30, stage=preset, alert=false] next[latched_blackout=false]  network agrees
step 5: in[fire_alarm=false, power_bad=false, link_ok=true, manual_blackout=false, release_blackout=false, service_key=false, door_open=true, session=live, cue=interval] state[latched_blackout=false]
   -> out[house=80, stage=soft, alert=false] next[latched_blackout=false]  network agrees
```

</details>

<details>
<summary>purchase_approval · 금지 품목 우선 → 증빙 보완 → 민감 품목 결재 → 500만 원 재무 결재 → 49만 원 자동 승인</summary>

```text
step 1: in[category=prohibited, budget_reserved=true, receipt_attached=false, approved_vendor=false, amount=700] state[]
   -> out[route=reject] next[]  network agrees
step 2: in[category=normal, budget_reserved=true, receipt_attached=false, approved_vendor=true, amount=500] state[]
   -> out[route=supply_receipt] next[]  network agrees
step 3: in[category=sensitive, budget_reserved=true, receipt_attached=true, approved_vendor=false, amount=500] state[]
   -> out[route=compliance] next[]  network agrees
step 4: in[category=normal, budget_reserved=true, receipt_attached=true, approved_vendor=false, amount=500] state[]
   -> out[route=finance] next[]  network agrees
step 5: in[category=normal, budget_reserved=true, receipt_attached=true, approved_vendor=true, amount=49] state[]
   -> out[route=auto_approve] next[]  network agrees
```

</details>

<details>
<summary>serial_link_session · 연결 → 버전 협상 → 손상 프레임 재전송 요청 → 종료 요청 → 종료 확인</summary>

```text
step 1: in[link_up=true, integrity_ok=true, frame=hello, version_ok=false] state[phase=idle]
   -> out[reply=hello_ack] next[phase=negotiate]  network agrees
step 2: in[link_up=true, integrity_ok=true, frame=version, version_ok=true] state[phase=negotiate]
   -> out[reply=ready] next[phase=open]  network agrees
step 3: in[link_up=true, integrity_ok=false, frame=data, version_ok=true] state[phase=open]
   -> out[reply=nack] next[phase=open]  network agrees
step 4: in[link_up=true, integrity_ok=true, frame=close, version_ok=true] state[phase=open]
   -> out[reply=close_ack] next[phase=closing]  network agrees
step 5: in[link_up=true, integrity_ok=true, frame=close_ack, version_ok=true] state[phase=closing]
   -> out[reply=clear] next[phase=idle]  network agrees
```

</details>

<details>
<summary>badge_airlock · 제한 구역 일반 배지 거절 → 시설 배지 허용 → 침입으로 잠금 → 문 열린 상태에서 해제 거절 → 잠금 해제</summary>

```text
step 1: in[badge=staff, restricted=true, approved=true, outer_closed=true, inner_closed=true, occupied=false, intrusion=false, reset_lockdown=false] state[locked_down=false]
   -> out[unlock_inner=false, status=refused] next[locked_down=false]  network agrees
step 2: in[badge=facilities, restricted=true, approved=true, outer_closed=true, inner_closed=true, occupied=false, intrusion=false, reset_lockdown=false] state[locked_down=false]
   -> out[unlock_inner=true, status=granted] next[locked_down=false]  network agrees
step 3: in[badge=facilities, restricted=true, approved=true, outer_closed=true, inner_closed=true, occupied=false, intrusion=true, reset_lockdown=true] state[locked_down=false]
   -> out[unlock_inner=false, status=lockdown] next[locked_down=true]  network agrees
step 4: in[badge=facilities, restricted=true, approved=true, outer_closed=false, inner_closed=true, occupied=false, intrusion=false, reset_lockdown=true] state[locked_down=true]
   -> out[unlock_inner=false, status=lockdown] next[locked_down=true]  network agrees
step 5: in[badge=facilities, restricted=true, approved=true, outer_closed=true, inner_closed=true, occupied=false, intrusion=false, reset_lockdown=true] state[locked_down=true]
   -> out[unlock_inner=false, status=secured] next[locked_down=false]  network agrees
```

</details>

<details>
<summary>pin_attempt_lock · 연속 세 번 실패 → 잠긴 상태에서 유효 PIN 거절 → 관리자 재설정</summary>

```text
step 1: in[event=invalid_pin] state[failures=c0]
   -> out[open_now=false, locked=false] next[failures=c1]  network agrees
step 2: in[event=invalid_pin] state[failures=c1]
   -> out[open_now=false, locked=false] next[failures=c2]  network agrees
step 3: in[event=invalid_pin] state[failures=c2]
   -> out[open_now=false, locked=true] next[failures=c3]  network agrees
step 4: in[event=valid_pin] state[failures=c3]
   -> out[open_now=false, locked=true] next[failures=c3]  network agrees
step 5: in[event=admin_reset] state[failures=c3]
   -> out[open_now=false, locked=false] next[failures=c0]  network agrees
```

</details>

<details>
<summary>dock_dispatch · 게이트 장애 우선 → 냉장 도크 대기 → 예약 29분 → 예약 30분 → 일반 120분</summary>

```text
step 1: in[gate_ok=false, manifest_ok=false, team_ready=true, refrigerated=true, cold_dock_free=false, open_docks=3, wait_min=120, priority=urgent] state[]
   -> out[route=hold_gate, expedited=false] next[]  network agrees
step 2: in[gate_ok=true, manifest_ok=true, team_ready=true, refrigerated=true, cold_dock_free=false, open_docks=3, wait_min=120, priority=urgent] state[]
   -> out[route=wait_dock, expedited=false] next[]  network agrees
step 3: in[gate_ok=true, manifest_ok=true, team_ready=true, refrigerated=true, cold_dock_free=true, open_docks=0, wait_min=29, priority=reserved] state[]
   -> out[route=cold_dock, expedited=false] next[]  network agrees
step 4: in[gate_ok=true, manifest_ok=true, team_ready=true, refrigerated=true, cold_dock_free=true, open_docks=0, wait_min=30, priority=reserved] state[]
   -> out[route=cold_dock, expedited=true] next[]  network agrees
step 5: in[gate_ok=true, manifest_ok=true, team_ready=true, refrigerated=false, cold_dock_free=false, open_docks=1, wait_min=120, priority=normal] state[]
   -> out[route=standard_dock, expedited=true] next[]  network agrees
```

</details>

<details>
<summary>alarm_panel · 연기 경보와 동시 확인 → 사이렌 정지 → 새 위험으로 재울림 → 신호 소멸 후 표시 유지 → 재설정과 정비 알림</summary>

```text
step 1: in[hazard=smoke, sensor_fault=true, acknowledge=true, reset_alarm=false] state[seen=none, silenced=false]
   -> out[evacuate=true, siren=true, service_alert=true] next[seen=smoke, silenced=false]  network agrees
step 2: in[hazard=smoke, sensor_fault=false, acknowledge=true, reset_alarm=false] state[seen=smoke, silenced=false]
   -> out[evacuate=true, siren=false, service_alert=false] next[seen=smoke, silenced=true]  network agrees
step 3: in[hazard=both, sensor_fault=false, acknowledge=false, reset_alarm=false] state[seen=smoke, silenced=true]
   -> out[evacuate=true, siren=true, service_alert=false] next[seen=both, silenced=false]  network agrees
step 4: in[hazard=none, sensor_fault=false, acknowledge=false, reset_alarm=false] state[seen=both, silenced=false]
   -> out[evacuate=true, siren=true, service_alert=false] next[seen=both, silenced=false]  network agrees
step 5: in[hazard=none, sensor_fault=true, acknowledge=false, reset_alarm=true] state[seen=both, silenced=false]
   -> out[evacuate=false, siren=false, service_alert=true] next[seen=none, silenced=false]  network agrees
```

</details>

<details>
<summary>sample_staleness · 연속 세 번 누락 → 타이머 포화 유지 → 유효 표본으로 회복</summary>

```text
step 1: in[valid_sample=false] state[age=s0]
   -> out[stale=false] next[age=s1]  network agrees
step 2: in[valid_sample=false] state[age=s1]
   -> out[stale=false] next[age=s2]  network agrees
step 3: in[valid_sample=false] state[age=s2]
   -> out[stale=true] next[age=s3]  network agrees
step 4: in[valid_sample=false] state[age=s3]
   -> out[stale=true] next[age=s3]  network agrees
step 5: in[valid_sample=true] state[age=s3]
   -> out[stale=false] next[age=s0]  network agrees
```

</details>

<details>
<summary>credit_limit_policy · 30일 연체 → 저한도 최대 요청액 → 저한도 초과 → 고한도 승인 → 부채 비율 경계</summary>

```text
step 1: in[identity_ok=true, source=verified, income=middle, late_days=30, debt_ratio=34, requested=200] state[]
   -> out[decision=deny, limit_amount=0] next[]  network agrees
step 2: in[identity_ok=true, source=verified, income=middle, late_days=0, debt_ratio=50, requested=100] state[]
   -> out[decision=approve, limit_amount=100] next[]  network agrees
step 3: in[identity_ok=true, source=verified, income=middle, late_days=0, debt_ratio=50, requested=101] state[]
   -> out[decision=manual, limit_amount=0] next[]  network agrees
step 4: in[identity_ok=true, source=verified, income=high, late_days=0, debt_ratio=34, requested=201] state[]
   -> out[decision=approve, limit_amount=300] next[]  network agrees
step 5: in[identity_ok=true, source=verified, income=high, late_days=0, debt_ratio=35, requested=201] state[]
   -> out[decision=manual, limit_amount=0] next[]  network agrees
```

</details>
