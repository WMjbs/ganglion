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

## 2차: 언어 확장 후 (TASK2)

**D(버그 의심) 0건.** 완료된 검증과 시나리오에서 불일치가 없었다.

| 문제 | 1차 분류 | 2차 분류 | 남은 부족 기능 | 경우의 수 | 기존 뉴런 | 최적화 뉴런 | 층 | 검증 | 컴파일 시간 | 시나리오 |
|---|---|---|---|---|---|---|---|---|---|---|
| [adaptive_retransmit](problems/adaptive_retransmit/adaptive_retransmit_v2.gn) | B | C | — | 3,229,640,118,282,240,000 | 37 | 37 | 4 | `VERIFIED (symbolic)` | 3.524 / 3.336 | 6/6 일치 |
| [parcel_volume_tariff](problems/parcel_volume_tariff/parcel_volume_tariff_v2.gn) | B | B (부분판 C) | 변수 간 곱셈, 올림 나눗셈 | 23,040,000,000,000,000 | 26 | 26 | 4 | `VERIFIED (symbolic)` | 2.877 / 6.408 | 5/5 일치 |
| [fleet_load_balance](problems/fleet_load_balance/fleet_load_balance_v2.gn) | B | C | — | 9,766,406,265,625,000,000,000 | 17 | 17 | 3 | `300초 중단` | 4.144 / 5.155 | 5/5 일치 |
| [live_balance_quota](problems/live_balance_quota/live_balance_quota_v2.gn) | B | C | — | 2,000,002,000,000 | 26 | 26 | 4 | `300초 중단` | 8.546 / 6.519 | 6/6 일치 |
| [pin_attempt_lock](problems/pin_attempt_lock/pin_attempt_lock_v2.gn) | B' | A | — | 16 | 28 | 28 | 4 | `VERIFIED` | 16.539 / 13.428 | 6/6 일치 |
| [sample_staleness](problems/sample_staleness/sample_staleness_v2.gn) | B' | A | — | 8 | 14 | 14 | 3 | `VERIFIED` | 5.763 / 8.859 | 5/5 일치 |

- **2차 분류** A 2개, B 1개, B' 0개, C 3개, D 0개. 배송 요금은 전체 문제 기준 B로 집계했고 부분 구현의 `plan` 규모 문제를 C로 함께 기록했다.
- **남은 기능** 공동 1위는 변수 간 곱셈(1건)과 정수 올림 나눗셈(1건)이다. 배송 요금의 세 변 곱과 5,000·1,000 나눗셈에 필요하다. 부분판은 원래 입력 범위를 보존하고 외부에서 계산한 `volume_kg`와 `measured_kg`를 받아 최댓값과 할증을 계산한다. 표의 경우의 수와 검증은 이 추가 입력도 독립적으로 센 부분판 결과다.
- **5분 제한** `plan` 4건(적응형 재전송, 배송 요금 부분판, 차량 배차, 잔액 한도)과 `verify --plain` 및 `verify` 각 2건(차량 배차, 잔액 한도)을 300초에 중단했다. 차량 배차와 잔액 한도의 전체 범위 검증 결과는 미확정이다.
- **망의 크기** 적응형 재전송이 37개로 가장 컸다. 컴파일의 은닉층 폭과 축소판 `plan`은 모두 9 + 9 + 9 + 10이었다. 마지막 층은 경과·지연의 정수 상태 유지와 조건부 대입을 포함하며, 백오프의 상한 처리에도 뉴런이 쓰인다. 다음으로 큰 PIN 잠금은 28개(7 + 7 + 6 + 8)로, 마지막 층에서 실패 횟수의 조건부 증가·포화·유지까지 처리한다. 시간 제한에 걸린 4개 모델 모두 축소판과 전체 범위판의 은닉층 폭이 같았다.
- **포화 의미** 재전송 지연, PIN 실패 횟수, 표본 누락 시간에서 실제 포화를 확인했다. 차량 배차는 enum 출력만 있고, 배송 요금은 최대 1,120,600원에 정확히 도달하므로 잘림이 생기는 입력이 없다. 잔액 한도는 초과 충전과 잔액 초과 결제를 거절해야 하므로 대입 전에 검사했다.
- **1차 A 중 다시 쓸 후보** 없음.

경우의 수는 선언한 입력과 상태의 전체 조합이다. 여러 명령을 병행 실행했으며 시간은 새 프로세스 시작부터 종료까지의 벽시계 초다. 기존 / 최적화 순서로 각각 `--plain` / 기본 경로를 사용했다. 산술 문법이 있는 버전은 기본 경로도 기존 컴파일러 결과를 사용한다. 컴파일 시간은 별도 `compile` 명령이다.

기존 가상환경의 Python 경로가 끊겨 로컬 Python 3.10.15를 임시 연결해 `.venv/Scripts/python`으로 실행했다. 기존 NumPy 2.2.6과 OR-Tools 9.15.6755를 사용했고 측정 후 가상환경 설정을 원복했다. 최초 측정에서 Windows 프로세스 트리 종료가 거부되어 결과를 회수하지 못한 명령은 같은 CLI 진입점에 300초 타이머를 적용해 재측정했다.

### 전체 범위 명령별 시간

| 문제 | check | verify --plain | verify | plan | run | 은닉층 폭 |
|---|---:|---:|---:|---:|---:|---|
| `adaptive_retransmit` | 1.349 | 42.085 | 83.508 | 300초 제한 | 3.067 | 9 + 9 + 9 + 10 |
| `parcel_volume_tariff` | 1.346 | 17.104 | 11.495 | 300초 제한 | 3.015 | 5 + 6 + 7 + 8 |
| `fleet_load_balance` | 1.141 | 300초 제한 | 300초 제한 | 300초 제한 | 5.527 | 6 + 7 + 4 |
| `live_balance_quota` | 0.868 | 300초 제한 | 300초 제한 | 300초 제한 | 6.342 | 8 + 4 + 7 + 7 |
| `pin_attempt_lock` | 1.172 | 12.619 | 13.895 | 71.813 | 13.465 | 7 + 7 + 6 + 8 |
| `sample_staleness` | 0.938 | 14.393 | 7.938 | 3.681 | 9.706 | 4 + 4 + 6 |

### B' enum 우회판과의 비교

| 문제 | enum 기존 / 최적화 | 정수 상태 기존 / 최적화 | 변화 기존 / 최적화 |
|---|---:|---:|---:|
| `pin_attempt_lock` | 30 / 7 | 28 / 28 | −2 / +21 |
| `sample_staleness` | 22 / 3 | 14 / 14 | −8 / +11 |

enum 우회판도 다시 전수 검증했다. `verify --plain` / `verify`는 PIN 잠금에서 6.115 / 8.599초, 표본 누락 타이머에서 6.505 / 5.755초가 걸렸다.

### 축소 범위 재측정

| 축소판 | 축소 범위 | 경우의 수 | 기존 / 최적화 뉴런 | 은닉층 폭 | 검증 | 시나리오 |
|---|---|---:|---:|---|---|---|
| [adaptive_retransmit_v2_small](problems/adaptive_retransmit/adaptive_retransmit_v2_small.gn) | RTT 25~60ms, 스텝 0~120ms, 경과 0~119ms, 지연 50~120ms | 296,904,960 | 37 / 37 | 9 + 9 + 9 + 10 | `VERIFIED (symbolic)` | 6/6 일치 |
| [parcel_volume_tariff_v2_small](problems/parcel_volume_tariff/parcel_volume_tariff_v2_small.gn) | 세 변 각 1~30cm, 실측 1~1,500g, 올림 중량 부피 1~6kg·실측 1~2kg, 상한 4,800원 | 972,000,000 | 26 / 26 | 5 + 6 + 7 + 8 | `VERIFIED (symbolic)` | 5/5 일치 |
| [fleet_load_balance_v2_small](problems/fleet_load_balance/fleet_load_balance_v2_small.gn) | 차량 한도와 짐 1~25kg, 기존 적재 0~25kg | 10,562,500 | 17 / 17 | 6 + 7 + 4 | `VERIFIED (symbolic)` | 5/5 일치 |
| [live_balance_quota_v2_small](problems/live_balance_quota/live_balance_quota_v2_small.gn) | 거래액 1~100원, 잔액 0~100원, 거절 상한 100원 | 20,200 | 26 / 26 | 8 + 4 + 7 + 7 | `VERIFIED` | 6/6 일치 |

| 축소판 | check | verify --plain | verify | plan | compile --plain / compile | run |
|---|---:|---:|---:|---:|---:|---:|
| `adaptive_retransmit` | 0.326 | 1.187 | 1.112 | 7.276 | 0.476 / 0.336 | 0.395 |
| `parcel_volume_tariff` | 0.358 | 0.934 | 0.938 | 58.763 | 0.330 / 0.411 | 0.323 |
| `fleet_load_balance` | 0.352 | 1.875 | 2.244 | 6.571 | 0.386 / 0.973 | 0.379 |
| `live_balance_quota` | 0.345 | 1.585 | 1.033 | 0.986 | 0.315 / 0.315 | 0.622 |

### 시나리오

전체 범위 33스텝과 축소 범위 22스텝에서 출력·다음 상태를 원안에서 계산한 기대값과 대조했다. 모든 스텝의 CLI 출력은 `network agrees`였다. 각 `in[...]`을 따옴표로 묶어 `run <파일>`의 인수로 전달하면 재현할 수 있다.

<details>
<summary>adaptive_retransmit · 두 배로 늘린 지연 40,000·60,000ms가 30,000ms로 포화됐다(3·4스텝). ACK가 기한 도달과 새 요청보다 우선했다.</summary>

```text
step 1: in[start_request=true, ack=false, rtt_ms=10000, delta_ms=0] state[active=false, elapsed_ms=0, delay_ms=50]
   -> out[retry=false] next[active=true, elapsed_ms=0, delay_ms=20000]  network agrees
step 2: in[start_request=false, ack=false, rtt_ms=25, delta_ms=19999] state[active=true, elapsed_ms=0, delay_ms=20000]
   -> out[retry=false] next[active=true, elapsed_ms=19999, delay_ms=20000]  network agrees
step 3: in[start_request=false, ack=false, rtt_ms=25, delta_ms=1] state[active=true, elapsed_ms=19999, delay_ms=20000]
   -> out[retry=true] next[active=true, elapsed_ms=0, delay_ms=30000]  network agrees
step 4: in[start_request=false, ack=false, rtt_ms=25, delta_ms=30000] state[active=true, elapsed_ms=0, delay_ms=30000]
   -> out[retry=true] next[active=true, elapsed_ms=0, delay_ms=30000]  network agrees
step 5: in[start_request=true, ack=true, rtt_ms=25, delta_ms=30000] state[active=true, elapsed_ms=0, delay_ms=30000]
   -> out[retry=false] next[active=false, elapsed_ms=0, delay_ms=30000]  network agrees
step 6: in[start_request=true, ack=false, rtt_ms=25, delta_ms=0] state[active=false, elapsed_ms=0, delay_ms=30000]
   -> out[retry=false] next[active=true, elapsed_ms=0, delay_ms=50]  network agrees
```

</details>

<details>
<summary>parcel_volume_tariff · 직접 계산한 올림 중량을 공급해 실측 우세, 부피 우세, 동률, 최대 요금, 최저 단위를 확인했다. 4스텝의 최대 요금은 계산값 자체가 상한과 같았다.</summary>

```text
step 1: in[length_cm=10, width_cm=10, height_cm=10, measured_g=1001, remote=true, volume_kg=1, measured_kg=2] state[]
   -> out[fee_won=2000] next[]  network agrees
step 2: in[length_cm=50, width_cm=50, height_cm=20, measured_g=5000, remote=false, volume_kg=10, measured_kg=5] state[]
   -> out[fee_won=7000] next[]  network agrees
step 3: in[length_cm=100, width_cm=50, height_cm=30, measured_g=30000, remote=true, volume_kg=30, measured_kg=30] state[]
   -> out[fee_won=21600] next[]  network agrees
step 4: in[length_cm=200, width_cm=200, height_cm=200, measured_g=30000, remote=true, volume_kg=1600, measured_kg=30] state[]
   -> out[fee_won=1120600] next[]  network agrees
step 5: in[length_cm=10, width_cm=10, height_cm=10, measured_g=1000, remote=false, volume_kg=1, measured_kg=1] state[]
   -> out[fee_won=700] next[]  network agrees
```

</details>

<details>
<summary>fleet_load_balance · 두 차량 모두 불가, B만 가능, A만 가능, B가 더 적게 남는 경우, 동일 잔여량에서 A 우선을 확인했다.</summary>

```text
step 1: in[capacity_a=25000, loaded_a=24000, capacity_b=25000, loaded_b=24500, shipment=1001] state[]
   -> out[route=hold] next[]  network agrees
step 2: in[capacity_a=25000, loaded_a=24000, capacity_b=25000, loaded_b=20000, shipment=1001] state[]
   -> out[route=vehicle_b] next[]  network agrees
step 3: in[capacity_a=25000, loaded_a=22000, capacity_b=25000, loaded_b=24500, shipment=1000] state[]
   -> out[route=vehicle_a] next[]  network agrees
step 4: in[capacity_a=25000, loaded_a=20000, capacity_b=25000, loaded_b=22000, shipment=3000] state[]
   -> out[route=vehicle_b] next[]  network agrees
step 5: in[capacity_a=25000, loaded_a=24000, capacity_b=20000, loaded_b=19000, shipment=1000] state[]
   -> out[route=vehicle_a] next[]  network agrees
```

</details>

<details>
<summary>live_balance_quota · 잔액 0원에서 결제를 거절하고, 최대 잔액에 정확히 도달하는 충전을 허용했다. 초과 충전과 잔액 초과 결제는 거절했으며 마지막 결제로 0원이 됐다.</summary>

```text
step 1: in[event=debit, amount=1] state[balance=0]
   -> out[new_balance=0, accepted=false] next[balance=0]  network agrees
step 2: in[event=top_up, amount=1000000] state[balance=0]
   -> out[new_balance=1000000, accepted=true] next[balance=1000000]  network agrees
step 3: in[event=top_up, amount=1] state[balance=1000000]
   -> out[new_balance=1000000, accepted=false] next[balance=1000000]  network agrees
step 4: in[event=debit, amount=999999] state[balance=1000000]
   -> out[new_balance=1, accepted=true] next[balance=1]  network agrees
step 5: in[event=debit, amount=2] state[balance=1]
   -> out[new_balance=1, accepted=false] next[balance=1]  network agrees
step 6: in[event=debit, amount=1] state[balance=1]
   -> out[new_balance=0, accepted=true] next[balance=0]  network agrees
```

</details>

<details>
<summary>pin_attempt_lock · 세 번째 실패로 잠기고, 네 번째 실패의 3 + 1은 3으로 포화됐다. 유효 PIN을 거절했고 관리자 재설정으로 잠금을 해제했다.</summary>

```text
step 1: in[event=invalid_pin] state[failures=0]
   -> out[open_now=false, locked=false] next[failures=1]  network agrees
step 2: in[event=invalid_pin] state[failures=1]
   -> out[open_now=false, locked=false] next[failures=2]  network agrees
step 3: in[event=invalid_pin] state[failures=2]
   -> out[open_now=false, locked=true] next[failures=3]  network agrees
step 4: in[event=invalid_pin] state[failures=3]
   -> out[open_now=false, locked=true] next[failures=3]  network agrees
step 5: in[event=valid_pin] state[failures=3]
   -> out[open_now=false, locked=true] next[failures=3]  network agrees
step 6: in[event=admin_reset] state[failures=3]
   -> out[open_now=false, locked=false] next[failures=0]  network agrees
```

</details>

<details>
<summary>sample_staleness · 세 번째 누락에 오래됨으로 전환했다. 네 번째 누락의 3 + 1은 3으로 포화됐으며, 유효 표본 하나로 즉시 회복했다.</summary>

```text
step 1: in[valid_sample=false] state[age_sec=0]
   -> out[stale=false] next[age_sec=1]  network agrees
step 2: in[valid_sample=false] state[age_sec=1]
   -> out[stale=false] next[age_sec=2]  network agrees
step 3: in[valid_sample=false] state[age_sec=2]
   -> out[stale=true] next[age_sec=3]  network agrees
step 4: in[valid_sample=false] state[age_sec=3]
   -> out[stale=true] next[age_sec=3]  network agrees
step 5: in[valid_sample=true] state[age_sec=3]
   -> out[stale=false] next[age_sec=0]  network agrees
```

</details>

<details>
<summary>adaptive_retransmit_v2_small · 80ms에서 재전송이 시작됐고, 지연 160·240ms가 120ms로 포화됐다.</summary>

```text
step 1: in[start_request=true, ack=false, rtt_ms=40, delta_ms=0] state[active=false, elapsed_ms=0, delay_ms=50]
   -> out[retry=false] next[active=true, elapsed_ms=0, delay_ms=80]  network agrees
step 2: in[start_request=false, ack=false, rtt_ms=25, delta_ms=79] state[active=true, elapsed_ms=0, delay_ms=80]
   -> out[retry=false] next[active=true, elapsed_ms=79, delay_ms=80]  network agrees
step 3: in[start_request=false, ack=false, rtt_ms=25, delta_ms=1] state[active=true, elapsed_ms=79, delay_ms=80]
   -> out[retry=true] next[active=true, elapsed_ms=0, delay_ms=120]  network agrees
step 4: in[start_request=false, ack=false, rtt_ms=25, delta_ms=120] state[active=true, elapsed_ms=0, delay_ms=120]
   -> out[retry=true] next[active=true, elapsed_ms=0, delay_ms=120]  network agrees
step 5: in[start_request=true, ack=true, rtt_ms=25, delta_ms=120] state[active=true, elapsed_ms=0, delay_ms=120]
   -> out[retry=false] next[active=false, elapsed_ms=0, delay_ms=120]  network agrees
step 6: in[start_request=true, ack=false, rtt_ms=25, delta_ms=0] state[active=false, elapsed_ms=0, delay_ms=120]
   -> out[retry=false] next[active=true, elapsed_ms=0, delay_ms=50]  network agrees
```

</details>

<details>
<summary>parcel_volume_tariff_v2_small · 2000·1400·2000·4800·700원이 계산됐으며, 외부 중량 입력은 각 치수·실측과 일치했다.</summary>

```text
step 1: in[length_cm=10, width_cm=10, height_cm=10, measured_g=1001, remote=true, volume_kg=1, measured_kg=2] state[]
   -> out[fee_won=2000] next[]  network agrees
step 2: in[length_cm=30, width_cm=20, height_cm=10, measured_g=1000, remote=false, volume_kg=2, measured_kg=1] state[]
   -> out[fee_won=1400] next[]  network agrees
step 3: in[length_cm=30, width_cm=20, height_cm=10, measured_g=1500, remote=true, volume_kg=2, measured_kg=2] state[]
   -> out[fee_won=2000] next[]  network agrees
step 4: in[length_cm=30, width_cm=30, height_cm=30, measured_g=1500, remote=true, volume_kg=6, measured_kg=2] state[]
   -> out[fee_won=4800] next[]  network agrees
step 5: in[length_cm=10, width_cm=10, height_cm=10, measured_g=1000, remote=false, volume_kg=1, measured_kg=1] state[]
   -> out[fee_won=700] next[]  network agrees
```

</details>

<details>
<summary>fleet_load_balance_v2_small · 결과는 보류, B, A, B, A였다.</summary>

```text
step 1: in[capacity_a=25, loaded_a=24, capacity_b=25, loaded_b=25, shipment=2] state[]
   -> out[route=hold] next[]  network agrees
step 2: in[capacity_a=25, loaded_a=24, capacity_b=25, loaded_b=20, shipment=2] state[]
   -> out[route=vehicle_b] next[]  network agrees
step 3: in[capacity_a=25, loaded_a=22, capacity_b=25, loaded_b=25, shipment=1] state[]
   -> out[route=vehicle_a] next[]  network agrees
step 4: in[capacity_a=25, loaded_a=20, capacity_b=25, loaded_b=22, shipment=3] state[]
   -> out[route=vehicle_b] next[]  network agrees
step 5: in[capacity_a=25, loaded_a=24, capacity_b=20, loaded_b=19, shipment=1] state[]
   -> out[route=vehicle_a] next[]  network agrees
```

</details>

<details>
<summary>live_balance_quota_v2_small · 잔액 0원과 100원, 두 가지 초과 거래 거절을 확인했다.</summary>

```text
step 1: in[event=debit, amount=1] state[balance=0]
   -> out[new_balance=0, accepted=false] next[balance=0]  network agrees
step 2: in[event=top_up, amount=100] state[balance=0]
   -> out[new_balance=100, accepted=true] next[balance=100]  network agrees
step 3: in[event=top_up, amount=1] state[balance=100]
   -> out[new_balance=100, accepted=false] next[balance=100]  network agrees
step 4: in[event=debit, amount=99] state[balance=100]
   -> out[new_balance=1, accepted=true] next[balance=1]  network agrees
step 5: in[event=debit, amount=2] state[balance=1]
   -> out[new_balance=1, accepted=false] next[balance=1]  network agrees
step 6: in[event=debit, amount=1] state[balance=1]
   -> out[new_balance=0, accepted=true] next[balance=0]  network agrees
```

</details>

### plan 출력

<details>
<summary>adaptive_retransmit_v2_small</summary>

```text
depth advice : 2 hidden layer(s) - rule at line 14 assigns an arithmetic expression; fire bit * value needs the bit first (one more layer)
lower bound  : last hidden layer needs >= 4 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 4 neurons (proven) - output rank
upper bound  : compiler gives 37 neurons [9, 9, 9, 10] (plain compiler: 37 in 4 hidden layers)
```

</details>

<details>
<summary>parcel_volume_tariff_v2_small</summary>

```text
depth advice : 2 hidden layer(s) - rule at line 18 assigns an arithmetic expression; fire bit * value needs the bit first (one more layer)
lower bound  : last hidden layer needs >= 1 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 1 neurons (proven) - output rank
upper bound  : compiler gives 26 neurons [5, 6, 7, 8] (plain compiler: 26 in 4 hidden layers)
```

</details>

<details>
<summary>fleet_load_balance_v2_small</summary>

```text
depth advice : 2 hidden layer(s) - rule at line 11 combines thresholds on (-capacity_a + loaded_a + shipment), (-capacity_b + loaded_b + shipment) (own condition + earlier rules failing); two integer thresholds cannot be folded into one neuron
lower bound  : last hidden layer needs >= 2 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 4 neurons (proven) - kink count along capacity_a with loaded_a=14, capacity_b=17, loaded_b=8, shipment=2
upper bound  : compiler gives 17 neurons [6, 7, 4] (plain compiler: 17 in 3 hidden layers)
```

</details>

<details>
<summary>live_balance_quota_v2_small</summary>

```text
depth advice : 2 hidden layer(s) - rule at line 10 assigns an arithmetic expression; fire bit * value needs the bit first (one more layer)
lower bound  : last hidden layer needs >= 2 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 2 neurons (proven) - output rank
upper bound  : compiler gives 26 neurons [8, 4, 7, 7] (plain compiler: 26 in 4 hidden layers)
```

</details>

<details>
<summary>pin_attempt_lock</summary>

```text
depth advice : 2 hidden layer(s) - rule at line 9 assigns an arithmetic expression; fire bit * value needs the bit first (one more layer)
lower bound  : last hidden layer needs >= 3 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 3 neurons (proven) - output rank
upper bound  : compiler gives 28 neurons [7, 7, 6, 8] (plain compiler: 28 in 4 hidden layers)
```

</details>

<details>
<summary>sample_staleness</summary>

```text
depth advice : 2 hidden layer(s) - rule at line 8 assigns an arithmetic expression; fire bit * value needs the bit first (one more layer)
lower bound  : last hidden layer needs >= 2 neurons, any depth (affine rank of the output table)
lower bound  : 1 hidden layer needs >= 2 neurons (proven) - output rank
upper bound  : compiler gives 14 neurons [4, 4, 6] (plain compiler: 14 in 3 hidden layers)
```

</details>

### 2차 후속 조치 (사람 + Claude)
- **기호적 검증 300초 초과 → 해결.** ReLU마다 켜짐 변수를 두고, 출력 칸·방향·발동 규칙별로 나눠 묻도록 바꿨다.
  전체 범위 `fleet_load_balance_v2` 0.2초, `live_balance_quota_v2` 0.6초, `adaptive_retransmit_v2` 0.2초, `parcel_volume_tariff_v2` 0.1초에 `VERIFIED (symbolic)`.
- **`plan` 5분 초과 → 해결.** 1층 하한 계산이 큰 범위의 모든 값을 훑던 것을 연속 구간 창(최대 2,000개)으로 제한했다(하한은 그대로 유효). 위 네 문제 3~9초.
- ~~남은 과제: 산술 문법을 최적화 컴파일러가 다루지 못함~~ → 지원함([design.md §3.6의 12](../docs/design.md)). 기존 / 최적화 뉴런:
  PIN 잠금 28 / 10, 표본 누락 14 / 4, 차량 배차 17 / 7, 잔액 한도 26 / 9, 배송 요금 부분판 26 / 10, 적응형 재전송 37 / 20. 모두 검증(큰 것은 기호적 증명) 통과.

## 3차: 산술 새 문제 (TASK3)

경우의 수는 모든 입력과 상태 값의 조합이다. 검증과 시간 열은 기존 → 최적화 순서이며 시간 열의 마지막 값은 `plan`이다. 층은 최적화 망의 은닉층과 층별 뉴런 수다. 여러 문제를 병행 실행해 시작부터 종료까지 경과 시간을 쟀다.

| 문제 | 분야 | 분류 | 쓴 산술 기능 | 부족 기능 | 경우의 수 | 기존 뉴런 | 최적화 뉴런 | shrink 뉴런 | 층 | 검증 | 시간(verify / plan) | 시나리오 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [arcade_combo](problems/arcade_combo/problem.md) | 게임 | C | 콤보 상태, 오차 비교, 점수식 | — | 882 | 26 | 12 | — (300초 제한) | 2 (5+7) | `VERIFIED` / `VERIFIED` | 0.39초 / 2.06초 / 2.06초 | 6/6 `network agrees` |
| [arena_shield](problems/arena_shield/problem.md) | 게임 | C | 충전·대기 상태, 공격력 비교, 피해식 | — | 2,535 | 31 | 18 | — (300초 제한) | 2 (10+8) | `VERIFIED` / `VERIFIED` | 0.34초 / 2.91초 / 4.83초 | 6/6 `network agrees` |
| [filter_backwash](problems/filter_backwash/problem.md) | 기기 제어 | C | 오염·수량 상태, 역세수 비교, 정수 배율 | — | 23,250 | 36 | 22 | — (300초 제한) | 2 (8+14) | `VERIFIED` / `VERIFIED` | 1.48초 / 5.31초 / 5.84초 | 6/6 `network agrees` |
| [lift_regen](problems/lift_regen/problem.md) | 기기 제어 | A | 에너지 상태, 회수·수요 비교, 전력·폐열식 | — | 24,002,800,100,001 | 36 | 9 | — (백만 초과) | 2 (5+4) | `VERIFIED (symbolic)` / `VERIFIED (symbolic)` | 0.95초 / 3.49초 / 21.53초 | 6/6 `network agrees` |
| [stock_reservation](problems/stock_reservation/problem.md) | 업무 규칙 | C | 재고·예약 상태, 수량 비교, 가용 재고식 | — | 44,100 | 101 | 39 | — (300초 제한) | 2 (13+26) | `VERIFIED` / `VERIFIED` | 2.56초 / 8.27초 / 13.64초 | 6/6 `network agrees` |
| [loyalty_redemption](problems/loyalty_redemption/problem.md) | 업무 규칙 | C | 포인트 상태, 결제액 비교, 현금 차액식 | — | 2,952 | 33 | 11 | — (300초 제한) | 2 (5+6) | `VERIFIED` / `VERIFIED` | 2.42초 / 8.13초 / 8.05초 | 6/6 `network agrees` |
| [receive_credit](problems/receive_credit/problem.md) | 통신 | C | 큐 길이 상태, 소비량 비교, 광고 윈도우식 | 인덱스 저장/배열 | 4,913 | 32 | 17 | — (300초 제한) | 2 (7+10) | `VERIFIED` / `VERIFIED` | 2.14초 / 7.42초 / 8.47초 | 5/5 `network agrees` |
| [telemetry_bucket](problems/telemetry_bucket/problem.md) | 통신 | C | 토큰 상태, 메시지 비용 비교, 보충·차감식 | — | 8,064 | 35 | 15 | — (300초 제한) | 2 (7+8) | `VERIFIED` / `VERIFIED` | 3.47초 / 11.72초 / 13.53초 | 6/6 `network agrees` |
| [axle_load_ticket](problems/axle_load_ticket/problem.md) | 교통·물류 | A | 실측 합계 비교, 표기·초과 중량식 | — | 27,002,700,090,001 | 20 | 5 | — (백만 초과) | 1 (5) | `VERIFIED (symbolic)` / `VERIFIED (symbolic)` | 108.17초 / 6.83초 / 34.45초 | 5/5 `network agrees` |
| [margin_collateral](problems/margin_collateral/problem.md) | 금융 | B | 배율 비교, 증거금 부족액식 | 변수 곱셈, 나눗셈 및 반올림 | 1,800,090,001 | 8 | 4 | — (백만 초과) | 1 (4) | `VERIFIED (symbolic)` / `VERIFIED (symbolic)` | 2.73초 / 56.66초 / 20.55초 | 5/5 `network agrees` |
| [noise_dose_log](problems/noise_dose_log/problem.md) | 안전 | C | 소음량 상태, 누적 한도 비교, 잔여량식 | — | 153,720 | 23 | 12 | — (300초 제한) | 2 (7+5) | `VERIFIED` / `VERIFIED` | 6.17초 / 8.91초 / 10.44초 | 6/6 `network agrees` |
| [cold_chain_handoff](problems/cold_chain_handoff/problem.md) | 교통·물류 | C | 노출·운송시간 상태, 온도 비교, 누적식 | 변수 곱셈 | 173,166 | 54 | 18 | — (300초 제한) | 2 (10+8) | `VERIFIED` / `VERIFIED` | 5.75초 / 10.58초 / 11.36초 | 6/6 `network agrees` |

### 분류와 언어 범위

- 분류 A 2 · B 1 · B' 0 · C 9 · D 0. 규모 제한에 걸린 문제는 C로 집계했다.
- 부족 기능은 변수 곱셈 2건, 인덱스 저장/배열 1건, 나눗셈 및 반올림 1건 순이다. 일부만 표현한 문제의 범위는 각 명세와 `// NEEDS:`에 적었다.
- 큰 범위 3개는 기존·최적화 모두 기호적 검증을 사용했다. 정수 상태가 2개 이상인 문제는 `arena_shield`, `filter_backwash`, `stock_reservation`, `cold_chain_handoff`이고, `stock_reservation`은 규칙도 9개다(`else` 포함).
- 원래 기반 Python 경로에 접근할 수 없어 `.venv/pyvenv.cfg`의 `home`을 로컬 Python 3.10.15로 임시 변경했다. 작업 뒤 원본과 직접 바이트를 비교했고 SHA-256 `D33F48E16BED0ED268B0D6C78859EBED337E3C266C6F91161B12CCAEF97AD3E3`도 일치했다.

### 최적화 뉴런 비율이 가장 높은 세 문제

- `filter_backwash` 22/36 (61.1%). `plan`의 한 은닉층 하한은 5개다. 여과·보충·역세에서 상태 두 개의 갱신 여부가 달라지고, 역세 승인에는 두 조건과 오염량의 하한 포화가 붙는다. 마지막 은닉층 하한 5에 비해 실제 마지막 층은 14개다.
- `arena_shield` 18/31 (58.1%). `plan`의 한 은닉층 하한은 3개다. 피격 시의 차액, 재충전의 상한, 대기 카운터의 하한을 우선순위에 맞게 처리하면서 상태별 유지도 계산한다. 마지막 은닉층 하한 3에 비해 실제 마지막 층은 8개다.
- `receive_credit` 17/32 (53.1%). `plan`의 한 은닉층 하한은 4개다. 기존 큐의 완전 소진, 배치 전량 거절, 광고 윈도우 포화를 서로 다른 구간에서 처리한다. 한 층만 쓸 때의 굴곡 하한은 4개이고, 두 층 구성의 마지막 층 하한은 3개인 데 비해 실제 마지막 층은 10개다.

비교에 쓴 하한은 한 은닉층을 쓰는 망 또는 모든 깊이의 마지막 층에 적용된다. 규칙 구성에 따른 설명은 측정한 비율에 대한 해석이다.

### 1분 이상 걸린 단계

- `noise_dose_log`의 `shrink` 명령을 300초에 중단했다. 입력 소음량 0~20·한도 1~60, 누적량 0~60. 입력 3개, 상태 1개, 규칙 3개.
- `telemetry_bucket`의 `shrink` 명령을 300초에 중단했다. 입력 보충 0~7·비용 1~24, 토큰 0~20. 입력 3개, 상태 1개, 규칙 4개.
- `filter_backwash`의 `shrink` 명령을 300초에 중단했다. 입력 물량 1~10, 오염 0~30, 역세수 0~24. 입력 2개, 상태 2개, 규칙 4개.
- `stock_reservation`의 `shrink` 명령을 300초에 중단했다. 입력 요청량 1~20, 실물·예약 각각 0~20. 입력 2개, 상태 2개, 규칙 9개.
- `arcade_combo`의 `shrink` 명령을 300초에 중단했다. 입력 두 범위 0~6, 콤보 0~8. 입력 3개, 상태 1개, 규칙 4개.
- `arena_shield`의 `shrink` 명령을 300초에 중단했다. 입력 공격력·충전량 0~12, 방패 0~12, 대기 0~4. 입력 2개, 상태 2개, 규칙 4개.
- `loyalty_redemption`의 `shrink` 명령을 300초에 중단했다. 입력 거래액 1~24, 포인트 0~40. 입력 2개, 상태 1개, 규칙 4개.
- `receive_credit`의 `shrink` 명령을 300초에 중단했다. 입력 도착·소비와 큐 각각 0~16. 입력 2개, 상태 1개, 규칙 3개.
- `cold_chain_handoff`의 `shrink` 명령을 300초에 중단했다. 입력 온도 −3~15·허용치 2~8, 노출 0~30, 운송시간 0~20. 입력 3개, 상태 2개, 규칙 6개.
- `axle_load_ticket`의 `verify --plain` 명령에 108.17초가 걸렸다(CP-SAT 107.4초). 두 축 각각 0~30,000kg, 등록 한도 10,000~40,000kg. 입력 3개, 상태 0개, 규칙 2개.

### 포화 전에 따로 판정한 경우

- `stock_reservation`은 입고 한도를 넘으면 전량 반려하고 재고를 유지한다. 가용 수량 표시에는 상한 9를 적용한다.
- `receive_credit`은 소비 뒤 새 배치가 큐 용량을 넘으면 일괄 거절한다. 윈도우 광고에는 상한 12를 적용한다.
- `telemetry_bucket`은 보충 직후 토큰을 20으로 제한한 값으로 비용을 판정한다. 상한을 적용하기 전에는 비용을 충족할 수 있는 틱도 거절한다.
- `lift_regen`은 버퍼 저장량을 포화시키기 전에 초과분을 계산해 폐열로 집계한다. `axle_load_ticket`은 표시를 40,000kg으로 제한하기 전에 실측값으로 초과량을 판정한다.

### check, run 및 shrink 시간

경우의 수가 100만 이하인 문제에는 `shrink <파일> --no-pool -o <저장소 밖 임시 파일>`을 실행했다. 최종 뉴런 수는 명령의 `smallest` 출력에서 확인한다.

| 문제 | check | run | shrink | shrink 결과 |
|---|---|---|---|---|
| `arcade_combo` | 0.36초 | 2.00초 | 300초 제한 | 마지막 출력 stage 2: exact search, 1 hidden layer, n = 2..12, &#124;W1&#124; <= 100, &#124;W2&#124; <= 2 |
| `arena_shield` | 0.30초 | 4.55초 | 300초 제한 | 마지막 출력 stage 2a: exhaustive check (small domain), n in [3, 4], &#124;W1&#124; <= 3, any real output weights |
| `filter_backwash` | 0.80초 | 6.44초 | 300초 제한 | 마지막 출력 stage 2: exact search, 1 hidden layer, n = 5..12, &#124;W1&#124; <= 100, &#124;W2&#124; <= 2 |
| `lift_regen` | 0.64초 | 11.41초 | — | 백만 초과 |
| `stock_reservation` | 0.86초 | 9.61초 | 300초 제한 | 마지막 출력 stage 2: exact search, 1 hidden layer, n = 4..12, &#124;W1&#124; <= 100, &#124;W2&#124; <= 2 |
| `loyalty_redemption` | 2.83초 | 8.78초 | 300초 제한 | 마지막 출력 stage 2a: exhaustive check (small domain), n in [3, 4], &#124;W1&#124; <= 3, any real output weights |
| `receive_credit` | 2.28초 | 9.16초 | 300초 제한 | 마지막 출력 stage 2: exact search, 1 hidden layer, n = 4..12, &#124;W1&#124; <= 100, &#124;W2&#124; <= 2 |
| `telemetry_bucket` | 2.42초 | 13.09초 | 300초 제한 | 마지막 출력 stage 2: exact search, 1 hidden layer, n = 3..12, &#124;W1&#124; <= 100, &#124;W2&#124; <= 2 |
| `axle_load_ticket` | 3.17초 | 15.39초 | — | 백만 초과 |
| `margin_collateral` | 5.23초 | 9.97초 | — | 백만 초과 |
| `noise_dose_log` | 4.70초 | 6.28초 | 300초 제한 | 마지막 출력 stage 2: exact search, 1 hidden layer, n = 3..11, &#124;W1&#124; <= 100, &#124;W2&#124; <= 2 |
| `cold_chain_handoff` | 1.20초 | 6.34초 | 300초 제한 | 마지막 출력 stage 2: exact search, 1 hidden layer, n = 3..12, &#124;W1&#124; <= 100, &#124;W2&#124; <= 2 |

### 시나리오 재현

12개 시나리오의 69스텝 중 69스텝에서 `network agrees`를 확인했다. 각 명세에서 손으로 계산한 출력과 다음 상태를 대조했다.

<details>
<summary>arcade_combo · 6/6 일치</summary>

①·③·⑤에서 등호 판정, ④·⑤에서 점수의 상한 30, ⑤에서 콤보 10 → 8, ⑥에서 콤보 초기화를 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/arcade_combo/arcade_combo.gn event=note,error_frames=1,tolerance=1 event=note,error_frames=0,tolerance=1 event=note,error_frames=1,tolerance=1 event=note,error_frames=0,tolerance=1 event=note,error_frames=1,tolerance=1 event=note,error_frames=2,tolerance=1
```

```text
step 1: in[event=note, error_frames=1, tolerance=1] state[combo=0]
   -> out[points=5] next[combo=2]  network agrees
step 2: in[event=note, error_frames=0, tolerance=1] state[combo=2]
   -> out[points=20] next[combo=4]  network agrees
step 3: in[event=note, error_frames=1, tolerance=1] state[combo=4]
   -> out[points=25] next[combo=6]  network agrees
step 4: in[event=note, error_frames=0, tolerance=1] state[combo=6]
   -> out[points=30] next[combo=8]  network agrees
step 5: in[event=note, error_frames=1, tolerance=1] state[combo=8]
   -> out[points=30] next[combo=8]  network agrees
step 6: in[event=note, error_frames=2, tolerance=1] state[combo=8]
   -> out[points=0] next[combo=0]  network agrees
```

</details>

<details>
<summary>arena_shield · 6/6 일치</summary>

① 충전량 16 → 12, ② 대기 −1 → 0, ③ 충전량과 공격력 12가 같을 때 피해 0을 확인했다. ④ 부족분 3이 피해로 나왔고 ⑤ 충전 요청은 대기로 처리됐다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/arena_shield/arena_shield.gn event=recharge,amount=4 event=idle,amount=0 event=hit,amount=12 event=hit,amount=3 event=recharge,amount=12 event=idle,amount=0
```

```text
step 1: in[event=recharge, amount=4] state[energy=12, cooldown=0]
   -> out[damage=0] next[energy=12, cooldown=0]  network agrees
step 2: in[event=idle, amount=0] state[energy=12, cooldown=0]
   -> out[damage=0] next[energy=12, cooldown=0]  network agrees
step 3: in[event=hit, amount=12] state[energy=12, cooldown=0]
   -> out[damage=0] next[energy=0, cooldown=4]  network agrees
step 4: in[event=hit, amount=3] state[energy=0, cooldown=4]
   -> out[damage=3] next[energy=0, cooldown=4]  network agrees
step 5: in[event=recharge, amount=12] state[energy=0, cooldown=4]
   -> out[damage=0] next[energy=0, cooldown=3]  network agrees
step 6: in[event=idle, amount=0] state[energy=0, cooldown=3]
   -> out[damage=0] next[energy=0, cooldown=2]  network agrees
```

</details>

<details>
<summary>filter_backwash · 6/6 일치</summary>

③ 오염량 19에서 역세수 10을 사용해 오염량 −1 → 0, ⑥ 역세수와 요청량이 모두 2일 때 승인해 잔량 0을 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/filter_backwash/filter_backwash.gn event=filter,units=9 event=filter,units=10 event=backwash,units=10 event=filter,units=10 event=filter,units=10 event=backwash,units=2
```

```text
step 1: in[event=filter, units=9] state[loading=0, reserve=12]
   -> out[used=0, result=normal] next[loading=9, reserve=12]  network agrees
step 2: in[event=filter, units=10] state[loading=9, reserve=12]
   -> out[used=0, result=normal] next[loading=19, reserve=12]  network agrees
step 3: in[event=backwash, units=10] state[loading=19, reserve=12]
   -> out[used=10, result=washed] next[loading=0, reserve=2]  network agrees
step 4: in[event=filter, units=10] state[loading=0, reserve=2]
   -> out[used=0, result=normal] next[loading=10, reserve=2]  network agrees
step 5: in[event=filter, units=10] state[loading=10, reserve=2]
   -> out[used=0, result=normal] next[loading=20, reserve=2]  network agrees
step 6: in[event=backwash, units=2] state[loading=20, reserve=2]
   -> out[used=2, result=washed] next[loading=16, reserve=0]  network agrees
```

</details>

<details>
<summary>lift_regen · 6/6 일치</summary>

① 외부 전력 20,000, ⑤ 저장 80,000 → 60,000 및 폐열 20,000, ⑥ 회수량과 수요가 같은 틱의 버퍼 유지를 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/lift_regen/lift_regen.gn recovered=0,demand=20000 recovered=20000,demand=0 recovered=20000,demand=0 recovered=20000,demand=0 recovered=20000,demand=0 recovered=12000,demand=12000
```

```text
step 1: in[recovered=0, demand=20000] state[stored=0]
   -> out[grid=20000, dissipated=0] next[stored=0]  network agrees
step 2: in[recovered=20000, demand=0] state[stored=0]
   -> out[grid=0, dissipated=0] next[stored=20000]  network agrees
step 3: in[recovered=20000, demand=0] state[stored=20000]
   -> out[grid=0, dissipated=0] next[stored=40000]  network agrees
step 4: in[recovered=20000, demand=0] state[stored=40000]
   -> out[grid=0, dissipated=0] next[stored=60000]  network agrees
step 5: in[recovered=20000, demand=0] state[stored=60000]
   -> out[grid=0, dissipated=20000] next[stored=60000]  network agrees
step 6: in[recovered=12000, demand=12000] state[stored=60000]
   -> out[grid=0, dissipated=0] next[stored=60000]  network agrees
```

</details>

<details>
<summary>stock_reservation · 6/6 일치</summary>

① 실물 20·표시 9, ② 초과 입고 전량 반려, ③·④ 가용량·예약량과 같은 수량 승인, ⑤·⑥ 부족 수량 반려를 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/stock_reservation/stock_reservation.gn event=receive,units=20 event=receive,units=1 event=reserve,units=20 event=ship,units=20 event=reserve,units=1 event=cancel,units=1
```

```text
step 1: in[event=receive, units=20] state[stock=0, held=0]
   -> out[accepted=true, available=9] next[stock=20, held=0]  network agrees
step 2: in[event=receive, units=1] state[stock=20, held=0]
   -> out[accepted=false, available=9] next[stock=20, held=0]  network agrees
step 3: in[event=reserve, units=20] state[stock=20, held=0]
   -> out[accepted=true, available=0] next[stock=20, held=20]  network agrees
step 4: in[event=ship, units=20] state[stock=20, held=20]
   -> out[accepted=true, available=0] next[stock=0, held=0]  network agrees
step 5: in[event=reserve, units=1] state[stock=0, held=0]
   -> out[accepted=false, available=0] next[stock=0, held=0]  network agrees
step 6: in[event=cancel, units=1] state[stock=0, held=0]
   -> out[accepted=false, available=0] next[stock=0, held=0]  network agrees
```

</details>

<details>
<summary>loyalty_redemption · 6/6 일치</summary>

① 적립 48 → 40, ③ 잔여 16과 결제액 16이 같을 때 전액 포인트 결제, ④ 현금 5 청구, ⑥ 일괄 만료를 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/loyalty_redemption/loyalty_redemption.gn event=earn,amount=24 event=redeem,amount=24 event=redeem,amount=16 event=redeem,amount=5 event=earn,amount=7 event=expire,amount=1
```

```text
step 1: in[event=earn, amount=24] state[points=0]
   -> out[cash_due=0, spent=0] next[points=40]  network agrees
step 2: in[event=redeem, amount=24] state[points=40]
   -> out[cash_due=0, spent=24] next[points=16]  network agrees
step 3: in[event=redeem, amount=16] state[points=16]
   -> out[cash_due=0, spent=16] next[points=0]  network agrees
step 4: in[event=redeem, amount=5] state[points=0]
   -> out[cash_due=5, spent=0] next[points=0]  network agrees
step 5: in[event=earn, amount=7] state[points=0]
   -> out[cash_due=0, spent=0] next[points=14]  network agrees
step 6: in[event=expire, amount=1] state[points=14]
   -> out[cash_due=0, spent=0] next[points=0]  network agrees
```

</details>

<details>
<summary>receive_credit · 5/5 일치</summary>

② 초과 배치 전량 거절, ③ 비운 두 칸에 두 프레임 수락, ④ 큐 길이와 소비량이 같은 경우 및 광고 여유 15 → 12, ⑤ 초과 소비와 광고 여유 16 → 12를 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/receive_credit/receive_credit.gn arrived=16,consumed=0 arrived=1,consumed=0 arrived=2,consumed=2 arrived=1,consumed=16 arrived=0,consumed=4
```

```text
step 1: in[arrived=16, consumed=0] state[queued=0]
   -> out[credit=0, accepted=true] next[queued=16]  network agrees
step 2: in[arrived=1, consumed=0] state[queued=16]
   -> out[credit=0, accepted=false] next[queued=16]  network agrees
step 3: in[arrived=2, consumed=2] state[queued=16]
   -> out[credit=0, accepted=true] next[queued=16]  network agrees
step 4: in[arrived=1, consumed=16] state[queued=16]
   -> out[credit=12, accepted=true] next[queued=1]  network agrees
step 5: in[arrived=0, consumed=4] state[queued=1]
   -> out[credit=12, accepted=true] next[queued=0]  network agrees
```

</details>

<details>
<summary>telemetry_bucket · 6/6 일치</summary>

③ 보충 직후 토큰과 비용이 20으로 같아서 전송했다. ⑥ 보충 결과 21 → 20이며 비용 21인 메시지를 거절했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/telemetry_bucket/telemetry_bucket.gn pending=false,refill=7,cost=1 pending=false,refill=7,cost=1 pending=true,refill=6,cost=20 pending=false,refill=7,cost=1 pending=false,refill=7,cost=1 pending=true,refill=7,cost=21
```

```text
step 1: in[pending=false, refill=7, cost=1] state[tokens=0]
   -> out[sent=false] next[tokens=7]  network agrees
step 2: in[pending=false, refill=7, cost=1] state[tokens=7]
   -> out[sent=false] next[tokens=14]  network agrees
step 3: in[pending=true, refill=6, cost=20] state[tokens=14]
   -> out[sent=true] next[tokens=0]  network agrees
step 4: in[pending=false, refill=7, cost=1] state[tokens=0]
   -> out[sent=false] next[tokens=7]  network agrees
step 5: in[pending=false, refill=7, cost=1] state[tokens=7]
   -> out[sent=false] next[tokens=14]  network agrees
step 6: in[pending=true, refill=7, cost=21] state[tokens=14]
   -> out[sent=false] next[tokens=20]  network agrees
```

</details>

<details>
<summary>axle_load_ticket · 5/5 일치</summary>

①·⑤ 합계와 등록 한도가 같아 통과했다. ② 실측 60,000kg은 40,000kg으로 표시됐고 초과량 20,000kg은 그대로 기록됐다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/axle_load_ticket/axle_load_ticket.gn front=15000,rear=15000,legal_total=30000 front=30000,rear=30000,legal_total=40000 front=10000,rear=8000,legal_total=17000 front=8000,rear=10000,legal_total=20000 front=20000,rear=20000,legal_total=40000
```

```text
step 1: in[front=15000, rear=15000, legal_total=30000] state[]
   -> out[printed_total=30000, excess=0, pass=true] next[]  network agrees
step 2: in[front=30000, rear=30000, legal_total=40000] state[]
   -> out[printed_total=40000, excess=20000, pass=false] next[]  network agrees
step 3: in[front=10000, rear=8000, legal_total=17000] state[]
   -> out[printed_total=18000, excess=1000, pass=false] next[]  network agrees
step 4: in[front=8000, rear=10000, legal_total=20000] state[]
   -> out[printed_total=18000, excess=0, pass=true] next[]  network agrees
step 5: in[front=20000, rear=20000, legal_total=40000] state[]
   -> out[printed_total=40000, excess=0, pass=true] next[]  network agrees
```

</details>

<details>
<summary>margin_collateral · 5/5 일치</summary>

① 인정액과 요구액이 같아 미알림, ② 1단위 미달로 알림, ③ 부족액 30,000 → 표시 10,000을 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/margin_collateral/margin_collateral.gn collateral_lots=20000,required_units=40000 collateral_lots=20000,required_units=40001 collateral_lots=10000,required_units=50000 collateral_lots=20000,required_units=39999 collateral_lots=0,required_units=0
```

```text
step 1: in[collateral_lots=20000, required_units=40000] state[]
   -> out[notify=false, shortfall_display=0] next[]  network agrees
step 2: in[collateral_lots=20000, required_units=40001] state[]
   -> out[notify=true, shortfall_display=1] next[]  network agrees
step 3: in[collateral_lots=10000, required_units=50000] state[]
   -> out[notify=true, shortfall_display=10000] next[]  network agrees
step 4: in[collateral_lots=20000, required_units=39999] state[]
   -> out[notify=false, shortfall_display=0] next[]  network agrees
step 5: in[collateral_lots=0, required_units=0] state[]
   -> out[notify=false, shortfall_display=0] next[]  network agrees
```

</details>

<details>
<summary>noise_dose_log · 6/6 일치</summary>

②·③ 누적량과 한도가 같은 틱에 알림이 켜졌고 ④ 누적 80 → 60, ⑤ 초기화가 측정값보다 우선함을 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/noise_dose_log/noise_dose_log.gn reset=false,dose=20,allowance=40 reset=false,dose=20,allowance=40 reset=false,dose=20,allowance=60 reset=false,dose=20,allowance=60 reset=true,dose=10,allowance=25 reset=false,dose=0,allowance=1
```

```text
step 1: in[reset=false, dose=20, allowance=40] state[total=0]
   -> out[alert=false, remaining=20] next[total=20]  network agrees
step 2: in[reset=false, dose=20, allowance=40] state[total=20]
   -> out[alert=true, remaining=0] next[total=40]  network agrees
step 3: in[reset=false, dose=20, allowance=60] state[total=40]
   -> out[alert=true, remaining=0] next[total=60]  network agrees
step 4: in[reset=false, dose=20, allowance=60] state[total=60]
   -> out[alert=true, remaining=0] next[total=60]  network agrees
step 5: in[reset=true, dose=10, allowance=25] state[total=60]
   -> out[alert=false, remaining=25] next[total=0]  network agrees
step 6: in[reset=false, dose=0, allowance=1] state[total=0]
   -> out[alert=false, remaining=1] next[total=0]  network agrees
```

</details>

<details>
<summary>cold_chain_handoff · 6/6 일치</summary>

① 온도와 허용치가 같은 틱에 노출 0, ④ 초과도·분 39 → 30과 인수 보류, ⑤ 보류 유지와 ⑥ 초기화를 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/cold_chain_handoff/cold_chain_handoff.gn restart=false,temp=4,limit_temp=4 restart=false,temp=15,limit_temp=2 restart=false,temp=15,limit_temp=2 restart=false,temp=15,limit_temp=2 restart=false,temp=0,limit_temp=2 restart=true,temp=15,limit_temp=2
```

```text
step 1: in[restart=false, temp=4, limit_temp=4] state[exposure=0, age=0]
   -> out[hold=false] next[exposure=0, age=1]  network agrees
step 2: in[restart=false, temp=15, limit_temp=2] state[exposure=0, age=1]
   -> out[hold=false] next[exposure=13, age=2]  network agrees
step 3: in[restart=false, temp=15, limit_temp=2] state[exposure=13, age=2]
   -> out[hold=false] next[exposure=26, age=3]  network agrees
step 4: in[restart=false, temp=15, limit_temp=2] state[exposure=26, age=3]
   -> out[hold=true] next[exposure=30, age=4]  network agrees
step 5: in[restart=false, temp=0, limit_temp=2] state[exposure=30, age=4]
   -> out[hold=true] next[exposure=30, age=5]  network agrees
step 6: in[restart=true, temp=15, limit_temp=2] state[exposure=30, age=5]
   -> out[hold=false] next[exposure=0, age=0]  network agrees
```

</details>

### 3차 후속 조치 (사람 + Claude)
- D(버그) 0건 확인. 12문제 모두 양쪽 컴파일러 검증 통과, 최적화 컴파일러가 뉴런을 크게 줄였다(기존 435 → 최적화 182, 12문제 합, 약 58%).
- **`shrink` 300초 초과 9건 → 대응.** 정확 탐색이 은닉 크기마다 최대 120초를 써서 크기 10개면 20분까지 걸렸다.
  `shrink --budget 초`(기본 600)를 추가해 2~4단계 전체 시간을 제한하고, 그때까지 찾은 가장 작은 망을 남긴다.
  예: `telemetry_bucket`을 `--budget 120`으로 122초에 끝냄(14개, 전수 검증).
- **`axle_load_ticket`의 `verify --plain` 108초**: 단독 실행에서는 0.7~6.3초였다. 여러 명령을 함께 돌릴 때 CP-SAT(8 워커)가 CPU를 나눠 쓰며 느려진 것으로 본다.


## 4차: 곱셈·나눗셈 (TASK4)

경우의 수는 선언된 입력과 상태 값의 조합이다. 층은 `plan`의 은닉층 개수와 층별 폭이다. 시간은 명령을 하나씩 실행한 벽시계 초이며, `compile --plain` → `verify --plain` / `verify` → `plan` 순이다. 곱과 나눗셈을 쓰는 모델은 기본 검증 경로에서도 기존 컴파일러의 망을 사용한다.

| 문제 | 새/다시 | 분류 | 쓴 기능 | 남은 부족 기능 | 경우의 수 | 기존 뉴런 | 층 | 검증 | 시간(compile / verify / plan) | 시나리오 |
|---|---|---|---|---|---|---|---|---|---|---|
| [`parcel_volume_tariff_v3`](problems/parcel_volume_tariff/parcel_volume_tariff_v3.gn) | 다시 | C | 변수 곱, 두 중량 올림, 최댓값 비교 | 세 변수 곱 (바닥 면적은 접수 시스템에서 계산) | 480,000,000,000 | — | — | 컴파일 오류 / 컴파일 오류 | 0.219 / (0.219 / 0.203) / 10.390 | 0/5 (컴파일 오류) |
| [`parcel_volume_tariff_v3_small`](problems/parcel_volume_tariff/parcel_volume_tariff_v3_small.gn) | 축소 | B' | 변수 곱, 두 중량 올림, 최댓값 비교 | 세 변수 곱 (바닥 면적 입력으로 우회) | 60,000,000 | 107 | 7 (31+31+7+9+10+11+8) | `VERIFIED (symbolic)` / `VERIFIED (symbolic)` | 0.203 / (0.922 / 0.906) / 9.188 | 6/6 `network agrees` |
| [`margin_collateral_v3`](problems/margin_collateral/margin_collateral_v3.gn) | 다시 | C | 변동 인정률 곱, 정수 반올림, 부족액 포화 | — | 18,002,700,100,001 | — | — | 컴파일 오류 / 컴파일 오류 | 0.219 / (0.188 / 0.218) / 7.000 | 0/6 (컴파일 오류) |
| [`margin_collateral_v3_small`](problems/margin_collateral/margin_collateral_v3_small.gn) | 축소 | A | 변동 인정률 곱, 정수 반올림, 부족액 포화 | — | 220,132 | 98 | 5 (3+3+43+45+4) | `VERIFIED` / `VERIFIED` | 0.234 / (3.078 / 3.062) / 4.766 | 6/6 `network agrees` |
| [`cold_chain_handoff_v3`](problems/cold_chain_handoff/cold_chain_handoff_v3.gn) | 다시 | A | 온도차 × 가변 시간, 정수 상태 포화 | — | 10,389,960 | 226 | 7 (36+35+37+34+34+34+16) | `VERIFIED (symbolic)` / `VERIFIED (symbolic)` | 0.203 / (1.594 / 1.531) / 3.281 | 6/6 `network agrees` |
| [`laundry_dose_pump`](problems/laundry_dose_pump/laundry_dose_pump.gn) | 새 | A | 무게 × 단위 투입량, 올림, 펌프 상한 | — | 1,460 | 1,103 | 6 (11+11+356+358+361+6) | `VERIFIED` / `VERIFIED` | 0.281 / (0.859 / 0.859) / 0.360 | 6/6 `network agrees` |
| [`rail_encoder_bin`](problems/rail_encoder_bin/rail_encoder_bin.gn) | 새 | A | 음수 내림, 표시 양끝 포화 | — | 2,501 | 93 | 5 (20+24+21+23+5) | `VERIFIED` / `VERIFIED` | 0.203 / (0.250 / 0.234) / 3.141 | 6/6 `network agrees` |
| [`market_stall_rental`](problems/market_stall_rental/market_stall_rental.gn) | 새 | A | 수량 × 단가, 보증금 상한 | — | 420,012 | 40 | 3 (13+13+14) | `VERIFIED` / `VERIFIED` | 0.219 / (3.938 / 3.766) / 4.671 | 6/6 `network agrees` |
| [`booklet_imposition`](problems/booklet_imposition/booklet_imposition.gn) | 새 | A | 장수 올림, 급지함 상한 | — | 384 | 586 | 4 (190+192+196+8) | `VERIFIED` / `VERIFIED` | 0.219 / (0.282 / 0.281) / 0.281 | 6/6 `network agrees` |
| [`seed_tray_loading`](problems/seed_tray_loading/seed_tray_loading.gn) | 새 | A | 행 × 열, 부족량 비교, 여유분 포화 | — | 423,729 | 107 | 5 (25+25+27+27+3) | `VERIFIED` / `VERIFIED` | 0.203 / (5.063 / 5.062) / 6.141 | 6/6 `network agrees` |

- **D(버그 의심) 0건.** 망을 생성한 8개 파일은 두 검증을 모두 통과했다. 48개 시나리오 스텝에서 `network agrees`를 확인했고 출력과 다음 상태가 수계산과 일치했다.
- **8문제 기준** A 6개, B 0개, B' 0개, C 2개, D 0개. 별도로 측정한 축소판은 A 1개와 B' 1개다. 배송 요금은 전체 범위 부분 구현도 규모 제한에 걸려 C로 집계했다.
- **남은 언어 기능** 세 변을 한 항에서 곱하는 기능 1건(배송 요금). 접수 시스템이 원래 1~200cm인 두 변의 곱을 바닥 면적으로 넘긴다. 배송 요금의 경우의 수는 선언된 면적·높이·중량·오지 여부를 기준으로 센 값이다.
- **5분 제한** 중단된 명령은 0개다. 전체 범위판 2개는 1,000단계 제한에서 컴파일이 중단됐다. 두 파일의 `check`는 통과했고 두 검증, `plan`, `compile --plain`, `run`에서 각각 같은 컴파일 오류를 확인했다.
- **실행 환경** 연결이 끊긴 `.venv/pyvenv.cfg`의 `home`을 로컬 Python 3.10.15로 임시 연결해 `.venv/Scripts/python`으로 실행했다. 기존 NumPy 2.2.6과 OR-Tools 9.15.6755를 사용했다. 측정 후 설정 원본과 직접 바이트를 비교했고 SHA-256 `D33F48E16BED0ED268B0D6C78859EBED337E3C266C6F91161B12CCAEF97AD3E3`도 일치했다.

### 전체 범위 제한과 축소 범위

- 배송 요금은 바닥 면적 1~40,000cm², 높이 1~200cm, 실측 1~30,000g을 사용한다. 최대 부피 중량 1,600kg까지 몫이 1,599번 바뀐다. 축소판은 바닥 면적 1~400cm², 높이 1~25cm, 실측 1~3,000g을 사용한다.
  ```text
  error: division by 5000: 1599 steps (more than 1000)
  ```
- 증거금은 묶음의 액면가 4단위와 기존 묶음·요구액 범위를 유지했다. 상품별 인정률은 0~10,000bp로 받아 인정 담보 합계를 정산 단위의 정수로 반올림한다. 축소판은 최대 10묶음, 요구액 최대 10,005단위, 인정률 5,249~5,250bp를 사용한다.
  ```text
  error: collateral_lots*recognition_bp: both ranges are wider than 1000 values
  ```
- 냉장 운송에서 표본 간격은 1~60분의 정수이며 새 표본 온도를 직전 간격에 적용한다고 가정했다. 온도 초과분에 간격을 곱해 누적하며, 운송 시간과 노출 표시의 기존 한도 20분·30도·분을 유지한다.

### 뉴런이 가장 많은 세 문제

1. **세제 투입기 1,103개** (`11 + 11 + 356 + 358 + 361 + 6`). 투입률 3~12mL/kg의 폭 9를 펼치는 곱은 앞 두 층에 걸친다. 올림 투입량이 2~180mL라서 178개의 몫 경계에 뉴런 356개가 든다. 세 번째 층에서 이 경계를 계산하고, 이후 두 층에서도 계단 신호를 조건·출력까지 중계해 층당 350개 이상이 든다.
2. **책자 인쇄 586개** (`190 + 192 + 196 + 8`). 1~384쪽에서 용지 장수 1~96이 되는 경계 95개에 첫 층 뉴런 190개가 든다. 다음 두 층은 이 신호를 중계하면서 급지 여부와 규칙 우선순위를 계산한다. 곱 없이도 장수의 범위가 넓어 나눗셈이 망 크기를 좌우했다.
3. **냉장 운송 226개** (`36 + 35 + 37 + 34 + 34 + 34 + 16`). 시간 범위의 폭은 59지만 각 곱이 펼치는 쪽은 온도 폭 18 또는 허용 온도 폭 6이다. 두 곱의 계단에 직접 필요한 뉴런은 합계 48개다. 이후 층에서 곱을 중계하며 노출·시간 두 상태의 갱신과 포화를 처리한다.

### 내림 나눗셈과 포화

- 배송 중량, 세제량, 인쇄 용지는 각각 분자에 `4999`·`999`, `9`, `3`을 더한 뒤 양의 상수로 내림 나눗셈해 올림했다. 배송 실측 1,000/1,001g은 보정 분자 1,999/2,000이고, 인쇄 4/5쪽은 보정 분자 7/8이라 양쪽 경계를 확인할 수 있다. 배송 요금의 선언 상한은 원래 최대 요금과 같아서 전체 범위에서도 잘릴 요금이 없다.
- 인정 담보는 분자에 `5000`을 더한 뒤 `10000`으로 나눠 정산 단위의 절반을 위로 반올림했다. 5묶음과 인정률 5,250/5,249bp에서 보정 분자 110,000/109,980은 인정액 11/10이 된다. 부족액은 표시 한도를 적용하기 전에 판정한다.
- 레일의 음수 위치는 그대로 내림했다. −251, −250, −1mm의 구간 번호는 각각 −2, −1, −1이다. 한계 밖 여부는 표시 번호를 −4~3으로 제한하기 전에 판정한다.

### check와 run 시간

| 파일 | check (초) | run (초) |
|---|---:|---:|
| `parcel_volume_tariff_v3.gn` | 0.203 | 0.203 |
| `parcel_volume_tariff_v3_small.gn` | 0.203 | 0.219 |
| `margin_collateral_v3.gn` | 0.219 | 0.203 |
| `margin_collateral_v3_small.gn` | 0.203 | 0.203 |
| `cold_chain_handoff_v3.gn` | 0.203 | 0.204 |
| `laundry_dose_pump.gn` | 0.203 | 0.281 |
| `rail_encoder_bin.gn` | 0.219 | 0.203 |
| `market_stall_rental.gn` | 0.203 | 0.203 |
| `booklet_imposition.gn` | 0.203 | 0.234 |
| `seed_tray_loading.gn` | 0.203 | 0.219 |

### 시나리오 재현

검증이 가능한 판의 기대값은 문제 명세대로 손으로 계산했다. 아래에서 전체 범위판 2개의 기대값은 수계산 결과이며, 해당 `run`은 첫 스텝 전에 컴파일 오류로 종료됐다.

<details>
<summary>parcel_volume_tariff_v3 · 컴파일 오류</summary>

수계산 요금(원)은 700, 2,000, 1,400, 700, 1,120,600이다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/parcel_volume_tariff/parcel_volume_tariff_v3.gn 'base_cm2=200,height_cm=25,measured_g=1000,remote=false' 'base_cm2=200,height_cm=25,measured_g=1001,remote=true' 'base_cm2=385,height_cm=13,measured_g=1000,remote=false' 'base_cm2=1,height_cm=1,measured_g=1,remote=false' 'base_cm2=40000,height_cm=200,measured_g=30000,remote=true'
```

</details>

<details>
<summary>parcel_volume_tariff_v3_small · 6/6 일치</summary>

요금(원)은 700, 2,000, 1,400, 700, 2,700, 1,300이다. 1~2스텝은 실측 올림 경계, 1·3스텝은 부피 5,000cm³와 5,005cm³의 차이를 확인한다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/parcel_volume_tariff/parcel_volume_tariff_v3_small.gn 'base_cm2=200,height_cm=25,measured_g=1000,remote=false' 'base_cm2=200,height_cm=25,measured_g=1001,remote=true' 'base_cm2=385,height_cm=13,measured_g=1000,remote=false' 'base_cm2=1,height_cm=1,measured_g=1,remote=false' 'base_cm2=400,height_cm=25,measured_g=3000,remote=true' 'base_cm2=1,height_cm=1,measured_g=1000,remote=true'
```

</details>

<details>
<summary>margin_collateral_v3 · 컴파일 오류</summary>

수계산 부족액 표시는 0, 1, 0, 10,000, 10,000, 0이고, 보충 요청은 2·4·5스텝이다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/margin_collateral/margin_collateral_v3.gn 'collateral_lots=5,required_units=11,recognition_bp=5250' 'collateral_lots=5,required_units=11,recognition_bp=5249' 'collateral_lots=10,required_units=20,recognition_bp=5000' 'collateral_lots=1,required_units=10002,recognition_bp=5000' 'collateral_lots=1,required_units=10003,recognition_bp=5000' 'collateral_lots=30000,required_units=60000,recognition_bp=10000'
```

</details>

<details>
<summary>margin_collateral_v3_small · 6/6 일치</summary>

부족액 표시는 0, 1, 0, 10,000, 10,000, 0이고, 보충 요청은 2·4·5스텝이다. 5스텝에서 부족액 10,001이 10,000에 포화된다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/margin_collateral/margin_collateral_v3_small.gn 'collateral_lots=5,required_units=11,recognition_bp=5250' 'collateral_lots=5,required_units=11,recognition_bp=5249' 'collateral_lots=10,required_units=21,recognition_bp=5249' 'collateral_lots=1,required_units=10002,recognition_bp=5250' 'collateral_lots=1,required_units=10003,recognition_bp=5250' 'collateral_lots=0,required_units=0,recognition_bp=5249'
```

</details>

<details>
<summary>cold_chain_handoff_v3 · 6/6 일치</summary>

노출과 경과(도·분, 분)는 순서대로 (0, 3), (12, 7), (30, 13), (30, 20), (0, 0), (0, 20)이다. 4스텝의 원래 값 (75, 22)는 표시 한도를 넘고, 보류는 3·4·6스텝에 켜진다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/cold_chain_handoff/cold_chain_handoff_v3.gn 'restart=false,temp=5,limit_temp=5,elapsed_min=3' 'restart=false,temp=8,limit_temp=5,elapsed_min=4' 'restart=false,temp=8,limit_temp=5,elapsed_min=6' 'restart=false,temp=10,limit_temp=5,elapsed_min=9' 'restart=true,temp=15,limit_temp=2,elapsed_min=60' 'restart=false,temp=-3,limit_temp=2,elapsed_min=20'
```

</details>

<details>
<summary>laundry_dose_pump · 6/6 일치</summary>

투입량(mL)은 18, 18, 19, 150, 150, 150이고, 추가 알림은 5·6스텝이다. 1·2스텝의 올림 보정 분자는 180과 189로 각각 배수와 다음 배수보다 1 작은 값이다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/laundry_dose_pump/laundry_dose_pump.gn 'load_decikg=19,ml_per_kg=9' 'load_decikg=20,ml_per_kg=9' 'load_decikg=21,ml_per_kg=9' 'load_decikg=125,ml_per_kg=12' 'load_decikg=126,ml_per_kg=12' 'load_decikg=150,ml_per_kg=12'
```

</details>

<details>
<summary>rail_encoder_bin · 6/6 일치</summary>

표시 구간은 −2, −1, −1, 0, −4, 3이다. −251mm와 −250mm에서 내림 경계를 확인했으며, 5·6스텝에서 범위 밖 표시와 양끝 포화를 확인했다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/rail_encoder_bin/rail_encoder_bin.gn 'offset_mm=-251' 'offset_mm=-250' 'offset_mm=-1' 'offset_mm=0' 'offset_mm=-1001' 'offset_mm=1000'
```

</details>

<details>
<summary>market_stall_rental · 6/6 일치</summary>

총액(원)은 10,000, 90,000, 99,999, 100,000, 100,002, 540,000이다. 보증금(원)은 10,000, 90,000, 99,999, 100,000, 100,000, 100,000이다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/market_stall_rental/market_stall_rental.gn 'stalls=1,rent_per_stall=10000' 'stalls=2,rent_per_stall=45000' 'stalls=3,rent_per_stall=33333' 'stalls=4,rent_per_stall=25000' 'stalls=3,rent_per_stall=33334' 'stalls=12,rent_per_stall=45000'
```

</details>

<details>
<summary>booklet_imposition · 6/6 일치</summary>

전체 장수는 1, 1, 2, 40, 41, 96이고 급지함 배정은 1, 1, 2, 40, 40, 40이다. 추가 급지 표시는 5·6스텝에 켜진다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/booklet_imposition/booklet_imposition.gn 'pages=1' 'pages=4' 'pages=5' 'pages=160' 'pages=161' 'pages=384'
```

</details>

<details>
<summary>seed_tray_loading · 6/6 일치</summary>

부족량은 1, 0, 0, 0, 676, 0이고 여유량 표시는 0, 0, 99, 99, 0, 99다. 4·6스텝의 여유량 100과 124는 99에 포화된다.

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/seed_tray_loading/seed_tray_loading.gn 'rows=4,columns=4,seeds=15' 'rows=4,columns=4,seeds=16' 'rows=4,columns=4,seeds=115' 'rows=4,columns=4,seeds=116' 'rows=26,columns=26,seeds=0' 'rows=26,columns=26,seeds=800'
```

</details>

### 4차 후속 조치 (사람 + Claude)
- D(버그) 0건 확인. 남은 부족 기능은 세 변수 곱 1건.
- **망이 지나치게 컸던 원인 → 수정.** 곱·나눗셈의 결과는 정수 하나인데, 그것을 이루는 계단 뉴런 수백 개를 뒤 층으로 하나씩 중계하고 있었다
  (Codex 분석: 세제 투입기 층마다 350개 이상). 여러 뉴런의 합을 뉴런 하나 `ReLU(q − lo) + lo`로 묶어 넘기도록 바꿨다(`Builder.squash`).
  기존 컴파일러 뉴런 수: 세제 투입기 1,103 → 395, 책자 인쇄 586 → 209, 냉장 운송 226 → 141, 모종판 107 → 63,
  증거금 축소판 98 → 59, 배송 요금 축소판 107 → 95, 엔코더 93 → 37, 시장 임대 40 → 29. 모두 검증 통과.
- 전체 범위판 2개(1,000단계 초과 컴파일 오류)는 벤치마크 테스트에서 "규모 한도"로 인정하도록 했다.
- **이진 나눗셈 (긴 나눗셈).** 계단이 12개 이상인 나눗셈은 몫을 비트 단위로도 만들고, 계단 방식과 비교해 작은 망을 쓴다.
  세제 투입기 395 → 160, 책자 인쇄 209 → 115 (증거금 축소판 59는 계단 방식이 더 작아 그대로).
  **배송 요금 전체 범위판**(입력 4.8·10¹¹가지)이 1,000단계 한도 컴파일 오류에서 벗어나 757뉴런으로 컴파일되고, 기호적 검증으로 145초에 증명된다.
  처음 만든 비트 `ReLU(r−c+1) − ReLU(r−c)`는 검증기의 구간 범위를 10⁶⁰까지 부풀려 int64를 넘었다. 그래서 비트를 `ReLU(1 − ReLU(c − r))`로 바꿔
  범위가 `[0, 1]`로 정확히 잡히게 했다(docs/design.md §2.5). 증거금 전체 범위판은 여전히 곱(양쪽 범위 1,000 초과)이 한도다.
- **비트 곱 + 보조정리 검증 (2026-12-09).** 곱도 작은 쪽 인수를 비트로 벗겨 만든다(범위 한도 없음). 그 결과
  **증거금 전체 범위판**(입력 1.8·10¹³가지)이 989뉴런으로 컴파일된다. 처음에는 기호적 검증이 900초에도 답을 못 냈다.
  컴파일러가 붙인 보조정리(나머지 범위, 비트, 부분곱, 곱, 몫) 78개를 검증기가 하나씩 증명하며 쌓자 **7~9초에 증명**됐다(docs/design.md §5.2).
  배송 요금 전체 범위판은 644뉴런, 증명 27초 → 1.8초. 이제 두 전체 범위판 모두 C(규모 한도)에서 벗어났다.
- **비트당 1층 + 최적화 컴파일러의 곱·나눗셈 (2026-12-09).** 긴 나눗셈·비트 곱을 비트당 1층으로, 부분곱은 누적 합으로 바꾸고,
  최적화 컴파일러가 곱·나눗셈 항을 새 입력으로 떼어 낸 뒤 기존 컴파일러의 앞단 망과 합친다(docs/design.md §3.6).
  뉴런(`compile_best`): 증거금 전체 범위판 989 → 188(증명 30~70초), 배송 요금 전체 범위판 644 → 173(8초), 세제 투입기 160 → 58,
  책자 인쇄 115 → 32, 냉장 운송 141 → 87, 배송 요금 축소판 95 → 76, 증거금 축소판 59 → 35, 엔코더 37 → 27, 모종판 63 → 55. 모두 검증 통과.

## 5차: 비트당 1층 + 최적화 컴파일러 곱·나눗셈 (TASK5)

경우의 수는 선언된 입력과 상태의 조합이다. 각 파일에서 `compile --plain` → `compile` → `verify` → `run`을 차례로 실행했다. 시간 열은 명령 전체의 벽시계 초다. 검증 결과에 나온 CP-SAT 시간은 증명 자체에 걸린 시간이다. 전수 검증과 증명 결과 줄 없이 종료된 명령은 claims를 `—`로 표시했다. 600초 제한에 걸린 명령은 0개다. 측정은 `17c8249`의 코드에서 완료했다. 마지막 측정 뒤 작업 트리의 `ganglion/compiler.py`에 별도 변경이 생겼다.

| 문제 | 새/재측정 | 경우의 수 | 4차 기존 뉴런 | 기존(--plain) 뉴런 / 층 | 최적화 뉴런 / 층 | 검증 결과 | claims (proved / dropped) | 시간(compile --plain / compile / verify) | 시나리오 |
|---|---|---|---|---|---|---|---|---|---|
| [`parcel_volume_tariff_v3`](problems/parcel_volume_tariff/parcel_volume_tariff_v3.gn) | 재측정 | 480,000,000,000 | — | 189 / 26 | 173 / 24 | `VERIFIED (symbolic): no input among all 480000000000 cases makes the network differ from the rules - CP-SAT proof, 11.3s; 97 claims proved, 0 dropped` | 97 / 0 | 0.283 / 3.096 / 14.439 | 5/5 `network agrees` |
| [`parcel_volume_tariff_v3_small`](problems/parcel_volume_tariff/parcel_volume_tariff_v3_small.gn) | 재측정 | 60,000,000 | 107 | 89 / 12 | 76 / 6 | `VERIFIED (symbolic): no input among all 60000000 cases makes the network differ from the rules - CP-SAT proof, 0.4s; 3 claims proved, 0 dropped` | 3 / 0 | 0.241 / 3.120 / 3.498 | 6/6 `network agrees` |
| [`margin_collateral_v3`](problems/margin_collateral/margin_collateral_v3.gn) | 재측정 | 18,002,700,100,001 | — | 192 / 36 | 188 / 35 | `VERIFIED (symbolic): no input among all 18002700100001 cases makes the network differ from the rules - CP-SAT proof, 202.0s; 147 claims proved, 0 dropped` | 147 / 0 | 0.300 / 2.479 / 205.235 | 6/6 `network agrees` |
| [`margin_collateral_v3_small`](problems/margin_collateral/margin_collateral_v3_small.gn) | 재측정 | 220,132 | 98 | 39 / 10 | 35 / 9 | `VERIFIED: matches the rules on all 220132 cases` | — | 0.260 / 2.327 / 5.237 | 6/6 `network agrees` |
| [`cold_chain_handoff_v3`](problems/cold_chain_handoff/cold_chain_handoff_v3.gn) | 재측정 | 10,389,960 | 226 | 141 / 8 | 87 / 5 | `VERIFIED (symbolic): no input among all 10389960 cases makes the network differ from the rules - CP-SAT proof, 0.8s; 2 claims proved, 0 dropped` | 2 / 0 | 0.255 / 24.927 / 25.965 | 6/6 `network agrees` |
| [`laundry_dose_pump`](problems/laundry_dose_pump/laundry_dose_pump.gn) | 재측정 | 1,460 | 1,103 | 69 / 15 | 58 / 13 | `VERIFIED: matches the rules on all 1460 cases` | — | 0.254 / 1.448 / 1.461 | 6/6 `network agrees` |
| [`rail_encoder_bin`](problems/rail_encoder_bin/rail_encoder_bin.gn) | 재측정 | 2,501 | 93 | 37 / 6 | 27 / 4 | `VERIFIED: matches the rules on all 2501 cases` | — | 0.238 / 1.382 / 1.446 | 6/6 `network agrees` |
| [`market_stall_rental`](problems/market_stall_rental/market_stall_rental.gn) | 재측정 | 420,012 | 40 | 29 / 4 | 29 / 4 | `VERIFIED: matches the rules on all 420012 cases` | — | 0.231 / 0.270 / 4.419 | 6/6 `network agrees` |
| [`booklet_imposition`](problems/booklet_imposition/booklet_imposition.gn) | 재측정 | 384 | 586 | 46 / 11 | 32 / 9 | `VERIFIED: matches the rules on all 384 cases` | — | 0.285 / 1.446 / 1.462 | 6/6 `network agrees` |
| [`seed_tray_loading`](problems/seed_tray_loading/seed_tray_loading.gn) | 재측정 | 423,729 | 107 | 57 / 10 | 55 / 4 | `VERIFIED: matches the rules on all 423729 cases` | — | 0.258 / 1.664 / 6.590 | 6/6 `network agrees` |
| [`textile_roll_invoice`](problems/textile_roll_invoice/textile_roll_invoice.gn) | 새 | 20,000,330,001 | — | 223 / 51 | 217 / 50 | `error: could not bound a hidden unit for the symbolic check (MODEL_INVALID: )` | — | 0.258 / 1.581 / 3.822 | 5/5 `network agrees` |
| [`water_submeter_charge`](problems/water_submeter_charge/water_submeter_charge.gn) | 새 | 30,006,005,001 | — | 187 / 44 | 181 / 43 | `error: could not bound a hidden unit for the symbolic check (MODEL_INVALID: )` | — | 0.259 / 1.504 / 2.997 | 5/5 `network agrees` |
| [`invoice_late_interest`](problems/invoice_late_interest/invoice_late_interest.gn) | 새 | 1,510,000,151 | — | 129 / 32 | 123 / 31 | `error: could not bound a hidden unit for the symbolic check (INFEASIBLE: )` | — | 0.246 / 1.485 / 16.111 | 5/5 `network agrees` |

### D(버그 의심) 3건

세 문제 모두 컴파일에 성공했다. 기호 검증은 은닉 뉴런의 범위를 계산하는 단계에서 오류를 반환했다(종료 코드 2). 각 문제의 시나리오 5개에서는 망·규칙·수계산이 일치했다.

#### `textile_roll_invoice`

```powershell
.venv/Scripts/python -m ganglion verify benchmarks/problems/textile_roll_invoice/textile_roll_invoice.gn
```

```text
error: could not bound a hidden unit for the symbolic check (MODEL_INVALID: )
```

#### `water_submeter_charge`

```powershell
.venv/Scripts/python -m ganglion verify benchmarks/problems/water_submeter_charge/water_submeter_charge.gn
```

```text
error: could not bound a hidden unit for the symbolic check (MODEL_INVALID: )
```

#### `invoice_late_interest`

```powershell
.venv/Scripts/python -m ganglion verify benchmarks/problems/invoice_late_interest/invoice_late_interest.gn
```

```text
error: could not bound a hidden unit for the symbolic check (INFEASIBLE: )
```

### 검증 시간과 뉴런 수

- `verify` 벽시계 상위 3개는 `margin_collateral_v3` 205.235초, `cold_chain_handoff_v3` 25.965초, `invoice_late_interest` 16.111초(오류 종료)다.
- CP-SAT 증명 시간 상위 3개는 `margin_collateral_v3` 202.0초, `parcel_volume_tariff_v3` 11.3초, `cold_chain_handoff_v3` 0.8초다.
- 4차 표에서 뉴런 수를 측정한 8개 파일은 모두 이번 `--plain`과 기본 `compile`에서 뉴런이 줄었다. 4차에 컴파일 오류였던 택배 요금·증거금 전체판은 이번 검증을 통과했다.
- 4차의 `run` 명령을 그대로 실행해 59/59스텝에서 망·규칙·수계산이 일치했다. 새 문제는 15/15스텝에서 일치했다. 기호 검증이 완료된 4개 파일의 보조정리는 모두 증명됐다(249개, 탈락 0개).
- `.venv/pyvenv.cfg`의 `home`을 기존 로컬 Python 3.10.15에 임시 연결했다. NumPy 2.2.6과 OR-Tools 9.15.6755를 사용했다. 측정 뒤 원본 설정과 바이트 일치를 확인했다(SHA-256 `D33F48E16BED0ED268B0D6C78859EBED337E3C266C6F91161B12CCAEF97AD3E3`).

### 새 문제 시나리오 재현

<details>
<summary>textile_roll_invoice · 5/5 일치</summary>

표의 분자는 두 입력의 곱이다. 분자를 100으로 나눈 내림값을 상한 적용 전 금액으로 썼다. 출력 `invoice_won` 및 `manual_review`는 수계산과 일치했다.

| 스텝 | `length_cm` | `won_per_m` | 분자 | 상한 적용 전 금액(원) | 청구액(원) | 별도 검토 | 확인 |
|---|---:|---:|---:|---:|---:|---|---|
| 정확히 나누어떨어짐 | 100 | 12,999 | 1,299,900 | 12,999 | 12,999 | `false` | 일치 |
| 다음 배수보다 1 작음 | 101 | 12,999 | 1,312,899 | 13,128 | 13,128 | `false` | 일치 |
| 상한과 같음 | 100,000 | 50,000 | 5,000,000,000 | 50,000,000 | 50,000,000 | `false` | 일치 |
| 상한 초과 및 포화 | 250,000 | 80,000 | 20,000,000,000 | 200,000,000 | 50,000,000 | `true` | 일치 |
| 0 | 0 | 80,000 | 0 | 0 | 0 | `false` | 일치 |

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/textile_roll_invoice/textile_roll_invoice.gn 'length_cm=100,won_per_m=12999' 'length_cm=101,won_per_m=12999' 'length_cm=100000,won_per_m=50000' 'length_cm=250000,won_per_m=80000' 'length_cm=0,won_per_m=80000'
```

</details>

<details>
<summary>water_submeter_charge · 5/5 일치</summary>

표의 분자는 두 입력의 곱에 500을 더한 값이다. 분자를 1,000으로 나눈 내림값을 상한 적용 전 금액으로 썼다. 출력 `charge_won` 및 `manual_review`는 수계산과 일치했다.

| 스텝 | `usage_l` | `won_per_kl` | 분자 | 상한 적용 전 금액(원) | 청구액(원) | 별도 검토 | 확인 |
|---|---:|---:|---:|---:|---:|---|---|
| 정확히 나누어떨어짐 | 500 | 999 | 500,000 | 500 | 500 | `false` | 일치 |
| 다음 배수보다 1 작음 | 499 | 1,001 | 499,999 | 499 | 499 | `false` | 일치 |
| 상한과 같음 | 4,000,000 | 2,500 | 10,000,000,500 | 10,000,000 | 10,000,000 | `false` | 일치 |
| 상한 초과 및 포화 | 6,000,000 | 5,000 | 30,000,000,500 | 30,000,000 | 10,000,000 | `true` | 일치 |
| 0 | 0 | 5,000 | 500 | 0 | 0 | `false` | 일치 |

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/water_submeter_charge/water_submeter_charge.gn 'usage_l=500,won_per_kl=999' 'usage_l=499,won_per_kl=1001' 'usage_l=4000000,won_per_kl=2500' 'usage_l=6000000,won_per_kl=5000' 'usage_l=0,won_per_kl=5000'
```

</details>

<details>
<summary>invoice_late_interest · 5/5 일치</summary>

표의 분자는 두 입력의 곱이다. 분자를 10,000으로 나눈 내림값을 상한 적용 전 금액으로 썼다. 출력 `interest_won` 및 `manual_review`는 수계산과 일치했다.

| 스텝 | `principal_won` | `monthly_bp` | 분자 | 상한 적용 전 금액(원) | 청구액(원) | 별도 검토 | 확인 |
|---|---:|---:|---:|---:|---:|---|---|
| 정확히 나누어떨어짐 | 120,000 | 1 | 120,000 | 12 | 12 | `false` | 일치 |
| 다음 배수보다 1 작음 | 119,999 | 1 | 119,999 | 11 | 11 | `false` | 일치 |
| 상한과 같음 | 10,000,000 | 100 | 1,000,000,000 | 100,000 | 100,000 | `false` | 일치 |
| 상한 초과 및 포화 | 10,000,000 | 150 | 1,500,000,000 | 150,000 | 100,000 | `true` | 일치 |
| 0 | 10,000,000 | 0 | 0 | 0 | 0 | `false` | 일치 |

```powershell
.venv/Scripts/python -m ganglion run benchmarks/problems/invoice_late_interest/invoice_late_interest.gn 'principal_won=120000,monthly_bp=1' 'principal_won=119999,monthly_bp=1' 'principal_won=10000000,monthly_bp=100' 'principal_won=10000000,monthly_bp=150' 'principal_won=10000000,monthly_bp=0'
```

</details>

### 5차 후속 조치 (사람 + Claude)
- **D 3건 → 해결.** 원인은 세 가지가 겹친 것이었다.
  1. *범위 증명이 틀린 값을 냈다*: tighten이 CP-SAT의 "최댓값 구하기"를 썼다. 값이 크면 2,097,151처럼 틀린 경계(실제 8,437,733)를 돌려줬고, 그것이 실제 입력을 모델에서 빼 버렸다.
     invoice의 `INFEASIBLE`이 이것이다. "z ≥ B+1은 불가능"이라는 INFEASIBLE 답만 쓰도록 바꿨다(B = 4ᵏ−1).
     공허성 검사(모든 실제 입력이 모델 안에 있어야 함)를 더해서 같은 종류의 실수를 막는다.
  2. *int64를 넘는 곱*: 비트당 1층 모양에서 `c·a`가 2.8·10²⁰까지 커졌다. 그래서 c·(R−c+1) > 2⁶⁰이면 2층 모양 `ReLU(1 − ReLU(c − r))`를 쓴다.
     textile·water의 뉴런이 이 때문에 각각 7개 늘었다. **Codex가 측정하는 도중에 이 변경이 compiler.py에 들어갔다.** 위 표의 마지막 측정 뒤 생긴 변경이 이것이다. 측정값 자체는 `17c8249` 기준이다.
  3. *진짜로 큰 경계를 실패로 처리*: 최적화 망의 `−3·10⁷ · ReLU(q − 10⁷) + q`는 실제로 −6·10¹⁴까지 간다.
     더 좁은 경계가 없을 때 tighten이 오류를 냈다. 이제 구간 경계가 2⁶⁰ 안이면 그대로 쓴다(구간 경계는 항상 참).
- **CP-SAT 오답 발견 → 모든 "해 없음"을 Z3로 다시 확인** (docs/design.md §5.3).
  - OR-Tools 9.15가 해 있는 모델을 INFEASIBLE이라고 답하는 것을 textile에서 찾았다. 최소 재현은 변수 3개, 제약 2개다. 10.0.0rc1에서는 고쳐져 있다.
  - 증명이 기대는 INFEASIBLE을 이제 전부 Z3(정확한 정수 연산)에도 묻는다.
- **절단점 국소 증명기** (`ganglion/cutpoint.py`): 주장을 작은 창 모델에서 하나씩 증명한다.
  - 쌍둥이 ReLU의 관계를 직접 넣어 CP-SAT의 느린 전파(문제 하나에 140초)를 없앴다.
  - 국소 증명이 만든 모든 사실을 실제 입력으로 대조하는 테스트를 더했다.
- 재측정 (기본 `verify` = 최적화 망, Z3 확인 포함, 모든 주장 증명, 탈락 0):

| 문제 | 경우의 수 | 5차 결과 | 지금 | Z3로 확인한 "해 없음" |
|---|---|---|---|---|
| textile_roll_invoice | 20,000,330,001 | 오류 (MODEL_INVALID) | 증명 65.6초, 주장 229개 | 408개, 18.4초 |
| water_submeter_charge | 30,006,005,001 | 오류 (MODEL_INVALID) | 증명 49.9초, 주장 190개 | 346개, 14.4초 |
| invoice_late_interest | 1,510,000,151 | 오류 (INFEASIBLE) | 증명 32.6초, 주장 132개 | 258개, 9.4초 |
| margin_collateral_v3 (기본 컴파일러) | 18,002,700,100,001 | 증명 202.0초 | 증명 75.3초, 주장 163개 | 300개, 11.6초 |
| parcel_volume_tariff_v3 (기본 컴파일러) | 480,000,000,000 | 증명 11.3초 | 증명 20.8초, 주장 115개 | 197개, 7.0초 |

## 6차: 기반 단계 마감 (TASK6)

사용자 지시로 Codex 대신 **Claude가 직접** TASK6을 수행했다. 모든 명령은 CLI(`.venv/Scripts/python -m ganglion ...`)로 하나씩 차례로 실행했고, 시간은 명령 전체의 벽시계 초다.
측정 기준은 코드 커밋 `b82bb23`이다(측정 중 `ganglion/` 변경 없음). 사용한 버전은 OR-Tools 9.15.6755와 Z3 5.5.0이다.
첫 줄이 `// NEEDS:`이고 전체가 주석인 옛 파일 6개는 건너뛰었다: adaptive_retransmit, fleet_load_balance, live_balance_quota, parcel_volume_tariff, pin_attempt_lock, sample_staleness(각 원본 `.gn`).
"주장 없는 망"은 경우의 수가 10⁶을 넘는 파일만 측정했다. `compile -o`로 쓴 JSON에서 `claims`를 지운 뒤 `verify --net`으로 검증했다.

| 문제 | 경우의 수 | 기존(--plain) 뉴런 / 층 | 최적화 뉴런 / 층 | 검증 결과 | claims (proved / dropped) | Z3 확인 | 시간(compile --plain / compile / verify) | 주장 없는 망: 추측 / 결과 / 시간 |
|---|---|---|---|---|---|---|---|---|
| [`adaptive_retransmit_v2`](problems/adaptive_retransmit/adaptive_retransmit_v2.gn) | 3,229,640,118,282,240,000 | 37 / 4 | 20 / 2 | 증명 (기호적) 1.9초 | 1 / 0 | 41, 1.3초 | 0.2 / 2.8 / 4.8 | 20 / 증명 (1 / 0) / 2.5초 |
| [`adaptive_retransmit_v2_small`](problems/adaptive_retransmit/adaptive_retransmit_v2_small.gn) | 296,904,960 | 37 / 4 | 20 / 2 | 증명 (기호적) 1.9초 | 1 / 0 | 41, 1.2초 | 0.2 / 2.8 / 4.7 | 20 / 증명 (1 / 0) / 2.5초 |
| [`alarm_panel`](problems/alarm_panel/alarm_panel.gn) | 256 | 72 / 4 | 20 / 1 | 증명 (전수 256) | — | — | 0.2 / 0.7 / 0.8 | — (전수) |
| [`arcade_combo`](problems/arcade_combo/arcade_combo.gn) | 882 | 26 / 5 | 12 / 2 | 증명 (전수 882) | — | — | 0.2 / 1.4 / 1.4 | — (전수) |
| [`arena_shield`](problems/arena_shield/arena_shield.gn) | 2,535 | 31 / 4 | 16 / 2 | 증명 (전수 2,535) | — | — | 0.2 / 1.4 / 1.4 | — (전수) |
| [`axle_load_ticket`](problems/axle_load_ticket/axle_load_ticket.gn) | 27,002,700,090,001 | 20 / 3 | 5 / 1 | 증명 (기호적) 0.6초 | — | 18, 0.3초 | 0.2 / 2.0 / 2.7 | 5 / 증명 (—) / 1.1초 |
| [`badge_airlock`](problems/badge_airlock/badge_airlock.gn) | 1,024 | 22 / 3 | 5 / 1 | 증명 (전수 1,024) | — | — | 0.2 / 0.4 / 0.4 | — (전수) |
| [`booklet_imposition`](problems/booklet_imposition/booklet_imposition.gn) | 384 | 46 / 11 | 32 / 9 | 증명 (전수 384) | — | — | 0.2 / 1.2 / 1.2 | — (전수) |
| [`cold_chain_handoff`](problems/cold_chain_handoff/cold_chain_handoff.gn) | 173,166 | 54 / 4 | 18 / 2 | 증명 (전수 173,166) | — | — | 0.2 / 3.5 / 5.1 | — (전수) |
| [`cold_chain_handoff_v3`](problems/cold_chain_handoff/cold_chain_handoff_v3.gn) | 10,389,960 | 141 / 8 | 87 / 5 | 증명 (기호적) 4.8초 | 2 / 0 | 40, 3.9초 | 0.2 / 20.7 / 25.6 | 93 / 증명 (9 / 0) / 7.7초 |
| [`conveyor_interlock`](problems/conveyor_interlock/conveyor_interlock.gn) | 384 | 31 / 3 | 5 / 1 | 증명 (전수 384) | — | — | 0.2 / 0.4 / 0.4 | — (전수) |
| [`credit_limit_policy`](problems/credit_limit_policy/credit_limit_policy.gn) | 98,717,400 | 47 / 4 | 15 / 2 | 증명 (기호적) 3.9초 | — | 80, 3.3초 | 0.2 / 5.6 / 9.8 | 15 / 증명 (—) / 4.6초 |
| [`dock_dispatch`](problems/dock_dispatch/dock_dispatch.gn) | 2,351,712 | 59 / 5 | 19 / 2 | 증명 (기호적) 7.1초 | — | 140, 6.4초 | 0.2 / 4.0 / 11.0 | 19 / 증명 (—) / 7.7초 |
| [`filter_backwash`](problems/filter_backwash/filter_backwash.gn) | 23,250 | 36 / 4 | 21 / 2 | 증명 (전수 23,250) | — | — | 0.2 / 1.6 / 1.9 | — (전수) |
| [`fleet_load_balance_v2`](problems/fleet_load_balance/fleet_load_balance_v2.gn) | 9,766,406,265,625,000,000,000 | 17 / 3 | 7 / 2 | 증명 (기호적) 1.2초 | — | 36, 0.8초 | 0.2 / 6.5 / 7.5 | 7 / 증명 (—) / 1.8초 |
| [`fleet_load_balance_v2_small`](problems/fleet_load_balance/fleet_load_balance_v2_small.gn) | 10,562,500 | 17 / 3 | 7 / 2 | 증명 (기호적) 1.3초 | — | 36, 0.9초 | 0.2 / 6.9 / 8.2 | 7 / 증명 (—) / 1.8초 |
| [`invoice_late_interest`](problems/invoice_late_interest/invoice_late_interest.gn) | 1,510,000,151 | 129 / 32 | 123 / 31 | 증명 (기호적) 30.1초 | 132 / 0 | 258, 8.2초 | 0.2 / 1.4 / 31.5 | 161 / 증명 (144 / 0) / 32.6초 |
| [`laundry_dose_pump`](problems/laundry_dose_pump/laundry_dose_pump.gn) | 1,460 | 69 / 15 | 58 / 13 | 증명 (전수 1,460) | — | — | 0.2 / 1.3 / 1.4 | — (전수) |
| [`lift_regen`](problems/lift_regen/lift_regen.gn) | 24,002,800,100,001 | 36 / 4 | 9 / 2 | 증명 (기호적) 1.1초 | — | 30, 0.7초 | 0.2 / 2.1 / 3.1 | 9 / 증명 (—) / 1.5초 |
| [`live_balance_quota_v2`](problems/live_balance_quota/live_balance_quota_v2.gn) | 2,000,002,000,000 | 26 / 4 | 9 / 2 | 증명 (기호적) 1.5초 | — | 24, 0.5초 | 0.2 / 1.3 / 2.8 | 9 / 증명 (—) / 2.0초 |
| [`live_balance_quota_v2_small`](problems/live_balance_quota/live_balance_quota_v2_small.gn) | 20,200 | 26 / 4 | 9 / 2 | 증명 (전수 20,200) | — | — | 0.2 / 1.2 / 1.5 | — (전수) |
| [`loyalty_redemption`](problems/loyalty_redemption/loyalty_redemption.gn) | 2,952 | 33 / 4 | 11 / 2 | 증명 (전수 2,952) | — | — | 0.2 / 1.2 / 1.3 | — (전수) |
| [`margin_collateral`](problems/margin_collateral/margin_collateral.gn) | 1,800,090,001 | 8 / 2 | 4 / 1 | 증명 (기호적) 0.5초 | — | 12, 0.1초 | 0.2 / 1.9 / 2.5 | 4 / 증명 (—) / 1.0초 |
| [`margin_collateral_v3`](problems/margin_collateral/margin_collateral_v3.gn) | 18,002,700,100,001 | 192 / 36 | 188 / 35 | 증명 (기호적) 71.6초 | 163 / 0 | 300, 10.3초 | 0.2 / 2.2 / 73.8 | 235 / 증명 (164 / 0) / 104.1초 |
| [`margin_collateral_v3_small`](problems/margin_collateral/margin_collateral_v3_small.gn) | 220,132 | 39 / 10 | 35 / 9 | 증명 (전수 220,132) | — | — | 0.2 / 2.2 / 4.1 | — (전수) |
| [`market_stall_rental`](problems/market_stall_rental/market_stall_rental.gn) | 420,012 | 29 / 4 | 29 / 4 | 증명 (전수 420,012) | — | — | 0.2 / 0.2 / 3.1 | — (전수) |
| [`museum_guide`](problems/museum_guide/museum_guide.gn) | 96 | 35 / 3 | 9 / 1 | 증명 (전수 96) | — | — | 0.2 / 1.9 / 1.9 | — (전수) |
| [`noise_dose_log`](problems/noise_dose_log/noise_dose_log.gn) | 153,720 | 23 / 3 | 12 / 2 | 증명 (전수 153,720) | — | — | 0.2 / 1.3 / 2.6 | — (전수) |
| [`parcel_volume_tariff_v2`](problems/parcel_volume_tariff/parcel_volume_tariff_v2.gn) | 23,040,000,000,000,000 | 26 / 4 | 10 / 2 | 증명 (기호적) 0.6초 | — | 10, 0.2초 | 0.2 / 5.3 / 5.8 | 10 / 증명 (—) / 1.1초 |
| [`parcel_volume_tariff_v2_small`](problems/parcel_volume_tariff/parcel_volume_tariff_v2_small.gn) | 972,000,000 | 26 / 4 | 9 / 2 | 증명 (기호적) 0.5초 | — | 10, 0.2초 | 0.2 / 5.2 / 5.7 | 9 / 증명 (—) / 1.0초 |
| [`parcel_volume_tariff_v3`](problems/parcel_volume_tariff/parcel_volume_tariff_v3.gn) | 480,000,000,000 | 189 / 26 | 173 / 24 | 증명 (기호적) 18.0초 | 111 / 0 | 193, 5.6초 | 0.2 / 2.5 / 20.5 | 225 / 증명 (145 / 0) / 23.3초 |
| [`parcel_volume_tariff_v3_small`](problems/parcel_volume_tariff/parcel_volume_tariff_v3_small.gn) | 60,000,000 | 89 / 12 | 76 / 6 | 증명 (기호적) 1.8초 | 3 / 0 | 16, 1.1초 | 0.2 / 2.4 / 4.2 | 87 / 증명 (16 / 0) / 4.7초 |
| [`parcel_volume_tariff_v4`](problems/parcel_volume_tariff/parcel_volume_tariff_v4.gn) | 480,000,000,000 | 435 / 35 | 419 / 33 | 증명 (기호적) 31.3초 | 148 / 0 | 247, 9.8초 | 0.2 / 5.3 / 36.6 | 559 / 증명 (276 / 0) / 42.2초 |
| [`pin_attempt_lock_enum`](problems/pin_attempt_lock/pin_attempt_lock_enum.gn) | 16 | 30 / 3 | 7 / 1 | 증명 (전수 16) | — | — | 0.2 / 0.4 / 0.4 | — (전수) |
| [`pin_attempt_lock_v2`](problems/pin_attempt_lock/pin_attempt_lock_v2.gn) | 16 | 28 / 4 | 10 / 1 | 증명 (전수 16) | — | — | 0.2 / 1.3 / 1.3 | — (전수) |
| [`purchase_approval`](problems/purchase_approval/purchase_approval.gn) | 24,024 | 14 / 2 | 9 / 1 | 증명 (전수 24,024) | — | — | 0.2 / 2.3 / 2.6 | — (전수) |
| [`rail_encoder_bin`](problems/rail_encoder_bin/rail_encoder_bin.gn) | 2,501 | 37 / 6 | 27 / 4 | 증명 (전수 2,501) | — | — | 0.2 / 1.2 / 1.2 | — (전수) |
| [`receive_credit`](problems/receive_credit/receive_credit.gn) | 4,913 | 32 / 3 | 17 / 2 | 증명 (전수 4,913) | — | — | 0.2 / 1.4 / 1.4 | — (전수) |
| [`sample_staleness_enum`](problems/sample_staleness/sample_staleness_enum.gn) | 8 | 22 / 3 | 3 / 1 | 증명 (전수 8) | — | — | 0.2 / 0.2 / 0.2 | — (전수) |
| [`sample_staleness_v2`](problems/sample_staleness/sample_staleness_v2.gn) | 8 | 14 / 3 | 4 / 1 | 증명 (전수 8) | — | — | 0.2 / 1.2 / 1.2 | — (전수) |
| [`seed_tray_loading`](problems/seed_tray_loading/seed_tray_loading.gn) | 423,729 | 57 / 10 | 55 / 4 | 증명 (전수 423,729) | — | — | 0.2 / 1.4 / 4.9 | — (전수) |
| [`serial_link_session`](problems/serial_link_session/serial_link_session.gn) | 192 | 45 / 3 | 13 / 1 | 증명 (전수 192) | — | — | 0.2 / 0.6 / 0.6 | — (전수) |
| [`stage_lighting`](problems/stage_lighting/stage_lighting.gn) | 11,520 | 76 / 3 | 34 / 1 | 증명 (전수 11,520) | — | — | 0.2 / 13.2 / 13.2 | — (전수) |
| [`stock_reservation`](problems/stock_reservation/stock_reservation.gn) | 44,100 | 101 / 5 | 39 / 2 | 증명 (전수 44,100) | — | — | 0.2 / 2.2 / 2.7 | — (전수) |
| [`telemetry_bucket`](problems/telemetry_bucket/telemetry_bucket.gn) | 8,064 | 35 / 4 | 15 / 2 | 증명 (전수 8,064) | — | — | 0.2 / 1.5 / 1.6 | — (전수) |
| [`textile_roll_invoice`](problems/textile_roll_invoice/textile_roll_invoice.gn) | 20,000,330,001 | 230 / 55 | 224 / 54 | 증명 (기호적) 61.3초 | 229 / 0 | 408, 15.9초 | 0.2 / 1.3 / 62.6 | 293 / 증명 (236 / 0) / 63.6초 |
| [`tournament_queue`](problems/tournament_queue/tournament_queue.gn) | 27,648 | 75 / 5 | 20 / 1 | 증명 (전수 27,648) | — | — | 0.2 / 10.5 / 10.8 | — (전수) |
| [`water_submeter_charge`](problems/water_submeter_charge/water_submeter_charge.gn) | 30,006,005,001 | 194 / 48 | 188 / 47 | 증명 (기호적) 46.8초 | 190 / 0 | 346, 12.2초 | 0.2 / 1.3 / 48.1 | 246 / 증명 (208 / 0) / 50.9초 |
| [`cold_storage_fee`](problems/cold_storage_fee/cold_storage_fee.gn) | 25,356,672,000 | 535 / 41 | 445 / 42 | 증명 (기호적) 35.3초 | 163 / 0 | 279, 11.8초 | 0.2 / 7.7 / 42.9 | 592 / 증명 (287 / 0) / 47.5초 |
| [`ev_session_charge`](problems/ev_session_charge/ev_session_charge.gn) | 23,114,795,682 | 571 / 64 | 518 / 65 | 증명 (기호적) 80.1초 | 283 / 0 | 494, 24.3초 | 0.2 / 2.7 / 82.8 | 717 / 증명 (422 / 0) / 90.0초 |

**D 0건.** 아래 기준 중 어느 것에도 해당하는 것이 없었다.
- 검증 실패
- dropped ≠ 0
- 예외/트레이스백
- 300초 안의 `UNKNOWN`
- 600초 초과
- 시나리오 불일치

- 50개 파일이 모두 두 컴파일러로 컴파일되었고, 기본 `verify`가 전부 증명했다.
- 주장 없는 망 22개도 전부 증명되었다. 추측한 주장 중 버린 것은 0개다.
- 가장 느린 검증 3개(`verify` 벽시계):
  - `ev_session_charge` 82.8초
  - `margin_collateral_v3` 73.8초
  - `textile_roll_invoice` 62.6초
- 주장 없는 망 중 가장 느린 것은 `margin_collateral_v3` 104.1초(추측 235개)다.
- 5차보다 뉴런이 늘어난 문제:
  - `textile_roll_invoice` 217 → 224
  - `water_submeter_charge` 181 → 188

  int64를 넘는 곱을 피하는 2층 모양 때문이다(5차 후속 조치 2). 다른 재측정 파일은 같거나 줄었다.
- 시나리오:
  - RESULTS.md에 기록된 `run` 명령 25개를 그대로 다시 돌렸다. 143스텝 모두 `network agrees`였다.
  - 새로 만든 아래 시나리오 19스텝도 모두 일치했다. 망, 규칙, 그리고 인터프리터와 무관한 정수 계산이 같은 값을 냈다.

<details>
<summary>cold_storage_fee (새, 세 변수 곱 → 올림 나눗셈) · 6/6 일치</summary>

| 입력 | 계산 | 결과 |
|---|---|---|
| 100×100×100, 500kg, 상온 | 1,000,000cm³ = 정확히 10단위 → 1,500 | `fee_won=1500, heavy_handling=false` |
| 101×99×10, 0kg, 냉동 | 99,990cm³ → 올림 1단위 → 450/2 = 225 | `fee_won=225` |
| 100×100×10, 0kg, 상온 | 정확히 100,000cm³ = 1단위 → 150 | `fee_won=150` |
| 240×120×220, 2,000kg, 냉동 | 6,336,000 → 64단위 → 14,400 + 2,000 = 16,400 → 상한 | `fee_won=12000, heavy_handling=true` |
| 1×1×1, 1,000kg, 상온 | 1단위, 1,000kg은 초과 아님 → 150 | `fee_won=150, heavy_handling=false` |
| 200×100×50, 1,001kg, 상온 | 10단위 → 1,500 + 2,000 | `fee_won=3500, heavy_handling=true` |
</details>

<details>
<summary>ev_session_charge (새, 세 변수 곱 → 반올림 나눗셈 → 할인) · 7/7 일치</summary>

| 입력 (W, 분, 원/kWh, 회원) | 계산 | 결과 |
|---|---|---|
| 0, 1440, 400, 아님 | 0 | `charge_won=0` |
| 1000, 60, 150, 회원 | 9,000,000/60,000 = 150 → 9·150/10 = 135 | `charge_won=135` |
| 1000, 30, 1, 아님 | 30,000 → 반올림 1 | `charge_won=1` |
| 131, 229, 1, 아님 | 29,999 → 반올림 0 | `charge_won=0` |
| 20000, 750, 400, 회원 | 정확히 100,000(초과 아님) → 90,000 | `charge_won=90000, over_cap=false` |
| 19947, 752, 400, 회원 | 6,000,057,600 → 100,001 → 상한 | `charge_won=100000, over_cap=true` |
| 20000, 1440, 400, 아님 | 192,000 → 상한 | `charge_won=100000, over_cap=true` |
</details>

<details>
<summary>parcel_volume_tariff_v4 (세 변수 곱 직접) · 6/6 일치</summary>

| 입력 (가로, 세로, 높이, g, 도서산간) | 계산 | 결과 |
|---|---|---|
| 50, 20, 5, 1000, 아님 | 부피 5,000 → 1kg, 실측 1kg → 700 | `fee_won=700` |
| 50, 20, 5, 1001, 예 | 부피 1kg < 실측 2kg → 1,400 + 600 | `fee_won=2000` |
| 50, 20, 6, 1000, 아님 | 6,000 → 2kg → 1,400 | `fee_won=1400` |
| 1, 1, 1, 1, 아님 | 1kg → 700 | `fee_won=700` |
| 200, 200, 200, 30000, 예 | 8,000,000 → 1,600kg → 1,120,600 | `fee_won=1120600` |
| 100, 50, 1, 999, 예 | 부피 1kg = 실측 1kg → 700 + 600 | `fee_won=1300` |
</details>

### 6차 후속 조치 (사람 + Claude)
- §6.2 완료 기준 5개를 모두 충족했다. 기반 단계(일반화·규칙화·표준화)를 마감한다.
- 주의: 이번 재측정은 같은 사람(Claude)이 만든 코드를 Claude가 측정한 것이다. 1~5차처럼 독립적인 측정은 아니다. 대신 판정은 사람이 읽는 출력 줄과 손계산으로만 했다.
