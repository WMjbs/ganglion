# 기존 모델 검사기와 나란히: NuSMV, Kind 2 (2026-12-11)

같은 닫힌 고리 모델을 Ganglion과 기존의 두 모델 검사기에 넣고, 답이 같은지와 걸린 시간을 비교한다.

- **NuSMV 2.6.0** (LGPL): BDD 기반 불변식 검사, `-dynamic`. [../tools/nusmv.Dockerfile](../tools/nusmv.Dockerfile)
- **Kind 2 v3.0.0** (Apache): SMT 기반. BMC, k-귀납, IC3를 병렬로 돌린다. 이미지 `kind2/kind2:dev`.
- nuXmv는 라이선스 동의가 필요해서 쓰지 않았다.

## 방법
[ganglion/tsexport.py](../../ganglion/tsexport.py)가 Ganglion 기호적 검사기([symtemporal.py](../../ganglion/symtemporal.py))의 Z3 전이 시스템을 그대로 바꿔 쓴다.
NuSMV에는 `.smv`, Kind 2에는 Lustre로 넘긴다. 정수 나눗셈은 내림 나눗셈을 정확히 옮긴다.
모델을 손으로 다시 쓰지 않았으므로, 세 도구가 보는 것은 같은 전이 시스템이다.

검사는 모두 "나쁜 상태에 도달할 수 있는가"로 바꾼다.
- `always P`: 나쁨 = `!P`. 기대하는 답은 Ganglion의 판정이다.
- `respond ... within`이 성립하고 Ganglion이 찾은 최악 대기가 W일 때 두 번 묻는다.
  - 나쁨 = 대기 > W: 도달 불가여야 한다(한계가 성립).
  - 나쁨 = 대기 > W−1: 도달 가능이어야 한다(W가 정확하다).

다른 도구는 W를 받아서 확인만 한다. W를 **찾는** 것은 Ganglion만 한다.

시간은 벽시계 기준이고 Docker 시작 시간(약 2~3초)을 포함한다. 시간 제한은 300초다.
다시 돌리려면: `PYTHONPATH=. python benchmarks/compare/run.py [모델 ...]`. 결과는 [results.jsonl](results.jsonl)에 쌓인다.

모델은 다섯 가지다.
- thermal_guard: [projects/thermal_guard](../../projects/thermal_guard/)
- thermal_guard_bad: [models/thermal_guard_bad](models/thermal_guard_bad/). heater에서 최대 듀티 규칙을 뺐고, t3가 깨진다.
- elevator: [examples/elevator](../../examples/elevator/)
- cmd_link: [projects/cmd_link](../../projects/cmd_link/) round 1
- k개 클라이언트 중재기: [../s3/scale/arbiter.py](../s3/scale/arbiter.py). k = 8, 12, 16, 24.

## 결과
**50개 검사에서 틀린 답은 0개다.**
- NuSMV는 50개 모두 기대한 답을 냈다.
- Kind 2는 41개에서 기대한 답을 냈고, 9개는 시간 초과였다.
- 따라서 Ganglion의 판정과 최악 대기 W가 독립된 두 도구로 확인됐다. 최악 대기는 W에서 성립하고 W−1에서 깨진다.

표의 시간 열은 기대한 답을 낸 경우의 시간이다. "시간 초과"는 300초 안에 답이 없었다는 뜻이다.
Ganglion 열은 `ganglion loop`(명시적 검사기)에서 그 속성 하나에 걸린 시간이다. 도달 상태 탐색 시간은 아래 표에 따로 있다.

| 모델 | 속성 | 한계 | 기대 | Ganglion | NuSMV | Kind 2 |
|---|---|---|---|---|---|---|
| thermal_guard | t3_no_false_alarm |  | 도달 불가 | 2.4 s | 27.6 s | 시간 초과 |
| thermal_guard | t4_latched |  | 도달 불가 | 2.6 s | 27.2 s | 3.2 s |
| thermal_guard | t1_dead_heater | 21 | 도달 불가 | 3.2 s | 16.0 s | 시간 초과 |
| thermal_guard | t1_dead_heater | 20 | 도달 가능 | 3.2 s | 8.0 s | 시간 초과 |
| thermal_guard | t2_probe_off | 20 | 도달 불가 | 3.1 s | 15.8 s | 132.3 s |
| thermal_guard | t2_probe_off | 19 | 도달 가능 | 3.1 s | 4.7 s | 15.3 s |
| thermal_guard_bad | t3_no_false_alarm |  | 도달 가능 | 0.2 s | 5.2 s | 시간 초과 |
| thermal_guard_bad | t4_latched |  | 도달 불가 | 1.0 s | 8.9 s | 3.3 s |
| thermal_guard_bad | t1_dead_heater | 21 | 도달 불가 | 1.2 s | 15.3 s | 시간 초과 |
| thermal_guard_bad | t1_dead_heater | 20 | 도달 가능 | 1.2 s | 8.2 s | 시간 초과 |
| thermal_guard_bad | t2_probe_off | 20 | 도달 불가 | 1.2 s | 24.9 s | 시간 초과 |
| thermal_guard_bad | t2_probe_off | 19 | 도달 가능 | 1.2 s | 5.7 s | 14.8 s |
| elevator | stays_in_shaft |  | 도달 불가 | 0.0 s | 3.4 s | 3.5 s |
| elevator | never_moves_open |  | 도달 불가 | 0.0 s | 3.4 s | 3.4 s |
| elevator | keeps_moving_between_floors |  | 도달 불가 | 0.0 s | 3.5 s | 3.9 s |
| elevator | door_dwell |  | 도달 불가 | 0.0 s | 3.7 s | 3.8 s |
| elevator | serve0 | 22 | 도달 불가 | 0.0 s | 3.6 s | 236.3 s |
| elevator | serve0 | 21 | 도달 가능 | 0.0 s | 3.2 s | 7.5 s |
| elevator | serve1 | 10 | 도달 불가 | 0.0 s | 3.4 s | 45.4 s |
| elevator | serve1 | 9 | 도달 가능 | 0.0 s | 3.3 s | 3.7 s |
| elevator | serve2 | 22 | 도달 불가 | 0.0 s | 3.7 s | 시간 초과 |
| elevator | serve2 | 21 | 도달 가능 | 0.0 s | 3.3 s | 17.1 s |
| cmd_link | p1_take_needs_req |  | 도달 불가 | 8.6 s | 6.6 s | 4.6 s |
| cmd_link | p2_no_silence |  | 도달 불가 | 8.2 s | 3.6 s | 3.8 s |
| cmd_link | p3_apply_once |  | 도달 불가 | 7.6 s | 4.0 s | 4.5 s |
| cmd_link | p4_ok_means_applied |  | 도달 불가 | 7.2 s | 3.8 s | 5.5 s |
| cmd_link | p5_watchdog |  | 도달 불가 | 8.3 s | 3.7 s | 4.2 s |
| cmd_link | p6_level_changes |  | 도달 불가 | 11.6 s | 4.4 s | 4.2 s |
| cmd_link | p7_no_false_trip |  | 도달 불가 | 60.9 s | 4.3 s | 4.1 s |
| cmd_link | p8_link_err |  | 도달 불가 | 9.1 s | 4.1 s | 3.7 s |
| cmd_link | r1_host_finishes | 12 | 도달 불가 | 13.9 s | 4.0 s | 4.0 s |
| cmd_link | r1_host_finishes | 11 | 도달 가능 | 13.9 s | 4.0 s | 4.1 s |
| cmd_link | r2_delivered | 9 | 도달 불가 | 14.8 s | 4.1 s | 26.7 s |
| cmd_link | r2_delivered | 8 | 도달 가능 | 14.8 s | 3.4 s | 3.7 s |
| arbiter_8 | serve0 | 7 | 도달 불가 | — | 3.5 s | 4.7 s |
| arbiter_8 | serve0 | 6 | 도달 가능 | — | 3.7 s | 4.2 s |
| arbiter_8 | serve7 | 7 | 도달 불가 | — | 3.8 s | 4.5 s |
| arbiter_8 | serve7 | 6 | 도달 가능 | — | 3.7 s | 4.5 s |
| arbiter_12 | serve0 | 11 | 도달 불가 | — | 3.5 s | 16.7 s |
| arbiter_12 | serve0 | 10 | 도달 가능 | — | 3.5 s | 14.0 s |
| arbiter_12 | serve11 | 11 | 도달 불가 | — | 3.4 s | 15.2 s |
| arbiter_12 | serve11 | 10 | 도달 가능 | — | 3.3 s | 7.9 s |
| arbiter_16 | serve0 | 15 | 도달 불가 | — | 3.6 s | 36.8 s |
| arbiter_16 | serve0 | 14 | 도달 가능 | — | 3.6 s | 32.8 s |
| arbiter_16 | serve15 | 15 | 도달 불가 | — | 3.6 s | 31.6 s |
| arbiter_16 | serve15 | 14 | 도달 가능 | — | 3.5 s | 28.7 s |
| arbiter_24 | serve0 | 23 | 도달 불가 | — | 5.7 s | 205.3 s |
| arbiter_24 | serve0 | 22 | 도달 가능 | — | 5.7 s | 시간 초과 |
| arbiter_24 | serve23 | 23 | 도달 불가 | — | 6.6 s | 110.8 s |
| arbiter_24 | serve23 | 22 | 도달 가능 | — | 5.8 s | 181.1 s |

**Ganglion 명시적 검사기의 공통 비용**

| 모델 | 도달 상태 | 모듈 증명 + 탐색 | 전체 벽시계 |
|---|---|---|---|
| thermal_guard | 426,566 | 59.5 s | 71.2 s |
| thermal_guard_bad | 215,811 | 37.4 s | 41.4 s |
| elevator | 228 | 76.9 s (대부분 "망 = 규칙" 모듈 증명) | 77.2 s |
| cmd_link | 471,071 | 40.0 s | 192.9 s |

중재기에서 Ganglion 명시적 검사기는 k ≥ 10에서 시작하지 못한다(지연 표를 쓰면 k=10에 183초).
기호적 검사기(`loop --symbolic`)는 최악 대기를 찾고 증명하는 데 k=10에서 48초, k=12에서 117초, k=16에서 793초가 걸린다
([../s3/README.md](../s3/README.md) §3). 같은 k=16에서 NuSMV는 검사 하나에 약 3.6초다.

## 결론
1. **정확성**: 세 도구는 50개 검사에서 한 번도 엇갈리지 않았다. Ganglion이 낸 판정과 최악 대기를 Ganglion 코드와 무관한 두 검사기가 확인했다.
   증명서 + 독립 검사기([checker](../../checker/README.md))와는 다른 방향의 교차 확인이다.
2. **속도: 이 규모에서는 NuSMV가 가장 빠르다.**
   - 모든 모델이 BDD에 잘 맞는다. 검사 하나가 Docker 시작을 빼면 1~25초다.
   - thermal_guard의 산술(PI, 비율)도 NuSMV는 30초 안에 끝냈다.
   - 중재기는 k=24에서도 6초 안팎이다.
   - Ganglion 명시적 검사기는 수십만 상태에서 NuSMV와 비슷하거나 느리다. 상태 공간이 커지는 중재기에서는 훨씬 느리다.
3. **Kind 2(SMT)는 산술과 긴 한계에서 약하다.**
   - thermal_guard는 4개 중 3개 속성이 시간 초과다.
   - elevator의 serve2 ≤ 22 증명도 시간 초과다.
   - 중재기 k=24에서는 반례 하나(23틱)를 300초 안에 찾지 못했다.
   - 한계가 커질수록 k-귀납에 필요한 깊이가 커지기 때문으로 보인다.
4. **그러면 Ganglion의 몫은 무엇인가.** 모델 검사 속도로는 경쟁하지 않는다. 다른 도구에 없는 것은 다음과 같다.
   - **최악 대기를 찾는다.** 다른 도구는 W를 받아 확인만 한다. W를 찾으려면 한계를 바꿔 가며 여러 번 돌려야 한다.
   - **망 = 규칙 증명.** NuSMV와 Kind 2가 본 것은 규칙의 전이 시스템이다. 배포되는 망(또는 규칙 표)이 그 규칙과 같다는 것은 Ganglion의 모듈 증명과 상자 증명서가 맡는다.
   - **증명서와 독립 검사기.** NuSMV와 Kind 2의 "참"은 도구를 믿어야 한다. Ganglion의 판정은 수백 줄짜리 검사기로 다시 확인된다.
   - **모듈 단위 assert 증명**, 규칙이 없는 모듈("어떤 출력이든"), 실행기와 가중치 표.
5. **실용적 결론**: 닫힌 고리 검사의 뒷단으로 NuSMV를 붙이는 것이 합리적이다.
   - tsexport가 이미 모델을 내보내므로, 큰 모델은 NuSMV로 확인하고 Ganglion은 최악 대기 탐색과 증명서를 맡는 식으로 나눌 수 있다.
   - 다만 NuSMV의 답은 증명서가 아니다. 인증 근거로 쓰려면 독립 검사기가 확인하는 Ganglion 증명서가 여전히 필요하다.
