# S3: if/else + CBMC 대 Ganglion

"왜 if/else가 아니라 망인가"를 잰다([design §6.12](../../docs/design.md)).
CBMC도 C를 SAT/SMT에 넣는 도구라, 솔버 기술은 같고 표현만 다르다.
if/else 쪽은 규칙이 곧 코드라서 "코드 = 규칙" 증명이 필요 없다. 그래서 비교하는 것은 다음 둘이다.
1. 시스템 안전 속성(assert)
2. AI가 쓴 로직

도구: CBMC 6.11 (공식 릴리스 .deb). 이미지는 `docker build -t ganglion-cbmc benchmarks/s3`로 만든다.
```
docker run --rm -v "<이 폴더>:/work" ganglion-cbmc cbmc reflex/safety_harness.c
```

## 1. reflex (2026-12-11)
[reflex/modules.h](reflex/modules.h)는 examples/reflex의 규칙 모듈(sensor, safety, gate)을 평범한 if/else C로 옮긴 것이다.
상태는 Ganglion과 같이 선언 범위의 모든 값(비결정 값)으로 둔다.

| 질문 | if/else + CBMC | Ganglion `system prove` |
|---|---|---|
| 안전 assert 4개, 뇌 출력은 **아무 값**(0..10) | 모두 증명, 1.3 s ([safety_harness.c](reflex/safety_harness.c)) | 모두 증명 ("for ANY weights of brain") |
| no_overshoot, 정상 뇌 | 증명, 0.2 s ([overshoot_harness.c](reflex/overshoot_harness.c)) | 증명 |
| no_overshoot, 틀린 뇌 (`-DBAD`) | 반례 즉시: setpoint 15, temp 17에서 가열 | (예제의 brain_bad.json으로 반례) |
| 전체 시간 | 1.3 s (Docker 시작 포함) | 3.7 s (모듈 컴파일과 "망 = 규칙" 증명 포함) |

**결론 (이 예제)**: 차이가 없다.
- 규칙 없는 B 모듈에 대한 "어떤 출력이든 안전" 증명은 C에서도 출력을 `nondet`으로 두면 똑같이 된다.
  이것은 감시기 구조(Simplex)의 장점이지 망이라는 표현의 장점이 아니다.
- 이 크기에서는 두 쪽 모두 즉시 끝난다.

남은 망의 후보 장점은 입력과 무관한 실행 시간과 가중치 표 교체다. 다음은 elevator와 bms(큰 시스템), 그리고 AI 작성 비교다.

## 2. elevator (2026-12-11)
[elevator/modules.h](elevator/modules.h)는 examples/elevator(2차)를 if/else C로 옮긴 것이다.
[diff_test.py](elevator/diff_test.py)로 규칙 인터프리터와 **모든 (입력, 상태) 294,912가지에서 같음**을 확인했다.

| 질문 | if/else + CBMC | Ganglion |
|---|---|---|
| 한 스텝 assert 13개 ([step_harness.c](elevator/step_harness.c)) | 모두 증명, 0.1 s | 모두 증명, 1분 24초 (거의 request.gn 컴파일) |
| 시간 속성 ([loop_harness.c](elevator/loop_harness.c), loop.gnv와 같은 환경 모델) | N틱까지만: N=40 3.5 s, N=60 약 11 s, N=80 29 s | 모든 시간: 도달 상태 228개 전부 탐색, 속성마다 수 ms |
| 최악 대기 | 제한을 바꿔 여러 번 실행해 찾는다 (21에서 실패, 22에서 통과) | 한 번에 정확한 값 22 / 10 / 22와 그 실행 |
| 영원히 기다리는 실행 | N틱 안에서만 보인다 | 순환(lasso)을 찾아 보여 준다 |

**결론 (이 예제)**
- 한 스텝 속성은 CBMC가 훨씬 빠르다. Ganglion은 컴파일과 "망 = 규칙" 증명 비용을 낸다.
- 시간 속성에서 처음으로 차이가 난다. CBMC는 유한한 깊이까지만 확인하고, 그 깊이가 충분한지는 알려 주지 않는다
  (k-귀납법과 사람이 쓴 불변식이 필요하다). Ganglion은 모든 시간에 대한 증명과 정확한 최악 대기를 낸다.
- 다만 이 장점은 망이라는 표현이 아니라 **Ganglion의 시간 속성 검사기**(명시적 상태 탐색)에서 나온다.
  상태 공간이 크면 명시적 탐색은 터지고, 기호적인 CBMC가 유리해질 수 있다.

## 3. 규모: 시간 속성 검사기는 어디서 버티지 못하나 (2026-12-11)
[scale/arbiter.py](scale/arbiter.py)는 k개 클라이언트의 라운드로빈 중재기를 만든다.
속성은 "요청은 k틱 안에 허가된다"이고, 최악 대기는 k−1이다. 같은 로직을 C로도 만든다.

| k | 도달 상태 | 명시적 (처음) | 명시적 + 지연 표 | **기호적 IC3/PDR** (`loop --symbolic`) | CBMC (2k+2틱까지만) |
|---|---|---|---|---|---|
| 6 | 192 | 0.6 s | | 4.3 s | 7.8 s |
| 8 | 1,024 | 18 s | 19 s | 19 s | 7.6 s |
| 10 | 약 5천 | 시작 못 함 | 183 s | **48 s** | 20 s |
| 12 | 약 2.5만 | 시작 못 함 | > 900 s | **117 s** | 33 s |
| 16 | 약 50만 | 시작 못 함 | | **793 s** | 68 s |
| 24 | | | | | 585 s |

기호적 검사기의 시간은 속성 두 개(serve0, serve(k−1))를 모두 증명하고 정확한 최악 대기 k−1을 찾은 합계다.
명시적·기호적 Ganglion은 **모든 시간**에 대한 증명이고, CBMC는 유한한 깊이까지의 확인이다.

**결론 (처음)**: 새 정체성(§0)의 핵심인 시간 속성 검사기가 k=10에서 멈췄다. 모듈을 (입력 × 상태) 전체 표로 만들고, 상태를 하나씩 탐색하기 때문이다.
CBMC는 완만하게 늘지만 유한한 깊이까지만 본다.
다음 과제: 규칙을 전이 관계로 바꿔 기호적 무한 시간 증명(IC3/PDR, Z3의 Spacer)에 넣는다.
목표는 "모든 시간에 대한 증명 + 정확한 최악 대기"를 큰 상태 공간에서도 내는 것이다.

**고친 것 (같은 날)**
1. **지연 표**: 모듈 경우의 수가 4백만을 넘으면 표를 미리 만들지 않고, 필요한 경우만 vexec로 계산한다([temporal.py](../../ganglion/temporal.py)).
   명시적 검사기가 k=10까지 간다. 도달 상태와 탐색 시간이 한계다.
2. **기호적 검사기** [symtemporal.py](../../ganglion/symtemporal.py) (`ganglion loop --symbolic`): 규칙을 Z3 전이 관계로 옮기고
   Spacer(IC3/PDR)로 "나쁜 상태에 도달할 수 없음"을 증명한다. 상태를 나열하지 않는다.
   - `respond ... within W`: 먼저 유한 깊이 펼치기(BMC)로 실제로 나오는 가장 긴 대기 L을 찾고, "대기 ≤ L"을 증명한다.
     안 되면 L을 늘린다. 느슨한 한계의 증명은 매우 느리고(elevator: "≤ 40"은 300초 넘음) 정확한 한계는 빠르기("≤ 10"은 26초) 때문이다.
   - `within` 없는 `respond`(영원히 기다리는 실행 찾기)와 열린 모듈은 아직 명시적 검사기만 다룬다.
   - [tests/test_symtemporal.py](../../tests/test_symtemporal.py): 연산자, 가장 짧은 반례 길이, elevator 변종 판정, 중재기 최악 대기가 명시적 검사기와 같다.
