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
