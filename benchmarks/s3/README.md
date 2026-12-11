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
