# gncheck: 독립 증명서 검사기

`ganglion certify`가 만든 증명서(`ganglion-cert/2`, [명세 §9](../docs/spec.md))를 확인하는 **두 번째 구현**이다.

- **누가 어떻게 썼나**: Codex가 [BRIEF.md](BRIEF.md)를 받고 명세(`docs/spec.md`)만 보고 썼다(2026-12-11).
  빈 작업 폴더에서 Ganglion 코드 없이 작업했다. 실행 기록의 명령 56개 중 작업 폴더 밖을 읽은 것은 없다.
- **의존성**: Python 3.9+ 표준 라이브러리와 numpy. `ganglion` 패키지를 import하지 않는다.
- **명세 결함 목록**: [SPEC_ISSUES.md](SPEC_ISSUES.md). 명세가 모호했던 17곳과 검사기가 고른 해석이다.
  명세 v1.0-draft에 반영한 내용은 명세 끝의 "결함 기록"에 있다.

```
python checker/gncheck.py CERT_DIR/cert.json [--limit N]     # 기본 한도 10,000,000 경우
```
주장마다 `CHECKED`, `REJECTED (이유)`, `NOT CHECKED (이유)` 중 하나를 출력한다. 마지막 줄은 `CERTIFICATE ACCEPTED`나
`CERTIFICATE REJECTED`다. 하나라도 거부되면 종료 코드 1이다.

**믿어야 하는 것**: 이 파일(약 1,360줄), Python, numpy. Ganglion 본체(약 12,000줄)와 CP-SAT, Z3는 믿지 않아도 된다.
예외는 증거가 `solver`인 모듈 주장이다. 이 주장은 `NOT CHECKED`로 보고된다(큰 모듈의 망 = 규칙).

첫 결과 (2026-12-11):

| 증명서 | 결과 | 시간 |
|---|---|---|
| thermal guard (모듈 5, assert 4, 시간 속성 4) | 받아들임. 확인 안 함: 큰 모듈 3개의 망 = 규칙(솔버 증거). S4는 `--limit 1e8`로 확인(7,100만 경우) | 27초 |
| thermal guard, 나쁜 히터 (오경보 반례) | 받아들임 (반례 재실행) | 8초 |
| 엘리베이터 (assert 13, 시간 속성 7) | 받아들임 | 1초 미만 |
| 엘리베이터 round1 (굶주림 올가미) | 받아들임 (올가미 재실행) | 1초 미만 |
| reflex (열린 모듈, assert 5) | 받아들임 | 1초 미만 |
| 변조 6가지 (노드 삭제, worst 낮춤, 원본 수정, 반례 아님, 올가미 아님, 순위 평탄화) | 모두 거부 | |

이 검사기가 처음 돌았을 때 기준 구현의 버그 하나를 찾았다. 증거 파일(.gz)을 텍스트로 보고 해시를 냈던 것이다.
