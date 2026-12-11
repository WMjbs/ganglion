# Command link — Ganglion 실무 프로젝트 2

손실 있는 직렬 링크 너머의 원격 액추에이터에 명령을 보내는 링크다. 호스트 MCU와 장치 MCU 양쪽 로직을 한 시스템으로 쓴다.
thermal guard(프로젝트 1, 아날로그 제어 고리)와 성격이 다르다. 상태 기계, 재전송, 중복 제거, 감시 타이머, 두 장치 사이의
상호작용을 다룬다. 명세·증명서·독립 검사기가 프로젝트 1에만 맞춰진 것이 아닌지 보는 것이 목적이다.

## 절차 (엘리베이터와 같은 교차 검사)

1. **문제** ([problem.md](problem.md)): 입출력 이름과 타입을 고정하고 원하는 동작 11가지를 적었다.
2. **검사자: Claude**: 답을 보기 **전에** 숨긴 검사를 썼다([checks/](checks/)). Codex에게는 보여주지 않았다.
   - 세상 모형: 호스트 앱([app.gn](checks/app.gn)), 끊김([line.gn](checks/line.gn)),
     프레임과 ack 방향의 손실([link_f.gn](checks/link_f.gn), [link_b.gn](checks/link_b.gn): 살아 있으면 연속 손실 2개까지),
     점수판([score.gn](checks/score.gn): 받아들인 마지막 명령과 그 적용 여부).
   - 성질 10개([loop.gnv.in](checks/loop.gnv.in)): 정확히 한 번 적용, sent_ok는 적용됐다는 뜻, 감시 타이머, 거짓 감시 없음,
     link_err, 호스트는 반드시 끝낸다, 받아들인 명령은 포기하지 않는 한 적용된다.
3. **검사의 검사**: 숨긴 검사가 맞는지 보려고 Claude가 참조 설계를 따로 썼다([reference/](reference/), Codex에게 비공개).
   포기하면 ping의 ack로 장치의 순서 비트를 다시 맞춘다. 10개 모두 증명됐다.
   그리고 흔한 실수 두 가지를 돌연변이로 넣었다([mutants/](mutants/)).
4. **작성자: Codex** ([prompt1.txt](prompt1.txt)): 문제만 있는 저장소 사본(숨긴 검사, 참조 설계, `projects/` 없음)에서
   쓰기 권한으로 일했다. `system prove`와 `loop`를 직접 돌렸고, 자기 세상 모형도 따로 썼다([round1/codex_checks/](round1/codex_checks/)).
   실행 기록의 명령 19개 중 작업 폴더 밖을 읽은 것은 없다(상위 폴더의 AGENTS.md를 찾았지만 없었다).
5. **증명과 증명서**: Ganglion이 증명하고, `ganglion certify`가 증명서를 내고, 독립 검사기가 다시 확인한다.

## 결과 (2026-12-11)

| 설계 | 모듈 망 = 규칙 | 성질 10개 | 도달 상태 |
|---|---|---|---|
| 참조 (Claude) | 3개 증명 | 모두 증명. 호스트 종료 최악 12틱, 적용 최악 9틱 | 421,359 |
| 돌연변이 flip: 포기하면 순서 비트를 바꾸고 바로 다음 명령 | | **p4, r2 실패** (15틱 반례, 3틱 올가미) | |
| 돌연변이 keep: 포기해도 순서 비트를 그대로 | | **p4, r2 실패** (15틱 반례, 3틱 올가미) | |
| **Codex 1차** ([round1/](round1/)) | 5개 증명, assert 10개 증명 | **모두 증명**. 최악 12틱 / 9틱 | 471,071 |

**함정**: 교대 비트 프로토콜에서 명령을 포기하면, 장치가 그 명령을 받았는지 호스트는 모른다. 순서 비트를 바꾸든 그대로 두든
한쪽 경우에서 다음 명령이 "재전송된 옛 명령"으로 보여 버려진다. 호스트는 ack를 받았으니 sent_ok를 낸다. 즉 "전달 확인"이 거짓이 된다.
돌연변이 둘 다 15틱 실행으로 잡혔다. 무작위 시험으로는 4번 연속 손실과 그 뒤의 정확한 타이밍이 함께 나와야 보이는 버그다.

**Codex의 답은 처음부터 맞았다.** 방법은 참조 설계와 다르다.
- 참조 설계: 포기한 뒤 동기화 단계에서 ping의 ack로 장치의 순서 비트를 다시 맞춘다.
- Codex: 장치가 **시간으로 구별**한다. 같은 명령의 사본은 9틱 안에 온다(3틱마다, 최대 4번). 같은 순서 비트라도 데이터 없이 9틱이 지난 뒤 오면
  새 명령이다. 앞 명령이 통째로 사라졌다면 그 명령의 포기까지 12틱 넘게 걸리기 때문이다.
  경계가 정확히 맞물린다(사본 간격 최대 8틱 침묵 < 9).
- Codex의 방법은 "보낸 것은 다음 틱에 도착하거나 사라진다"(문제의 링크 가정)에 기댄다. 지연이 변하는 링크라면 다시 증명해야 한다.

**가혹한 링크** (손실 한도 없음, [checks/harsh](checks/harsh/), `harsh.gnv`): 참조와 Codex 1차 모두 안전 성질(p1–p6, p8)과
호스트 종료(r1)가 그대로 증명된다. 손실 한도는 거짓 감시 없음(p7)과 전달(r2)에만 필요하다.

**증명서와 독립 검사기**: `ganglion certify projects/cmd_link/round1/loop.gnv`가 주장 25개(모듈 5, assert 10, 시간 성질 10)를
5분 20초에 냈다(증거 17 MB). 독립 검사기는 25개를 **모두 확인**하고 받아들였다(3분 30초). 프로젝트 1을 위해 만든 명세와 검사기가
고치지 않고 새 종류의 프로젝트에 그대로 맞았다.

**도구에 대한 관찰**
- 명시적 탐색은 도달 상태 × 자유 값(47만 × 64 = 3천만)의 배열을 만든다. `loop` 두 개를 동시에 돌리면 메모리가 부족해 멈췄다
  (하나씩은 문제없음). 상태가 수백만을 넘으면 탐색을 나눠야 한다.
- 거짓 감시 없음(p7)은 `once(12, …)` 감시 상태 때문에 도달 상태가 230만으로 늘어 가장 오래 걸렸다(약 60초).

## 실행
```
python -m ganglion system prove projects/cmd_link/round1/link.gns        # 모듈 5 + Codex assert 10
python -m ganglion loop projects/cmd_link/round1/loop.gnv                # 숨긴 성질 10, 약 3분
python -m ganglion loop projects/cmd_link/mutants/flip/loop.gnv          # NOT PROVED: p4, r2
python -m ganglion certify projects/cmd_link/round1/loop.gnv -o build/cmdlink_cert
python checker/gncheck.py build/cmdlink_cert/cert.json
```
