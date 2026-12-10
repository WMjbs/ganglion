# 3층 엘리베이터: Codex가 쓰고, Claude가 몰래 검사하고, Ganglion이 증명한다

자연어 문제 하나에서 출발한 교차 검사다. 작성자와 검사자를 나눴다.

1. **문제** ([problem.md](problem.md)): 입출력 이름과 타입은 고정했다. 원하는 동작은 10가지다(호출 기억, 문 3틱 유지, 문이 안 닫혔으면 출발 금지, 방향 유지, 비상 정지 등).
2. **작성자: Codex**: 문제만 보고 규칙 모듈과 시스템 assert를 쓴다. 사람이 고친 곳은 없다.
3. **검사자: Claude**: 답을 보기 **전에** 문제만 보고 검사를 써 두었다. 작성자에게는 보여주지 않았다(Codex는 이 폴더가 빠진 사본에서 일했다).
   - **숨긴 assert 12개** ([acceptance_asserts.txt](acceptance_asserts.txt)): 매 틱 성립해야 하는 안전 조건이다.
   - **폐루프 시뮬레이션** ([acceptance_sim.py](acceptance_sim.py)): 반 층 단위 승강로와 문 모형에 무작위 승객, 끼임, 정원 초과, 비상 정지를 섞는다. 호출이 40틱 안에 처리되는지, 문이 열린 채 움직이지 않는지, 문이 3틱 이상 열려 있는지, 규칙과 신경망이 매 틱 같은지 본다.
   - **시간에 걸친 성질의 전수 증명** ([loop.gnv](loop.gnv), `ganglion loop`): 아래에서 설명한다.
4. **증명: Ganglion**: 망 = 규칙(모듈마다 전수), assert, 시간 성질을 모두 증명한다.

## 두 번의 라운드

| | 1차 ([round1/](round1/), [prompt1.txt](prompt1.txt)) | 2차 (이 폴더, [prompt2.txt](prompt2.txt)) |
|---|---|---|
| Codex가 받은 것 | 문제 | 문제 + 굶주림 반례 + 요구 11 |
| 모듈 / Codex assert | 7개 / 13개 | 8개 / 13개 (3개는 요구 11에 맞게 고치고 이유를 주석으로 남김) |
| 망 = 규칙, Codex assert, 숨긴 assert 12개 | 모두 증명 | 모두 증명 |
| 무작위 시뮬레이션 | 문제 0 (11회 × 4000틱) | 문제 0 (5회 × 4000틱) |
| 안전 시간 성질 4개 | 증명 | 증명 |
| 호출 처리 (`respond`) | **굶주림**: 영원히 기다리는 실행이 있음 | **증명**: 최악 대기 0·2층 22틱, 1층 10틱 |

### 1차에서 찾은 문제: 굶주림 ([round1/starvation.gnv](round1/starvation.gnv))

카가 서 있는 층의 버튼을 문이 닫히기 시작할 때마다(4틱마다) 누르면 문이 계속 다시 열린다. 카는 그 층을 영원히 떠나지 못하고, 다른 층 호출은 끝없이 기다린다.

- 1차 답은 problem.md의 요구 10가지를 모두 지킨다. 문제 문장 자체에 빈틈이 있었다.
- 무작위 시뮬레이션은 44,000틱 동안 한 번도 이 타이밍을 만나지 못했다. 전수 증명은 바로 찾았다(4틱 고리 반례).
- 1차 답은 "서 있는 층의 버튼 누름"도 방해로 셀 때만 대기 한계가 증명된다(최악 20틱, 1층 8틱; [round1/loop.gnv](round1/loop.gnv)).

### 2차: 반례만 돌려주고 고치게 했다

Codex에게는 반례 실행(틱별 표)과 새 요구 11만 주었다(검사 내용은 주지 않았다).

> 11. 다른 층에 기다리는 호출이 있으면, 지금 층의 버튼이 계속 눌려도 카는 결국 그 층을 떠나 다른 호출을 처리해야 한다. 비상 정지, 정원 초과, 장애물로 붙잡혀 있는 동안은 예외다. 지금 층의 버튼은 기억해 두었다가 나중에 처리한다.

Codex는 층별 요청 모듈 3개를 하나([request.gn](request.gn))로 합쳤다. 이번 방문에서 이미 처리한 층을 기억해, 다른 층 호출이 있으면 다시 열지 않고 그 호출은 남겨 둔다. 결과는 위 표와 같다. 추가 방해 조건 없이 호출 처리가 증명됐다. 미뤘다가 다시 와서 처리하는 경우 때문에 최악 대기는 2틱 늘었다.

## 시간에 걸친 성질의 증명 ([loop.gnv](loop.gnv), `ganglion loop`)

assert는 한 틱만 본다. "문은 3틱 이상 열려 있다", "호출은 언젠가 처리된다"는 시간에 걸친 성질이라 여러 틱을 이어서 봐야 한다. 그래서 세상의 모형을 규칙 모듈로 쓰고, 제어기와 닫힌 고리로 묶어 **도달 가능한 모든 상태**를 전부 훑는다.

- **세상 모형**: 제어기와 같은 .gn 규칙으로 쓴다. 검사에만 쓰이고 배포되지 않는다.
  - [sensors.gn](sensors.gn): 카 위치 → at_floor, floor
  - [doorway.gn](doorway.gn): 문 → door_closed, obstruct (문 사이 사람은 아무 틱에나 나타날 수 있다)
  - [shaft.gn](shaft.gn): 모터가 카를 반 층씩 움직이고, 문이 1틱에 열리고 닫힌다
- **자유 입력**: 매 틱 모든 값을 다 시도한다. call0..2, overload, estop, 문 사이 사람.
- **과거 시제 연산자**: `prev(c)`, `held(N, c)`, `once(N, c)`, `since(a, b)`. 각각 작은 감시 상태가 되어 같이 돈다.
- **`respond T ~> G unless U within N`**: T가 오면 G가 온다. U(방해)가 있는 틱은 시계를 처음부터 다시 잰다. 최악의 대기를 **정확히** 계산하고, 그 최악의 실행을 보여준다. 영원히 기다리는 실행이 있으면 반복 고리(lasso)를 보여준다.

2차 답 기준으로 도달 가능한 상태는 228개, 매 틱 자유 입력은 64가지다. 성질 증명은 1초 미만이고, 모듈 증명을 포함하면 수십 초다.

## 검사가 진짜 잡는가: 돌연변이 ([round1/mutants/](round1/mutants/))

통과만 보면 검사가 허술한 것일 수도 있다. 그래서 1차 답을 한 줄씩 일부러 망가뜨려 봤다.

| 돌연변이 | 바꾼 곳 | 한 틱 assert | 무작위 시뮬레이션 | 시간 성질 증명 (`loop`) |
|---|---|---|---|---|
| mA | 문 유지 3틱 → 2틱 | 못 잡음 | 잡음 | **잡음**: door_dwell |
| mB | "문 열라고 명령 중이면 정지" 삭제 | 잡음 | 잡음 | **잡음**: 5개 실패 |
| mC | 2층에서 1층 호출로 내려가는 조건 삭제 | 못 잡음 | 잡음 | **잡음**: serve1 (영원히 대기) |

한 틱 assert는 시간에 걸친 성질을 못 잡는다. 무작위 시뮬레이션은 잡더라도 운에 기댄다. `loop`는 셋을 모두 증명으로 잡았고, 시뮬레이션이 놓친 굶주림까지 찾았다.

## 실행

```
python -m ganglion system prove examples/elevator/acceptance.gns    # 모듈 + assert 25개 (Codex 13 + 숨긴 12)
python examples/elevator/acceptance_sim.py examples/elevator/elevator.gns
python -m ganglion loop examples/elevator/loop.gnv                  # 시간 성질 7개, 최악 대기 포함
python -m ganglion loop examples/elevator/round1/starvation.gnv     # 1차 답: NOT PROVED + 반복 고리
python -m ganglion view examples/elevator/elevator.gns -o build/elevator.html
python -m unittest tests.test_system.TestElevator tests.test_temporal  # 위 전부 + 돌연변이
```
