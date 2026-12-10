# 3층 엘리베이터: Codex가 쓰고, Claude가 몰래 검사하고, Ganglion이 증명한다

자연어 문제 하나에서 출발한 교차 검사다. 작성자와 검사자를 나눴다.

1. **문제** ([problem.md](problem.md)): 입출력 이름과 타입은 고정했다. 원하는 동작은 10가지다(호출 기억, 문 3틱 유지, 문이 안 닫혔으면 출발 금지, 방향 유지, 비상 정지 등).
2. **작성자: Codex** ([prompt1.txt](prompt1.txt)): 문제만 보고 규칙 모듈 6종(7개)과 시스템 assert 13개를 썼다. 사람이 고친 곳은 없다.
   - [landing.gn](landing.gn), [request.gn](request.gn)(층마다 1개), [doors.gn](doors.gn), [drive.gn](drive.gn), [alarm_logic.gn](alarm_logic.gn), [elevator.gns](elevator.gns)
3. **검사자: Claude**: 답을 보기 **전에** 문제만 보고 검사 두 가지를 써 두었다. 작성자에게는 보여주지 않았다.
   - **숨긴 assert 12개** ([acceptance_asserts.txt](acceptance_asserts.txt)): 매 틱 성립해야 하는 안전 조건이다. Codex의 시스템 뒤에 붙인 것이 [acceptance.gns](acceptance.gns)다.
   - **폐루프 시뮬레이션** ([acceptance_sim.py](acceptance_sim.py)): 반 층 단위 승강로와 1틱에 열리고 닫히는 문 모형에 무작위 승객, 끼임, 정원 초과, 비상 정지를 섞는다. 다음을 본다.
     - 모든 호출이 40틱 안에 처리되는가 (생존성)
     - 문이 덜 닫힌 채 움직이거나 승강로를 벗어나는가
     - 문이 3틱 이상 열려 있는가
     - 규칙과 신경망이 매 틱 같은가
4. **증명: Ganglion**: 모듈 7개는 망 = 규칙으로 증명했다(경우 1,698개 전수). assert 25개(Codex 13 + 숨긴 12)를 모두 증명했다.

## 결과

| 검사 | Codex의 첫 답 |
|---|---|
| 모듈 7개: 망 = 규칙 | 증명 |
| Codex의 assert 13개 | 증명 |
| 숨긴 assert 12개 | 증명 |
| 시뮬레이션 11회 × 4000틱 | 문제 0, 망·규칙 불일치 0 (가장 긴 대기 22틱) |

첫 답이 모두 통과해서 되돌려 보낼 반례가 없었다.

## 검사가 진짜 잡는가: 돌연변이

통과만 보면 검사가 허술한 것일 수도 있다. 그래서 Codex의 답을 한 줄씩 일부러 망가뜨려 봤다 ([mutants/](mutants/)).

| 돌연변이 | 바꾼 곳 | assert 증명 | 시뮬레이션 |
|---|---|---|---|
| mA | 문 유지 3틱 → 2틱 | 통과 (못 잡음) | **잡음**: 2틱 만에 닫힘 |
| mB | "문 열라고 명령 중이면 정지" 삭제 | **잡음**: 반례 motor=up, door=open | **잡음** |
| mC | 2층에서 1층 호출로 내려가는 조건 삭제 | 통과 (못 잡음) | **잡음**: 1층 호출 40틱 방치 |

assert는 **한 틱 안의** 성질만 증명한다. "몇 틱 동안", "언젠가는" 같은 시간에 걸친 성질은 시뮬레이션이 잡는다. 둘은 서로를 대신하지 못하고, 함께 써야 한다.

## 실행

```
python -m ganglion system prove examples/elevator/acceptance.gns    # 모듈 + assert 25개 (약 30초)
python examples/elevator/acceptance_sim.py examples/elevator/elevator.gns
python -m ganglion view examples/elevator/elevator.gns -o build/elevator.html
python -m unittest tests.test_system.TestElevator                   # 위 전부 + 돌연변이
```
