# 사전 조사: "AI가 신경망 가중치를 만든다" 현황 (2026-12)

## 1. 네 갈래의 기존 연구

### A. 사람이 규칙을 쓰고 → 컴파일러가 가중치로 (정확, 수동)
- **RASP** (2021): 트랜스포머 연산을 프로그래밍 언어로 정리.
- **Tracr** (DeepMind, 2023): RASP → 트랜스포머 가중치 컴파일. MLP는 조밀한 룩업 테이블. https://github.com/google-deepmind/tracr
- **ALTA** (DeepMind, TMLR 2025): 루프 지원, Universal Transformer로 컴파일, MLP를 희소 전이 규칙으로. https://github.com/google-deepmind/alta
- 개인 프로젝트: WeightLang(`weightc`), neural-weights-compiler, handwired(JS → 신경망), handnet, handwritten-poker-net.
- **한계**: 사람이 전용 언어로 직접 짜야 함. 모델 크기도 컴파일러가 기계적으로 정함 (최소화 X).

### B. LLM이 가중치를 직접 읽고/씀 (자동, 근사)
- **MIT "Weight-space programming"** (2026.11): LLM이 학습 없이 게임 정책망 가중치를 한 번에 작성, 학습된 망보다 높은 점수 보고.
  https://rikiyat.github.io/blog/weight-space-programming/ — 재현 결과는 엇갈림.
- 후속: *Weight-Space Programming Doesn't Need Transformers* https://arxiv.org/pdf/2611.22055
- 목록: https://github.com/da03/sajjad-awesome-weight-space-programming
- **한계**: 결과가 "대략 잘함" 수준. 정확성 보장 없음. 숫자를 직접 쓰므로 큰 망에서 오류가 쉬움.

### C. 자연어 → 작은 신경망으로 "컴파일" (학습된 컴파일러)
- **Program-as-Weights** (2026.7, NeurIPS 2026): 4B 컴파일러가 영어 명세 → 어댑터 가중치, 0.6B 인터프리터가 실행. https://arxiv.org/abs/2607.02512
- **한계**: 퍼지 함수(분류·추출 등) 대상. 엄밀한 제어 로직, 정확성 보장은 목표가 아님.

### D. 가중치 생성 모델 (하이퍼네트워크/확산)
- Text2Weight (2025) https://arxiv.org/abs/2508.13633, D2NWG https://arxiv.org/abs/2402.18153,
  HyperCLIP/HyperLDM https://arxiv.org/abs/2210.08942, HyperFields https://arxiv.org/pdf/2310.17075
- **한계**: 대량의 (과제, 가중치) 학습 데이터가 필요. 정해진 구조 안에서만 생성.

## 2. 빈자리 = Ganglion의 위치

| | 자동(AI) | 정확성 보장 | 크기 결정/최소화 | 제어 로직(상태·신호) |
|---|---|---|---|---|
| A. Tracr/ALTA | ✗ | ✓ | △ | △ |
| B. LLM 직접 작성 | ✓ | ✗ | △ | △ |
| C. Program-as-Weights | ✓ | ✗ | ✗ | ✗ |
| D. 가중치 생성 모델 | ✓ | ✗ | ✗ | ✗ |
| **Ganglion** | **✓** | **✓** | **✓** | **✓** |

핵심 아이디어: **AI는 "규칙"과 "크기"를 정하고, 가중치 수치는 결정적 컴파일러가 만들고, 검증기가 정확성을 보장한다.**
덤으로, B 방식(AI가 숫자를 직접 씀)도 백엔드로 넣어 **같은 문제에서 두 방식을 비교**할 수 있다.
