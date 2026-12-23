# 이교원 | 근거리 서라운드 뷰 실험 키트 2.0

**2026.12.20 · 12월 9일 기준 시스템 유지 · 정적 경계 대상**  
먼저 동봉한 DIGLAB_Surround_View_E3_Guide.pdf를 읽고 아래 순서로 시작하세요. 기존 kit/의 원본 실행법도 유지됩니다. 기존 폴더에 덮어쓰지 말고 새 폴더에서 실행하세요.

## 1. 약 5분 내 설치와 점검

Python 3.10 이상, NumPy. Windows와 Linux 모두 압축을 푼 뒤 study.py가 보이는 폴더에서 실행합니다. 이미 NumPy가 설치된 기존 실험 환경에서는 첫 줄을 생략할 수 있습니다. 새 결과에는 새 출력 경로를 지정하세요.

```bash
python -m pip install -r requirements.txt
python verify.py
python study.py replay --out runs/replay
python study.py demo --out runs/demo
```

- verify.py는 기존 16개와 신규 13개 검사를 따로 실행합니다. 두 번의 OK가 나오는지 봅니다.
- replay는 공개된 기록을 다시 집계합니다. runs/replay/replay.csv의 near, 2.0 행에서 33개 중 32개, 새 카메라만 1개, 후속 두 시각 이상 29개가 나와야 합니다.
- demo는 가상의 추적 오류, 거리, 지도 단면과 지연을 만듭니다. 논문 수치에 넣지 마세요. “No A.csv” 또는 “A.csv missing”은 원본이 없는 모의 예제에서 정상입니다.
- runs/demo/input은 직접 표를 준비할 때 볼 완성 예시입니다. runs/demo/views는 가상 카메라 파일 예시입니다. runs/demo/e3, depth, maps, bridge_check 폴더에서 각각 결과를 확인합니다.
- 명령을 반복할 때 기존 출력은 보존하고 새 이름을 지정합니다. 모든 명령은 장면 하나부터 먼저 검증하세요.

## 2. 실제 작업 순서

[연결 방법과 입력 규격](INPUTS.md) · [결과 읽기](METRICS.md) · [제출 양식](REPORT.md)

1. **5일차** — 합성 주차장 S03의 기둥 또는 S04의 차량 하단이 나타나는 구간을 고릅니다. E1에서 예측 거리와 정답 거리만 바꾸는 실험을 하고, 동시에 정답 연결로 E3를 돌립니다. 학습·가중치 변경은 보류합니다.
2. **6일차** — 기존 추적기를 넣어 자동 대응 성공·오연결·누락을 측정합니다. 첫 카메라 고정과 전체 카메라 허용을 비교합니다.
3. **7일차** — 다른 평지 장면과 새 주행으로 반복하고 잘못된 두 후보, 판정 보류, 선택 실패, 추적 실패를 나눠 보고합니다. S06 경사로는 별도 기록합니다.
4. **8~10일차** — 지도에 선택된 위치를 실제로 교체한 뒤 E4 결과를 제출합니다.

### 기존 프로그램 연결 예시

아래 경로는 예시입니다. 첫 줄은 학생 PC에서 기존 run_e2.py가 만든 장면 폴더를 가리켜야 합니다. 공개 저장소에는 truth.csv가 빠져 있습니다. stage_scene.py는 기존 결과를 새 폴더로 복사하며 원본을 수정하지 않습니다. 원본 run_e2.py 자체는 실행 중 일부 결과 폴더를 지우므로 기존 결과를 보존한 별도 작업공간에서만 다시 실행하세요.

```bash
python stage_scene.py --e2 old/e2/scene-03_reverse_B11_pillar --out data/S03
```

그다음 INPUTS.md대로 data/S03에 깊이 배열, views.csv, 선택적으로 tracks.csv를 작성합니다. 새 실험의 카메라, 차량 크기, 시각 기준을 확인하세요. 이미 직접 관측 표를 만들었다면 bridge.py는 건너뛰고 해당 폴더를 e3 입력으로 씁니다.

```bash
python study.py depth --input data/S03 --out runs/S03_depth
python bridge.py --input data/S03 --out inputs/S03
python study.py e3 --input inputs/S03 --out runs/S03_e3
python study.py maps --input data/S03 --out runs/S03_maps
```

각 명령은 독립적입니다. 마지막 maps 명령은 학생의 실제 지도 출력에서 sections.csv를 만든 뒤에만 실행합니다. PRED/REF 및 A/B/C는 서로 다른 폴더에서 비교해도 됩니다. 지도와 표식 평가의 단위를 혼합하지 마세요.

## 3. 코드 구성과 주의점

| 파일 | 역할 |
|---|---|
| kit/ | 기존 코드와 양식. 기존 실행은 이 폴더에서 python run.py 또는 compare.py 사용 |
| recorded/ | 학생 공개 E2 사건표 6개, 근거리 첫 0.5초 발췌, E1 깊이 결과표 |
| export_depth.py · depth_pair.py | 정답 깊이 경계 분류, 광선 거리 변환, 동일 입력 마스크, 지도 연결 함수 |
| stage_scene.py · bridge.py | 기존 결과 연결, 예측값 추출, 정답 화면 위치 투영, 추적 ID 평가용 표 생성 |
| lk.py | 기존 추적기가 없을 때 가상 화면별로 동작하는 선택적 광류 비교 실험 |
| experiments.py · study.py | 기존 후보 선택 코드 활용, 인과적 갱신, 자동 대응·위치·단면 평가와 실행 명령 |
| tests/ · verify.py | 자동 검사. 판정 규칙, 누락·오연결, 입력 분리와 미래 관측 영향 검사 |

### 준비물과 범위

새 코드는 저장된 거리와 관측을 분석하는 연구용 구현입니다. 학생 모델의 실행 파일·가중치, Blender6 원본, AVM-SLAM, 주차장 지도 렌더러는 포함하지 않습니다. 실제 자동 연결 성능은 기존 추적기의 독립적인 ID가 있어야 측정할 수 있습니다. 스크립트의 파일 처리 시간은 시스템 표시 지연이 아닙니다.

### 출처

[학생 실험 저장소 2026-12-20](https://github.com/kyowon1108/diglab-surround-view-exp/tree/aad5e9984ebb5cc519d7e3d61e62823487001a6c)에서 이전에 제공한 kit/와 공개 결과를 가져왔습니다. 원본의 실험 어댑터는 학생 저장소에서 유지합니다. recorded/는 기본 가림 허용 오차 5 cm인 events.csv와 S03~05의 seen.csv 중 최초 거리 0~2 m 표식의 첫 0.5초 자료를 사용합니다. 수치 표는 동일하며 줄바꿈·문자 인코딩은 달라질 수 있습니다. 원본 보고서 그림 4를 안내서에 출처와 함께 실었습니다. 연구실 내부 실험용입니다.
