# DIGLAB · 이교원 | 근거리 서라운드 뷰 실험 키트

**첫 목표**는 주차 중 앞 카메라에서 보인 기둥과 연석을 옆 카메라가 다시 볼 때, 잘못 그린 경계를 실제로 고칠 수 있는지 확인하는 것입니다. 동봉한 PDF 1~3쪽부터 읽고 다음 순서로 진행합니다.

## 1. 동작 확인

압축을 풀고 run.py가 있는 폴더에서 실행합니다. Python 3.10 이상과 NumPy가 필요합니다. 예제와 평가는 그래픽 장치 없이 작동합니다. 기존 가상환경에서도 실행할 수 있습니다.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py demo
python compare.py --results demo_run/results --out demo_compare
```

- 자동 검사 16개가 통과하고 demo_run/results/manifest.json에 SYNTHETIC CHECK ONLY가 기록되는지 확인하세요.
- demo_run/input은 코드에서 만든 가상 점, 카메라 거리, 임의 시간 기록입니다. 실제 학습이나 학생 모델 실행 결과가 아닙니다. 특히 sections.csv는 측정기를 검사하는 가상 입력입니다.
- 정상적인 예제에서도 'No A.csv', 'No paired B/C map sections', 'Fewer than five drives'가 표시됩니다. 기존 시스템과 실제 지도가 없고 예제는 한 구간만 쓰기 때문입니다.
- 재실행 시 빈 출력 폴더를 지정합니다. 예: python run.py demo --out demo_run_02
- 기존 코드, 원본 데이터, Solv3R 가중치, 실시간 렌더러는 포함하지 않습니다. 통합 지점은 모델 추론 직후와 기존 지도 갱신 직후입니다. 여기의 두 후보 방식은 정적 표식 단위 연구용 초기 구현입니다. 자동 추적, 실시간 화면 전체 복원, 이동 물체 제거는 기존 시스템에서 담당합니다.

## 2. 실제 데이터로 전환

작업 폴더를 data/dev01로 만듭니다. templates에서 필요한 항목만 가져와 실제 값으로 채우세요. 헤더만 있는 빈 파일과 예제용 설정을 통째로 복사하면 안 됩니다. Python에서 저장하는 예시는 FORMATS.md에 있습니다.

| 우선순위 | 학생 코드에서 준비할 자료 | 키트가 만드는 결과 |
|---|---|---|
| 1 | 렌즈 보정값 lens.json, 깊이와 별도 정답 depth.npz | lens_px.csv, depth.csv |
| 2 | 실제로 보인 정적 점 seen.csv 또는 가림 검사용 visibility.npz | events.csv, revisit.csv 및 정답이 있으면 revisit_by_band.csv |
| 3 | 관측 obs.csv 및 정답 truth.csv, 기존 결과 A.csv | predictions.csv, point_detail.csv, point_metrics.csv |
| 4 | 실제 표시 지도의 고정 단면 sections.csv, 시간 timing.csv | map_metrics.csv, latency.csv |
| 5 | 선택적으로 정답 하나만 교체한 obs_D_range.csv, obs_D_pose.csv, obs_D_match.csv | diagnostic_*.csv와 별도 D 행 |

관측을 이미 저장한 경우 처음 두 명령은 생략합니다. 자세한 입력 형식과 좌표계는 [FORMATS.md](FORMATS.md)에 있습니다.

```bash
python collect.py --index data/dev01/crops.csv --out data/dev01/obs.csv
python run.py visibility --npz data/dev01/visibility.npz --cameras data/dev01/cameras.json --out data/dev01/seen.csv --tol 0.05
python run.py run --input data/dev01 --out results/dev01_v1
python compare.py --results results/dev01_v1 --out results/dev01_near
python compare.py --results results/dev01_v1 --band 2-5 --out results/dev01_far
```

run 명령은 입력이 있는 단계만 수행합니다. compare에는 실제로 해당 거리대의 점 오차 결과가 있어야 합니다. 결과에서 빈 값은 평가 불가입니다. 0으로 바꾸지 마세요. 보정 결과를 고정한 다음에야 관측 생성에 반영하세요. 검사 결과가 다음 단계에 자동 적용되지는 않습니다.

## 3. 비교 조건

- **A**는 기존 12월 9일 코드에서 직접 추출합니다. A.csv가 없을 때 A 점수를 만들지 않습니다.
- **B**는 단일 후보를 신뢰도와 이상치에 덜 민감한 Huber 가중치로 평균합니다. visible=0은 모든 방법에서 제외합니다.
- **C**는 첫 관측의 깊이점과 동일 광선의 추정 지면 교점을 보관합니다. 새로운 시점에서 두 후보의 투영 간격이 충분해야 지지도를 갱신합니다. 판단 보류 중에는 첫 깊이점을 내고 상태를 pending으로 기록합니다. 실제 위치가 두 후보 모두와 다르면 오차가 남을 수 있습니다.
- **C_no_gate**는 투영 간격 조건만 끕니다. **C_one**은 첫 후보 한 개에 이동량·각도 조건을 적용한 가중 평균입니다. 한 후보로는 둘 사이의 투영 간격이 정의되지 않습니다. C_one 대 C의 차이는 후보 수와 갱신 규칙이 함께 바뀐 효과입니다.
- **D**는 각각 거리, 자세, 대응만 정답으로 바꿔 반복하는 진단 실험입니다. 조작할 수 있는 변수를 한 번에 하나로 제한합니다. 학습·시험 입력과 섞지 마세요.
- 두 후보가 있을 때 C는 원래 위치를 바꾸지 않고 둘 중 하나를 선택합니다. 한 후보만 유효하면 C_one으로 동작합니다. 지도에 이미 남은 표면의 삭제·교체 효과는 실제 지도를 갱신한 뒤 별도로 측정해야 합니다.
- 시각 t까지의 관측만 쓸 것. 한 물리 카메라의 중복 영상은 동일 시각·동일 표식당 가장 신뢰도 높은 관측 하나로 묶습니다. 여러 물리 카메라 사이에서도 실제 광학 중심 이동과 시차를 검사합니다. 2초 넘는 공백은 새 상태로 시작합니다.
- score_min, baseline_m, angle_deg, sigma_px, duplicate_cm은 예비 설정입니다. 개발 구간에서만 선택하고 최종 시험 전에 고정합니다. 시행마다 코드 버전, 데이터 구간, 차량 자세 출처, 보정값과 설정 파일을 보관하세요.

## 4. 보고

[REPORT.md](REPORT.md)를 복사해 표를 채우세요. 첫 중간 보고에서는 렌즈·깊이 검사, 0.5/1/2초 재관측률, 가장 잘못된 장면 3개를 먼저 보여주세요. 결과가 나쁘거나 재관측이 드물어도 그대로 보고하세요. 실제 차량에 독립 측량이 없으면 위치 오차를 비워 두고 일관성만 보고합니다.

## 5. 코드 위치

| 경로 | 역할 |
|---|---|
| run.py · collect.py · compare.py | 단계 실행, 저장한 깊이에서 관측 추출, 주행별 쌍 비교 |
| nearview/tools.py | 렌즈 투영, 거리 해석, 좌표 변환 |
| nearview/visibility.py · evaluate.py | 정답 가림 검사, 재관측과 위치·지도·시간 집계 |
| nearview/fusion.py | 정답 파일을 읽지 않는 온라인 점 갱신 |
| nearview/demo.py · tests | 재현 가능한 가상 입력과 자동 검사 |
| templates | 입력 열 이름과 예시 설정. 보정값은 가상 수치 |

근거 자료는 [학생 저장소](https://github.com/kyowon1108/gsplat-onthefly-nvs-study/tree/716496bf8f254fa0a83bb52a8dbf5b0efc49a3b7), [Solv3R](https://github.com/ubc-vision/solv3r), [KITTI-360 투영 코드](https://github.com/autonomousvision/kitti360Scripts/blob/master/kitti360scripts/helpers/project.py)를 참조하세요.
