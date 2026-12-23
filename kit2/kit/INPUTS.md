# 데이터 연결과 입력 형식

## 좌표와 단위

- 파일은 UTF-8 형식이다. t는 주행 시작부터의 초다. 모든 파일에 **동일한 원본에서 추출한 같은 시각**을 기록한다. 시간 보간이나 근사 결합을 자동으로 하지 않는다. 모든 길이는 표에 cm가 붙은 경우만 센티미터이고 나머지는 미터다.
- 카메라 좌표는 오른쪽 +X, 아래 +Y, 정면 +Z다. 차량 중심 좌표는 전방 +X, 좌측 +Y, 위 +Z다. 좌표 변환은 열벡터를 기준으로 한다. T_wc는 카메라 좌표를 세계로 보낸다. 차체 중심이 뒷차축과 다르면 중심 변환을 반영한다.
- 모든 가상 카메라의 회전은 포함한다. 한 물리 카메라에서 나온 가상 화면들의 광학 중심은 같다. K는 **해당 가상 화면의 실제 해상도에서** 계산한 3×3 내부 행렬이다.
- config.json은 kit/templates/config.json을 참고하되 반드시 width_m과 length_m을 확인한다. 학생의 12월 20일 합성 실험은 폭 2.36, 길이 5.04를 썼다. 실제 주행의 차체 값은 별도로 확인한다.
- 입력과 출력 폴더를 분리한다. demo 결과에서 복사한 가상 자료와 실험 자료를 섞지 않는다. 선택 항목은 내용이 있을 때만 넣는다.

## E1 추가 실험

기존 adapters/run_e1.py의 run_e1_depth 안에서 가상 화면별 유효 마스크 val_vp, 예측 광축 깊이 d_pred, 가상 화면에서 원본 정답 거리 배열을 찾아가는 mx_g, my_g, val_g를 얻는다. **기존의 smooth 필터를 적용하기 전**에 아래처럼 저장한다. 실제 프로젝트에 맞게 변수 이름을 연결한다. 별도 코드에서 실행하면 키트 최상위 경로를 Python 모듈 검색 경로에 추가한다.

```python
from export_depth import view, write_frame
from bridge import archive
import numpy as np
from pathlib import Path

# 한 시각의 루프 전
views = []
names = []
# 아래는 가상 화면별 루프 안에 둔다. K와 회전은 remap 생성 당시 값을 보관한다.
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
valid = val_vp[vi] & val_g
views.append(view(d_pred[vi], scale, K, T_body_view, gt_npz[file_tag],
                  mx_g, my_g, valid, length_m, width_m))
names.append(file_tag)
archive(Path("data/S03") / "views" / f"{fid}_{vi}.npz", d_pred[vi],
        K, T_wc_est, T_wc_ref, val_vp[vi], scale)
# 모든 가상 화면 처리 후 한 번만 호출
write_frame(Path("data/S03/depth") / f"{fid}.npz", names, views)
```

- 위 예시는 **삽입 위치 설명**이다. archive의 depth_z는 미터 배율 적용 전 광축 깊이다. scale은 프레임별 정답 정렬을 금지하고, 개발용 고정 배율 또는 해당 시각까지 산출한 기존 시스템 배율을 사용한다. 이미 미터 광축 깊이면 1을 쓴다. 가상 시점 방향은 기준 광선을 회전해 실제 어안 영상과 대응하는지 먼저 점검한다.
- T_body_view는 가상 카메라 → 차체 중심, T_wc_est는 가상 카메라 → 추정 세계, T_wc_ref는 가상 카메라 → 정답 세계다. 셋 모두 4×4다. 추정 세계와 정답 세계는 평가 전에 같은 초기 좌표계로 맞춘다. 전체 미래 구간을 사용해 위치를 정렬하지 않는다. 정답 자세를 쓴 실험은 진단 전용으로 명시한다.
- depth/*.npz는 pred_m, gt_m, valid, edge, gap_m을 [가상 화면 수, 높이, 너비] 형태로 담고 cam은 [가상 화면 수]다. pred_m과 gt_m은 **카메라 중심부터의 광선 거리**다. gap_m은 정답점과 차량 사각형의 수평 거리다. 원본 정답 3×3 이웃에서 최댓값과 최솟값의 차이가 중심 거리의 5% 이상인 점은 edge=1이다. 깊이 경계와 페인트 선은 의미가 다르다.
- depth 명령은 swap/에 공통 유효 영역에서만 값이 있는 pred_m, gt_m, mask, cam을 만든다. 누락은 별도 비율로 기록한다. 두 조건의 지도는 서로 다른 인스턴스로 만들고 **미터 거리 결정 직후, 바닥·장애물 분리 전**에 개입한다. 이미 예측을 거친 마스크나 분류를 정답에 다시 맞추지 않는다. 화면 색, 자세, 보정, 시각, 후속 처리와 초기 상태를 고정한다. 공통 마스크 밖의 원래 누락은 별도 보고한다.

```python
from depth_pair import inject
# sequence는 매 시각 (변경하지 않는 문맥, 예측 미터 거리, 정답 미터 거리, 유효 마스크)를 제공한다.
# new_mapper()는 초기 상태가 같은 독립 지도, step은 두 입력 모두에 같은 함수를 사용한다.
for predicted, reference in inject(sequence, new_mapper, step):
    # step(map_instance, context, metric_range, mask)에서 중복 배율 적용은 금지한다.
    record_sections(predicted, reference)
```

학생 지도 생성기는 별도 환경에 있으므로 new_mapper, step, record_sections는 기존 코드에서 연결한다. 단면이 생성되기 전까지 지도 개선을 주장하지 않는다.

## E2 및 E3 입력 경로 1 · 가상 화면을 저장할 수 있는 경우

stage_scene.py로 복사한 폴더에 다음 두 표를 추가한다. run_e2.py의 gt_range 정답 좌표와 시각은 동일하게 유지한다. 시험용 0.5초, 1초, 2초 내의 **모든 시각**에 깊이를 출력한다. 8장만 등간격으로 고른 기존 E1 표본은 사용할 수 없다.

| 파일 | 필수 열 및 작성법 |
|---|---|
| views.csv | scene,t,cam,crop,file,floor_z,sigma_px. file은 폴더 안 상대 경로다. archive로 만든 화면 하나당 한 줄이다. floor_z는 검출한 국소 바닥 높이, sigma_px는 독립 개발 구간에서 추정한 투영 오차의 표준편차다. |
| tracks.csv | scene,t,cam,crop,track,u,v,quality. track은 추적기가 발행한 물리점 ID, u,v는 가상 화면 픽셀, quality는 0 초과 1 이하의 신뢰도다. 카메라 간 동일한 물리점으로 연결했을 때만 같은 ID를 부여한다. 새 물체에 동일 ID를 재사용하지 않는다. |

- bridge.py는 정답 표식을 가상 영상으로 투영하고 **예측 깊이**를 읽어 ideal.csv를 만든다. 참조 위치에 대응하는 가상 화면이 없거나 예측이 빠진 경우는 보충하지 않는다. 추적기가 있으면 이와 별개로 obs.csv와 links.csv를 생성한다. 가까운 화면 표식과의 대응을 오프라인에서만 확인한다. 한 표식에 중복된 검출은 가장 가까운 하나만, 한 검출 반경 안에 두 표식이 있으면 미대응으로 처리한다.
- 반경 시작값은 2픽셀이다. --radius 1과 --radius 3도 별도 출력 경로에 적용해 결과 민감도를 기록한다. 자동 생성한 links.csv를 겹침·가림·경계·오연결 사례에서 직접 검수한다. 판별이 어려우면 영상을 확인해 정정하고 정정 이력을 분리 보관한다.
- tracks.csv가 없으면 ideal만 진단할 수 있다. 실제 추적기를 아직 연결하지 못한 경우에만 아래 보조 실험을 쓴다. views.csv에 image 열을 추가해 해당 가상 화면과 동일한 크기의 영상 상대 경로를 넣는다. 기존 OpenCV 환경에서는 별도 설치를 생략한다.

```bash
python -m pip install -r requirements-lk.txt
python lk.py --input data/S03 --out data/S03/tracks.csv
```

lk.py는 각 가상 화면 안에서 밝기 무늬를 따라가는 Lucas–Kanade 광류의 예시다. 서로 다른 화면으로 ID를 넘기지 않는다. 이 결과로 다중 카메라 효과를 판단하지 않는다. 2~4초 구간으로 자료 연결을 먼저 확인하고 대량 처리 시 장면별로 실행한다.

## E2 및 E3 입력 경로 2 · 이미 관측을 내보내는 경우

아래 표를 직접 모아 e3 명령에 넣는다. 표의 예시는 runs/demo/input 및 templates/에 있다. 좌표 세부 사항은 kit/FORMATS.md에도 있다.

| 파일 | 의미 |
|---|---|
| seen.csv | 독립 정답으로 실제로 보이는 표식만 기록. scene,t,end_s,track,cam,cx,cy,cz,gx,gy,gz. c는 카메라 중심, g는 표식 위치다. |
| truth.csv | 장면의 모든 시각에 정답 표식의 세계 위치와 차량 중심 자세. scene,t,track,gx,gy,gz,ego_x,ego_y,yaw_rad. 가려짐과 검출 실패에도 행을 남긴다. 최소 초당 5회 이상, 실제 주행 6회 또는 그 이상 권장. |
| obs.csv | 추적기 ID를 가진 관측. kit/templates/obs.csv와 동일하다. c는 추정 카메라 중심, d는 추정 세계 방향, range_m은 예측 광선 거리다. 측정이 없으면 행을 생략한다. |
| links.csv | scene,t,track,cam,ref. track은 추적기 ID이고 ref는 실제 물리 표식의 정답 ID다. 잘못 연결된 추적도 당시 실제로 가리킨 표식을 기록한다. 어떤 표식에도 대응되지 않으면 -를 쓴다. 중복 가상 화면을 묶은 뒤 물리 카메라별 한 행씩 작성한다. |
| ideal.csv | 선택 입력. 정답 화면 좌표에서 읽은 추정 광선과 예측 거리, 정답 ID를 가진 관측이다. obs.csv와 열은 같다. |
| A.csv | 선택 입력. 12월 9일 원본에서 실제로 표시된 표식 위치를 동일 시각에 기록한다. scene,t,track,px,py,pz. track은 평가용 표식 이름이다. |

## E4 실제 지도 출력

- sections.csv는 scene,t,track,method,dt_s,offsets_cm을 쓴다. 고정 단면 이름 track과 표시 시간 dt_s를 공유한다. 실제 중심에서 부호를 가진 거리 한 개는 3, 두 개는 -2|14, 누락은 빈 마지막 칸이다. 주차선의 두 외곽선을 중심 하나로 합친다. E1은 PRED와 REF, E4는 A와 B와 C를 같은 단면에서 모두 입력한다.
- coverage.csv에는 scene,t,method,valid_px,roi_px를 쓴다. 같은 평가 영역의 전체 픽셀 수를 roi_px, 표시한 픽셀 수를 valid_px로 기록한다.
- timing.csv는 scene,method,capture_s,display_s다. 같은 시계로 초 단위를 쓰고 버린 입력은 표시 시각만 비운다. 처리 프레임 속도와 전체 표시 지연을 구별한다.
- E4에서 전체 지도를 만드는 코드는 학생의 기존 구현을 이용한다. 업데이트의 track이 직전 위치를 교체하게 한다. 가상 예제의 지도 단면은 손으로 지정한 검사 자료다.
