# 실행 순서

`lib.py`의 경로에 12월 9일 시스템, 합성 주행, 키트 2.0이 있어야 함. 장면 이름은 `S03`, `S04`, `S05`, `S06`이고 `S06H`는 바닥을 수평면으로 둔 경우임.

| 순서 | 명령 | 하는 일 |
| --- | --- | --- |
| 1 | `export.py S03` | Solv3R를 한 번 실행해 깊이와 키트 입력을 저장 |
| 2 | `lk_dense.py S03 250`, `lk_dense.py S03 1500` | 키트 `lk.py`로 추적. 앞은 E2·E3용, 뒤는 E4용 |
| 3 | `sections_def.py S03` | 정답 탑뷰에서 주차선 단면 선택 |
| 4 | `maps.py S03` | A, B, C, F, PRED, REF 지도와 `A.csv` 생성 |
| 5 | `e2e3.py S03 fix 1,2,3` | 키트 `bridge.py`, `study.py e3` 실행 |
| 6 | `live.py S03` | 촬영부터 표시까지 시간 측정 |
| 7 | `kit_maps.py S03` | 키트 `study.py maps` 실행 |
| 8 | `template_tables.py`, `final_numbers.py`, `extra_checks.py` | 보고서 표의 수치 계산 |
| 9 | `overview.py`, `video.py success`, `e1_clip.py S03 58`, `real.py` | 그림과 영상 |

`check_same.py`는 지도 코드가 12월 9일 원본과 같은 화면을 내는지(평균 차이 0.003/255), `check_states.py`는 B·C 계산이 키트와 같은지(차이 1e-13 m 이하) 확인함. `run_latent_memory_test.py`는 Solv3R 특징 추적기임.
