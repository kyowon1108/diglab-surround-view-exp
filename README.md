# DIGLAB 근거리 서라운드 뷰 실험 저장소 (E1 / E2 중간 보고)

12월 9일 Solv3R 기반 4-Camera 어안 온라인 매핑(`716496b`)을 그대로 보존한 상태에서, 교수님 실험 키트(`kit/`, 원본 무수정)를 기준으로 **E1(렌즈/깊이/4단계 이중선 점검)**과 **E2(합성 주차장 5개 + 경사로 1개 재관측률)** 결과를 정리한 저장소임.

## 폴더 구성

- `REPORT.md`: 교수님 템플릿 양식과 DIGLAB 보고서 규칙을 반영한 1~4일차 중간 보고서
- `kit/`: 제공받은 근거리 서라운드 뷰 실험 키트 원본 (무수정, `unittest` 16/16 통과)
- `adapters/`: `run_e1.py`, `run_e2.py` (원본 데이터/모델에서 키트 입력 CSV/NPZ 생성)
- `results/e1/`: `lens_px.csv`, `depth.csv`, `manifest.json`, `e1_4step_summary.json`
- `results/e2/`: 장면별 `revisit.csv`, `revisit_by_band.csv`, `events.csv`, `seen.csv`(`tol=5cm`), `manifest.json`, `cameras.json`, `config.json`, `e2_summary.json`
- `report/video_picture/261220/`: 보고서 삽입 Figure 1~7 원본 PNG

## 키트 동작 확인

```bash
cd kit
python3 -m unittest discover -s tests -v
```

## 데이터 포함 범위

- 원본 영상(`AVM-SLAM`, `Blender6`), `.blend`, `gt_range/*.npz`, `Solv3R` 가중치(`.safetensors`)는 용량과 라이선스 문제로 포함하지 않음.
- 어댑터 실행에는 `~/OTFPARK/data/blender6/`, `~/OTFPARK/data/storm/avmslam/`, `~/OTFPARK/solv3r-avmslam/`(읽기 전용)이 있는 로컬 GPU 환경이 필요함.
