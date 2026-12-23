# DIGLAB 근거리 서라운드 뷰 실험 저장소

12월 9일 Solv3R 기반 4-Camera 어안 온라인 매핑(`716496b`)을 고정하고, 교수님 실험 키트로 측정한 결과를 차수별로 정리함.

| 차수 | 키트 | 보고서 | 다룬 실험 |
| --- | --- | --- | --- |
| 1차, 2026-12-20 | `kit/` | [REPORT.md](./REPORT.md) | E1 렌즈와 깊이 해석, E2 재관측 기회 |
| 2차, 2026-12-23 | `kit2/kit/` (2.0) | [kit2/REPORT.md](./kit2/REPORT.md) | E1 깊이 교체, E2 자동 연결, E3 위치 후보, E4 실제 지도 |

## 폴더 구성

| 내용 | 1차 | 2차 |
| --- | --- | --- |
| 키트 원본(수정 없음) | `kit/` | `kit2/kit/` |
| 실행 코드 | `adapters/` | `kit2/adapters/` ([실행 순서](./kit2/adapters/README.md)) |
| 결과표와 `manifest.json` | `results/` | `kit2/results/` |
| 그림과 영상 | `report/video_picture/261220/` | `kit2/report/video_picture/261223/` |

## 키트 동작 확인

```bash
cd kit && python3 -m unittest discover -s tests -v
```

```bash
cd kit2/kit && python3 verify.py
```

## 포함하지 않은 자료

- 원본 영상(`AVM-SLAM`, `Blender6`), `.blend`, 정답 거리(`gt_range/*.npz`), 정답 표식 위치(`truth.csv`), `Solv3R` 가중치는 용량과 라이선스 문제로 넣지 않음.
- 실행 코드에는 `~/OTFPARK/data/blender6/`, `~/OTFPARK/data/storm/avmslam/`, `~/OTFPARK/solv3r-avmslam/`이 있는 GPU 환경이 필요함.
