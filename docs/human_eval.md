# 위험 설명(반경·특정 단계)과 사람 평가 검증

점수(가중치 × 확신도, 위치·신원 두 축)는 그대로 두고, 그 위에 사람이 바로 이해하는 설명을 얹는다.

## A·B. 설명 (src/pg/explain.py, config `explain:`)
- **위치 반경**: 단서마다 '하나로 좁혀지는 반경' (정확한 주소 20m, 사업자번호 50m, 가게 전화 100m, 상호 300m,
  정류장·역 500m, 영어 건물명 500m, 도로명만 1km, 동 이름 1.5km, 창밖 2km, 소속 3km, 체인점 20km).
  동·호수 + 주소 = 집 10m. 가장 좁은 단서 × 0.6^(서로 다른 종류 단서 수, 최대 3, 3km 이하만), 하한 20m.
  단계: 집 ≤10m · 건물 ≤30m · 블록 ≤150m · 동네 ≤700m · 구 ≤3km · 도시 · 알 수 없음
- **신원 단계**: 0 없음 / 1 외모만(얼굴·일부 번호) / 2 검색 가능(이름·소속·예약번호·번호판·전화 하나) /
  3 특정 가능(이름+연락처·소속, 이름+주소, 얼굴+이름) / 4 도용 위험(주민·카드번호·신분증)
- 둘 다 **확정만**과 **추정 포함**을 따로. 이유 목록은 정보 종류만 (원문 없음)
- 표시: `analysis.json["explain"]`, 3단계 `report.json["explain"]`(before·expected·after·after_known),
  run_log 줄, compare.png 맨 위 띠, make_story 4·6번 패널, 4단계 게이지 아래(지금 / 예상), 발표용 내보내기 side 그림.
  예: `위치: 반경 약 30m (건물 수준) · 신원: 3단계 특정 가능`

## D. 사람 평가 (사진 세트 단위)
세트 이름별로 결과가 나뉜다: `outputs/sets/<세트>/{photos.json, analysis/, ratings/, eval/}` (git 제외).
사진 폴더는 프로젝트 밖이어도 읽기만 (복사·수정 없음). 하위 폴더까지, 같은 이름은 처음 것만.

노트북 PowerShell (프로젝트 폴더, docs/laptop.md 0번 먼저):
```powershell
# 1) 2단계 분석 (GPU, SAM 끔). 이미 한 사진은 건너뜀
& $PY scripts\analyze_set.py --photos "D:\job\인공지능\딥러닝\DATA" --set prelim52 --config configs\laptop_analyze.yaml
# 2) 사람 평가 (모델 없음, .venv도 가능) → 브라우저 127.0.0.1:7860
.venv\Scripts\python -m pg.app --rate "D:\job\인공지능\딥러닝\DATA" --set prelim52 --rater 이름
# 3) 분석·보정 (CPU) → outputs\sets\prelim52\eval\MMDD_HHMM\
.venv\Scripts\python scripts\human_eval.py --set prelim52
```
본 평가는 사진 폴더와 세트 이름만 바꾼다 (`--photos <v2 폴더> --set v2`, `--rate <v2 폴더> --set v2`).

- 평가 화면: 사진(상자·점수 없음) + 위치 위험 1~5, 어디까지 좁혀질지(집~도시·모름), 신원 위험 1~5.
  고를 때·넘길 때 자동 저장 `ratings/<평가자>.json`, 다시 열면 안 끝낸 첫 사진부터
- report.md: 순위 상관(Spearman) **전체 / 글자 거의 못 읽은 사진 제외**, 평가자 2명 이상이면 일치도(Spearman·가중 카파),
  크게 어긋난 사진(과대·과소평가, 정보 종류만), 사진별 표. scatter.png(보정 전·후)
- 보정: `human_eval.calibrate`의 값 6개만(위치 가중치 3 + 상호 반경, 신원 가중치 2) 배수 0.5~1.5 좌표 탐색,
  상관이 0.02 이상 좋아질 때만 바꿈. 5겹 교차 검증(밖에 둔 사진의 점수로 상관)으로 보정 전·후 비교.
  결과는 `calibrated_candidate.yaml` 후보만 (config를 자동으로 고치지 않음)
- 글자 거의 못 읽음: 못 읽은 줄 비율 ≥ 0.6, 또는 못 읽은 줄이 있고 읽힌 글자 < 6 (`human_eval.low_read`)
