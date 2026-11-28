# privacy-guard (1차: 뼈대 + 규칙)

SNS 사진의 위치·신원 노출을 진단하고 처리하는 팀 프로젝트 코드입니다.
1차에는 모델이 필요 없는 부분(형식, 전처리, 패턴, 정보 항목, 두 축 점수)만 들어 있습니다.

## 설치
서버(딥노이드 H200, Linux):
```bash
bash setup.sh            # 환경 + 패키지 + 가중치 + 테스트까지 한 번에 (재시작 후에도 이것만)
```
연구실 PC(Windows, 규칙 부분 개발·테스트용):
```powershell
conda create -n privacy python=3.10 -y
conda activate privacy
pip install -e ".[dev,heic]"
```
프로젝트 맥락과 작업 규칙은 `CLAUDE.md`에 있습니다 (Claude Code가 시작할 때 읽음).

## 바로 해볼 것
```bash
pytest                                                   # 테스트 (모델 없이 PC에서 도는 것만)
python -m pg.pipeline --elements examples/delivery_photo.json   # 점수 계산 예시
python scripts/prep_gallery.py --raw raw --clean clean --meta meta   # 갤러리 전처리
python -m pg.analyze --dir 사진폴더                       # (서버) 사진 → 탐지·OCR·마스크·점수
bash scripts/smoke_pod.sh 사진폴더                        # (파드) 빠른 확인
```

## 구조
| 파일 | 단계 | 내용 |
|---|---|---|
| `configs/default.yaml` | 전체 | 클래스·프롬프트·기준값, 정보 가중치, 점수 구간, 기본 처리 |
| `src/pg/schema.py` | 전체 | 팀 공통 형식 (Element, InfoItem, Analysis) |
| `src/pg/preprocess.py` | 0 | 회전 반영 → GPS 분리 → 메타데이터 삭제, 작업 사본, 중복 해시 |
| `src/pg/verify/patterns.py` | 2 | 주소·동호수·동 이름·전화·카드(룬)·주민번호·차량·예약번호·이름·탑승권 QR |
| `src/pg/info.py` | 5 | 요소 → 정보 항목, 중복 합치기, 이름 조합 |
| `src/pg/score.py` | 6 | 두 축 점수, 기여도, 요소 색, 추천 처리, 실시간 재계산 |
| `src/pg/detect/gdino.py` | 1 | Grounding DINO tiny 14종, 프롬프트 나눠 넣기, SAHI(옵션), 클래스별·클래스 무관 NMS |
| `src/pg/detect/qr.py` | 1 | QR·바코드 (OpenCV + pyzbar), 해독 결과 qr_data |
| `src/pg/detect/face.py` | 1 | 얼굴 (YuNet) |
| `src/pg/detect/scene.py` | 1 | 창밖 풍경 (CLIP, 사진 전체) |
| `src/pg/verify/clip_reclass.py` | 3 | CLIP 재분류: 확실한 '기타'만 제외, 카드류·표지판류 그룹 안에서 재분류 |
| `src/pg/verify/ocr.py` | 2 | PaddleOCR 3.x (crop 묶음 한 번에), 좌표 되돌리기, 패턴 |
| `src/pg/mask.py` | 4 | 글자=다각형, 물건=상자, 얼굴=타원, 넓히기, PNG |
| `src/pg/models.py` | 공용 | 모델 lazy 로더 (GPU 자동) |
| `src/pg/pipeline.py` | 진입점 | 요소 JSON → 점수, 작업 사본 → Stage들 → 점수 |
| `src/pg/analyze.py` | CLI | 사진·폴더 → 사진별 결과 폴더 + outputs/run_log.txt |
| `scripts/prep_gallery.py` | 데이터 | 갤러리 일괄 전처리 (원본 수정 안 함, 중복은 _duplicates로 이동) |

## 규칙
- 원본은 덮어쓰지 않습니다. 출력은 항상 다른 폴더.
- `raw/`, `clean/`, `meta/`는 `.gitignore`에 있습니다. 개인정보가 담긴 데이터는 커밋하지 마세요.
- 형식(`schema.py`)이나 가중치(`default.yaml`)를 바꿀 때는 팀 합의 후 수정하고 테스트를 함께 고칩니다.

## 다음
2단계 남은 것: 자동 정답 COCO 내보내기, 갤러리 얼굴 블러. 그다음 3단계 처리(블러·지우기·교체)·검사.

## 외부 데이터 출처
- **GIST-Signboard** (K-STR-Bench의 GIST_Signboard 부분), CC BY 4.0 — 5단계 LoRA 학습(간판 장면 구멍 채우기)에만 사용, 재배포하지 않음.
  https://huggingface.co/datasets/hoonisone/K-STR-Bench ·
  Han, Myounghun and Hong, Jin-Hyuk. *K-STR-Bench: A Challenge-Aware Benchmark Suite for Korean Scene Text Recognition.* ACCV 2026.
