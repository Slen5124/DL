# privacy-guard — 프로젝트 맥락

## 한 줄 요약
SNS에 올릴 사진에서 **위치 노출**(집·동네 특정)과 **신원 노출**(이름·전화·카드번호 등) 위험을 찾아
두 축 점수(0~100)로 보여주고, 사용자가 고른 요소를 블러·지우기·교체(디퓨전)로 처리하는 시스템.
딥러닝 수업 팀 프로젝트(약 6명). 발표는 12월 초, 수업은 **눈에 보이는 결과(잘 처리된 사진)**를 중요하게 봄.

## 작업 방식 (꼭 지킬 것)
- 큰 변경은 **계획을 먼저 보여주고 승인 후 실행**한다.
- git 커밋·push, GPU 학습 실행 같은 작업은 사용자가 직접 한다. 필요한 명령은 복사해서 쓸 수 있게 제시한다.
- **원본 파일은 절대 덮어쓰지 않는다.** 출력은 항상 다른 폴더.
- 파일 삭제는 사용자에게 두세 번 확인한 뒤에만.
- 설명은 쉬운 말로, 결정이 필요한 건 선택지로 묻는다.
- `schema.py`(공통 형식)와 `configs/default.yaml`(가중치·기준값)은 팀 공통 약속이다. 바꿀 땐 이유를 말하고 테스트를 같이 고친다.
- **코드는 Python 3.10에서 돌아가야 한다** (파드가 3.10). 3.11 이후 문법·표준 라이브러리 금지
  (예: `tomllib`, `ExceptionGroup`/`except*`, `typing.Self`, `StrEnum`, `datetime.UTC`, 제네릭 `class A[T]`·`type X = ...`).
  PC·노트북 .venv가 3.13이라도 마찬가지.

## 환경
| 장소 | 용도 | 비고 |
|---|---|---|
| 연구실 PC (Windows) `C:\yunhan\personal\DL` | **Claude Code는 여기서만 사용.** 코드 작성·수정, 모델 없는 부분 테스트 | 영문 경로 유지 |
| 딥노이드 GPU 파드 `djung-gpu-shell-v1-worker-0` (H200 141GB, 이미지 nvcr.io/nvidia/pytorch:23.10-py3) `/workspace/yunhan/DL` | 모델 실행, 학습, 데모. **Claude Code 사용 불가, 사용자가 직접 명령 실행** | 연구실 PC → 게이트웨이(ssh) → 파드(게이트웨이에서 `bash ~/attach.sh`). 교수님 파드를 허락받고 공용 사용 |

**작업 흐름:** PC에서 코드 수정 → git push(사용자) → 파드에서 git pull·실행(사용자) → 결과·오류를 PC의 Claude Code에 붙여넣기 → 수정.
- 서버에서 돌릴 명령은 항상 **복사해서 바로 쓸 수 있는 형태**로 제시한다.
- 모델을 쓰는 코드도 PC에서 **가짜 모델·CPU·작은 입력으로 먼저 돌려볼 수 있게** 짠다 (서버엔 형식 오류 없는 상태로).
- 서버 실행 결과는 `outputs/run_log.txt`에 요약해서 남기게 짠다 (그 파일만 붙여넣으면 되게).

**서버 주의** (자세한 명령은 `docs/server.md`):
- 파드 안 파일은 파드가 지워지면 사라진다. 영구 저장은 게이트웨이(`~/yunhan-backups/dl/`)와 연구실 PC.
- 백업 경로: 파드 `/workspace/yunhan/DL/outputs` → `kubectl cp` → 게이트웨이 `~/yunhan-backups/dl/날짜` → `scp` → PC. 학습이 끝날 때마다.
- 사진 넣기: PC → `scp` → 게이트웨이 `~/yunhan-transfer/dl/` → `kubectl cp` → 파드 `/workspace/yunhan/DL`.
- 공용 서버: 게이트웨이와 파드는 **HOI 연구도 같이 쓴다.** 파드는 `/workspace/yunhan/DL`, 게이트웨이는 `~/yunhan-backups/dl/`·`~/yunhan-transfer/dl/` **밖은 건드리지 않는다.**
- 공용 파드: 파드 기본 파이썬에 설치 금지(`.venv`만), `kubectl delete pytorchjob` 절대 금지.
- 가중치 캐시(`/workspace/yunhan/DL/hf_cache`)와 패키지는 `setup.sh`로 복구 가능하므로 백업 불필요.
- 결과물은 전부 `outputs/` 아래에 모은다(내려받기 쉽게).
- 서버 명령을 제시할 때는 어디서(PC / 게이트웨이 / 파드) 실행하는지 반드시 함께 적는다.

## 파이프라인 (최종)
0. 입력 전처리: 회전 반영 → GPS 분리 → 메타데이터 삭제 → 작업 사본(긴 변 2048)
1. 탐지: 위험물 14종(Less: Grounding DINO tiny / Full: YOLO 학생 + G-DINO 혼합, SAHI는 옵션),
   QR·바코드(OpenCV+pyzbar, 해독까지), 타인 얼굴(YuNet), 창밖 풍경(CLIP B/16 장면 점수)
2. OCR + 패턴: PaddleOCR 한국어 → 주소·동호수·동 이름·전화·카드(룬)·주민번호·차량·예약번호·이름·탑승권 QR
3. CLIP 재분류: 카드류(명함·신분증·결제 카드) 구분, '기타' 제외
4. 마스크: 간판·판·문서(전체 교체)·카드·화면·직접 영역은 SAM 1 윤곽(sam.model, 기본 ViT-H), 실패하면 상자. 문서 민감한 줄=줄 띠, 얼굴=타원
5. 정보 항목: 요소 → 노출된 정보(정확한 주소, 동네 단서, 이름, 전화…), 같은 정보는 하나로
6. 두 축 점수: 점수 = 100 × (1 − Π(1 − 가중치 × 확신도)), 이름+전화/소속은 조합 0.85, 낮은 확신도는 '확인 필요'
7. 사용자 선택(Gradio): 요소별 유지·지우기·교체·블러, 점수 즉시 갱신
8. 처리: 블러, 가짜 QR, LaMa 지우기, 교체(SD 1.5 인페인팅, Full은 + LoRA). 마스크 주변만 잘라 생성 후 붙임
9. 품질 검사·재평가: 새 글자 생기면 탈락, 재탐지 후 점수, 실패 시 8 재시도(최대 3회)

위험물 14종: address_sign, apt_unit, shop_sign, license_plate, transit_sign, parcel_mail,
delivery_sticker, receipt, id_badge, id_document, payment_card, ticket, screen, medicine
(+ 모듈: qr_code, face, window_view)

## Less / Full
- **Less(먼저)**: 학습 없음. 위 파이프라인을 사전학습 모델 + 규칙으로 완성. 데모 사진 30~50장이면 충분.
- **Full(나중)**: 학습 2개를 설정 스위치로 끼움.
  - 탐지 증류: G-DINO 조합의 자동 정답 → YOLO(작은 버전) 학습. 목적은 정확도가 아니라 **속도**.
  - LoRA: 한국 사진에 위험물 없는 곳만 구멍 뚫어 '구멍 채우기' 자기지도 학습. 실험 R0~R5는 SD 1.5,
    SDXL 최종 학습 여부는 데모 보고 결정.
- 스위치: `switches.detector: teacher|student|hybrid`, `switches.use_lora: true|false`
- 설명 문장은 Florence-2 대신 고정 문장. CLIP은 B/16 기본.

## 데이터 규칙
- 실제 신분증·여권·카드 사진 사용 금지(견본·가짜로 대체). 타인 얼굴 크게 나온 사진 제외.
- `raw/`, `clean/`, `meta/`(GPS·파일명 대응표)는 커밋 금지(.gitignore).
- 평가용으로 뺀 100장 목록(`meta/holdout.txt`)은 증류·LoRA 학습에서 **반드시 제외**.
- 사람이 만든 탐지 정답은 보류 중. 평가 코드는 정답이 있으면 정확도까지, 없으면 일치율·속도만.

## 코드 상태
- 1단계 완료(테스트 26개 통과): schema, config, preprocess, patterns, info, score, pipeline(요소 JSON → 점수), prep_gallery
- 2단계 완료(파드 실행 확인): detect/(gdino·qr·face·scene), verify/(clip_reclass·ocr),
  mask, models(lazy 로더), pipeline.run_stages·build_stages, `python -m pg.analyze` CLI, scripts/smoke_pod.sh
  - 순서: gdino → qr → face → scene → text_scan → clip_reclass → ocr(+다시 읽기) → clip_confirm → mask → 점수.
    좌표·마스크는 작업 사본 기준(analysis.json의 image.scale)
  - 역할: 탐지+CLIP = 바꿀 곳 제안 / 글자 읽기 = 점수와 이유 / 사용자 = 최종 결정(4단계) / 처리 = 새로 생성(블러는 안전장치)
  - 후보 등급(risk_tier): confirmed(읽어서 정보) → 기본 처리 / inferred(CLIP 동의 + 못 읽음, 짧은 변 16px 이상,
    탐지 0.40 이상, 가장자리 2% 밖, 사진 면적 0.1% 이상, 문서류는 이름·동네 단서만
    config inferred_info로 점수, "확인 필요") → 기본 처리 / weak(나머지, 읽었는데 정보 없음 포함) → keep.
    판 클래스(plate_classes: 주소판·동호수판·번호판)는 CLIP 동의 + 확정 정보 없음이면 읽힌 글자와 상관없이 inferred.
    text_scan 후보는 inferred 불가. 해독 안 된 QR은 inferred(점수 없음). analysis.json choices에 등급·기본·허용 처리
  - OCR: 못 읽은 줄도 text_lines에 보존(dt_polys), 긴 문서는 조각, 글자 2개 미만이면 확대 → 좌우 뒤집기(ocr_mirrored)
  - 문서류·결제 카드는 민감한 줄(TextLine.sensitive)만 지움. 새 패턴 card_masked(신원 0.35), business_no(위치 단서)
  - 영어 건물·상호 이름(간판·주소판 + CLIP 동의)은 weak_clue(위치 0.175)
  - CLIP '다른 클래스' = clip_agree False + clip_label이 other 아님 + 클래스·같은 그룹과 다름 (확률만 낮은 같은 클래스는 아님)
  - 지역번호 없는 가게 번호: T./TEL/☎/전화 바로 뒤 3~4-4자리만 phone_local → 간판·스티커류(phone_local_for)에서 위치 단서
  - 오탐 대책: 애매한 CLIP '기타'는 OCR 뒤 정보 0개면 제외, 신원 클래스는 clip_agree=False면 클래스만으로 정보 안 생김,
    영어만 있는 자유 글자는 동네 단서 아님, 포함 관계 중복 제거(contain_keep_pairs 예외). 결과 확인: scripts/summarize.py
  - window_view는 창문 영역을 몰라 기본 keep(점수에만 반영)
  - 송장·배달 스티커(presence_risk_classes): 판 클래스처럼 CLIP 동의 + 확정 정보 없음 → 글자 수와 상관없이 추정.
    다른 그룹에서 CLIP 1등으로 재분류된 경우(clip_label == 클래스)도 동의로 봄. CLIP 상위 3위라도 확률 < clip.top3_min_prob(0.05)면
    3위 밖(medicine 0.001 때문에 재분류가 안 되던 문제). 운송장 번호 waybill(숫자 10~13자리, 전화·날짜·금액·사업자번호 제외,
    waybill_classes에서만, 신원 0.60, 민감한 줄). 송장류는 패턴이 없으면 다시 읽기 2배 확대 (ocr.retry_always·retry_scale)
  - 원본 해상도로 다시 읽기 (ocr.original_reread): 글씨 작은 물건(retry_always + document_classes + payment_card)에서 작업 사본으로
    패턴이 안 나오면 <이름>_original.jpg에서 잘라 한 번 더 (긴 변 original_max_long_side 3200, 문서는 조각), 바로 → 180°
    (거꾸로 붙은 송장, original_rotations). 새 패턴이 나올 때만 받고 좌표는 작업 사본으로 되돌림. 로그 '원본 다시 읽기 n개 (성공 m)'.
    안심번호 050x는 전화(phone_full), 0으로 시작하는 숫자는 운송장 아님
- 2단계 남은 것: 자동 정답 COCO 내보내기, 갤러리 얼굴 블러
- 3단계 완료(파드 실행 확인): src/pg/process/ (masks·ops·qa·core·__main__),
  `python -m pg.process --analysis <2단계 결과>`, scripts/smoke_pod_process.sh
  - 4단계에서 쓸 함수: process.core.resolve_actions + run_with_qa (이미지 + 요소 + 처리 선택 → 결과)
  - 방향: 블러는 기본값으로 쓰지 않음 (재시도 마지막 안전장치·사용자 선택만). 기본은 새로 생성(SD) 또는 지우고 채우기(LaMa)
  - 기본 처리: 판(주소판·동호수·번호판) 통째로 LaMa / 간판 SD 빈 간판 / 문서 민감한 줄 LaMa,
    못 읽은 문서는 SD 빈 종이 / 신분증 카드 전체 SD / 결제 카드 숫자·이름 줄 / 얼굴은 크기와 상관없이 SD 새 얼굴
    (작은 얼굴은 faces.context_by_size만큼 넉넉히 잘라 키워서 생성, 원본 짧은 변 faces.min_identifiable_px 미만은
    알아볼 수 없음 → 정보 없음·weak·유지). 사진 면적 10%(actions.replace_max_area) 넘는 교체는 기본 지우기 + 경고(얼굴 예외)
  - 재시도: replace 시드1 → 시드2 → 넓혀서 LaMa → 더 넓혀서 LaMa → 블러 / 얼굴 시드1 → 시드2 → 더 넓게 잘라 → 블러 /
    erase 넓히기 2번 → SD 교체 → 블러 / 가짜 QR → LaMa → 블러. 재분석 최대 4회.
    블러로 대체된 요소 = 품질 지표 (report.json blur_fallback, run_log '★블러 대체 n/처리 m', 마지막 줄 합계)
  - SD 안전 필터 끔(process.replace.safety_checker: false — 얼굴·사람 장면을 오탐해 검은 그림을 돌려줬음).
    단색 후보(마스크 안 평균 밝기 12 미만·표준편차 6 미만, 또는 생성 그림 전체 표준편차 1 미만, process.replace.flat)는
    가짜 글자 검사 전에 탈락 → 다음 시드. report.json flat_rejected, run_log '단색 후보 탈락 n'.
    테스트 가짜 생성 그림은 tests/fake_gen.py(옅은 무늬, 완전 단색이면 탈락하므로)
  - SD 후보는 가짜 글자 검사(글자 위치 찾기, 마스크 안 면적 1%·0.4%)로 탈락. 재분석의 새 요소는 new_found로 기록만,
    점수 after / after_known(새로 발견 제외)
  - LaMa는 models/big-lama.pt, config 해시(sha256 없으면 md5)가 다르면 Telea로 대체
- 4단계 완료(파드에서 화면 띄워 사용 확인): `python -m pg.app` (gradio 6.32.0 고정)
  - 로직은 src/pg/ui_logic.py(테스트 대상), 화면은 src/pg/app.py. 127.0.0.1 전용, share 금지(코드 고정)
  - 세션: outputs/ui_sessions/<시각>/ (photo/ 2단계 결과, actions.json, round1/ safe.jpg·compare.png …).
    gradio 임시 파일은 outputs/ui_sessions/_gradio_tmp (GRADIO_TEMP_DIR, 시작 때 남은 파일 목록만 알림)
  - 원문(OCR 글자·정보 값)은 '원문 보기' 체크 때만. 새로 발견 요소는 처리된 사진 기준으로 다음 처리 단위
  - 사진(gr.HTML + JS): 상자 클릭 = 유지 ↔ 처리, 끌어서 사각형 = 직접 고른 영역(class manual_region, source manual,
    새로 생성·지우기·블러, 영어 프리셋/자유 입력, 한글이면 경고 후 기본). JS가 안 되면 '두 번 클릭으로 그리기'
  - 처리 선택은 Radio(버튼형), 결과는 ImageSlider(바뀐 곳 테두리·번호) + 바뀐 곳 확대 갤러리. compare.png도 같은 방식
    좌표: 처리 기록 box = 조각이 실제로 바꾼 범위(원본 좌표, mask_box는 마스크 상자). 확대는 전·후를 같은 원본 상자로,
    슬라이더·compare.png는 process.compare.display_pair로 사진과 box를 같은 배율. 갤러리는 object_fit=contain 필수
  - PC 확인: python scripts/ui_fake_demo.py (모델 없이 가짜 분석·처리, 127.0.0.1:7861)
  - SAM 윤곽(src/pg/segment.py, transformers SamModel, 업그레이드 없이): mask 단계에서 상자 → 후보 3장 → 검사(점수 0.80,
    상자 대비 20%, 상자 밖 15%, 조각 1개, 가장 큰 조각 85%) → 통과하면 masks/{id}_{cls}_outline.png (글자 다각형 합침),
    실패하면 상자 + 사유 (run_log '윤곽 n / 상자 대체 m'). 상대 마스크 경로는 segment.resolve_masks로 (3단계·4단계·재분석)
  - 간판 기본: actions.sign_default (LoRA 없음 erase_text=윤곽 안 글자만 LaMa / LoRA 있음 replace=윤곽 안 SD).
    사다리 글자만 → 넓혀서 → SD 시드1 → 시드2 → 윤곽 LaMa → 블러 (LoRA면 SD 먼저). 재분석 최대 5회
  - 얼굴 오탐: YuNet 5점(눈·코·입) 위치 + CLIP '사람 얼굴' vs '둥근 표지판…' 확인, 실패하면 clip_agree=False → 약한 후보(유지)
  - 화면: 처리 고른 요소는 윤곽선, '미리보기(바뀔 모양)', 직접 영역 '윤곽만 / 그린 네모 전체'
  - 정답 표시 모드(평가용, 모델 없음): `python -m pg.app --label <사진 폴더> --labeler <이름>`, 로직 src/pg/label.py.
    정답 <사진 폴더>/../labels/<이름>.json {image, size, boxes[{box 0~1 비율, axis location|identity|both}], none, labeler},
    EXIF 회전 반영 좌표, 넘길 때·고칠 때마다 자동 저장, 글자 메모 칸 없음, 정답 폴더는 프로젝트 안만, labels/ git 제외
  - gradio State 변경 감지는 해시 기준 → Session·LabelSession은 내용 기준 __hash__ (제자리 수정도 카드 다시 그림)
  - 접속: 파드 앱 → 게이트웨이 kubectl port-forward 17860:7860 → PC ssh -L 7860:127.0.0.1:17860 (docs/server.md 7절)
- 발표용 가림·내보내기 (발표는 정성적 전후 사진 중심): src/pg/redact.py, src/pg/slides.py, config slides
  - '처리 전' 그림에만 회색 상자 + "실제 정보 가림": 이름·휴대폰(가려진 번호 포함)·카드번호·주민번호·예약번호·
    결제 카드 숫자/이름 줄·숫자 8자리 이상 줄, 문서류(slides.address_classes)의 주소 줄. 줄 위치는 text_lines,
    못 찾으면 요소 상자. 번호판(plate_classes)은 확정·추정이면 판 영역(SAM 윤곽 상자, 없으면 요소 상자), 약한 후보는 안 가림.
    간판·주소판·정류장·동호수판(public_classes)과 가게 전화·영수증 가게 이름/주소는 안 가림.
    얼굴은 --redact-faces. 처리 후 사진(safe.jpg)·analysis.json·report.json은 건드리지 않음
  - make_story·compare.png(3단계 CLI·4단계 round)·내보내기 모두 기본 켜짐(--no-redact로 끔). 4단계 화면 슬라이더는 원본 그대로
  - 4단계 '발표용 내보내기' 버튼 → outputs/slides/<세션>/photo_01_{side,before,after,zooms,story}.* (+ panels/),
    여러 장은 scripts/export_slides.py. 파일 이름은 번호만 (원래 사진 이름 안 씀), after는 safe.jpg 그대로 복사
- **파드 실행 결과 (v2 일상 사진 104장)**: 2단계 분석 + 3단계 처리 오류 0. 처리 204곳 중 블러 대체 13곳(6.4%),
  SD 안전 필터를 끈 뒤 단색 후보 탈락 0. SAM ViT-H 파드 확인(상자 8개 0.43초, GPU 4.6GB). 4단계 화면 파드에서 사용 확인.
- 남은 수정 (LoRA 다음): ① 처리 후 점수가 재분석의 흔들림(같은 곳을 다르게 읽음)까지 담는 문제,
  ② 영수증 줄 지우기가 옆 줄 때문에(가짜 글자 검사에 걸려) 블러로 가는 문제
- 5단계 LoRA 코드 작성(PC 가짜 테스트 통과, 파드 실행 전): src/pg/lora/ (gist·data·prep·train·compare), config `lora:`
  - 데이터: GIST-Signboard(K-STR-Bench, CC BY 4.0, 출처 README) 장면만 `scripts/gist_download.py` → data_ext/gist/ (git 제외).
    우리 사진은 학습에 안 씀(비교 그림만). 짧은 변 720 미만 제외, 장면 ID 순 마지막 300장 검증 + 앞 30장 버퍼 학습 제외,
    학습 장면 상한 3,000(고르게), 장면당 3~4샘플
  - `scripts/lora_prep.py`: A 70%(글자·얼굴 피한 구멍, 정답=원본, "natural background, no text") /
    B 30%(간판 글자 구멍, 정답=LaMa, 가짜 글자 검사+OCR로 글자 남으면 버림, 빈 간판 문장). 마스크 안이 흐리면
    (라플라시안 분산 < 25 이고 밝기 표준편차 ≥ 12, lora.data.blur) 버림. 결과 data_ext/lora/korean_v1/ (manifest·stats·split·val),
    확인 그림 outputs/lora/korean_v1/prep_check/
  - `scripts/lora_train.py`: UNet 어텐션 LoRA 랭크16·alpha16·lr 1e-4·배치8·4,000단계·bf16, 1,000단계마다
    models/lora/korean_v1/step_XXXX/ + 검증 그림(기본 SD와 나란히), 마지막 단계 → final/ (process.replace.lora_path)
  - `scripts/compare_lora.py`: --metric(검증 간판 영역 100개 가짜 글자 탈락률 표, 기본 vs 단계별), --region 사진폴더:id|box=…
    (처리 전 발표용 가림 | 기본 | LoRA, 단계별 줄). 결과 outputs/lora/compare/
  - 처리 연결: switches.use_lora(기본 false, 비교 보고 켬) + lora_path 폴더가 있을 때만 LoRA.
    process.replace.lora_classes(간판·판·직접 영역·문서류)만 LoRA, 얼굴 등은 기본 SD (ops.SdReplaceEngine.for_class)
  - 노트북 학습(서버 다운 대비, docs/laptop.md): Windows RTX 4060 8GB, conda `pg-train`(Python 3.10), `configs/laptop_lora.yaml`
    (`extends: default.yaml`로 덮어쓰기 — pg.config.load_config). 장면 1,000·장면당 3, 배치 2×누적 4, 2,000단계, 500마다 저장,
    fp16 + 고정 가중치 fp16 + gradient checkpointing. 결과 laptop_v1 폴더. 스크립트는 `--config`, `--log`(UTF-8 파일) 받음,
    `lora_train.py --steps 20 --no-val`로 최대 GPU 메모리·속도 확인. 가중치 `download_models.py --only-lora`
  - **노트북 학습 결과 (11/29)**: 장면 1,000 → 샘플 2,364(A 1,815 / B 549), 2,000단계 132분, GPU 최대 3.75GB.
    가짜 글자 탈락률(검증 100곳) 기본 SD 58% → LoRA 500 13% / 1000 18% / 1500 13% / 2000 13%. 추천 2000(= final).
    발표용 outputs/lora/compare_laptop/1129_1117/showcase.jpg. 아직 switches.use_lora false (켜는 건 사용자 결정)
  - **노트북 4단계 화면 LoRA 켜고 사용**: `scripts/laptop_app.ps1` (configs/laptop_app.yaml: use_lora, laptop_v1/final,
    `process.replace.share_pipeline`=기본 SD·LoRA가 파이프라인 하나를 어댑터 켜고 끄며 같이 씀, SAM ViT-B, VAE slicing,
    글꼴 맑은 고딕). 실측 최대 GPU 5.35GB(분석 때), 처리 173초/9곳. 파드로 옮기기 docs/server.md 8-1, 파드는 configs/pod_lora.yaml
  - 비교는 모델마다 models.release_sd_inpaint()로 파이프라인을 내린다 (LoRA 경로마다 파이프라인이 따로 캐시돼
    8GB에서 4번째 모델부터 넘쳐 5시간 걸렸음). compare_lora `--steps`, `--no-base`, `--showcase N`
- 위험 설명·사람 평가 (docs/human_eval.md): 점수는 그대로, 위에 설명을 얹음
  - src/pg/explain.py (config `explain:`): 위치 반경(단서별 반경, 가장 좁은 단서 × 0.6^다른 종류 수, 하한 20m, 동·호수+주소=집)
    → 단계 집·건물·블록·동네·구·도시·알 수 없음 / 신원 0~4단계 (외모만·검색 가능·특정 가능·도용 위험). 확정만 / 추정 포함.
    Analysis.explain(새 필드, 예전 파일은 빈 dict) → analysis.json·report.json(before·expected·after)·compare.png 띠·
    make_story·4단계 게이지 아래·발표용 내보내기. 이유는 정보 종류만
  - 사람 평가: `python -m pg.app --rate <사진폴더> --set <세트> --rater <이름>` (pg.rate, 점수 안 보여줌) →
    outputs/sets/<세트>/ratings/. 분석 `scripts/analyze_set.py`(세트 폴더 analysis/), 검증·보정 `scripts/human_eval.py`
    (Spearman 전체/글자 못 읽은 사진 제외, 평가자 일치도, 어긋난 사진, 6개 값 보정 + 5겹 교차 검증, config 후보만, 산점도)
  - 예비 평가 세트 prelim52(예전 첫 테스트 52장, 견본·외국 사진 많음) → 본 평가는 v2 104장으로
  - 노트북 분석: configs/laptop_analyze.yaml (SAM 끔), 가중치 `download_models.py --only-analyze` (G-DINO·CLIP 1.2GB)
- 이후: 6단계 증류, 7단계 평가

## 자주 쓰는 명령
```bash
bash setup.sh                       # 서버 환경 + 가중치 준비 (재시작 후에도 이것만)
pytest                              # 규칙 부분 테스트
python -m pg.pipeline --elements examples/delivery_photo.json
python -m pg.analyze --dir 사진폴더            # 사진 → 탐지·OCR·마스크·점수 (결과 outputs/analyze_*, 요약 outputs/run_log.txt)
bash scripts/smoke_pod.sh 사진폴더             # 파드 빠른 확인 + PaddleOCR 캐시 위치 확인
python -m pg.process --analysis outputs/smoke_XXXX   # 3단계 처리 (safe.jpg, compare.png, report.json)
bash scripts/smoke_pod_process.sh outputs/smoke_XXXX  # 파드 3단계 빠른 확인
python scripts/make_story.py --analysis <2단계 사진 폴더> --process <3단계 사진 폴더> --out outputs/story/x.png  # 발표용 6패널 (처리 전 가림 기본)
python scripts/export_slides.py --analysis <2단계 폴더> --process <3단계 폴더>   # 발표용 묶음 (outputs/slides/MMDD_HHMM)
python scripts/export_slides.py --session outputs/ui_sessions/<세션> ...         # 4단계 세션 여러 개
python -m pg.app                                      # 4단계 화면 (127.0.0.1:7860, --no-preload)
python scripts/ui_fake_demo.py                        # 4단계 화면을 모델 없이 PC에서 확인 (127.0.0.1:7861)
python scripts/smoke_sam.py                           # 파드 SAM 윤곽 빠른 확인 (합성 이미지, outputs/smoke_sam)
python -m pg.app --label raw/eval --labeler 이름     # 정답 표시 모드 (정답은 raw/labels/)
python scripts/ui_fake_demo.py --label                # 정답 표시 모드를 합성 사진으로 확인
python scripts/prep_gallery.py --raw raw --clean clean --meta meta
python scripts/gist_download.py                       # 5단계 GIST 받기 (파드, nohup, docs/server.md 8절)
python scripts/lora_prep.py --limit 20                # 5단계 학습 데이터 빠른 확인 (전체는 --limit 없이)
python scripts/lora_train.py                          # 5단계 LoRA 학습 (파드, nohup)
python scripts/compare_lora.py --metric               # 5단계 기본 SD vs LoRA 탈락률 표 (+ --region 사진폴더:id | 사진.jpg:box=…)
python scripts/analyze_set.py --photos 사진폴더 --set 세트   # 사람 평가용 세트 분석 (outputs/sets/<세트>/analysis)
python -m pg.app --rate 사진폴더 --set 세트 --rater 이름     # 사람 평가 모드 (점수 안 보여줌)
python scripts/human_eval.py --set 세트                       # 우리 점수 vs 사람 평가 상관·보정 후보·산점도
```
