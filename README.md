대변 이미지 분석 파이프라인 (Stool Image Analysis Pipeline)

integrated_stool_dashboard.py — 대변 사진의 색상 category를 분류하고, 경직도·증상·음식 색소를 함께 보여주는 연구용 데스크톱 대시보드(tkinter, 단일 파일)입니다.

중요 — 연구용 참고 도구입니다. 이미지의 색상이나 Bristol 분류만으로 출혈이나 질환을 확진하는 구조로 만들지 않았습니다. 화면의 "참고 표시"는 진단·응급도 판정이 아니며, 증상이 걱정되면 의료진과 상담해야 합니다. 점수(%)는 확률이나 보정된 신뢰도가 아니라 모델/규칙 점수입니다.

1. 주요 기능
기능	설명
색상 category 분류	갈색 · 황색 · 녹색 · 흑색 · 적색 · 회백색 (6종) + 비대변(대변이 아닌 이미지, 대변 여부 학습용)
대변 영역 추출	변기 도기의 흰 부분, 흰색이 아닌 변기 커버·시트, 흰 노이즈를 제거하고 대변만 남김 (팔레트 방식 + OpenCV GrabCut)
Seed 기반 학습 파이프라인	사람이 확인한 이미지(seed)로만 학습 → holdout 검증 → 후보 선별·분류 → 사람이 검토한 것만 추가 학습 (자기강화 오류 방지)
이미지 수집	PubMed/PMC 논문 그림, DuckDuckGo, 공개 데이터셋(Zenodo/Kaggle/URL/ZIP), Bing(예비)
미리 받은 이미지 분류	크롤링 없이 폴더·ZIP·파일을 자동 분류 (도구 메뉴, Ctrl+O)
문진·보조 입력	경직도(딱딱함/무름/물설사), 위험 증상 8개, 음식·음료·보충제 색소 26종
3D 시각화	개인정보 보호형(흐린 밝기 지도) 호박색 곡면 — 마우스 드래그로 회전
물방울 아바타	분석 결과를 상태별 2줄 말풍선으로 설명 (표정·애니메이션)
가챠 카드 (재미용)	컨디션 스칼라 0.0~1.0 → 모델 ID 0~49 → Tier 1~5 → 미소녀/몬스터 변형 카드
2. 설치

Python 3.10 이상 권장(3.12에서 시험). Windows 터미널 한 줄:

python -m pip install --upgrade pip numpy pillow matplotlib scikit-learn opencv-python-headless ddgs icrawler kaggle torch torchvision transformers

최소 구성(GUI + 초기 모델 학습 + 대변 영역 추출):

python -m pip install --upgrade pip numpy pillow matplotlib scikit-learn opencv-python-headless ddgs
패키지	필요 여부	용도
numpy, pillow(≥10.1), matplotlib	필수	GUI·이미지 처리·3D 곡면
scikit-learn	학습 시 필수	특징 기반 초기 모델(RandomForest)
opencv-python-headless	강력 권장	GrabCut 대변 영역 분리 (질감 있는 배경)
torch, torchvision	선택	CNN(EfficientNet-B0) 학습 — 있으면 두 모델을 비교해 더 좋은 쪽 사용
transformers	선택	CLIP 대변 판별 (처음 한 번 모델 약 600MB 다운로드, torch 필요)
ddgs	선택	DuckDuckGo 이미지 수집
icrawler	선택	Bing 이미지 수집(예비)
kaggle	선택	Kaggle 데이터셋 검색·다운로드 (~/.kaggle/kaggle.json 필요)

tkinter는 python.org 설치본에 포함되어 있습니다. NVIDIA GPU용 torch는 PyTorch 공식 안내의 --index-url을 사용하세요.

실행:

python integrated_stool_dashboard.py
3. 권장 작업 순서 (Seed 기반 파이프라인)
① Seed 확보 → ② 초기 모델 학습·검증 → ③ 이미지 다운로드/분류 → ④ 후보 검토 → ⑤ 검토분만 추가 학습
단계	앱에서의 위치	하는 일
① Seed	버튼 1. 데이터셋 만들기	사람이 확인한 이미지(색상 6폴더 + 비대변)만 학습 데이터로 가져옴. 기본 폴더 seed_images/
② 초기 모델	버튼 4. 모델 학습 / 저장	색상 + 대변 여부를 학습하고 holdout으로 검증 → 혼동행렬·오분류 목록·신뢰도 기준 표시
③ 수집·분류	버튼 2. 이미지 다운로드, 메뉴 미리 받은 Feces 이미지 분류	검증된 모델로 대변 후보만 선별 → 색상 폴더 / 검토필요 / 제외(비대변) (후보 풀)
④ 검토	버튼 3. 데이터셋 점검(현황판) → 후보 검토	키보드로 한 장씩 확정 — 확정한 이미지만 학습 데이터로 승격
⑤ 추가 학습	버튼 4	출처가 seed/reviewed인 이미지만으로 재학습 (holdout은 고정 유지)

핵심 원칙: 자동 분류 결과는 학습 데이터가 아닙니다. 모든 학습 이미지는 _manifest.csv에 출처(seed / reviewed / external_trusted / legacy)가 기록되며, 자동 분류 결과는 학습에 들어갈 경로가 없습니다.

권장 데이터 양
category당 20장 이상(최소 5장 — holdout 불가 기준), 비대변도 20장 이상.
비대변 seed에는 의자·그래프·3D 이미지·동물·배경만 있는 사진처럼 자주 잘못 걸리는 것을 넣으세요.
4. 화면 구성

시안(똥시안3.png) 레이아웃을 PIL로 그려 창 크기에 맞춰 확대·축소합니다.

왼쪽 버튼 6개
데이터셋 만들기 — Seed 가져오기 (자동 분류 결과 폴더는 차단)
이미지 다운로드 — 수집 방법 선택창 (모델 없음/정확도 낮음이면 경고)
데이터셋 점검 — 파이프라인 현황판 (seed·모델·후보·검토·추가 학습 대기)
모델 학습 / 저장 — 초기 모델 학습 + 검증 보고서
이미지 선택 — 분석할 사진 선택 (대변 영역 자동 추출)
이미지 분석 — 색상 분석 + 아바타 설명 + 가챠 카드
오른쪽 카드
경직도 체크리스트 — 딱딱함/무름/물설사 토글(하나만 선택, 없으면 "보통"), 음식·음료 색소 >, 위험 증상 체크 >
참고 요약 카드 — "참고 표시 (진단 아님)": 표시 없음 / 확인 권고 / 의료진 확인 권고. 구름을 클릭하면 카드 재열기
임상 & 부위별 분석 — 위험 증상 막대, 부위별 지표, 3×3 부위별 색상(대변이 25% 미만인 칸은 -)
메뉴 도구

미리 받은 Feces 이미지 분류…(Ctrl+O) · 후보 검토… · 파이프라인 현황… · 초기 모델 검증 보고서… · 대변 영역 확인… · 캐릭터 카드 다시 보기

기타 조작
3D 돔: 마우스 드래그로 회전
아바타 클릭: 점프 / 받침대 앞 대변 영역 확인 >: 추출 결과 확인·추출 on/off
5. 대변 영역 추출

prepare_image() → segment_stool()

팔레트 방식: 사진 가장자리 색(흰 도기·시트·물 등)을 배경으로 학습, 가장자리와 연결된 배경 + 아주 밝은 흰 영역 제거, 가운데에서 시작해 대변 색과 비슷한 덩어리만 선택
GrabCut(OpenCV가 있고 결과가 불확실하거나 윤곽이 복잡할 때): 아스팔트·흙·타일 같은 질감 배경 처리
대변 안의 흰 반사/노이즈는 주변 색으로 보정, 배경은 대변 평균색으로 채워 224×224 정사각형으로 저장
학습·분류·분석이 같은 전처리를 거침 (analyze_for_pipeline)

대변이 없는 사진·화면을 가득 채운 사진은 각각 "못 찾음"/"전체 사용"으로 처리합니다. 대변 영역 확인 창에서 원본(제거된 배경은 어둡게)과 추출 결과를 확인하고 자동 추출을 끌 수 있습니다.

6. 이미지 수집 (2. 이미지 다운로드)
방법	내용
PubMed / PMC 논문 그림	E-utilities 검색 + PMC AWS 공개 버킷(pmc-oa-opendata)에서 논문 XML·그림 수집. 로그인·API 키·이메일 불필요. 요청 간격 기본 1.5초, 429/503은 Retry-After를 따르고 간격을 자동으로 늘려 재시도. 캡션 필터(대변 단어 + 외형 단서, 통계·미생물·동물·도표 제외) + 이미지 그래프 탐지. 결과: PMC_논문그림/미분류/ + index.csv(PMCID·라이선스·캡션·caption_color_hint)
DuckDuckGo	feces/bowel movement 검색어 + -chair -furniture -3d. 제목·URL의 의자/3D/그래픽 사이트 차단, magic-bytes로 진짜 이미지만 저장. 제한(rate limit) 시 30초부터 재시도. 출처는 DuckDuckGo_출처.csv
공개 데이터셋	Zenodo 검색·다운로드, Kaggle 검색·다운로드, URL 직접 받기, 로컬 ZIP/폴더. 받은 뒤 폴더별 색상 지정 창 → 후보 풀(권장) 또는 "라벨을 신뢰하고 seed에 추가"
Bing(예비)	icrawler. 3D mesh·압축 파일·깨진 파일은 받은 뒤 자동 삭제

2026-08 이후 PMC의 구형 FTP/oa.fcgi 서비스는 종료되어 AWS 버킷을 사용합니다. 공개 변 데이터셋의 라벨은 대부분 Bristol 형태(경직도)라 색상 category와 다릅니다 — 색 단어가 없는 폴더는 "건너뛰기"가 기본입니다.

수집 후 옵션에 따라 자동 분류가 이어지며, 저장 위치 기본값은 download_candidates/입니다.

7. 자동 분류 (AutoSorter)

결과 폴더: <저장 위치>/자동분류/

자동분류/
├─ 갈색/ 황색/ 녹색/ 흑색/ 적색/ 회백색/   ← 자동 확정 후보
├─ 검토필요/                                ← 확신이 낮거나 애매한 이미지
├─ 제외(비대변)/                            ← 의자·3D·그래프·동물 등
├─ 자동분류_결과.csv                        ← 판정·점수·근거
└─ 검토기록.csv                             ← 사람이 검토한 기록

판정 방식

seed 모델이 있으면 모델(85%) + 색상 규칙(15%)으로 색상, 모델의 비대변 점수 + 규칙(7:3)으로 대변 여부 판단. 자동 확정 기준은 holdout에서 보정한 클래스별 임계값(없으면 0.75)
모델이 없으면 규칙 기반(Lab 색상 prototype + 대변 가능성 규칙) + 선택적 CLIP
기준: 대변 점수 0.60 이상 & 색상 점수 ≥ 임계값 → 색상 폴더 / 대변 점수 0.30 미만 → 제외 / 그 외 → 검토필요
검색어·캡션·폴더 이름의 색상 힌트는 판정에 사용하지 않습니다 (CSV의 source_hint 열에 기록만)
CLIP 값은 softmax 유사도 점수이며 확률/보정된 신뢰도가 아닙니다 (score_basis 열에 근거 표시)
이미 학습 데이터에 있는 이미지(해시 기준)와 이미 후보 풀에 있는 이미지는 건너뜀, 원본은 복사만 하고 수정하지 않음
후보 검토 도구
키보드: 1~7(갈·황·녹·흑·적·회백·비대변), Space(자동 분류가 맞음), S(건너뛰기), Backspace(되돌리기)
검토필요 → 제외 → 자동 확정 순서(불확실한 것부터)로 보여주고, 확정하면 reviewed 출처로 학습 데이터에 승격
현황판에서 "자동 분류와 사람 판단 일치율"을 확인 가능
8. 모델과 검증
모델	설명
특징 기반(feature)	scikit-learn RandomForest. 색(Lab 통계·색조 히스토그램)·질감·파이프라인 단서(대변 영역 크기, 그래프 지표 등). seed가 적어도 학습되고 torch 불필요
CNN	EfficientNet-B0 전이학습 (torch가 있을 때). 클래스 가중치, 색조/채도 변형 없음
학습 후 holdout macro-F1이 높은 쪽을 active 모델로 저장
holdout: 클래스당 약 20%를 고정(models/holdout.json)해 재학습해도 학습에 쓰이지 않음. 클래스당 5장 미만이면 holdout을 만들지 않음
검증 보고서: 정확도·macro-F1·대변 여부 정밀도/재현율·혼동행렬·오분류 목록(더블클릭으로 이미지 확인, models/오분류_목록.csv 저장)
신뢰도 기준 보정: 정밀도 90%를 만족하는 최소 점수(예측 3건 이상일 때), 부족하면 0.75
holdout이 작으면 보고서에 경고가 표시됩니다
9. 참고 표시 · 보조 입력
위험 증상 체크 (8개)
경고 증상(4): 눈에 보이는 혈변, 검고 끈적한 변, 심한 복통, 실신/어지러움 → 체크하면 의료진 확인 권고 (증상 체크 기준, 진단 아님)
지속 증상(4): 설사, 변비, 체중 감소, 발열 → 2개 이상이면 확인 권고
참고 표시 규칙 (_effective_triage)
적색·흑색·회백색 이미지 점수 50% 이상 → 최대 확인 권고 (음식·약 색소로 설명될 가능성이 0.6 이상이면 올리지 않음)
적색/흑색 + 묽은 변 조합도 확인 권고까지만 (검증되지 않은 규칙이라 긴급 단계로 올리지 않음)
경직도는 단독으로 단계를 올리지 않고, 같은 방향의 지속 증상(설사/변비/발열)과 함께일 때만 근거로 보강
음식·음료·보충제 색소 (FOOD_PIGMENTS, 26종)

항목별 색상 침착도(0~1, 정성적 추정치)를 noisy-OR로 합산해 "색소 영향 가능성"을 표시합니다. 개인차가 크며 임상 검증이 필요합니다. 묽은 변(무름/물설사)일 때는 색소로 설명하지 않고 그대로 경고합니다.

10. 가챠 카드 (재미용, 의료 판정 아님)
컨디션 스칼라 S(0.0~1.0) → 모델 ID 0~49 → Tier 1~5 (10단계씩) → 미소녀/몬스터 변형 계수
S = (색상 점수 가중합 + 색소 보정) × 경직도 계수 × 증상 계수, 확신이 낮으면 중간값으로 당김 — 임상적 근거 없는 연출용 휴리스틱 (GACHA_COLOR_BASE, GACHA_CONS_FACTOR)
희귀도: Tier 1~5 = N / R / SR / SSR / UR
ID ≥ 25 → 미소녀(체형·창백도·발광), < 25 → 몬스터(거대 스케일 ×1~3·뿔 0~4개·오라). 경계는 GACHA_GIRL_MIN_ID
같은 사진은 같은 카드가 나오며(이미지 해시 기반), 경직도·증상·색소를 바꾸면 열린 카드가 즉시 갱신
모든 카드 하단에 "재미용 연출 · 의료 판정·진단이 아니에요" 문구가 들어갑니다
11. 폴더·파일 구조

실행 파일이 있는 폴더(APP_DIR) 기준:

integrated_stool_dashboard.py
dashboard_settings.json        # 마지막 폴더, 추출 on/off, 카드 자동 열기 등 (비밀번호·API 키는 저장 안 함)
seed_images/                   # Seed 넣는 곳: 갈색 황색 녹색 흑색 적색 회백색 비대변
stool_dataset/                 # 학습 데이터 (처리된 이미지) + _manifest.csv (출처 기록)
download_candidates/           # 기본 다운로드/후보 풀 위치
models/
├─ active_model.json           # 현재 사용하는 모델(feature/cnn)
├─ feature_model.pkl           # 특징 기반 모델
├─ stool_best_auc.pth          # CNN 체크포인트 (torch)
├─ validation.json             # 검증 결과(혼동행렬·오분류·임계값)
├─ holdout.json                # 고정 holdout 목록
└─ 오분류_목록.csv

데이터셋 파일 이름: <해시>_ex.jpg(대변 추출) / <해시>_fb.jpg(추출 실패 후 가운데 crop). _manifest.csv 없이 들어 있던 이전 파일은 legacy(사람이 넣은 것으로 간주)로 취급합니다.

12. 코드 구조 (한 파일, 주요 섹션)
섹션	내용
상수·클래스	COLOR_INFO, ALL_CLASSES, 폴더 이름 변환, 별칭
대변 영역 추출	segment_stool, _grabcut_segment, prepare_image
데이터	DatasetManager, manifest, import_images, add_verified
모델	FeatureModel, StoolModel, train_initial_models, SeedPredictor, evaluate_predictions
임상 규칙	ClinicalTriage, avatar_message, FOOD_PIGMENTS
렌더링 엔진	Stage, Canvas2D, 시안 장면/카드/아바타/말풍선
이미지 수집	PMCFigureHarvester, download_ddg_images, Zenodo/Kaggle/URL, RateLimiter, http_get
자동 분류	AutoSorter, ClipJudge, classify_color_pixels, stool_likeness, looks_like_chart
가챠	compute_gacha, render_gacha_card
앱	StoolDashboard (이벤트, 현황판, 검증 보고서, 검토 도구, 수집/분류 대화상자)

자주 수정하는 상수: COLOR_INFO(검색어·색), PMC_QUERIES, DDG_QUERIES, AutoSorter.ACCEPT_*, MIN_PER_CLASS_FOR_HOLDOUT, GACHA_*.

13. 검증 상태와 한계

시험한 것(샌드박스, 합성 데이터·모의 서버·사용자 제공 사진 2장)

색상 분류 합성 시험: 자동 확정된 이미지의 약 97%가 정답, 의자·만화·3D 렌더·그래프는 제외/검토로 분리
사용자 사진: 아스팔트 위 실제 대변 → 갈색, 통계 그래프 → 제외
Seed 가져오기 → 학습 → 다운로드 → 후보 풀 → 검토 → 분석 전체 흐름, PMC/DDG/Zenodo 로직(429·503 재시도 포함)

시험하지 못한 것

실제 NCBI/AWS/DuckDuckGo/Zenodo/Kaggle 서버 (모의 서버로만 확인) — PMC 버킷의 실제 파일 이름 규칙이 다르면 0장이 나올 수 있음
torch 기반 CNN 학습 경로, CLIP 판별
실제 스마트폰 변기 사진 대량 시험 (조명·화이트밸런스에 따라 색상 분류 정확도가 크게 달라질 수 있음)

알려진 한계

흰 도기 위의 아주 옅은 회백색 대변은 분리·판별이 약함
흑색 대변이 검은 시트와 맞닿으면 영역이 잘릴 수 있음
holdout이 작을 때(클래스당 10장 미만) 정확도·임계값이 불안정
규칙 기반 판별은 대변 모양의 갈색 물체(흙 등)를 구별하지 못할 수 있음 → seed 모델·CLIP 권장
웹 이미지는 저작권이 있고 라벨이 틀린 경우가 많음 (PMC 이미지는 index.csv의 라이선스 열을 확인)
14. 문제 해결
증상	해결
ModuleNotFoundError: No module named 'xxx'	python -m pip install xxx
4번 학습이 안 됨	scikit-learn 설치, 각 category에 seed 5장 이상 확인
다운로드가 0장	pip install -U ddgs icrawler, 네트워크 확인, PMC는 목표 장수를 줄이거나 라이선스 제한 해제
대변 영역이 이상함	pip install opencv-python-headless, 대변 영역 확인 창에서 확인·추출 끄기, 대변이 가운데 오게 재촬영
"이전 방식(Bristol) 모델" 오류	색상 category로 4번 재학습
한글 경로/권한 오류	영문 경로(예: C:\stool_app)에서 실행
