# 🍽️ 딥바이트 (DeepBite)

> **공공데이터 · 양방향 PyTorch AI · KoELECTRA 리뷰 분석 기반 성북구 미세 상권 분석 및 창업 입지 추천 시스템**

`DeepBite`는 단순히 점포 수가 많은 과당경쟁 업종(레드오션)을 추천하는 한계를 극복하고, 성북구 공공데이터의 인허가·폐업 이력과 시계열 매출 데이터, 실제 소비자 리뷰(NLP)를 결합하여 **실제 생존율과 차기 분기 예상 매출이 검증된 유망 업종 및 최적 입지**를 제안하는 GIS 상권 분석 대시보드입니다.

---

## 🚀 주요 기능

- **📍 지도 기반 반경 타겟팅 (GIS)**
  - 지도의 특정 좌표를 클릭하고 분석 반경(`100m ~ 1000m`)을 조절하여 반경 내 영업/폐업 점포 수, 평균 영업 유지 기간, 기존 생존율(`%`) 및 최근 5년(2022~2026) 개·폐업 트렌드를 실시간으로 분석합니다.
- **🤖 양방향 PyTorch AI 상권·매출 예측 (`DeepBiteRecommender`)**
  - 상권 피처와 서울 시계열 학습 데이터를 결합한 양방향 PyTorch 모델을 통해 **AI 상권 적합도 점수(0~100점)**, **차기 분기 예상 점포당 매출(만 원)**, **신뢰도 평점**을 산출하고 타겟 지점의 최적 유망 업종을 추천합니다.
- **🏆 업종별 최적 입지 추천 (TOP 5)**
  - 한식, 분식, 호프/통닭, 까페, 일식, 중국식, 경양식, 통닭(치킨) 등 창업 희망 업종을 선택하면 성북구 내 법정동별 AI 적합도 점수와 예상 매출을 비교하여 **상위 5개 유망 권역**을 지도 마커 및 순위표로 제공합니다.
- **💬 KoELECTRA 기반 리뷰 인사이트 연동**
  - 권역·표준업종별 리뷰 분석 데이터(`seongbuk_nlp_region_category_insights.csv`)를 연동하여 **주요 불만 요인 TOP 2**와 **AI 창업 기회 제안**을 함께 제공합니다.
- **🗺️ Leaflet.js 대시보드 & 성북구 경계선(GeoJSON) 시각화**
  - `/api/seongbuk-boundary` 엔드포인트를 통해 성북구 법정동 경계선(`seongbuk_dong.geojson`)을 지도 위에 오버레이하고, 반경 원과 주변 영업 점포 마커를 직관적으로 시각화합니다.

---

## 🛠️ 기술 스택 (Tech Stack)

- **Backend**: Python 3.11, FastAPI, Uvicorn, PyTorch, Pandas, NumPy, PyProj
- **AI / NLP**: Bidirectional PyTorch Model (상권 적합도 및 차기 분기 매출 예측), KoELECTRA (리뷰 감성·불만 요인 분석)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript, Leaflet.js
- **Spatial / GIS**: `EPSG:5181`(중부원점) ➡️ `EPSG:4326`(WGS84 GPS) 좌표 변환, Haversine 반경 거리 계산, GeoJSON 행정경계 레이어

---

## 📂 프로젝트 구조

```text
DeepBite/
├── main.py                                       # FastAPI 백엔드 API 및 Leaflet 프론트엔드 대시보드
├── deepbite_bidirectional_ai.py                  # 양방향 PyTorch AI 모델 학습 및 추론 모듈
├── requirements.txt                              # Python 패키지 의존성 목록
├── seongbuk_dong.geojson                         # 성북구 법정동 행정경계 GeoJSON 데이터
├── seongbuk_training_features.csv                # 성북구 상권 학습 피처 데이터
├── seoul_timeseries_training.csv                 # 서울시 시계열 매출 학습 데이터
├── seongbuk_nlp_region_category_insights.csv     # 권역·업종별 KoELECTRA 리뷰 인사이트 데이터
├── data/
│   └── seongbuk_market.csv                       # 성북구 일반음식점 인허가 공공데이터
└── models/
```

---

## 🏃 실행 방법

### 1. 가상환경 생성 및 활성화

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

```

### 2. 필수 라이브러리 설치

```bash
pip install -r requirements.txt

```

### 3. FastAPI 서버 실행

```bash
uvicorn main:app --reload

```

실행 후 로컬 브라우저에서 `http://127.0.0.1:8000`으로 접속하여 확인할 수 있습니다.

### 4. 외부 접속 터널링 (선택 사항, 새 터미널에서 실행)

```bash
winget install Ngrok.Ngrok
ngrok config add-authtoken 본인의_토큰
ngrok http --domain=endpoint-semifinal-lasso.ngrok-free.dev 8000

```

실행 후 브라우저에서 `https://endpoint-semifinal-lasso.ngrok-free.dev/` 로 접속합니다.

---

## 🔌 주요 API 엔드포인트

| Method | Endpoint | 설명 |
| --- | --- | --- |
| `GET` | `/` | Leaflet 기반 DeepBite 상권 분석 웹 대시보드 반환 |
| `GET` | `/api/seongbuk-boundary` | 성북구 법정동 경계선(`seongbuk_dong.geojson`) 데이터 반환 |
| `GET` | `/api/radius-analysis` | 특정 좌표(`lat`, `lng`) 및 반경(`radius_m`) 내 상권 통계·AI 추천 업종·리뷰 인사이트 반환 |
| `GET` | `/api/industry-recommendation` | 선택한 업종(`industry`) 기준 성북구 내 AI 적합도 TOP 5 법정동 추천 |

---

## 📊 데이터 출처 및 라이선스 (Data Citation & License)

### 1. 공공데이터 출처 표기

본 프로젝트는 **[공공데이터포털(data.go.kr)]** 및 [지방행정인허가데이터개방(localdata.go.kr)]에서 제공하는 **'서울특별시 성북구 일반음식점 인허가 정보'** 공공데이터를 가공하여 활용하였습니다.

* **데이터명**: 서울특별시 성북구 일반음식점 인허가 정보
* **제공 기관**: 서울특별시 성북구
* **이용 조건**: 공공누리 제1유형 (출처표시 조건)

### 2. Software License

This project is licensed under the **MIT License** - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.
