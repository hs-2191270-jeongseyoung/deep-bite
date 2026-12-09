import json
import math
import os
from deepbite_bidirectional_ai import DeepBiteRecommender, train_bidirectional_model
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
import pandas as pd
from pyproj import Transformer

app = FastAPI()


# ---------------------------------------------------------
# 0. 성북구 GeoJSON 경계선 API
# ---------------------------------------------------------
@app.get("/api/seongbuk-boundary")
def get_seongbuk_boundary():
    geojson_path = "seongbuk_dong.geojson"
    if not os.path.exists(geojson_path):
        raise HTTPException(
            status_code=404, detail="seongbuk_dong.geojson 파일이 없습니다."
        )

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return JSONResponse(content=data)


# ---------------------------------------------------------
# 1. 양방향 PyTorch AI 모델 로더 (기존 MarketEvaluationModel 대체)
# ---------------------------------------------------------
_recommender = None
_nlp_df = None


def get_ai_recommender() -> DeepBiteRecommender:
    global _recommender
    if _recommender is None:
        artifacts = train_bidirectional_model(
            features_csv_path="seongbuk_training_features.csv",
            timeseries_csv_path="seoul_timeseries_training.csv",
            model_save_dir="models",
            epochs=80,
            lr=0.005,
        )
        _recommender = DeepBiteRecommender(
            "seongbuk_training_features.csv", artifacts
        )
    return _recommender


def get_nlp_insights_df() -> pd.DataFrame:
    global _nlp_df
    if _nlp_df is None:
        nlp_path = "seongbuk_nlp_region_category_insights.csv"
        if os.path.exists(nlp_path):
            try:
                _nlp_df = pd.read_csv(nlp_path, encoding="utf-8-sig")
            except UnicodeDecodeError:
                _nlp_df = pd.read_csv(nlp_path, encoding="cp949")
        else:
            _nlp_df = pd.DataFrame()
    return _nlp_df


def lookup_nlp_insight(region: str, category: str) -> dict:
    df_nlp = get_nlp_insights_df()
    if df_nlp.empty:
        return {
            "complaint_top2": "리뷰 인사이트 데이터 미연동",
            "opportunity_insight": (
                "리뷰 분석 CSV 파일을 추가하면 상세 인사이트가 표시됩니다."
            ),
        }

    # 권역명 '하월곡동 -> 월곡동' 자동 호환 매핑
    region_candidates = [region]
    if region == "하월곡동":
        region_candidates.append("월곡동")
    elif region == "월곡동":
        region_candidates.append("하월곡동")

    matched = pd.DataFrame()
    if "권역" in df_nlp.columns and "표준업종" in df_nlp.columns:
        matched = df_nlp[
            df_nlp["권역"].isin(region_candidates)
            & (df_nlp["표준업종"] == category)
        ]
        if matched.empty:
            matched = df_nlp[df_nlp["권역"].isin(region_candidates)]

    if matched.empty:
        return {
            "complaint_top2": "해당 권역·업종 리뷰 데이터 없음",
            "opportunity_insight": (
                "주변 상권의 영업 지속 기간과 기존 생존율을 함께 참고해 보세요."
            ),
        }

    row = matched.iloc[0]
    complaint = (
        row.get("주요_불만요인_TOP2")
        or row.get("불만요인_TOP2")
        or "주요 불만 요인 집계 없음"
    )
    opportunity = (
        row.get("AI_창업기회_인사이트")
        or row.get("창업기회_인사이트")
        or "안정적인 운영 지표 확인 필요"
    )
    return {
        "complaint_top2": str(complaint),
        "opportunity_insight": str(opportunity),
    }


# ---------------------------------------------------------
# 2. 공공데이터 로드 및 시계열/생존 기간 전처리 파이프라인
# ---------------------------------------------------------
DATA_FILE = "data/seongbuk_market.csv"
transformer = Transformer.from_crs("epsg:5181", "epsg:4326", always_xy=True)

COORDINATES = {
    "길음동": {"lat": 37.6033, "lng": 127.0242},
    "정릉동": {"lat": 37.6096, "lng": 127.0118},
    "장위동": {"lat": 37.6151, "lng": 127.0527},
    "석관동": {"lat": 37.6074, "lng": 127.0561},
    "하월곡동": {"lat": 37.6021, "lng": 127.0385},
    "월곡동": {"lat": 37.6021, "lng": 127.0385},
    "종암동": {"lat": 37.5958, "lng": 127.0326},
    "동선동": {"lat": 37.5904, "lng": 127.0169},
    "안암동": {"lat": 37.5862, "lng": 127.0292},
    "성북동": {"lat": 37.5951, "lng": 126.9936},
    "삼선동": {"lat": 37.5878, "lng": 127.0119},
    "돈암동": {"lat": 37.5925, "lng": 127.0169},
}

cached_df = None


def load_and_preprocess_data():
    global cached_df
    if cached_df is not None:
        return cached_df

    if not os.path.exists(DATA_FILE):
        return pd.DataFrame()

    try:
        df = pd.read_csv(DATA_FILE, encoding="cp949", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(DATA_FILE, encoding="utf-8", low_memory=False)
    except Exception:
        return pd.DataFrame()

    valid_coords = df.dropna(subset=["좌표정보(X)", "좌표정보(Y)"]).copy()

    def convert_coords(row):
        try:
            x, y = float(row["좌표정보(X)"]), float(row["좌표정보(Y)"])
            lon, lat = transformer.transform(x, y)
            return pd.Series([lat, lon])
        except Exception:
            return pd.Series([None, None])

    valid_coords[["lat", "lng"]] = valid_coords.apply(convert_coords, axis=1)
    df_processed = valid_coords.dropna(subset=["lat", "lng"]).copy()

    def extract_dong(addr):
        if pd.isna(addr):
            return "기타"
        parts = str(addr).split()
        if len(parts) > 2:
            dong = parts[2]
            for key in COORDINATES.keys():
                if key in dong:
                    return key
        return "기타"

    df_processed["법정동"] = df_processed["지번주소"].apply(extract_dong)

    df_processed["인허가일자_dt"] = pd.to_datetime(
        df_processed["인허가일자"], errors="coerce"
    )
    df_processed["폐업일자_dt"] = pd.to_datetime(
        df_processed["폐업일자"], errors="coerce"
    )

    current_date = pd.to_datetime("2026-10-28")

    def calc_lifespan(row):
        if pd.notnull(row["폐업일자_dt"]):
            delta = row["폐업일자_dt"] - row["인허가일자_dt"]
        else:
            delta = current_date - row["인허가일자_dt"]
        return max(delta.days, 0) / 365.25

    df_processed["영업유지기간_년"] = df_processed.apply(calc_lifespan, axis=1)
    df_processed["개업년도"] = (
        df_processed["인허가일자_dt"].dt.year.fillna(0).astype(int)
    )
    df_processed["폐업년도"] = (
        df_processed["폐업일자_dt"].dt.year.fillna(0).astype(int)
    )

    cached_df = df_processed
    return cached_df


def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def find_nearest_dong(lat: float, lng: float) -> str:
    nearest = "길음동"
    min_dist = float("inf")
    for dong, coord in COORDINATES.items():
        if dong == "월곡동":
            continue
        d = haversine_distance(lat, lng, coord["lat"], coord["lng"])
        if d < min_dist:
            min_dist = d
            nearest = dong
    return nearest


# ---------------------------------------------------------
# 3. API 엔드포인트 1: 반경 미세 상권 분석 + 양방향 AI 추천
# ---------------------------------------------------------
@app.get("/api/radius-analysis")
def analyze_radius(lat: float, lng: float, radius_m: float = 300.0):
    df = load_and_preprocess_data()
    if df.empty:
        raise HTTPException(status_code=500, detail="데이터 로드 실패")

    df["distance"] = df.apply(
        lambda r: haversine_distance(lat, lng, r["lat"], r["lng"]), axis=1
    )
    nearby_df = df[df["distance"] <= radius_m]

    total_count = len(nearby_df)
    active_df = nearby_df[nearby_df["상세영업상태명"] == "영업"]
    closed_df = nearby_df[nearby_df["상세영업상태명"] == "폐업"]
    active_count = len(active_df)
    closed_count = len(closed_df)

    # 기존 생존율 계산 (반경 내 영업 점포 / 전체 인허가 점포)
    historical_survival_pct = (
        round((active_count / total_count) * 100, 1) if total_count > 0 else 0.0
    )

    avg_active_lifespan = (
        round(active_df["영업유지기간_년"].mean(), 1)
        if not active_df.empty
        else 0.0
    )
    avg_closed_lifespan = (
        round(closed_df["영업유지기간_년"].mean(), 1)
        if not closed_df.empty
        else 0.0
    )

    recent_years = [2022, 2023, 2024, 2025, 2026]
    yearly_trend = {}
    for y in recent_years:
        op_cnt = len(nearby_df[nearby_df["개업년도"] == y])
        cl_cnt = len(nearby_df[nearby_df["폐업년도"] == y])
        yearly_trend[str(y)] = {"open": op_cnt, "close": cl_cnt}

    top_categories = (
        active_df["업태구분명"].value_counts().head(3).to_dict()
        if not active_df.empty
        else {"데이터 없음": 0}
    )

    # [2번 연동] 양방향 PyTorch 추천 모델 호출
    rec = get_ai_recommender()
    ai_top = rec.recommend_categories_for_region(lat=lat, lng=lng, top_k=1)[0]

    recommended_industry = str(ai_top["추천_업종"])
    ai_score = round(float(ai_top["AI_상권적합도_점수"]), 1)
    pred_sales_manwon = round(float(ai_top["AI_예측_차기분기_점포당매출_만원"]), 1)
    trust_rating = round(float(ai_top["평균_신뢰도평점"]), 2)

    nearest_dong = find_nearest_dong(lat, lng)
    nlp_info = lookup_nlp_insight(nearest_dong, recommended_industry)

    industry_reason = (
        f"반경 내 기존 생존율 {historical_survival_pct}%, 차기 분기 예상 점포당 매출 "
        f"{pred_sales_manwon:,.1f}만 원(신뢰도 평점 {trust_rating}점)을 바탕으로 도출된 추천 업종입니다."
    )
    recommendation = (
        f"🤖 [양방향 AI 분석] 추천 업종: {recommended_industry} | "
        f"상권 적합도 {ai_score}점 | 기존 생존율 {historical_survival_pct}%"
    )

    nearby_stores = []
    for _, store in active_df.head(30).iterrows():
        nearby_stores.append({
            "name": str(store["사업장명"]),
            "category": str(store["업태구분명"]),
            "lat": store["lat"],
            "lng": store["lng"],
        })

    return {
        "lat": lat,
        "lng": lng,
        "radius_m": radius_m,
        "nearest_dong": nearest_dong,
        "active_store_count": active_count,
        "closed_store_count": closed_count,
        "historical_survival_pct": historical_survival_pct,
        "avg_active_lifespan": avg_active_lifespan,
        "avg_closed_lifespan": avg_closed_lifespan,
        "yearly_trend": yearly_trend,
        "top_categories": top_categories,
        "recommended_industry": recommended_industry,
        "industry_reason": industry_reason,
        "estimated_score": ai_score,
        "pred_sales_manwon": pred_sales_manwon,
        "trust_rating": trust_rating,
        "complaint_top2": nlp_info["complaint_top2"],
        "opportunity_insight": nlp_info["opportunity_insight"],
        "recommendation": recommendation,
        "nearby_stores": nearby_stores,
    }


# ---------------------------------------------------------
# 4. API 엔드포인트 2: 업종별 최적 입지 추천 (AI 점수 기준 순위)
# ---------------------------------------------------------
@app.get("/api/industry-recommendation")
def industry_recommendation(industry: str = "한식"):
    df = load_and_preprocess_data()
    if df.empty:
        raise HTTPException(status_code=500, detail="데이터 로드 실패")

    rec = get_ai_recommender()
    target_dongs = [d for d in COORDINATES.keys() if d != "월곡동"]

    recommendations = []
    for dong in target_dongs:
        coord = COORDINATES[dong]
        pair = rec.get_pair_score(region=dong, category=industry)
        if not pair:
            continue

        ai_score = round(float(pair["AI_상권적합도_점수"]), 1)
        pred_sales = round(float(pair["AI_예측_차기분기_점포당매출_만원"]), 1)
        trust_rating = round(float(pair["평균_신뢰도평점"]), 2)

        dong_ind_df = df[(df["법정동"] == dong) & (df["업태구분명"] == industry)]
        active_cnt = int((dong_ind_df["상세영업상태명"] == "영업").sum())
        total_cnt = int(len(dong_ind_df))

        recommendations.append({
            "district": dong,
            "lat": coord["lat"],
            "lng": coord["lng"],
            "active_count": active_cnt,
            "total_count": total_cnt,
            "pred_sales_manwon": pred_sales,
            "trust_rating": trust_rating,
            "score": ai_score,
        })

    recommendations.sort(key=lambda x: x["score"], reverse=True)
    top5 = recommendations[:5]
    top_nlp = (
        lookup_nlp_insight(top5[0]["district"], industry)
        if top5
        else {"complaint_top2": "-", "opportunity_insight": "-"}
    )

    return {
        "industry": industry,
        "top_nlp": top_nlp,
        "recommendations": top5,
    }


# ---------------------------------------------------------
# 5. 프론트엔드 대시보드
# ---------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def read_root():
    return """
    <html>
        <head>
            <title>딥바이트 (DeepBite) - 양방향 AI 상권 및 업종별 입지 추천</title>
            <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
            <style>
                body { font-family: 'Malgun Gothic', sans-serif; margin: 0; padding: 0; background-color: #f4f4f9; display: flex; height: 100vh; }
                .sidebar { width: 490px; background: white; padding: 25px; box-shadow: 4px 0 15px rgba(0,0,0,0.1); z-index: 1000; box-sizing: border-box; overflow-y: auto; }
                #map { flex-grow: 1; height: 100%; cursor: crosshair; }
                h2 { color: #2c3e50; margin-top: 0; }
                .badge { background: #2980b9; color: white; padding: 3px 8px; border-radius: 4px; font-size: 12px; }
                .tab-menu { display: flex; margin-bottom: 15px; border-bottom: 2px solid #ddd; }
                .tab-btn { flex: 1; padding: 10px; text-align: center; cursor: pointer; font-weight: bold; color: #7f8c8d; background: #ecf0f1; border: none; }
                .tab-btn.active { background: #2980b9; color: white; }
                .mode-content { display: none; }
                .mode-content.active { display: block; }
                .radius-control, .industry-control { background: #f8f9fa; padding: 15px; border-radius: 8px; margin: 15px 0; border: 1px solid #e9ecef; }
                input[type=range], select { width: 100%; margin-top: 8px; padding: 10px; box-sizing: border-box; }
                button.action-btn { width: 100%; padding: 12px; background: #27ae60; color: white; border: none; border-radius: 6px; font-weight: bold; cursor: pointer; margin-top: 10px; }
                button.action-btn:hover { background: #219653; }
                #result, #indResult { margin-top: 15px; background: #ebf5fb; padding: 15px; border-radius: 6px; border-left: 5px solid #2980b9; font-size: 14px; }
                .recommend-box { background: #fef9e7; border: 1px solid #f9e79f; padding: 12px; border-radius: 6px; margin-top: 15px; }
                .nlp-box { background: #fdf2e9; border: 1px solid #f5cba7; padding: 12px; border-radius: 6px; margin-top: 12px; font-size: 13px; }
                .trend-table, .ind-table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12px; }
                .trend-table th, .trend-table td, .ind-table th, .ind-table td { border: 1px solid #d4e6f1; padding: 6px; text-align: center; }
                .trend-table th, .ind-table th { background: #aed6f1; color: #1b4f72; }
            </style>
        </head>
        <body>
            <div class="sidebar">
                <h2>🎯 딥바이트 <span class="badge">양방향 PyTorch AI</span></h2>
                
                <div class="tab-menu">
                    <button class="tab-btn active" onclick="switchMode('radius', this)">📍 지도 반경 분석</button>
                    <button class="tab-btn" onclick="switchMode('industry', this)">🏆 업종별 최적 입지</button>
                </div>

                <!-- 모드 1: 반경 분석 -->
                <div id="modeRadius" class="mode-content active">
                    <p>지도를 클릭하여 반경 내 점포의 <b>영업 유지 기간·시계열 트렌드</b>와 <b>AI 추천 업종</b>을 확인하세요.</p>
                    <div class="radius-control">
                        <label><b>📏 분석 반경 설정: <span id="radiusVal" style="color:#e67e22;">300</span>m</b></label>
                        <input type="range" id="radiusInput" min="100" max="1000" step="50" value="300" oninput="updateRadius(this.value)">
                    </div>
                    <div id="result">지도를 클릭하면 상세 분석 리포트가 생성됩니다.</div>
                </div>

                <!-- 모드 2: 업종별 최적 입지 추천 -->
                <div id="modeIndustry" class="mode-content">
                    <p>창업 희망 업종을 선택하면 <b>성북구 내 AI 적합도 점수 기준 TOP 5 지역</b>을 추천합니다.</p>
                    <div class="industry-control">
                        <label><b>🍜 창업 희망 업종 선택</b></label>
                        <select id="industrySelect">
                            <option value="한식">한식</option>
                            <option value="분식">분식</option>
                            <option value="호프/통닭">호프/통닭</option>
                            <option value="까페">까페</option>
                            <option value="일식">일식</option>
                            <option value="중국식">중국식</option>
                            <option value="경양식">경양식</option>
                            <option value="통닭(치킨)">통닭(치킨)</option>
                        </select>
                        <button class="action-btn" onclick="getIndustryRecommendation()">🔍 업종별 최적 입지 검색</button>
                    </div>
                    <div id="indResult">업종을 선택하고 검색 버튼을 누르세요.</div>
                </div>
            </div>

            <div id="map"></div>

            <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
            <script>
                const map = L.map('map').setView([37.6033, 127.0242], 14);

                L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                    maxZoom: 19,
                    attribution: '© OpenStreetMap'
                }).addTo(map);

                let currentMode = 'radius';
                let currentLat = 37.6033;
                let currentLng = 127.0242;
                let seongbukLayer = null;
                let clickMarker = null;
                let radiusCircle = null;
                let storeMarkers = [];
                let indMarkers = [];

                // 성북구 경계선(GeoJSON) 그리기
                async function drawSeongbukBoundary() {
                    try {
                        const res = await fetch('/api/seongbuk-boundary');
                        if (!res.ok) return;
                        const geojsonData = await res.json();

                        if (seongbukLayer) {
                            map.removeLayer(seongbukLayer);
                        }

                        seongbukLayer = L.geoJSON(geojsonData, {
                            interactive: false, // 경계선이 지도 클릭을 방해하지 않도록 설정
                            style: {
                                color: '#1b4f72',      // 경계선 색상
                                weight: 2.5,           // 선 굵기
                                opacity: 0.9,
                                fillColor: '#3498db',  // 내부 살짝 채우기
                                fillOpacity: 0.04
                            }
                        }).addTo(map);
                    } catch (err) {
                        console.error('성북구 경계선 로딩 실패:', err);
                    }
                }

                function switchMode(mode, btnEl) {
                    currentMode = mode;
                    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                    document.querySelectorAll('.mode-content').forEach(c => c.classList.remove('active'));
                    if (btnEl) btnEl.classList.add('active');

                    if (mode === 'radius') {
                        document.getElementById('modeRadius').classList.add('active');
                        clearIndMarkers();
                        getAnalysis(currentLat, currentLng);
                    } else {
                        document.getElementById('modeIndustry').classList.add('active');
                        clearRadiusMarkers();
                        getIndustryRecommendation();
                    }
                }

                function clearRadiusMarkers() {
                    if (clickMarker) map.removeLayer(clickMarker);
                    if (radiusCircle) map.removeLayer(radiusCircle);
                    storeMarkers.forEach(m => map.removeLayer(m));
                    storeMarkers = [];
                }

                function clearIndMarkers() {
                    indMarkers.forEach(m => map.removeLayer(m));
                    indMarkers = [];
                }

                function updateRadius(val) {
                    document.getElementById('radiusVal').innerText = val;
                    if (currentMode === 'radius' && clickMarker) {
                        getAnalysis(currentLat, currentLng);
                    }
                }

                map.on('click', function(e) {
                    if (currentMode === 'radius') {
                        currentLat = e.latlng.lat;
                        currentLng = e.latlng.lng;
                        getAnalysis(currentLat, currentLng);
                    }
                });

                async function getAnalysis(lat, lng) {
                    const radius = document.getElementById('radiusInput').value;
                    const res = await fetch(`/api/radius-analysis?lat=${lat}&lng=${lng}&radius_m=${radius}`);
                    const data = await res.json();

                    clearRadiusMarkers();

                    clickMarker = L.marker([lat, lng]).addTo(map).bindPopup("<b>분석 타겟 지점</b>").openPopup();
                    radiusCircle = L.circle([lat, lng], {
                        color: '#e67e22',
                        fillColor: '#f39c12',
                        fillOpacity: 0.2,
                        radius: parseInt(radius)
                    }).addTo(map);

                    if (data.nearby_stores) {
                        data.nearby_stores.forEach(s => {
                            let sm = L.circleMarker([s.lat, s.lng], {
                                radius: 4,
                                color: '#27ae60',
                                fillColor: '#2ecc71',
                                fillOpacity: 0.8
                            }).addTo(map).bindPopup(`<b>${s.name}</b><br>업태: ${s.category}`);
                            storeMarkers.push(sm);
                        });
                    }

                    let categoriesStr = "";
                    for (const [cat, cnt] of Object.entries(data.top_categories)) {
                        categoriesStr += `• ${cat}: ${cnt}개<br>`;
                    }

                    let trendRows = "";
                    for (const [year, stats] of Object.entries(data.yearly_trend)) {
                        trendRows += `<tr><td><b>${year}년</b></td><td style="color:green;">+${stats.open}건</td><td style="color:red;">-${stats.close}건</td></tr>`;
                    }

                    document.getElementById('result').innerHTML = `
                        <b>📍 선택 좌표:</b> ${lat.toFixed(4)}, ${lng.toFixed(4)} (인근: ${data.nearest_dong})<br>
                        <b>🟢 영업 점포:</b> ${data.active_store_count}개 (평균 운영: <b>${data.avg_active_lifespan}년</b>)<br>
                        <b>🔴 폐업 점포:</b> ${data.closed_store_count}개 (평균 생존: <b>${data.avg_closed_lifespan}년</b>)<br>
                        <b>📊 기존 생존율:</b> <b style="color:#27ae60;">${data.historical_survival_pct}%</b><br>
                        <hr style="border: 0.5px solid #aed6f1;">
                        <b>📈 연도별 개폐업 트렌드 (최근 5년):</b>
                        <table class="trend-table">
                            <tr><th>연도</th><th>개업</th><th>폐업</th></tr>
                            ${trendRows}
                        </table>
                        <br>
                        <b>🚨 반경 내 경쟁 업체 수 TOP 3:</b><br>${categoriesStr}
                        
                        <div class="recommend-box">
                            <b>🎯 AI 추천 유망 업종:</b> <span style="color: #c0392b; font-size: 16px;"><b>${data.recommended_industry}</b></span><br>
                            <p style="margin: 6px 0 0 0; font-size: 12px; color: #5d6d7e;">${data.industry_reason}</p>
                        </div>

                        <div class="nlp-box">
                            <b>💬 KoELECTRA 리뷰 인사이트 (${data.nearest_dong} · ${data.recommended_industry})</b><br>
- <b>주요 불만요인 TOP2:</b> ${data.complaint_top2}<br>
- <b>창업기회 제안:</b> ${data.opportunity_insight}
                        </div>

                        <div style="margin-top: 15px;">
                            <b>⭐ AI 상권 적합도:</b> <b style="font-size: 17px; color: #2980b9;">${data.estimated_score}점</b>
                            <span style="font-size:12px; color:#555;">(기존 생존율 ${data.historical_survival_pct}% · 예상 매출 ${Number(data.pred_sales_manwon).toLocaleString()}만원)</span>
                        </div>
                        <p style="color: #1b4f72; font-weight: bold; margin-top:10px; margin-bottom:0;">${data.recommendation}</p>
                    `;
                }

                async function getIndustryRecommendation() {
                    const industry = document.getElementById('industrySelect').value;
                    const res = await fetch(`/api/industry-recommendation?industry=${encodeURIComponent(industry)}`);
                    const data = await res.json();

                    clearIndMarkers();

                    let rows = "";
                    if (data.recommendations.length > 0) {
                        data.recommendations.forEach((rec, idx) => {
                            rows += `<tr>
                                <td><b>${idx+1}위</b></td>
                                <td><b>${rec.district}</b></td>
                                <td>${Number(rec.pred_sales_manwon).toLocaleString()}만</td>
                                <td style="color:#2980b9;"><b>${rec.score}점</b></td>
                            </tr>`;

                            let m = L.marker([rec.lat, rec.lng]).addTo(map)
                                .bindPopup(
                                    `<b>[${idx+1}위] 성북구 ${rec.district}</b><br>` +
                                    `업종: ${industry}<br>` +
                                    `예상 점포당 매출: ${Number(rec.pred_sales_manwon).toLocaleString()}만 원<br>` +
                                    `AI 점수: ${rec.score}점`
                                );
                            indMarkers.push(m);
                        });

                        map.setView([data.recommendations[0].lat, data.recommendations[0].lng], 14);
                    } else {
                        rows = `<tr><td colspan="4">해당 업종 데이터가 부족합니다.</td></tr>`;
                    }

                    document.getElementById('indResult').innerHTML = `
                        <b>🏆 성북구 '${data.industry}' 창업 유망 지역 TOP 5 (AI 점수순)</b>
                        <table class="ind-table">
                            <tr><th>순위</th><th>법정동</th><th>예상매출</th><th>AI점수</th></tr>
                            ${rows}
                        </table>
                        <div class="nlp-box">
                            <b>💬 KoELECTRA 1위 지역 리뷰 요약</b><br>
- <b>주요 불만요인 TOP2:</b> ${data.top_nlp.complaint_top2}<br>
- <b>창업기회 제안:</b> ${data.top_nlp.opportunity_insight}
                        </div>
                        <p style="margin-top:10px; font-size:12px; color:#5d6d7e;">💡 지도 마커를 클릭하면 예상 매출과 AI 점수를 확인할 수 있습니다.</p>
                    `;
                }

                window.onload = () => {
                    drawSeongbukBoundary();
                    getAnalysis(currentLat, currentLng);
                };
            </script>
        </body>
    </html>
    """