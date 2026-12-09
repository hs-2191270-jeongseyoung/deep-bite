"""
DeepBite (딥바이트) - 한국어 사전학습 Transformer(KoELECTRA) 기반
성북구 음식점 리뷰(2,261건) 속성별 감성 분석(ABSA) 및 불만 요인 추출 파이프라인

교수님 피드백 반영 목적:
- 유동인구·매출 등 정형 통계는 수식으로도 근사할 수 있으나,
  비정형 한국어 리뷰 텍스트의 문맥·부정 표현('나쁘지 않다', '기대 안 했는데 맛있다') 및
  속성별 소비자 불만(맛·가격·친절·분위기·웨이팅/주차·양)은 딥러닝 NLP AI가 필수적임.
- 사전학습 한국어 KoELECTRA 감성분석 모델을 활용해 성북구 12대 권역 x 9대 업종별
  소비자 감성 점수, 핵심 불만 요인 TOP 2, 창업 공략 인사이트를 자동 추출합니다.

Google Colab (GPU 권장) 실행 방법:
    !pip install -q transformers torch accelerate pandas numpy
    !python review_nlp_analyzer.py
"""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# 6대 외식업 핵심 평가 속성 (Aspect-Based Sentiment Analysis)
ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "맛/음식품질": [
        "맛", "국물", "간", "신선", "재료", "퀄리티", "식감", "요리", "반찬",
        "고기", "면", "커피", "원두", "디저트", "빵", "짜", "싱겁", "느끼",
        "비리", "잡내", "바삭", "부드럽", "존맛", "맛집", "손맛", "음식",
    ],
    "가격/가성비": [
        "가격", "가성비", "비싸", "저렴", "싸다", "만원", "원", "합리적",
        "혜자", "창렬", "돈", "부담", "금액", "값", "할인", "코스",
    ],
    "서비스/친절": [
        "친절", "불친절", "직원", "사장님", "응대", "서비스", "태도", "무뚝뚝",
        "알바", "서빙", "인사", "설명", "배려", "기분", "불쾌", "느리", "늦게",
    ],
    "분위기/청결": [
        "분위기", "인테리어", "뷰", "조용", "깔끔", "위생", "청결", "냄새",
        "시끄럽", "좁다", "좁아", "쾌적", "아늑", "한옥", "데이트", "감성", "더럽", "지저분",
    ],
    "웨이팅/주차·접근성": [
        "웨이팅", "대기", "줄", "예약", "주차", "주차장", "역", "출구",
        "붐비", "자리", "협소", "만석", "기다리", "오래", "찾기", "골목", "접근",
    ],
    "양/메뉴구성": [
        "양", "푸짐", "적다", "적어", "작다", "구성", "메뉴", "다양",
        "리필", "배부르", "부족", "줄었", "사이즈", "인분",
    ],
}

# 한국어 사전학습 감성분석 Transformer 후보 (HuggingFace 공개 모델)
DEFAULT_MODELS: List[str] = [
    "jaehyeong/koelectra-base-v3-generalized-sentiment-analysis",
    "matthewburke/korean_sentiment",
]


def split_korean_sentences(text: str) -> List[str]:
    """리뷰 문단을 문장 단위로 분리합니다."""
    if pd.isna(text) or not str(text).strip():
        return []
    cleaned = re.sub(r"\s+", " ", str(text).replace("\r", "\n")).strip()
    parts = re.split(r"(?:\n+|(?<=[.!?])\s+|(?<=요)\s+(?=[가-힣])|(?<=다)\s+(?=[가-힣]))", cleaned)
    sentences = [p.strip() for p in parts if len(p.strip()) >= 5]
    return sentences if sentences else ([cleaned] if len(cleaned) >= 3 else [])


def detect_aspects(sentence: str) -> List[str]:
    """문장이 언급하고 있는 외식업 속성(최대 복수 매칭)을 판별합니다."""
    matched = [
        aspect
        for aspect, kws in ASPECT_KEYWORDS.items()
        if any(kw in sentence for kw in kws)
    ]
    return matched if matched else ["맛/음식품질"]


class KoreanReviewSentimentEngine:
    """
    HuggingFace Transformers 기반 한국어 사전학습 감성분석(KoELECTRA/KcELECTRA) 추론 엔진.
    GPU(CUDA/MPS) 자동 가속 및 배치 추론을 지원합니다.
    """

    def __init__(self, model_name: Optional[str] = None, offline_fallback: bool = False) -> None:
        self.model_name = model_name or DEFAULT_MODELS[0]
        self.pipe = None
        self.backend = "offline_fallback"

        if offline_fallback:
            return

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            device = 0 if torch.cuda.is_available() else -1
            candidates = [model_name] if model_name else DEFAULT_MODELS
            last_err: Optional[Exception] = None

            for cand in candidates:
                if not cand:
                    continue
                try:
                    tokenizer = AutoTokenizer.from_pretrained(cand)
                    model = AutoModelForSequenceClassification.from_pretrained(cand)
                    self.pipe = pipeline(
                        "sentiment-analysis",
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        truncation=True,
                        max_length=256,
                        top_k=None,
                    )
                    self.model_name = cand
                    self.backend = f"transformers ({cand}, {'GPU' if device == 0 else 'CPU'})"
                    break
                except Exception as e:
                    last_err = e

            if self.pipe is None and last_err is not None:
                raise RuntimeError(
                    f"사전학습 모델 로드 실패 ({last_err}). "
                    "인터넷이 연결된 Google Colab 또는 로컬 환경에서 실행해 주세요."
                )
        except ImportError as e:
            raise ImportError(
                "transformers 또는 torch 패키지가 설치되지 않았습니다. "
                "`pip install transformers torch` 실행 후 다시 시도해 주세요."
            ) from e

    @staticmethod
    def _extract_positive_prob(score_list: List[Dict[str, object]]) -> float:
        """모델 출력 라벨('1', 'LABEL_1', 'positive', '긍정' 등)에서 긍정 확률(0~1)을 추출합니다."""
        pos_keys = {"1", "label_1", "pos", "positive", "긍정"}
        neg_keys = {"0", "label_0", "neg", "negative", "부정"}
        for item in score_list:
            lbl = str(item.get("label", "")).strip().lower()
            if lbl in pos_keys:
                return float(item["score"])
        for item in score_list:
            lbl = str(item.get("label", "")).strip().lower()
            if lbl in neg_keys:
                return 1.0 - float(item["score"])
        return float(score_list[0]["score"]) if score_list else 0.5

    @staticmethod
    def _offline_heuristic_prob(text: str) -> float:
        """오프라인 테스트 전용 경량 폴백 (실제 분석은 반드시 Transformers 모델 사용)."""
        pos = ["맛집", "맛있", "친절", "가성비", "추천", "깔끔", "만족", "좋아", "훌륭", "푸짐", "나쁘지 않", "최고"]
        neg = ["불친절", "별로", "실망", "비싸", "아쉽", "느리", "시끄럽", "좁", "주차", "웨이팅", "줄", "대기", "짜다", "냄새", "불쾌", "다시는"]
        p = sum(1 for k in pos if k in text)
        n = sum(1 for k in neg if k in text)
        return float(np.clip(0.62 + 0.09 * p - 0.16 * n, 0.05, 0.98))

    def predict_positive_probs(self, texts: List[str], batch_size: int = 32) -> List[float]:
        """텍스트 리스트에 대해 긍정 확률(0.0 ~ 1.0) 리스트를 반환합니다."""
        if not texts:
            return []
        if self.pipe is None:
            return [self._offline_heuristic_prob(t) for t in texts]

        probs: List[float] = []
        for start in range(0, len(texts), batch_size):
            batch = [t[:400] for t in texts[start : start + batch_size]]
            outputs = self.pipe(batch, batch_size=batch_size)
            for out in outputs:
                if isinstance(out, list):
                    probs.append(self._extract_positive_prob(out))
                elif isinstance(out, dict):
                    probs.append(self._extract_positive_prob([out]))
                else:
                    probs.append(0.5)
        return probs


def run_review_nlp_analysis(
    input_reviews_csv: str,
    output_scored_reviews_csv: str,
    output_insights_csv: str,
    features_csv_to_update: Optional[str] = None,
    model_name: Optional[str] = None,
    neg_threshold: float = 0.45,
    batch_size: int = 32,
    offline_fallback: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    1. 성북구 2,261건 음식점 리뷰에 한국어 사전학습 감성분석(KoELECTRA) 적용
    2. 문장 단위 6대 속성(ABSA) 감성 분류로 동네별·업종별 핵심 불만 요인 및 대표 불만 문장 추출
    3. 기존 seongbuk_training_features.csv가 제공되면 NLP 감성 점수 및 불만 요인을 자동 반영
    """
    df = pd.read_csv(input_reviews_csv).copy()
    engine = KoreanReviewSentimentEngine(model_name=model_name, offline_fallback=offline_fallback)
    print(f"[NLP 엔진 로드 완료] {engine.backend}")

    # 1) 점포 전체 리뷰 감성 분석
    review_series = df["핵심 리뷰"].fillna("").astype(str).str.strip()
    valid_indices = [i for i, txt in enumerate(review_series) if len(txt) >= 3]
    valid_texts = [review_series.iloc[i] for i in valid_indices]

    print(f"[1/2] 점포 전체 리뷰 {len(valid_texts):,}건 감성 분석 중...")
    doc_probs = engine.predict_positive_probs(valid_texts, batch_size=batch_size)

    nlp_probs = np.full(len(df), np.nan, dtype=np.float32)
    for idx, prob in zip(valid_indices, doc_probs):
        nlp_probs[idx] = prob

    df["nlp_긍정확률"] = np.round(nlp_probs, 4)
    df["nlp_감성라벨"] = np.where(
        pd.isna(df["nlp_긍정확률"]),
        "리뷰없음",
        np.where(df["nlp_긍정확률"] >= neg_threshold, "긍정", "부정"),
    )

    # 2) 문장 단위 6대 속성 기반 감성 분석 (ABSA)
    sent_records: List[Dict[str, object]] = []
    for row_idx in valid_indices:
        reg = str(df.iloc[row_idx]["권역(행정동)"])
        cat = str(df.iloc[row_idx]["표준업종"])
        store_name = str(df.iloc[row_idx]["음식점 이름"])
        for sent in split_korean_sentences(review_series.iloc[row_idx]):
            sent_records.append({
                "row_idx": row_idx,
                "권역": reg,
                "표준업종": cat,
                "음식점": store_name,
                "문장": sent,
                "속성목록": detect_aspects(sent),
            })

    print(f"[2/2] 리뷰 문장 {len(sent_records):,}건 속성별(ABSA) 감성 및 불만 요인 분석 중...")
    sent_probs = engine.predict_positive_probs(
        [r["문장"] for r in sent_records], batch_size=batch_size
    )

    store_pain_aspects: Dict[int, List[str]] = {}
    aspect_rows: List[Dict[str, object]] = []
    for rec, prob in zip(sent_records, sent_probs):
        is_neg = prob < neg_threshold
        if is_neg:
            store_pain_aspects.setdefault(int(rec["row_idx"]), []).extend(rec["속성목록"])
        for asp in rec["속성목록"]:
            aspect_rows.append({
                "권역": rec["권역"],
                "표준업종": rec["표준업종"],
                "음식점": rec["음식점"],
                "속성": asp,
                "긍정확률": prob,
                "부정여부": int(is_neg),
                "문장": rec["문장"],
            })

    df["감지된_불만속성"] = [
        ", ".join(sorted(set(store_pain_aspects.get(i, [])))) if i in store_pain_aspects else "없음"
        for i in range(len(df))
    ]
    aspect_df = pd.DataFrame(aspect_rows)

    # 3) 권역 x 업종별 소비자 감성 & 핵심 불만 요인 집계
    insight_rows: List[Dict[str, object]] = []
    for (reg, cat), grp in df.groupby(["권역(행정동)", "표준업종"]):
        valid_grp = grp.dropna(subset=["nlp_긍정확률"])
        mean_pos = float(valid_grp["nlp_긍정확률"].mean()) if not valid_grp.empty else 0.65
        neg_store_ratio = float((valid_grp["nlp_감성라벨"] == "부정").mean()) if not valid_grp.empty else 0.0

        sub_asp = aspect_df[(aspect_df["권역"] == reg) & (aspect_df["표준업종"] == cat)] if not aspect_df.empty else pd.DataFrame()
        neg_asp = sub_asp[sub_asp["부정여부"] == 1] if not sub_asp.empty else pd.DataFrame()

        if not neg_asp.empty:
            top_pains = Counter(neg_asp["속성"]).most_common(2)
            pain_summary = ", ".join([f"{k}({v}건)" for k, v in top_pains])
            top_pain_name = top_pains[0][0]
            worst_row = neg_asp.sort_values(by="긍정확률", ascending=True).iloc[0]
            sample_complaint = f"[{worst_row['음식점']}] {str(worst_row['문장'])[:90]}"
            opportunity_tip = (
                f"{reg} '{cat}' 상권은 기존 점포 리뷰에서 '{top_pain_name}' 불만이 가장 두드러지므로, "
                f"신규 창업 시 {top_pain_name} 영역을 차별화하면 경쟁 우위를 확보할 수 있습니다."
            )
        else:
            pain_summary = "특이 불만 적음"
            top_pain_name = "없음"
            sample_complaint = "-"
            opportunity_tip = (
                f"{reg} '{cat}' 상권은 전반적인 소비자 만족도(긍정률 {mean_pos*100:.1f}%)가 "
                f"안정적이며 기존 검증된 수요를 공략하기 좋습니다."
            )

        insight_rows.append({
            "권역": reg,
            "표준업종": cat,
            "분석_점포수": len(grp),
            "리뷰보유_점포수": len(valid_grp),
            "nlp_평균_긍정확률": round(mean_pos, 4),
            "nlp_부정점포_비율": round(neg_store_ratio, 4),
            "최다_불만속성": top_pain_name,
            "주요_불만요인_TOP2": pain_summary,
            "대표_불만문장": sample_complaint,
            "AI_창업기회_인사이트": opportunity_tip,
        })

    insights_df = pd.DataFrame(insight_rows).sort_values(
        by=["권역", "nlp_평균_긍정확률"], ascending=[True, False]
    ).reset_index(drop=True)

    for p in (output_scored_reviews_csv, output_insights_csv):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_scored_reviews_csv, index=False, encoding="utf-8-sig")
    insights_df.to_csv(output_insights_csv, index=False, encoding="utf-8-sig")

    # 4) 기존 seongbuk_training_features.csv에 KoELECTRA 감성 점수 & 불만 인사이트 반영
    if features_csv_to_update and os.path.exists(features_csv_to_update):
        feat_df = pd.read_csv(features_csv_to_update)
        ins_map = {
            (r["권역"], r["표준업종"]): r for _, r in insights_df.iterrows()
        }
        nlp_scores = []
        pain_labels = []
        tips = []
        for _, row in feat_df.iterrows():
            info = ins_map.get((row["권역"], row["표준업종"]))
            if info is not None:
                nlp_pos = float(info["nlp_평균_긍정확률"])
                pain_labels.append(str(info["주요_불만요인_TOP2"]))
                tips.append(str(info["AI_창업기회_인사이트"]))
            else:
                nlp_pos = float(row.get("평균_리뷰감성점수", 0.60))
                pain_labels.append("리뷰 부족")
                tips.append("신규 틈새 상권으로 초기 리뷰 확보 전략이 유효합니다.")
            nlp_scores.append(round(nlp_pos, 4))

        feat_df["평균_리뷰감성점수"] = nlp_scores
        feat_df["주요_불만요인"] = pain_labels
        feat_df["AI_창업기회_인사이트"] = tips

        # 구글리뷰_로컬점수를 KoELECTRA 감성 점수 기반으로 재산출
        feat_df["구글리뷰_로컬점수"] = np.round(
            np.clip(
                (
                    0.40 * ((feat_df["평균_신뢰도평점"] - 3.6) / 1.4)
                    + 0.40 * feat_df["평균_리뷰감성점수"]
                    + 0.20 * np.minimum(feat_df["권역내_리뷰수요비중"] * 4.0, 1.0)
                ) * 100.0,
                20.0,
                96.0,
            ),
            2,
        )
        feat_df.to_csv(features_csv_to_update, index=False, encoding="utf-8-sig")
        print(f"[피처 테이블 갱신 완료] {features_csv_to_update}에 KoELECTRA 감성·불만 요인 반영 완료")

    return df, insights_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepBite 한국어 사전학습 NLP 리뷰 감성·불만 분석기")
    parser.add_argument("--input", default="seongbuk_reviews_cleaned.csv", help="정제된 리뷰 CSV 경로")
    parser.add_argument("--out-reviews", default="seongbuk_reviews_nlp_scored.csv", help="점포별 NLP 결과 CSV")
    parser.add_argument("--out-insights", default="seongbuk_nlp_region_category_insights.csv", help="권역x업종 불만 인사이트 CSV")
    parser.add_argument("--update-features", default="seongbuk_training_features.csv", help="갱신할 학습 피처 CSV")
    parser.add_argument("--model", default=None, help="HuggingFace 한국어 감성분석 모델명")
    parser.add_argument("--batch-size", type=int, default=32, help="추론 배치 크기")
    parser.add_argument("--offline-test", action="store_true", help="인터넷 없는 환경 문법/집계 테스트용")
    args = parser.parse_args()

    scored_df, ins_df = run_review_nlp_analysis(
        input_reviews_csv=args.input,
        output_scored_reviews_csv=args.out_reviews,
        output_insights_csv=args.out_insights,
        features_csv_to_update=args.update_features if os.path.exists(args.update_features) else None,
        model_name=args.model,
        batch_size=args.batch_size,
        offline_fallback=args.offline_test,
    )

    print("\n=== [성북구 주요 상권별 NLP 감성 & 핵심 불만 요인 TOP 8] ===")
    preview = ins_df[ins_df["리뷰보유_점포수"] >= 10].sort_values(
        by="nlp_부정점포_비율", ascending=False
    ).head(8)
    for _, r in preview.iterrows():
        print(
            f"  - {r['권역']} [{r['표준업종']}] | 긍정률 {r['nlp_평균_긍정확률']*100:.1f}% "
            f"| 불만 TOP2: {r['주요_불만요인_TOP2']}"
        )
        print(f"    대표 불만: {r['대표_불만문장']}")