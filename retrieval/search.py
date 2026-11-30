import json
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

KST = timezone(timedelta(hours=9))
DATA = Path(__file__).resolve().parents[1] / "data"

# 시간 표현 -> 시간 범위
DAY_WORDS = [("그저께", -2), ("엊그제", -2), ("그제", -2), ("어제", -1), ("오늘", 0)]
PART_WORDS = [  # (단어, 시작시, 끝시)
    ("새벽", 0, 6), ("아침", 5, 11), ("오전", 0, 12), ("점심", 11, 14), ("낮", 11, 17),
    ("오후", 12, 18), ("저녁", 17, 21), ("밤", 19, 24),
]


HOUR_RE = re.compile(r"(\d{1,2})\s*시(?!간)\s*(반|\d{1,2}\s*분)?")  # '2시간'은 제외
HOUR_MARGIN = timedelta(hours=1)  # "3시쯤" -> 2시~4시
AFTER_RE = re.compile(r"넘어|이후|지나서")  # "11시 넘어서" -> 11시부터 그날 끝까지
AM_WORDS = ("새벽", "아침", "오전")
PM_WORDS = ("오후", "저녁", "밤", "낮", "점심")


def get_time_range(question, now):
    """'오늘 아침' -> (05:00, 11:00), '오후 3시쯤' -> (14:00, 16:00)
    날짜 단어 없으면 오늘, 구간 단어 없으면 하루 전체, 끝은 now까지
    """
    offset = next((d for w, d in DAY_WORDS if w in question), 0)
    day = (now + timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)
    lo, hi = day, day + timedelta(days=1)
    for w, h1, h2 in PART_WORDS:
        if w in question:
            lo, hi = day + timedelta(hours=h1), day + timedelta(hours=h2)
            break

    m = HOUR_RE.search(question)
    if m and 0 <= int(m.group(1)) <= 24:
        h = int(m.group(1))
        minute = 30 if m.group(2) == "반" else int(re.sub(r"\D", "", m.group(2) or "") or 0)
        # 오후/저녁/밤이 있거나, 오전 단어 없이 1~6시면 오후로 본다 (집 안 일과 기준)
        if h < 12 and (any(w in question for w in PM_WORDS)
                       or (1 <= h <= 6 and not any(w in question for w in AM_WORDS))):
            h += 12
        center = day + timedelta(hours=h, minutes=minute)
        lo, hi = center - HOUR_MARGIN, center + HOUR_MARGIN
        if AFTER_RE.search(question):
            lo, hi = center, day + timedelta(days=1)
    return lo, min(hi, now)


def parse_now(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=KST)


def load_events(path=DATA / "gold_dev.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def event_text(e):
    # 임베딩용 텍스트
    objs = ", ".join(e.get("objects", []))
    return f"{e['room']} {e['action']}: {e['description']} (물건: {objs})"


class Embedder:
    def __init__(self, name="kure"):
        self.name = name
        if name == "kure":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("nlpai-lab/KURE-v1")
            try:
                self.model.encode(["테스트"])
            except Exception:  # RTX 50 + 구버전 torch면 GPU 에러 -> CPU
                print("GPU로 임베딩이 안 돼서 CPU로 바꿉니다.")
                self.model = SentenceTransformer("nlpai-lab/KURE-v1", device="cpu")
        elif name == "bge-m3":
            import ollama
            self.ollama = ollama
        elif name == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
        else:
            raise ValueError("emb는 kure / bge-m3 / tfidf 중 하나")

    def encode(self, texts, fit=False):
        if self.name == "kure":
            v = self.model.encode(texts)
        elif self.name == "bge-m3":
            v = self.ollama.embed(model="bge-m3", input=texts)["embeddings"]
        else:
            v = (self.vec.fit_transform(texts) if fit else self.vec.transform(texts)).toarray()
        v = np.asarray(v, dtype=np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


# 신뢰도가 이보다 낮은 이벤트는 근거로 쓰지 않는다 (공통형식: low confidence 제외)
MIN_CONFIDENCE = 0.0


# chromadb 없으면 numpy로 검색
class EventIndex:
    def __init__(self, events, embedder, min_confidence=MIN_CONFIDENCE):
        n_all = len(events)
        events = [e for e in events if float(e.get("confidence", 1.0)) >= min_confidence]
        self.dropped = n_all - len(events)  # 신뢰도가 낮아 뺀 이벤트 수
        self.emb = embedder
        self.events = {e["event_id"]: e for e in events}
        self.ids = [e["event_id"] for e in events]
        self.texts = [event_text(e) for e in events]
        self.ts = np.array([e["start_ts"] for e in events])
        self.vecs = embedder.encode(self.texts, fit=True)
        try:
            import chromadb
            client = chromadb.EphemeralClient()
            self.col = client.create_collection(f"events_{uuid.uuid4().hex[:8]}",
                                                metadata={"hnsw:space": "cosine"})
            self.col.add(ids=self.ids, embeddings=self.vecs.tolist(), documents=self.texts,
                         metadatas=[{"start_ts": int(e["start_ts"]), "room": e["room"],
                                     "action": e["action"]} for e in events])
            self.backend = "ChromaDB"
        except ImportError:
            self.col = None
            self.backend = "numpy"

    def search(self, question, k=5, time_range=None):
        """[(event_id, score), ...] 내림차순"""
        if time_range:
            lo, hi = int(time_range[0].timestamp()), int(time_range[1].timestamp())
            n_cand = int(((self.ts >= lo) & (self.ts <= hi)).sum())
        else:
            n_cand = len(self.ids)
        if n_cand == 0:
            return []
        q = self.emb.encode([question])[0]
        k = min(k, n_cand)

        if self.col is not None:
            where = ({"$and": [{"start_ts": {"$gte": lo}}, {"start_ts": {"$lte": hi}}]}
                     if time_range else None)
            res = self.col.query(query_embeddings=[q.tolist()], n_results=k, where=where)
            return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

        scores = self.vecs @ q
        if time_range:
            scores = np.where((self.ts >= lo) & (self.ts <= hi), scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


# 답없음 판정 (검색 단계)
# 기록에 없는 일을 물어도 검색은 항상 상위 k개를 돌려준다 ("오늘 손님 왔어?" -> 물 마시기 기록).
# 관련 기록이 있으면 1등 점수가 높거나 1등이 2등보다 확실히 앞선다.
# 관련 기록이 없으면 점수가 고르게 낮다 (1등과 2등 차이가 거의 없음).
# -> 1등 점수 >= top_min 이거나, 1등-2등 차이 >= gap_min 이면 "답 있음"
# 점수 범위가 임베딩마다 달라서 기준값도 임베딩별로 따로 정한다 (eval/eval_answerable.py로 측정).
ANSWERABLE_RULE = {
    "tfidf": {"top_min": 0.60, "gap_min": 0.02},
    # KURE: 개발 질문 90개(답 있음 68 / 답없음 22) 기준. 정상 질문을 '확인 불가'로 막는 게 더 나빠서
    # 정상 질문 68/68을 모두 살리는 값 중 답없음을 가장 많이 거르는 값으로 잡음 (답없음 9/22).
    # 같은 질문("저녁 약은 드셨어?")이 날에 따라 답이 있기도 없기도 해서 점수만으로는 다 못 거름
    # -> 나머지는 LLM이 기록을 보고 '확인 불가'라고 답해야 함
    "kure": {"top_min": 0.435, "gap_min": 0.02},
}


OPEN_RE = re.compile(r"뭐|뭘|무엇|무슨 일")


def is_answerable(hits, top_min, gap_min, question=""):
    """hits: search() 결과 [(event_id, score), ...] -> (답 있음 여부, 이유)
    '2시쯤 뭐 했어?'처럼 무엇이든 묻는 질문은 특정 행동과 닮을 필요가 없어서,
    그 시간에 기록이 하나라도 있으면 답 있음으로 본다.
    """
    if not hits:
        return False, "해당 시간에 기록 없음"
    if OPEN_RE.search(question):
        return True, f"무엇이든 묻는 질문 + 그 시간 기록 {len(hits)}건"
    top = hits[0][1]
    gap = top - hits[1][1] if len(hits) > 1 else top
    if top >= top_min or gap >= gap_min:
        return True, f"관련 기록 있음 (1등 {top:.2f}, 2등과 차이 {gap:.2f})"
    return False, f"관련 기록 없음 (1등 {top:.2f}, 2등과 차이 {gap:.2f})"


def timed(fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, (time.perf_counter() - t0) * 1000
