"""baseline: 원본 프레임을 클라우드 VLM(Gemini)에 그대로 보내 답하게 하는 방식 (제안서 4-1).
같은 질문을 같은 기준으로 채점해서 우리 방식과 정확도, 외부 전송량을 비교한다.

질문마다 하는 일
  1) 질문의 시간 표현을 우리 검색과 같은 규칙(retrieval.search.get_time_range)으로 범위로 바꾼다
  2) 그 범위에 찍힌 영상(data/videos/)에서 프레임을 고르게 몇 장씩 뽑는다
  3) 각 이미지에 "영상 이름 · 시각 · 방"을 붙여 질문과 함께 Gemini에 보낸다
  4) 답을 채점하고, 밖으로 보낸 데이터 크기(이미지 + 글자)를 잰다

실행 (저장소 맨 위 폴더, .env에 GEMINI_API_KEY 필요)
  python eval/eval_baseline.py --dry-run                     # API 없이 보낼 이미지 수와 전송량만 계산
  python eval/eval_baseline.py --tag p1                      # 기본은 qa_p1.csv (나영 영상만 있으면 됨)
  python eval/eval_baseline.py --qa data/qa_p1.csv data/qa_p2p4.csv --tag dev
  python eval/eval_baseline.py --tag p1 --compare results/e2e_vlm.csv --events data/outputs/gap1/events.jsonl
      -> 우리 방식(eval_e2e.py 결과)도 같은 채점 기준으로 다시 채점하고 전송량을 나란히 보여 준다

채점 기준 (baseline은 근거 번호가 없어서, 두 방식 모두 답 글자만 보고 채점)
  답없음 질문: '확인 불가'면 맞음
  답 있는 질문: '확인 불가'가 아니면서 횟수는 숫자가 같고, 시간은 5분 안, 위치는 방 이름이 있으면 맞음.
               그 밖의 사건 질문(했어?)은 '확인 불가'가 아니면 맞음
"""
import argparse
import csv
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from eval_e2e import ROOMS, count_in, times_in  # noqa: E402  (예은님 채점 규칙을 그대로 씀)
from retrieval.search import KST, event_text, get_time_range, load_events, parse_now  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
EXTS = {".mp4", ".mov"}
RULES = (
    "당신은 홈캠 이미지를 보고 답하는 도우미입니다. 아래 이미지만 근거로 한국어로 짧게 답하세요.\n"
    "- 각 이미지 앞에 [영상 이름 · 촬영 시각 · 방]이 붙어 있습니다. 같은 영상 이름은 같은 장면입니다.\n"
    "- 근거가 된 시각을 14:30처럼 쓰세요.\n"
    "- 횟수를 물으면 해당하는 장면(영상) 개수를 세서 답하세요.\n"
    "- 이미지에 근거가 없거나, 행동이 끝까지 보이지 않아 확실하지 않으면 '확인 불가'라고 답하고 이유를 한 줄로 쓰세요.\n"
    "- 이미지에 없는 내용을 추측하지 마세요."
)
# 우리 방식(server.py)이 답변 모델에 보내는 규칙 글자 수. 전송량 비교용 근사값
OUR_RULES_BYTES = 420


def load_scenes(path):
    scenes = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            start = datetime.strptime(f"{r['date']} {r['start']}", "%Y-%m-%d %H:%M").replace(tzinfo=KST)
            scenes.append({"video_id": r["video_id"], "start": start, "room": r["room"],
                           "duration": int(float(r["duration_sec"] or 0))})
    return scenes


def find_videos(folder):
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in folder.iterdir() if p.suffix.lower() in EXTS}


def frames_of(path, k, max_side, quality):
    """영상에서 프레임 k장을 고르게 뽑아 [(영상 안 초, jpeg 바이트)]"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for i in range(k):
        idx = int(total * (i + 0.5) / k) if total else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out.append((idx / fps, buf.tobytes()))
    cap.release()
    return out


def unsure(answer):
    return "확인 불가" in answer


def judge(q, answer):
    """-> (맞음 여부, 기준)  두 방식에 똑같이 쓰는 글자 기준 채점"""
    gold = q["gold_answer"]
    if q["answerable"].strip().upper() == "N":
        return unsure(answer), "답없음"
    if unsure(answer):
        return False, "답 있는데 확인 불가"
    m = re.search(r"(\d+)\s*번", gold)
    if m:
        return count_in(answer) == int(m.group(1)), "횟수"
    m = re.match(r"\s*(\d+)\s*개", gold)
    if m:
        got = re.search(r"(\d+)\s*개", answer)
        return bool(got) and int(got.group(1)) == int(m.group(1)), "개수"
    if q["type"] == "시간":
        t = re.search(r"(\d{1,2}):(\d{2})", gold)
        if t:
            g = int(t.group(1)) * 60 + int(t.group(2))
            return any(abs(x - g) <= 5 for x in times_in(answer)), "시간 5분 안"
    if q["type"] == "위치":
        room = next((r for r in ROOMS if r in gold), None)
        if room:
            return room in answer, "위치"
    return True, "사건: 확인 불가가 아니면 맞음"


def ask_gemini(client, types, parts, retries=4):
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL, contents=parts,
                config=types.GenerateContentConfig(temperature=0))
            u = getattr(resp, "usage_metadata", None)
            usage = {k: int(getattr(u, k, 0) or 0) for k in
                     ("prompt_token_count", "candidates_token_count", "thoughts_token_count")} if u else {}
            return (resp.text or "").strip(), usage
        except Exception as e:  # 429(요청 한도)면 잠깐 쉬고 다시
            msg = str(e)
            if attempt + 1 < retries and ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg):
                wait = 30 * (attempt + 1)
                print(f"    요청 한도에 걸려서 {wait}초 쉬고 다시 보냄")
                time.sleep(wait)
                continue
            raise


def read_qa(paths):
    qa = []
    for p in paths:
        with open(p, encoding="utf-8-sig", newline="") as f:
            qa += list(csv.DictReader(f))
    return qa


def compare(args, qa_by_id, base_rows):
    """eval_e2e.py 질문별 결과(우리 방식)를 같은 기준으로 다시 채점하고 전송량을 계산"""
    with open(args.compare, encoding="utf-8-sig", newline="") as f:
        ours = {r["qid"]: r for r in csv.DictReader(f)}
    events = {e["event_id"]: e for e in load_events(args.events)} if args.events else {}
    rows = []
    for b in base_rows:
        o = ours.get(b["qid"])
        if not o:
            continue
        q = qa_by_id[b["qid"]]
        ok, _ = judge(q, o["answer"])
        texts = [event_text(events[i]) for i in o.get("retrieved", "").split() if i in events]
        text_bytes = OUR_RULES_BYTES + len(q["question"].encode()) + sum(len(t.encode()) + 30 for t in texts)
        rows.append({"qid": b["qid"], "base_ok": b["correct"], "ours_ok": int(ok),
                     "base_bytes": b["image_bytes"] + b["text_bytes"], "ours_bytes": text_bytes,
                     "ours_local": "gemini" not in (o.get("model") or "").lower()})
    if not rows:
        print("\n[비교] 겹치는 질문이 없어요. --compare 파일의 질문과 --qa가 같은지 확인해 주세요.")
        return
    n = len(rows)
    base_acc = mean(r["base_ok"] for r in rows)
    ours_acc = mean(r["ours_ok"] for r in rows)
    base_b = sum(r["base_bytes"] for r in rows)
    ours_b = sum(r["ours_bytes"] for r in rows)
    local = all(r["ours_local"] for r in rows)
    print(f"\n[비교] 같은 질문 {n}개 · 같은 채점 기준")
    print(f"  정확도      baseline {base_acc * 100:.1f}%  /  우리 방식 {ours_acc * 100:.1f}%  "
          f"→ baseline 대비 {ours_acc / base_acc * 100 if base_acc else 0:.0f}% (목표 90% 이상)")
    print(f"  외부 전송량  baseline {base_b / 1e6:.2f}MB  /  우리 방식(답변을 Gemini로 할 때) {ours_b / 1e3:.1f}KB  "
          f"→ {100 - ours_b / base_b * 100 if base_b else 0:.2f}% 감소 (목표 95% 이상)")
    if local:
        print("  ※ 이번 우리 방식 결과는 답변도 로컬 모델이라 실제 외부 전송량은 0이에요.")
        print("     위 KB 값은 답변만 Gemini로 바꿨을 때 보내게 될 글자 크기예요.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", nargs="+", default=[str(ROOT / "data" / "qa_p1.csv")])
    ap.add_argument("--scenario", default=str(ROOT / "data" / "scenario.csv"))
    ap.add_argument("--videos", default=str(ROOT / "data" / "videos"))
    ap.add_argument("--frames-per-video", type=int, default=4)
    ap.add_argument("--max-side", type=int, default=768, help="이미지 긴 변 (픽셀)")
    ap.add_argument("--quality", type=int, default=85, help="JPEG 품질")
    ap.add_argument("--sleep", type=float, default=6.0, help="질문 사이 쉬는 시간(초). 무료 한도용")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--dry-run", action="store_true", help="API 없이 보낼 이미지와 전송량만 계산")
    ap.add_argument("--limit", type=int, help="앞에서부터 이 개수만 돌리기 (비용 시험용)")
    ap.add_argument("--skip-done", nargs="+", default=[],
                    help="이전 결과 csv들. 거기서 이미 답을 받은 질문은 건너뜀 (돈 아끼기용)")
    ap.add_argument("--price-in", type=float, default=0.75, help="입력 100만 토큰당 달러 (gemini-3.8-flash 기준)")
    ap.add_argument("--price-out", type=float, default=3.75, help="출력(생각 포함) 100만 토큰당 달러")
    ap.add_argument("--skip-missing", action="store_true",
                    help="질문 시간 범위에 영상 폴더에 없는 장면이 있으면 그 질문은 건너뜀 (공정한 비교용)")
    ap.add_argument("--compare", help="eval_e2e.py가 만든 results/e2e_<태그>.csv")
    ap.add_argument("--events", help="--compare 결과를 만들 때 서버가 읽은 이벤트 파일")
    args = ap.parse_args()

    qa = read_qa(args.qa)
    done_ids = set()
    for p in args.skip_done:
        with open(p, encoding="utf-8-sig", newline="") as f:
            done_ids |= {r["qid"] for r in csv.DictReader(f)
                         if r.get("answer") and not r["answer"].startswith("(Gemini 오류") and r["answer"] != "(dry-run)"}
    if done_ids:
        before = len(qa)
        qa = [q for q in qa if q["qid"] not in done_ids]
        print(f"이전 결과에 답이 있는 질문 {before - len(qa)}개는 건너뜀 -> 이번에 {len(qa)}개")
    if args.limit:
        qa = qa[: args.limit]
    scenes = load_scenes(args.scenario)
    videos = find_videos(Path(args.videos))
    print(f"질문 {len(qa)}개 · 시나리오 장면 {len(scenes)}개 · 영상 폴더에 있는 영상 {len(videos)}개")

    client = types = None
    if not args.dry_run:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            sys.exit(".env에 GEMINI_API_KEY가 없어요. (확인만 하려면 --dry-run)")
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key)

    rows, missing_all, skipped = [], set(), []
    errors_in_row = 0
    tok_in = tok_out = 0
    for k, q in enumerate(qa, 1):
        now = parse_now(q["now"])
        lo, hi = get_time_range(q["question"], now)
        in_range = [s for s in scenes if lo <= s["start"] < hi]
        missing = [s["video_id"] for s in in_range if s["video_id"] not in videos]
        missing_all.update(missing)
        if missing and args.skip_missing:
            skipped.append(q["qid"])
            print(f"  [건너뜀] {q['qid']} {q['question']}  (영상 없음: {', '.join(missing)})")
            continue
        parts, n_img, img_bytes = [], 0, 0
        header = f"{RULES}\n\n현재 시각: {now:%Y-%m-%d %H:%M}\n"
        for s in sorted(in_range, key=lambda s: s["start"]):
            if s["video_id"] not in videos:
                continue
            for sec, jpg in frames_of(videos[s["video_id"]], args.frames_per_video, args.max_side, args.quality):
                t = s["start"] + timedelta(seconds=sec)
                parts.append(f"[{s['video_id']} · {t:%Y-%m-%d %H:%M:%S} · {s['room']}]")
                parts.append(jpg)
                n_img += 1
                img_bytes += len(jpg)
        question = f"[질문] {q['question']}"
        text_bytes = len(header.encode()) + len(question.encode()) + sum(len(p.encode()) for p in parts if isinstance(p, str))

        t0 = time.perf_counter()
        if n_img == 0:
            answer = "확인 불가 (해당 시간에 영상이 없어요)"
        elif args.dry_run:
            answer = "(dry-run)"
        else:
            contents = [header]
            for p in parts:
                contents.append(types.Part.from_bytes(data=p, mime_type="image/jpeg") if isinstance(p, bytes) else p)
            contents.append(question)
            try:
                answer, usage = ask_gemini(client, types, contents)
                tok_in += usage.get("prompt_token_count", 0)
                tok_out += usage.get("candidates_token_count", 0) + usage.get("thoughts_token_count", 0)
                errors_in_row = 0
            except Exception as e:
                answer = f"(Gemini 오류: {type(e).__name__})"
                errors_in_row += 1
                print(f"    오류 내용: {str(e)[:400]}")
                if errors_in_row >= 3:
                    sys.exit("Gemini 오류가 3번 연속 나서 멈췄어요. 위 오류 내용을 확인해 주세요.")
            time.sleep(args.sleep)
        elapsed = time.perf_counter() - t0
        if args.dry_run:
            ok, rule = False, ""
        elif answer.startswith("(Gemini 오류"):
            ok, rule = False, "오류 (채점 제외해야 함)"
        else:
            ok, rule = judge(q, answer)
        rows.append({"qid": q["qid"], "type": q["type"], "question": q["question"], "now": q["now"],
                     "gold_answer": q["gold_answer"], "answer": answer, "correct": int(ok), "rule": rule,
                     "unsure": int(unsure(answer)), "videos": len(in_range) - len(missing),
                     "missing_videos": len(missing), "images": n_img, "image_bytes": img_bytes,
                     "text_bytes": text_bytes, "elapsed_sec": round(elapsed, 2)})
        mark = "" if args.dry_run else ("O " if ok else "X ")
        if not args.dry_run and tok_in:
            cost = tok_in / 1e6 * args.price_in + tok_out / 1e6 * args.price_out
            mark = f"{mark}[누적 ${cost:.2f}] "
        print(f"  {mark}[{k}/{len(qa)}] {q['qid']} 이미지 {n_img:>3}장 {img_bytes / 1e6:5.2f}MB  "
              f"{q['question']}  →  {answer}")

    if not rows:
        sys.exit("채점할 질문이 없어요. (모두 영상이 없어서 건너뜀)")
    n = len(rows)
    total_img = sum(r["image_bytes"] for r in rows)
    total_txt = sum(r["text_bytes"] for r in rows)
    print(f"\n[{args.tag}] 질문 {n}개 · 질문당 평균 이미지 {mean(r['images'] for r in rows):.1f}장 · "
          f"외부 전송 총 {(total_img + total_txt) / 1e6:.2f}MB (질문당 {(total_img + total_txt) / n / 1e6:.2f}MB)")
    if skipped:
        print(f"영상이 없어서 건너뛴 질문 {len(skipped)}개: {', '.join(skipped)}")
    if missing_all and not args.skip_missing:
        print(f"[주의] 영상 폴더에 없는 장면 {len(missing_all)}개 (그 장면은 이미지 없이 보냄): "
              f"{', '.join(sorted(missing_all)[:10])}{' 외' if len(missing_all) > 10 else ''}")
    if args.dry_run:
        print("확인만 했어요. 실제로 돌리려면 --dry-run 을 빼고 실행하세요.")
        return

    by_id = {q["qid"]: q for q in qa}
    yes = [r for r in rows if by_id[r["qid"]]["answerable"].strip().upper() == "Y"]
    no = [r for r in rows if r not in yes]
    print(f"  정확도 {mean(r['correct'] for r in rows) * 100:.1f}%"
          + (f" · 답 있는 질문 {mean(r['correct'] for r in yes) * 100:.1f}%" if yes else "")
          + (f" · 답없음 질문 확인 불가 {mean(r['unsure'] for r in no) * 100:.1f}%" if no else ""))
    if tok_in:
        cost = tok_in / 1e6 * args.price_in + tok_out / 1e6 * args.price_out
        done = sum(1 for r in rows if r["images"])
        print(f"  토큰: 입력 {tok_in:,} · 출력(생각 포함) {tok_out:,} → 약 ${cost:.2f} "
              f"(모델 부른 질문당 ${cost / max(done, 1):.3f})")
    if any(r["answer"].startswith("(Gemini 오류") for r in rows):
        print("[주의] Gemini 오류가 난 질문이 있어요. 키와 요청 한도를 확인하고 다시 돌려 주세요.")

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    per_q = out_dir / f"baseline_{args.tag}.csv"
    with open(per_q, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"질문별 결과: {per_q.relative_to(ROOT)}")

    if args.compare:
        compare(args, {q["qid"]: q for q in qa}, rows)


if __name__ == "__main__":
    main()
