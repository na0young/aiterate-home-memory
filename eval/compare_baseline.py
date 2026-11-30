"""baseline 결과와 우리 방식 결과를 같은 질문, 같은 기준으로 비교한다. (API를 다시 부르지 않음)

  python eval/compare_baseline.py --baseline results/baseline_dev_part.csv --ours results/e2e_vlm.csv --events data/outputs/vlm/events.jsonl

- 두 결과에 모두 있는 질문만 비교한다.
- 우리 방식 이벤트 파일에 없는 영상이 질문 시간 범위에 있으면 그 질문은 뺀다 (아직 변환 안 된 영상 때문에 불리해지지 않게).
- 채점은 eval_baseline.py의 judge (답 글자만 보는 기준)를 두 방식에 똑같이 쓴다.
- 외부 전송량: baseline은 실제로 보낸 이미지+글자, 우리 방식은 답변 모델에 보내는 글자(질문+검색된 기록+규칙).
  우리 방식 답변을 로컬 모델로 했으면 실제 외부 전송은 0이다.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from eval_baseline import OUR_RULES_BYTES, judge, load_scenes  # noqa: E402
from retrieval.search import event_text, get_time_range, load_events, parse_now  # noqa: E402


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, nargs="+",
                    help="results/baseline_<태그>.csv (여러 개면 합침, 뒤 파일이 우선)")
    ap.add_argument("--ours", required=True, help="eval_e2e.py가 만든 results/e2e_<태그>.csv")
    ap.add_argument("--events", required=True, help="우리 방식 서버가 읽은 이벤트 파일")
    ap.add_argument("--qa", nargs="+", default=[str(ROOT / "data" / "qa_p1.csv"), str(ROOT / "data" / "qa_p2p4.csv")])
    ap.add_argument("--scenario", default=str(ROOT / "data" / "scenario.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "compare_baseline.csv"))
    args = ap.parse_args()

    qa = {q["qid"]: q for p in args.qa for q in read_csv(p)}
    base = {}
    for p in args.baseline:
        base.update({r["qid"]: r for r in read_csv(p)})
    ours = {r["qid"]: r for r in read_csv(args.ours)}
    events = {e["event_id"]: e for e in load_events(args.events)}
    covered = {e["video_id"] for e in events.values()}
    scenes = load_scenes(args.scenario)

    rows, dropped = [], []
    for qid in sorted(set(base) & set(ours) & set(qa)):
        q, b, o = qa[qid], base[qid], ours[qid]
        if b["answer"].startswith("(Gemini 오류") or o["answer"].startswith("(답변 모델 연결 안 됨"):
            dropped.append((qid, "오류"))
            continue
        lo, hi = get_time_range(q["question"], parse_now(q["now"]))
        need = {s["video_id"] for s in scenes if lo <= s["start"] < hi}
        if need - covered:
            dropped.append((qid, "우리 이벤트에 없는 영상"))
            continue
        b_ok, _ = judge(q, b["answer"])
        o_ok, _ = judge(q, o["answer"])
        texts = [event_text(events[i]) for i in o.get("retrieved", "").split() if i in events]
        o_bytes = OUR_RULES_BYTES + len(q["question"].encode()) + sum(len(t.encode()) + 30 for t in texts)
        b_bytes = int(b["image_bytes"]) + int(b["text_bytes"])
        rows.append({"qid": qid, "type": q["type"], "question": q["question"],
                     "gold_answer": q["gold_answer"], "baseline_answer": b["answer"], "ours_answer": o["answer"],
                     "baseline_ok": int(b_ok), "ours_ok": int(o_ok),
                     "baseline_bytes": b_bytes, "ours_bytes": o_bytes,
                     "ours_model": o.get("model", "")})
    if not rows:
        sys.exit("비교할 질문이 없어요. 파일 경로와 질문 번호를 확인해 주세요.")

    n = len(rows)
    b_acc = sum(r["baseline_ok"] for r in rows) / n
    o_acc = sum(r["ours_ok"] for r in rows) / n
    b_bytes = sum(r["baseline_bytes"] for r in rows)
    o_bytes = sum(r["ours_bytes"] for r in rows)
    local = all("gemini" not in r["ours_model"].lower() for r in rows)

    print(f"비교한 질문 {n}개 (뺀 질문 {len(dropped)}개)")
    print(f"\n  정확도      baseline {b_acc * 100:.1f}%  /  우리 방식 {o_acc * 100:.1f}%"
          f"  → baseline 대비 {o_acc / b_acc * 100 if b_acc else 0:.1f}%  (목표 90% 이상)")
    print(f"  외부 전송량  baseline {b_bytes / 1e6:.1f}MB (질문당 {b_bytes / n / 1e6:.2f}MB)"
          f"  /  우리 방식 {o_bytes / 1e3:.1f}KB (질문당 {o_bytes / n / 1e3:.2f}KB)"
          f"  → {100 - o_bytes / b_bytes * 100:.2f}% 감소  (목표 95% 이상)")
    if local:
        print("  ※ 이번 우리 방식은 답변도 로컬 모델이라 실제 외부 전송은 0이에요."
              " 위 KB는 답변만 클라우드로 바꿨을 때 보낼 글자 크기예요.")

    print("\n  유형별 정확도 (baseline / 우리 방식)")
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    for t, rs in by.items():
        print(f"    {t:<4} {len(rs):>3}개  {sum(r['baseline_ok'] for r in rs) / len(rs) * 100:5.1f}%"
              f"  /  {sum(r['ours_ok'] for r in rs) / len(rs) * 100:5.1f}%")

    diff = [r for r in rows if r["baseline_ok"] != r["ours_ok"]]
    if diff:
        print(f"\n  결과가 갈린 질문 {len(diff)}개")
        for r in diff:
            who = "baseline만 맞음" if r["baseline_ok"] else "우리만 맞음"
            print(f"    {r['qid']} [{who}] {r['question']}  정답: {r['gold_answer']}")
            print(f"        baseline: {r['baseline_answer'][:60]}")
            print(f"        우리:     {r['ours_answer'][:60]}")
    if dropped:
        print(f"\n  뺀 질문: {', '.join(f'{q}({why})' for q, why in dropped[:15])}{' 외' if len(dropped) > 15 else ''}")

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n질문별 비교: {out}")


if __name__ == "__main__":
    main()
