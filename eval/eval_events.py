"""영상 -> 이벤트 단계 평가 (사건 기록 비율, 프레임 간격별 정확도, 개인정보 유출).
이벤트가 있는 영상만 평가한다. 프레임 간격별 정확도도 이벤트를 1초 단위로 펼쳐서 계산한다.
표준 라이브러리만 사용한다.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

GAPS = (1, 2, 3, 5)

# 개인정보 유출 검사 단어. 필요하면 여기에 추가한다.
NAMES = ["홍서윤", "윤나영", "이예은", "한초연", "서윤", "나영", "예은", "초연"]
APPEARANCE = [
    "남자", "여자", "남성", "여성", "할머니", "할아버지", "아주머니", "아저씨",
    "노인", "어르신", "청년", "소년", "소녀", "아이", "어린이", "학생",
    "젊은", "나이 든", "늙은", "중년",
    "얼굴", "안경", "마스크", "수염", "곱슬", "긴 머리", "짧은 머리", "검은 머리",
    "파란 옷", "빨간 옷", "검은 옷", "흰 옷", "하얀 옷", "티셔츠", "후드", "원피스",
]
PHONE = re.compile(r"01[016789][-\s]?\d{3,4}[-\s]?\d{4}|\d{2,3}-\d{3,4}-\d{4}")
LONG_NUMBER = re.compile(r"\d{6,}")  # 송장·계좌·주문번호 등


def read_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def overlap(a_start, a_end, b_start, b_end):
    return min(a_end, b_end) - max(a_start, b_start)


def frames_from_events(events, gold):
    """이벤트를 1초 단위로 펼쳐 video_id -> [(t_sec, action)]을 만든다.

    이벤트는 1초 프레임을 같은 행동끼리 이어 붙인 것이라 펼치면 프레임별 행동이 된다.
    '사람 없음' 구간은 이벤트에 없으므로 빠진다. t_sec는 정답 사건 시작 기준이다.
    """
    start = {}
    for g in gold:
        start[g["video_id"]] = min(start.get(g["video_id"], g["start_ts"]), g["start_ts"])
    frames = defaultdict(list)
    for e in events:
        base = start.get(e["video_id"])
        if base is None:
            continue
        for ts in range(int(e["start_ts"]), int(e["end_ts"])):
            frames[e["video_id"]].append((float(ts - base), e["action"]))
    return frames


def pct(num, den):
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else "0/0 (-)"


def event_recording(gold, events, tol):
    """정답 사건마다: 시간이 겹치고(허용 오차 tol초) 행동이 같은 예측 이벤트가 있으면 기록됨."""
    rows = []
    for g in gold:
        hit = any(
            e["video_id"] == g["video_id"]
            and e["action"] == g["action"]
            and overlap(g["start_ts"] - tol, g["end_ts"] + tol, e["start_ts"], e["end_ts"]) > 0
            for e in events
        )
        rows.append((g, hit))
    return rows


def false_events(gold, events, tol):
    """행동이 겹치는 정답 사건과 하나도 안 맞는 예측 이벤트 (잘못 기록한 이벤트)."""
    wrong = []
    for e in events:
        ok = any(
            g["video_id"] == e["video_id"]
            and g["action"] == e["action"]
            and overlap(g["start_ts"] - tol, g["end_ts"] + tol, e["start_ts"], e["end_ts"]) > 0
            for g in gold
        )
        if not ok:
            wrong.append(e)
    return wrong


def gold_action_at(gold_by_video, video_id, t_abs, tol):
    """프레임 시각에 해당하는 정답 행동. 여러 개면 가운데로 더 가까운 쪽, 없으면 None."""
    best = None
    for g in gold_by_video.get(video_id, []):
        if g["start_ts"] - tol <= t_abs <= g["end_ts"] + tol:
            inside = g["start_ts"] <= t_abs <= g["end_ts"]
            if best is None or inside:
                best = g
    return best["action"] if best else None


def frame_gap_eval(gold, frames, tol):
    """1초 프레임을 gap초 간격으로 솎아 정확도와 사건 기록 비율을 계산한다."""
    gold_by_video = defaultdict(list)
    for g in gold:
        gold_by_video[g["video_id"]].append(g)
    start = {v: min(g["start_ts"] for g in gs) for v, gs in gold_by_video.items()}

    out = {}
    for gap in GAPS:
        right = total = 0
        recorded = Counter()
        for g in gold:
            recorded[id(g)] = 0
        for video_id, recs in frames.items():
            if video_id not in start:
                continue
            for t_sec, action in recs:
                if round(t_sec) % gap:
                    continue
                t_abs = start[video_id] + t_sec
                truth = gold_action_at(gold_by_video, video_id, t_abs, 0)
                if truth is None:
                    continue
                total += 1
                right += action == truth
                for g in gold_by_video[video_id]:
                    if action == g["action"] and g["start_ts"] <= t_abs <= g["end_ts"]:
                        recorded[id(g)] += 1
        done = [g for g in gold if g["video_id"] in frames]
        out[gap] = {
            "frames": total,
            "frame_accuracy": right / total if total else None,
            "gold_recorded": sum(recorded[id(g)] > 0 for g in done),
            "gold_total": len(done),
        }
    return out


def confusion(gold, frames):
    gold_by_video = defaultdict(list)
    for g in gold:
        gold_by_video[g["video_id"]].append(g)
    start = {v: min(g["start_ts"] for g in gs) for v, gs in gold_by_video.items()}
    table = Counter()
    for video_id, recs in frames.items():
        if video_id not in start:
            continue
        for t_sec, action in recs:
            truth = gold_action_at(gold_by_video, video_id, start[video_id] + t_sec, 0)
            if truth is not None:
                table[(truth, action or "형식 오류")] += 1
    return table


def pii_hits(text):
    hits = [w for w in NAMES if w in text] + [w for w in APPEARANCE if w in text]
    hits += PHONE.findall(text) + LONG_NUMBER.findall(text)
    return hits


def pii_eval(events):
    leaked = []
    for e in events:
        text = " ".join([e.get("description", ""), " ".join(e.get("objects", []))])
        hits = pii_hits(text)
        if hits:
            leaked.append((e["event_id"], hits, e.get("description", "")))
    return leaked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="data/outputs/<run>/events.jsonl을 읽음")
    ap.add_argument("--events", help="이벤트 파일을 직접 지정 (예: data/events_test.jsonl)")
    ap.add_argument("--gold", default="data/gold_dev.jsonl")
    ap.add_argument("--outputs", default="data/outputs")
    ap.add_argument("--tol", type=float, default=5, help="시간 허용 오차(초)")
    args = ap.parse_args()
    if not args.run and not args.events:
        ap.error("--run 또는 --events 중 하나는 필요합니다.")

    run_dir = Path(args.outputs) / args.run if args.run else None
    events_path = Path(args.events) if args.events else run_dir / "events.jsonl"
    events = read_jsonl(events_path)
    done = {e["video_id"] for e in events}
    gold = [g for g in read_jsonl(args.gold) if g["video_id"] in done]
    events = [e for e in events if e["video_id"] in {g["video_id"] for g in gold}]
    frames = frames_from_events(events, gold)
    if not gold:
        raise SystemExit("평가할 영상이 없습니다. --gold 경로와 영상 이름을 확인하세요.")

    print(f"이벤트={events_path}  영상 {len(done)}개  정답 사건 {len(gold)}개  이벤트 {len(events)}개  "
          f"(시간 허용 ±{args.tol:g}초)\n")

    # 1. 사건 기록 비율
    rows = event_recording(gold, events, args.tol)
    print("[1] 사건 기록 비율 =", pct(sum(h for _, h in rows), len(rows)))
    per = defaultdict(lambda: [0, 0])
    for g, hit in rows:
        per[g["action"]][1] += 1
        per[g["action"]][0] += hit
    for action, (n, d) in sorted(per.items()):
        print(f"    {action:<8} {pct(n, d)}")
    missed = [g for g, hit in rows if not hit]
    if missed:
        print("    놓친 사건:", ", ".join(f"{g['video_id']}({g['action']})" for g in missed))
    wrong = false_events(gold, events, args.tol)
    print(f"    잘못 기록한 이벤트(행동이 정답과 안 맞음) = {pct(len(wrong), len(events))}")

    # 2. 프레임 간격별 정확도
    gap = frame_gap_eval(gold, frames, args.tol)
    print("\n[2] 프레임 간격별 (이벤트를 1초 프레임으로 펼친 뒤 솎아서 계산)")
    print("    간격   프레임수  프레임 정확도   정답 사건 기록")
    for g, r in gap.items():
        acc = f"{100 * r['frame_accuracy']:.1f}%" if r["frame_accuracy"] is not None else "-"
        print(f"    {g}초   {r['frames']:>6}   {acc:>10}   {pct(r['gold_recorded'], r['gold_total'])}")

    # 혼동 행렬 (1초)
    table = confusion(gold, frames)
    if table:
        print("\n    정답 -> 예측 (프레임 수, 1초 간격)")
        for (truth, pred), n in sorted(table.items(), key=lambda x: (x[0][0], -x[1])):
            mark = "" if truth == pred else "  <- 틀림"
            print(f"    {truth:<8} -> {pred:<8} {n:>4}{mark}")

    # 3. 개인정보 유출
    leaked = pii_eval(events)
    print("\n[3] 개인정보 유출 (이름·전화번호·긴 숫자·외모/성별/나이 단어) =", pct(len(leaked), len(events)))
    for event_id, hits, desc in leaked[:20]:
        print(f"    {event_id}: {hits}  {desc}")

    result = {
        "run": args.run,
        "events": str(events_path),
        "tol": args.tol,
        "recorded": [sum(h for _, h in rows), len(rows)],
        "false_events": [len(wrong), len(events)],
        "frame_gap": gap,
        "pii_leaked": [len(leaked), len(events)],
    }
    out = events_path.with_name(f"{events_path.stem}_eval.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()