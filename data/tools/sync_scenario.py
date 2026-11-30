"""실제 영상 길이를 data/scenario.csv에 반영하고, 정답 이벤트를 다시 만든다.

저장소 맨 위 폴더에서 실행 (영상은 data/videos/ 에 있다고 가정)
  python data/tools/sync_scenario.py                # 확인만 (파일은 안 바꿈)
  python data/tools/sync_scenario.py --write        # scenario.csv, gold_dev.jsonl 덮어쓰기

- 영상이 있는 장면: duration_sec, end를 실제 길이로 바꾸고 filmed=O
- 영상이 없는 장면: 그대로 두고 목록만 보여 줌
- 정답 이벤트: filmed=O 인 장면만. 개발용(p1, p2, p4)은 data/gold_dev.jsonl,
  평가용(p3)은 --test-out 경로에 따로 저장 (기본 data/gold_test.jsonl, 깃허브에 올리지 말 것)
- 장면 내용(description, objects)은 스프레드시트에서 내려받은 scenario.csv 값을 그대로 쓴다
"""
import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
KST = timezone(timedelta(hours=9))
TEST_PERSON = "3"
EXTS = {".mp4", ".mov"}


def video_seconds(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return frames / fps if fps > 0 and frames > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default=str(ROOT / "data" / "scenario.csv"))
    ap.add_argument("--videos", default=str(ROOT / "data" / "videos"))
    ap.add_argument("--dev-out", default=str(ROOT / "data" / "gold_dev.jsonl"))
    ap.add_argument("--test-out", default=str(ROOT / "data" / "gold_test.jsonl"))
    ap.add_argument("--write", action="store_true", help="파일을 실제로 바꾼다")
    args = ap.parse_args()

    path = Path(args.scenario)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols, rows = reader.fieldnames, list(reader)

    videos = {p.stem: p for p in Path(args.videos).iterdir() if p.suffix.lower() in EXTS} \
        if Path(args.videos).is_dir() else {}
    if not videos:
        print(f"[주의] 영상 폴더가 비었거나 없습니다: {args.videos}")

    changed, missing = [], []
    for r in rows:
        v = videos.get(r["video_id"])
        if v is None:
            if r.get("filmed", "").strip().upper() != "O":
                missing.append(r["video_id"])
            continue
        sec = video_seconds(v)
        if sec is None:
            print(f"[건너뜀] {v.name}: 영상을 열 수 없음")
            continue
        new = max(1, round(sec))
        start = datetime.strptime(f"{r['date']} {r['start']}", "%Y-%m-%d %H:%M")
        if str(new) != r["duration_sec"]:
            changed.append((r["video_id"], r["duration_sec"], new))
        r["duration_sec"] = str(new)
        r["end"] = (start + timedelta(seconds=new)).strftime("%H:%M:%S")
        r["filmed"] = "O"

    print(f"영상 {len(videos)}개 확인 · 길이가 바뀐 장면 {len(changed)}개")
    for vid, old, new in changed:
        print(f"  {vid}: {old}초 -> {new}초")
    if missing:
        print(f"영상이 없는 장면 {len(missing)}개: {', '.join(missing)}")

    dev, test = [], []
    for r in rows:
        if r.get("filmed", "").strip().upper() != "O":
            continue
        start = datetime.strptime(f"{r['date']} {r['start']}", "%Y-%m-%d %H:%M").replace(tzinfo=KST)
        ev = {
            "event_id": f"E{r['set']}{int(r['clip']):03d}",
            "video_id": r["video_id"],
            "room": r["room"],
            "start_ts": int(start.timestamp()),
            "end_ts": int(start.timestamp()) + int(r["duration_sec"]),
            "start_text": start.strftime("%Y-%m-%d %H:%M:%S"),
            "action": r["action"],
            "objects": [o.strip() for o in r["objects"].split(",") if o.strip()],
            "description": r["description"],
            "confidence": 1.0,
            "observed": True,
            "clip_kept": False,
        }
        (test if r["set"] == TEST_PERSON else dev).append(ev)
    print(f"정답 이벤트: 개발용 {len(dev)}개, 평가용 {len(test)}개")

    if not args.write:
        print("\n확인만 했습니다. 바꾸려면 --write 를 붙여 다시 실행하세요.")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for out, evs in ((args.dev_out, dev), (args.test_out, test)):
        with open(out, "w", encoding="utf-8") as f:
            for ev in evs:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    print(f"저장: {path.name}, {Path(args.dev_out).name}, {Path(args.test_out).name}")
    print("※ gold_test.jsonl(평가용)은 깃허브에 올리지 마세요.")


if __name__ == "__main__":
    main()
