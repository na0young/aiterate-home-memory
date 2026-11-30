"""공개 데이터셋(Charades)으로 행동 인식 검증: 저희가 찍지 않은 영상에서도 약 먹기와 물 마시기를 구분하는지 본다.

준비 (연구실 PC)
  data/external/charades/Charades/Charades_v1_test.csv   <- Charades.zip 압축 풀기
  data/external/charades/Charades_v1_480/*.mp4            <- Charades_v1_480.zip 압축 풀기

실행 (저장소 맨 위 폴더, Ollama 켜 둔 상태)
  python eval/eval_external_charades.py --dry-run          # 고른 클립 목록만 확인 (VLM 안 부름)
  python eval/eval_external_charades.py                    # 행동마다 10개씩, 클립당 프레임 최대 6장
  python eval/eval_external_charades.py --per-class 5      # 빨리 끝내고 싶을 때

- 프롬프트와 모델은 우리 파이프라인과 같은 ingest.vlm.describe_frame 을 그대로 쓴다.
- 클립 판정 두 가지
  다수결: 프레임에서 가장 많이 나온 행동 (사람 없음 제외)
  파이프라인 방식: 우리 병합 규칙처럼 '약 복용' 프레임이 하나라도 있으면 약 복용 이벤트가 생김
- 프레임 이미지는 저장하지 않는다. 결과 csv에는 영상 번호와 행동만 남는다.
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Charades 행동 번호 -> (설명, 우리 행동 목록에서 맞는 답)
TARGETS = {
    "c129": ("약 먹기 (Taking/consuming some medicine)", "약 복용"),
    "c106": ("물 마시기 (Drinking from a cup/glass/bottle)", "물 마시기"),
    "c108": ("컵에 따르기 (Pouring something into a cup)", "기타 활동"),
    "c156": ("먹기 (Someone is eating something)", "식사"),
}
MEDICINE = {"c128", "c129"}  # 약을 들고 있거나 먹는 장면
DRINK = {"c106"}
ABSENT = "사람 없음"


def parse_actions(text):
    out = []
    for part in (text or "").split(";"):
        bits = part.split()
        if len(bits) == 3:
            out.append((bits[0], float(bits[1]), float(bits[2])))
    return out


def overlaps(a, b):
    return a[1] < b[2] and b[1] < a[2]


def pick_clips(csv_path, video_dir, per_class, seed, min_len, max_len):
    """행동마다 per_class개씩 고른다. 헷갈리는 장면(물 마시기 클립에 약이 나오는 등)은 뺀다."""
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pools = defaultdict(list)
    for r in rows:
        acts = parse_actions(r.get("actions"))
        if not (video_dir / f"{r['id']}.mp4").exists():
            continue
        for a in acts:
            code, s, e = a
            if code not in TARGETS or not (min_len <= e - s <= max_len):
                continue
            others = [b for b in acts if b is not a and overlaps(a, b)]
            codes = {b[0] for b in others}
            if code == "c106" and ({b[0] for b in acts} & MEDICINE):
                continue  # 약이 한 번이라도 나오는 영상은 물 마시기 예시에서 뺀다
            if code == "c108" and codes & (MEDICINE | DRINK):
                continue  # 따르면서 마시거나 약을 먹으면 뺀다
            if code == "c156" and codes & (MEDICINE | DRINK):
                continue
            pools[code].append({"video": r["id"], "code": code, "start": s, "end": e,
                                "scene": r.get("scene", ""), "others": " ".join(sorted(codes))})
    rng = random.Random(seed)
    chosen = []
    for code in TARGETS:
        pool = pools[code]
        rng.shuffle(pool)
        seen, picked = set(), []
        for c in pool:  # 한 영상에서 여러 개 뽑지 않는다
            if c["video"] in seen:
                continue
            seen.add(c["video"])
            picked.append(c)
            if len(picked) == per_class:
                break
        chosen += picked
        print(f"  {code} {TARGETS[code][0]}: 후보 {len(pool)}개 중 {len(picked)}개")
    return chosen


def frames_in(video_path, start, end, max_frames):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    n = max(1, min(max_frames, int(end - start) + 1))
    times = [start + (end - start) * (i + 0.5) / n for i in range(n)]
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            out.append((round(t, 1), frame))
    cap.release()
    return out


TRY1_PROMPT = (
    "홈캠 화면 한 장입니다. 사람이 하고 있는 행동을 아래 목록에서 하나만 고르고, "
    "눈에 띄는 물건 1~3개와 한 문장 설명을 한국어로 적으세요.\n"
    "행동 목록: {actions}\n"
    "판단 기준:\n"
    "- 알약을 입에 넣거나, 약통·알약이 보이는 상태에서 컵으로 마시면 '약 복용'\n"
    "- 약통이 없고 컵으로 마시기만 하면 '물 마시기'\n"
    "- 약통을 열거나 들고만 있고 먹는 모습이 없으면 '기타 활동' (설명에 본 것만 쓰기)\n"
    "- 휴대폰을 귀에 대고 있으면 '기타 활동' (설명에 통화라고 쓰기)\n"
    "- 노트북·컴퓨터는 배경일 뿐이니, 손에 든 물건과 손의 움직임을 먼저 보세요\n"
    "규칙: 사람은 '사람'이라고만 씁니다. 성별, 나이, 얼굴 생김새, 이름, "
    "화면이나 종이에 적힌 글자는 적지 않습니다. "
    "확실하지 않으면 '기타 활동'을 고릅니다. JSON으로만 답합니다."
)


def use_prompt(name):
    """--prompt try1 이면 ingest.vlm의 프롬프트를 중간발표 때 프롬프트(Try1)로 잠깐 바꾼다 (파일은 안 바꿈)"""
    import ingest.vlm as vlm
    if name == "try1":
        vlm.VLM_PROMPT = TRY1_PROMPT.format(actions=", ".join(vlm.PROMPT_ACTIONS))
    print(f"프롬프트: {'Try1 (중간발표 때 판단 기준)' if name == 'try1' else '현재 ingest/vlm.py 프롬프트'}")


def main():
    ap = argparse.ArgumentParser()
    base = ROOT / "data" / "external" / "charades"
    ap.add_argument("--csv", default=str(base / "Charades" / "Charades_v1_test.csv"))
    ap.add_argument("--videos", default=str(base / "Charades_v1_480"))
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=6, help="클립당 VLM에 넣을 프레임 수")
    ap.add_argument("--min-len", type=float, default=3.0)
    ap.add_argument("--max-len", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="current", choices=["current", "try1"],
                    help="try1: 중간발표 때 프롬프트로 비교 (ingest/vlm.py는 안 바꿈)")
    ap.add_argument("--dry-run", action="store_true", help="VLM 없이 고른 클립만 보기")
    ap.add_argument("--out", default=str(ROOT / "results" / "external_charades.csv"))
    args = ap.parse_args()

    csv_path, video_dir = Path(args.csv), Path(args.videos)
    if not csv_path.exists():
        sys.exit(f"주석 파일이 없어요: {csv_path} (Charades.zip을 data/external/charades/ 에 풀었는지 확인)")
    if not video_dir.is_dir():
        sys.exit(f"영상 폴더가 없어요: {video_dir} (Charades_v1_480.zip을 풀었는지 확인)")

    print("클립 고르는 중")
    clips = pick_clips(csv_path, video_dir, args.per_class, args.seed, args.min_len, args.max_len)
    if not clips:
        sys.exit("고른 클립이 없어요. 영상 폴더 경로를 확인해 주세요.")
    if args.dry_run:
        for c in clips:
            print(f"  {c['video']} {c['code']} {c['start']:.1f}~{c['end']:.1f}초")
        print(f"\n클립 {len(clips)}개 · 예상 시간 약 {len(clips) * args.max_frames * 5 / 60:.0f}분 (프레임당 5초 기준)")
        return

    from ingest.vlm import VLMResponseError, describe_frame
    use_prompt(args.prompt)

    rows = []
    for k, c in enumerate(clips, 1):
        actions, descs = [], []
        for t, frame in frames_in(video_dir / f"{c['video']}.mp4", c["start"], c["end"], args.max_frames):
            try:
                result, _ = describe_frame(frame)
                actions.append(result.action if result.person_present else ABSENT)
                descs.append(result.description)
            except VLMResponseError:
                actions.append("형식 오류")
        seen = [a for a in actions if a not in (ABSENT, "형식 오류")]
        major = Counter(seen).most_common(1)[0][0] if seen else ABSENT
        any_med = "약 복용" in seen
        expected = TARGETS[c["code"]][1]
        rows.append({**c, "expected": expected, "frame_actions": " / ".join(actions),
                     "pred_majority": major, "correct_majority": int(major == expected),
                     "has_medicine_frame": int(any_med),
                     "descriptions": " / ".join(dict.fromkeys(descs))})
        print(f"  [{k}/{len(clips)}] {c['video']} {c['code']} 정답 {expected:<5} → 다수결 {major:<5} "
              f"{'O' if major == expected else 'X'}  ({' / '.join(actions)})")
        if descs:
            print(f"      설명 예: {descs[len(descs) // 2]}")

    print("\n[행동별 결과]")
    print(f"  {'Charades 행동':<38} 클립  다수결 정답률   약 복용 프레임이 있는 클립")
    for code, (name, expected) in TARGETS.items():
        rs = [r for r in rows if r["code"] == code]
        if not rs:
            continue
        acc = sum(r["correct_majority"] for r in rs) / len(rs)
        med = sum(r["has_medicine_frame"] for r in rs)
        print(f"  {name:<38} {len(rs):>3}   {acc * 100:5.1f}%          {med}/{len(rs)}")
    print("\n[혼동표] 실제 행동 → 다수결로 고른 행동")
    labels = ["약 복용", "물 마시기", "식사", "기타 활동", "휴식", "출입", "택배 수령", ABSENT]
    print("  " + " " * 12 + "".join(f"{l:>8}" for l in labels))
    for code, (name, _) in TARGETS.items():
        cnt = Counter(r["pred_majority"] for r in rows if r["code"] == code)
        if cnt:
            print(f"  {name.split(' (')[0]:<12}" + "".join(f"{cnt.get(l, 0):>8}" for l in labels))
    drink = [r for r in rows if r["code"] == "c106"]
    med = [r for r in rows if r["code"] == "c129"]
    if drink:
        print(f"\n물 마시기 클립을 약 복용으로 잡은 비율 (파이프라인 방식): "
              f"{sum(r['has_medicine_frame'] for r in drink)}/{len(drink)}")
    if med:
        print(f"약 먹기 클립에서 약 복용 이벤트가 생긴 비율 (파이프라인 방식): "
              f"{sum(r['has_medicine_frame'] for r in med)}/{len(med)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n클립별 결과 저장: {out}")


if __name__ == "__main__":
    main()
