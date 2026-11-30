"""공개 데이터셋(ETRI-Activity3D 샘플)으로 행동 인식 검증.
저희가 찍지 않은 영상(다른 사람, 다른 집, 고령자 포함)에서도 약 먹기와 물 마시기를 구분하는지 본다.

준비: SampleVideos.zip을 data/external/etri/ 에 압축 풀기 (하위 폴더가 있어도 됨)

실행 (저장소 맨 위 폴더, Ollama 켜 둔 상태)
  python eval/eval_external_etri.py --dry-run      # 영상 목록과 행동 번호만 확인 (VLM 안 부름)
  python eval/eval_external_etri.py                # 행동 1~4번 영상만 채점
  python eval/eval_external_etri.py --all          # 샘플의 다른 행동·번호 없는 영상도 결과만 같이 보기 (채점은 1~4번만)
- DS(깊이) 영상은 자동으로 빼고 RGB 영상만 쓴다.

- 파일 이름의 A001, A003 같은 부분(또는 폴더 이름)에서 행동 번호를 읽는다.
- 프롬프트와 모델은 우리 파이프라인과 같은 ingest.vlm.describe_frame 을 그대로 쓴다.
- 영상 하나 = 행동 하나. 프레임을 고르게 최대 6장 뽑아 판정한다.
  다수결: 프레임에서 가장 많이 나온 행동 (사람 없음 제외)
  파이프라인 방식: '약 복용' 프레임이 하나라도 있으면 약 복용 이벤트가 생김 (우리 병합 규칙과 같음)
- 프레임 이미지는 저장하지 않는다. 결과 csv에는 파일 이름과 행동만 남는다.
"""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ETRI 행동 번호 -> (설명, 우리 행동 목록에서 맞는 답, 기타 활동일 때 설명에 나와야 하는 말)
# '기타 활동'은 여러 행동이 다 들어가는 칸이라, 설명에 무엇을 했는지가 나와야 맞음으로 센다 (eval_e2e.py와 같은 생각)
TARGETS = {
    1: ("포크로 먹기", "식사", []),
    2: ("컵에 물 따르기", "기타 활동", ["따르", "붓"]),
    3: ("약 먹기", "약 복용", []),
    4: ("물 마시기", "물 마시기", []),
    10: ("양치하기", "기타 활동", ["양치", "칫솔", "이를 닦", "이 닦"]),
    24: ("걸레로 바닥 닦기", "기타 활동", ["걸레", "닦", "청소"]),
    29: ("빨래 널기", "기타 활동", ["빨래", "널", "건조대"]),
}
ABSENT = "사람 없음"
EXTS = {".mp4", ".avi", ".mov", ".mkv"}
ACTION_RE = re.compile(r"(?<![A-Za-z0-9])A(\d{3})(?!\d)")


LEADING_RE = re.compile(r"^(\d{1,2})(?:_|$)")  # 샘플 파일 이름: 10_RGB.mp4 -> 10번 행동


def action_id(path, root):
    rel = path.relative_to(root)
    for text in (rel.stem, *[p.name for p in rel.parents if p.name]):
        m = ACTION_RE.search(text) or LEADING_RE.match(text)
        if m:
            return int(m.group(1))
    return None


def sample_frames(path, max_frames):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return []
    n = min(max_frames, total)
    idxs = [int(total * (i + 0.5) / n) for i in range(n)]
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok:
            out.append(frame)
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
    ap.add_argument("--dir", default=str(ROOT / "data" / "external" / "etri"))
    ap.add_argument("--max-frames", type=int, default=6)
    ap.add_argument("--all", action="store_true", help="1~4번 말고 다른 행동 영상도 돌려서 결과만 보기")
    ap.add_argument("--prompt", default="current", choices=["current", "try1"],
                    help="try1: 중간발표 때 프롬프트로 비교 (ingest/vlm.py는 안 바꿈)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "external_etri.csv"))
    args = ap.parse_args()

    folder = Path(args.dir)
    every = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS) if folder.is_dir() else []
    if not every:
        sys.exit(f"영상이 없어요: {folder} (SampleVideos.zip을 여기에 풀었는지 확인)")
    # 깊이 영상(DS, depth)은 사람 눈으로 보는 영상이 아니라서 빼고 RGB만 쓴다
    def is_depth(p):
        parts = [x.lower() for x in p.relative_to(folder).parts]
        return any(x in ("ds", "depth") or x.startswith(("ds_", "depth")) or "_ds" in x or "depth" in x for x in parts)
    videos = [p for p in every if not is_depth(p)]
    print(f"영상 파일 {len(every)}개 중 깊이 영상 {len(every) - len(videos)}개 제외 -> RGB {len(videos)}개")
    for p in every:
        print(f"  {'[제외] ' if p not in videos else ''}{p.relative_to(folder)}")

    found = Counter(action_id(v, folder) for v in videos)
    print(f"영상 {len(videos)}개 · 행동 번호별 개수: "
          + ", ".join(f"{'번호 못 읽음' if k is None else f'{k}번'} {n}개" for k, n in sorted(found.items(), key=lambda x: (x[0] is None, x[0] or 0))))
    picked = [v for v in videos if action_id(v, folder) in TARGETS or args.all]
    targets_found = [k for k in TARGETS if found.get(k)]
    print(f"채점할 행동 중 샘플에 있는 것: {', '.join(f'{k}번 {TARGETS[k][0]}' for k in targets_found) or '없음'}")
    if args.dry_run:
        for v in picked[:60]:
            aid = action_id(v, folder)
            print(f"  {v.relative_to(folder)}  →  {f'{aid}번 ' + TARGETS[aid][0] if aid in TARGETS else (f'{aid}번 (채점 대상 아님)' if aid else '행동 번호 못 읽음')}")
        print(f"\n돌릴 영상 {len(picked)}개 · 예상 시간 약 {len(picked) * args.max_frames * 5 / 60:.0f}분")
        if not targets_found:
            print("※ 1~4번 영상이 없으면 --all 로 다른 행동 결과만 볼 수 있어요.")
        return
    if not picked:
        sys.exit("1~4번 행동 영상이 없어요. --dry-run 으로 목록을 확인하거나 --all 로 돌려 보세요.")

    from ingest.vlm import VLMResponseError, describe_frame
    use_prompt(args.prompt)

    rows = []
    for k, v in enumerate(picked, 1):
        aid = action_id(v, folder)
        actions, descs = [], []
        for frame in sample_frames(v, args.max_frames):
            try:
                result, _ = describe_frame(frame)
                actions.append(result.action if result.person_present else ABSENT)
                descs.append(result.description)
            except VLMResponseError:
                actions.append("형식 오류")
        seen = [a for a in actions if a not in (ABSENT, "형식 오류")]
        major = Counter(seen).most_common(1)[0][0] if seen else ABSENT
        expected = TARGETS[aid][1] if aid in TARGETS else ""
        words = TARGETS[aid][2] if aid in TARGETS else []
        hit = [w for w in words if w in " ".join(descs)]
        said = bool(hit) if words else True
        rows.append({"file": str(v.relative_to(folder)), "action_id": str(aid) if aid else "?",
                     "action_name": TARGETS[aid][0] if aid in TARGETS else "",
                     "expected": expected, "frame_actions": " / ".join(actions),
                     "pred_majority": major, "correct_majority": "" if not expected else int(major == expected and said),
                     "action_only_ok": "" if not expected else int(major == expected),
                     "description_mentions": int(said), "matched_words": " ".join(hit) if words else "",
                     "all_descriptions": " / ".join(descs),
                     "has_medicine_frame": int("약 복용" in seen),
                     "sample_description": descs[len(descs) // 2] if descs else ""})
        mark = "" if not expected else ("O" if major == expected and said else "X")
        print(f"  [{k}/{len(picked)}] {v.relative_to(folder)} {aid or '?'}번 {TARGETS.get(aid, ('?',))[0]} · 정답 {expected or '-'} → {major} {mark}")
        print(f"      프레임: {' / '.join(actions)}")
        for d in dict.fromkeys(descs):
            print(f"      설명: {d}")
        if words:
            print(f"      설명에서 찾은 말: {', '.join(hit) or '없음'}  (찾는 말: {', '.join(words)})")

    print("\n[행동별 결과]  (정답률: 다수결 행동이 맞고, 기타 활동이면 설명에 한 일이 나옴 / 약 복용 프레임이 있는 영상)")
    for aid, (name, expected, _) in TARGETS.items():
        rs = [r for r in rows if r["action_id"] == str(aid)]
        if rs:
            acc = sum(r["correct_majority"] for r in rs) / len(rs)
            med = sum(r["has_medicine_frame"] for r in rs)
            print(f"  {aid:>2}번 {name:<10} 정답 {expected:<5} 영상 {len(rs):>2}개 · 정답률 {acc * 100:5.1f}% · 약 복용 프레임 {med}/{len(rs)}")
    labels = ["약 복용", "물 마시기", "식사", "기타 활동", "휴식", ABSENT]
    print("\n[혼동표] 실제 행동 → 다수결로 고른 행동")
    print("  " + " " * 16 + "".join(f"{l:>8}" for l in labels))
    for aid, (name, _, _) in TARGETS.items():
        cnt = Counter(r["pred_majority"] for r in rows if r["action_id"] == str(aid))
        if cnt:
            print(f"  {f'{aid}번 {name}':<16}" + "".join(f"{cnt.get(l, 0):>8}" for l in labels))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n영상별 결과 저장: {out}")


if __name__ == "__main__":
    main()
