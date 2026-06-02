import argparse
import contextlib
import io
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("DEEPFACE_HOME", str(PROJECT_DIR))

DEFAULT_WORKBOOK = Path.home() / "Desktop" / "sample_1000_accounts.xlsx"
DEFAULT_RECORDINGS_DIR = Path(
    "/Users/crystal/Douyin_project/DouyinLiveRecorder/downloads/抖音直播"
)
VIDEO_EXTENSIONS = {".ts", ".mp4", ".mkv", ".mov"}
MAX_ANALYZE_SECONDS = 75
TARGET_FRAME_COUNT = 24
MIN_AGE_RESULTS = 6
MIN_GENDER_RESULTS = 6
GENDER_DOMINANCE_RATIO = 0.65
GENDER_MIN_MARGIN = 0.18
MULTI_HOST_SECOND_FACE_RATIO = 0.60
MULTI_HOST_FRAME_RATIO = 0.30
MIN_MULTI_HOST_FRAMES = 4
MIN_FACE_SIZE_RATIO = 0.08
MIN_FACE_QUALITY = 0.42
FACE_SIGNATURE_SIZE = 32
FACE_CLUSTER_SIMILARITY = 0.82
SECOND_HOST_CLUSTER_RATIO = 0.65
MIN_HOST_CLUSTER_FRAMES = 5
HOST_SWITCH_MIN_SEPARATION_RATIO = 0.45
OUTLIER_AGE_DEVIATION = 10.0
SAVE_CROPPED_FACES = False

try:
    import cv2
except ModuleNotFoundError:
    print("缺少依赖: cv2")
    print(f"请使用项目虚拟环境运行: {PROJECT_DIR}/.venv/bin/python {__file__}")
    sys.exit(1)


try:
    from deepface import DeepFace
except ModuleNotFoundError:
    print("缺少依赖: deepface")
    print(f"请使用项目虚拟环境运行: {PROJECT_DIR}/.venv/bin/python {__file__}")
    sys.exit(1)

try:
    from mtcnn.mtcnn import MTCNN
except ModuleNotFoundError:
    MTCNN = None

MTCNN_DETECTOR = MTCNN() if MTCNN else None

try:
    from openpyxl import load_workbook
except ModuleNotFoundError:
    print("缺少依赖: openpyxl")
    print(f"请使用项目虚拟环境运行: {PROJECT_DIR}/.venv/bin/python {__file__}")
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量为已录制直播账号回填 visual_age / gender / process_status"
    )
    parser.add_argument("--sheet", default=str(DEFAULT_WORKBOOK))
    parser.add_argument("--recordings-dir", default=str(DEFAULT_RECORDINGS_DIR))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-status", default="")
    parser.add_argument("--save-faces", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize_name(text: str) -> str:
    return "".join(re.findall(r"[0-9A-Za-z\u4e00-\u9fff]+", str(text))).lower()


def median_value(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def weighted_median(items: list[tuple[float, float]]) -> float | None:
    items = [(float(value), max(0.0, float(weight))) for value, weight in items if value is not None]
    items = [(value, weight) for value, weight in items if weight > 0]
    if not items:
        return None

    items.sort(key=lambda item: item[0])
    total_weight = sum(weight for _, weight in items)
    midpoint = total_weight / 2
    running = 0.0

    for value, weight in items:
        running += weight
        if running >= midpoint:
            return value

    return items[-1][0]


def normalize_gender(gender: str | None) -> str | None:
    if not gender:
        return None

    value = str(gender).strip().lower()
    if value.startswith("man") or value.startswith("male") or value == "m":
        return "Man"
    if value.startswith("woman") or value.startswith("female") or value == "f":
        return "Woman"
    return None


def weighted_gender_vote(items: list[tuple[str | None, float, float]]) -> tuple[str | None, float, int]:
    scores: dict[str, float] = {}
    count = 0

    for gender, quality, confidence in items:
        normalized = normalize_gender(gender)
        if normalized is None:
            continue

        quality = clamp(float(quality))
        confidence = clamp(float(confidence) / 100.0 if confidence > 1 else float(confidence))
        weight = max(0.01, quality * confidence)
        scores[normalized] = scores.get(normalized, 0.0) + weight
        count += 1

    if not scores:
        return None, 0.0, 0

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_gender, top_score = ordered[0]
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0
    total_score = sum(scores.values())
    dominance = top_score / total_score if total_score > 0 else 0.0
    margin = (top_score - second_score) / total_score if total_score > 0 else 0.0

    if count < MIN_GENDER_RESULTS:
        return None, dominance, count
    if dominance < GENDER_DOMINANCE_RATIO:
        return None, dominance, count
    if margin < GENDER_MIN_MARGIN:
        return None, dominance, count

    return top_gender, dominance, count


def face_quality_score(img, x: int, y: int, w: int, h: int, confidence: float) -> float:
    img_h, img_w = img.shape[:2]
    area_ratio = (w * h) / max(1, img_w * img_h)
    size_score = clamp(area_ratio / 0.25)

    face_cx = x + w / 2
    face_cy = y + h / 2
    frame_cx = img_w / 2
    frame_cy = img_h / 2
    distance = math.sqrt((face_cx - frame_cx) ** 2 + (face_cy - frame_cy) ** 2)
    max_distance = math.sqrt(frame_cx ** 2 + frame_cy ** 2)
    center_score = 1.0 - clamp(distance / max_distance)

    crop = img[max(0, y):min(img_h, y + h), max(0, x):min(img_w, x + w)]
    if crop.size == 0:
        return 0.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = clamp(cv2.Laplacian(gray, cv2.CV_64F).var() / 250.0)
    brightness = clamp(1.0 - abs(float(gray.mean()) - 128.0) / 128.0)
    confidence_score = clamp(confidence / 100.0 if confidence > 1 else confidence)

    return (
        0.34 * size_score
        + 0.26 * center_score
        + 0.18 * blur
        + 0.12 * brightness
        + 0.10 * confidence_score
    )


def run_command(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=False,
        capture_output=capture,
        text=True,
    )


def get_video_duration(video_path: Path) -> float:
    probe = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture=True,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        raise RuntimeError(probe.stderr.strip() or f"ffprobe 失败: {video_path}")
    return float(probe.stdout.strip())


def extract_frames(video_path: Path, output_dir: Path, max_seconds: float) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    start_at = 1 if max_seconds > 1.5 else 0
    window = max_seconds - start_at
    if window <= 0:
        return []

    fps_value = min(1.0, TARGET_FRAME_COUNT / window) if window > 0 else 1.0

    pattern = output_dir / "frame_%03d.jpg"
    run_command(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "quiet",
            "-hide_banner",
            "-ss",
            str(start_at),
            "-t",
            f"{window:.2f}",
            "-i",
            str(video_path),
            "-an",
            "-sn",
            "-vf",
            f"fps={fps_value:.5f}",
            "-q:v",
            "2",
            "-vsync",
            "vfr",
            str(pattern),
            "-y",
        ]
    )

    return sorted(p for p in output_dir.glob("frame_*.jpg") if p.stat().st_size > 0)


def rank_face_candidates(faces: list[dict], img) -> list[tuple[float, float, float, int, int, int, int]]:
    min_face = max(70, int(min(img.shape[0], img.shape[1]) * MIN_FACE_SIZE_RATIO))
    candidates = []

    for face in faces:
        area = face.get("facial_area") or {}
        x = int(area.get("x", 0))
        y = int(area.get("y", 0))
        w = int(area.get("w", 0))
        h = int(area.get("h", 0))
        confidence = float(face.get("confidence") or 0)

        if w < min_face or h < min_face:
            continue

        quality = face_quality_score(img, x, y, w, h, confidence)
        if quality < MIN_FACE_QUALITY:
            continue

        candidates.append((quality, w * h, confidence, x, y, w, h))

    return sorted(candidates, reverse=True)


# --- MTCNN fallback face detection ---
def mtcnn_faces_from_image(img) -> list[dict]:
    if MTCNN_DETECTOR is None:
        return []

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        raw_faces = MTCNN_DETECTOR.detect_faces(rgb)
    except Exception:
        return []

    faces = []
    img_h, img_w = img.shape[:2]

    for item in raw_faces:
        x, y, w, h = item.get("box", [0, 0, 0, 0])
        x = max(0, int(x))
        y = max(0, int(y))
        w = int(w)
        h = int(h)

        if w <= 0 or h <= 0:
            continue

        if x + w > img_w:
            w = img_w - x
        if y + h > img_h:
            h = img_h - y

        if w <= 0 or h <= 0:
            continue

        faces.append({
            "facial_area": {"x": x, "y": y, "w": w, "h": h},
            "confidence": float(item.get("confidence", 0.0)),
            "detector": "mtcnn",
        })

    return faces


def build_face_signature(face_crop) -> np.ndarray | None:
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, (FACE_SIGNATURE_SIZE, FACE_SIGNATURE_SIZE), interpolation=cv2.INTER_AREA)
    vector = thumb.astype("float32").reshape(-1)
    vector -= vector.mean()
    norm = np.linalg.norm(vector)
    if norm < 1e-6:
        return None
    return vector / norm


def extract_signature_crop(img, x: int, y: int, w: int, h: int):
    pad_x = int(w * 0.08)
    pad_y = int(h * 0.08)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img.shape[1], x + w + pad_x)
    y2 = min(img.shape[0], y + h + pad_y)
    return img[y1:y2, x1:x2]


def detect_and_crop_face(frame_path: Path, save_dir: Path | None = None) -> tuple[Path | None, str, np.ndarray | None, float]:
    img = cv2.imread(str(frame_path))
    if img is None:
        return None, "read_failed", None, 0.0

    try:
        faces = DeepFace.extract_faces(
            img_path=str(frame_path),
            detector_backend="opencv",
            enforce_detection=False,
            align=True,
        )
    except Exception:
        faces = []

    candidates = rank_face_candidates(faces, img)

    if not candidates:
        mtcnn_faces = mtcnn_faces_from_image(img)
        candidates = rank_face_candidates(mtcnn_faces, img)

    if not candidates:
        return None, "no_face", None, 0.0

    face_status = "ok"
    if len(candidates) > 1 and candidates[1][1] >= candidates[0][1] * MULTI_HOST_SECOND_FACE_RATIO:
        face_status = "ambiguous_multi_host"

    quality, _, _, x, y, w, h = candidates[0]
    pad_x = int(w * 0.20)
    pad_top = int(h * 0.35)
    pad_bottom = int(h * 0.20)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_top)
    x2 = min(img.shape[1], x + w + pad_x)
    y2 = min(img.shape[0], y + h + pad_bottom)

    face_crop = img[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None, "crop_failed", None, 0.0

    signature_crop = extract_signature_crop(img, x, y, w, h)
    signature = build_face_signature(signature_crop) if signature_crop.size else None

    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / frame_path.name.replace(".jpg", "_face.jpg")
    else:
        out_path = frame_path.with_name(frame_path.stem + "_face.jpg")

    cv2.imwrite(str(out_path), face_crop)
    return out_path, face_status, signature, quality


def analyze_face(face_path: Path) -> tuple[float | None, str | None, float]:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = DeepFace.analyze(
                img_path=str(face_path),
                actions=["age", "gender"],
                detector_backend="skip",
                enforce_detection=False,
            )
    except Exception:
        return None, None, 0.0

    if isinstance(result, list):
        result = result[0]

    age = result.get("age")
    gender = result.get("dominant_gender")
    gender_confidence = 0.0
    gender_scores = result.get("gender") or {}

    normalized = normalize_gender(gender)
    if normalized and isinstance(gender_scores, dict):
        for key, value in gender_scores.items():
            if normalize_gender(key) == normalized:
                gender_confidence = float(value)
                break

    return age, normalized, gender_confidence


def add_to_face_clusters(clusters: list[dict], signature: np.ndarray | None, observation: dict) -> None:
    if signature is None:
        clusters.append({"signature": None, "items": [observation]})
        return

    best_cluster = None
    best_similarity = -1.0
    for cluster in clusters:
        cluster_signature = cluster.get("signature")
        if cluster_signature is None:
            continue
        similarity = float(np.dot(signature, cluster_signature))
        if similarity > best_similarity:
            best_similarity = similarity
            best_cluster = cluster

    if best_cluster is not None and best_similarity >= FACE_CLUSTER_SIMILARITY:
        best_cluster["items"].append(observation)
        stacked = np.vstack([item["signature"] for item in best_cluster["items"] if item["signature"] is not None])
        mean_signature = stacked.mean(axis=0)
        norm = np.linalg.norm(mean_signature)
        best_cluster["signature"] = mean_signature / norm if norm >= 1e-6 else None
        return

    clusters.append({"signature": signature, "items": [observation]})


def classify_host_pattern(clusters: list[dict], total_frames: int, ambiguous_multi_host_frames: int) -> tuple[str | None, dict | None]:
    if not clusters:
        return None, None

    dominant_cluster = max(clusters, key=lambda cluster: len(cluster["items"]))
    dominant_count = len(dominant_cluster["items"])
    significant_clusters = [
        cluster
        for cluster in clusters
        if len(cluster["items"]) >= MIN_HOST_CLUSTER_FRAMES
        and len(cluster["items"]) >= dominant_count * SECOND_HOST_CLUSTER_RATIO
    ]

    if len(significant_clusters) < 2:
        multi_host_threshold = max(MIN_MULTI_HOST_FRAMES, math.ceil(total_frames * MULTI_HOST_FRAME_RATIO))
        if ambiguous_multi_host_frames >= multi_host_threshold:
            return "multi_host_review", dominant_cluster
        return None, dominant_cluster

    significant_clusters.sort(key=lambda cluster: len(cluster["items"]), reverse=True)
    dominant_cluster = significant_clusters[0]
    second_cluster = significant_clusters[1]

    dominant_frames = [item["frame_idx"] for item in dominant_cluster["items"]]
    second_frames = [item["frame_idx"] for item in second_cluster["items"]]
    dominant_start, dominant_end = min(dominant_frames), max(dominant_frames)
    second_start, second_end = min(second_frames), max(second_frames)
    overlap = max(0, min(dominant_end, second_end) - max(dominant_start, second_start) + 1)
    centroid_gap = abs(np.mean(dominant_frames) - np.mean(second_frames))
    centroid_threshold = total_frames * HOST_SWITCH_MIN_SEPARATION_RATIO

    if overlap <= 1 and centroid_gap >= centroid_threshold:
        return "host_switch_review", dominant_cluster

    multi_host_threshold = max(MIN_MULTI_HOST_FRAMES, math.ceil(total_frames * MULTI_HOST_FRAME_RATIO))
    if ambiguous_multi_host_frames >= multi_host_threshold:
        return "multi_host_review", dominant_cluster

    return None, dominant_cluster


def summarize_video(video_path: Path, face_output_dir: Path | None = None) -> dict:
    try:
        duration = get_video_duration(video_path)
    except Exception:
        return {"status": "frame_failed"}

    analyze_seconds = min(duration, MAX_ANALYZE_SECONDS)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        frames = extract_frames(video_path, tmpdir_path / "frames", analyze_seconds)
        if not frames:
            return {"status": "frame_failed"}

        valid_faces = 0
        ambiguous_multi_host_frames = 0
        face_clusters: list[dict] = []

        for frame_idx, frame_path in enumerate(frames):
            face_path, face_status, signature, quality = detect_and_crop_face(frame_path, face_output_dir)
            if face_status == "ambiguous_multi_host":
                ambiguous_multi_host_frames += 1
            if not face_path:
                continue

            valid_faces += 1
            age, gender, gender_confidence = analyze_face(face_path)
            observation = {
                "frame_idx": frame_idx,
                "age": float(age) if age is not None else None,
                "gender": gender,
                "gender_confidence": gender_confidence,
                "signature": signature,
                "quality": quality,
            }
            add_to_face_clusters(face_clusters, signature, observation)

    host_status, dominant_cluster = classify_host_pattern(
        face_clusters, len(frames), ambiguous_multi_host_frames
    )
    host_items = dominant_cluster["items"] if dominant_cluster else []
    age_items = [
        (item["age"], item.get("quality", 1.0))
        for item in host_items
        if item.get("age") is not None
    ]
    gender_items = [
        (item.get("gender"), item.get("quality", 1.0), item.get("gender_confidence", 0.0))
        for item in host_items
        if item.get("gender") is not None
    ]
    age_results = len(age_items)
    gender_results = len(gender_items)
    if host_status == "multi_host_review":
        return {
            "status": "multi_host_review",
            "frames": len(frames),
            "valid_faces": valid_faces,
            "age_results": age_results,
            "gender_results": gender_results,
            "multi_host_frames": ambiguous_multi_host_frames,
        }
    if host_status == "host_switch_review":
        return {
            "status": "host_switch_review",
            "frames": len(frames),
            "valid_faces": valid_faces,
            "age_results": age_results,
            "gender_results": gender_results,
            "multi_host_frames": ambiguous_multi_host_frames,
        }

    if age_results < MIN_AGE_RESULTS:
        return {
            "status": "no_face",
            "frames": len(frames),
            "valid_faces": valid_faces,
            "age_results": age_results,
        }

    first_age = weighted_median(age_items)
    filtered_age_items = [
        (age, weight)
        for age, weight in age_items
        if first_age is not None and abs(age - first_age) <= OUTLIER_AGE_DEVIATION
    ]
    age_value = weighted_median(filtered_age_items) if filtered_age_items else first_age
    if age_value is None:
        return {
            "status": "no_face",
            "frames": len(frames),
            "valid_faces": valid_faces,
            "age_results": age_results,
        }

    age_value = round(age_value, 1)
    top_gender, dominance_ratio, total_gender_votes = weighted_gender_vote(gender_items)

    if top_gender is None:
        return {
            "status": "gender_review",
            "frames": len(frames),
            "valid_faces": valid_faces,
            "age_results": age_results,
            "gender_results": total_gender_votes,
            "gender_dominance": round(dominance_ratio, 3),
            "age": age_value,
        }

    return {
        "status": "processed",
        "frames": len(frames),
        "valid_faces": valid_faces,
        "age_results": age_results,
        "gender_results": total_gender_votes,
        "gender_dominance": round(dominance_ratio, 3),
        "age": age_value,
        "gender": top_gender,
    }


def build_video_index(recordings_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for account_dir in recordings_dir.iterdir():
        if not account_dir.is_dir():
            continue

        videos = [
            p
            for p in account_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and p.stat().st_size > 0
        ]
        if not videos:
            continue

        key = normalize_name(account_dir.name)
        latest = max(videos, key=lambda p: (p.stat().st_mtime, p.name))
        current = index.get(key)
        if current is None or latest.stat().st_mtime > current.stat().st_mtime:
            index[key] = latest

    return index


def get_headers(ws) -> dict[str, int]:
    headers = {}
    for idx in range(1, ws.max_column + 1):
        value = ws.cell(1, idx).value
        if value:
            headers[str(value).strip()] = idx
    return headers


def ensure_process_status_column(ws) -> dict[str, int]:
    headers = get_headers(ws)
    if "visual_gender" not in headers and "gender" in headers:
        ws.cell(1, headers["gender"]).value = "visual_gender"
        headers = get_headers(ws)
    if "process_status" not in headers:
        ws.cell(1, ws.max_column + 1).value = "process_status"
        headers = get_headers(ws)
    return headers


def backup_workbook(workbook_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = workbook_path.with_name(f"{workbook_path.stem}_backup_{timestamp}{workbook_path.suffix}")
    shutil.copy2(workbook_path, backup_path)
    return backup_path


def should_process(age, gender, status: str, retry_statuses: set[str]) -> bool:
    status = status.strip()
    if status in retry_statuses:
        return True
    if status:
        return False
    return not (age is not None or gender)


def safe_output_dir(base_dir: Path, account_name: str, douyin_id: str) -> Path:
    slug = normalize_name(account_name) or normalize_name(douyin_id) or "unknown"
    return base_dir / slug


def write_result(ws, row_idx: int, headers: dict[str, int], result: dict) -> None:
    age_col = headers["visual_age"]
    gender_col = headers["visual_gender"]
    status_col = headers["process_status"]

    ws.cell(row_idx, age_col).value = None
    ws.cell(row_idx, gender_col).value = None
    ws.cell(row_idx, status_col).value = result["status"]

    if result["status"] in {"processed", "gender_review"}:
        ws.cell(row_idx, age_col).value = result["age"]
    if result["status"] == "processed":
        ws.cell(row_idx, gender_col).value = result["gender"]


def main() -> None:
    args = parse_args()
    workbook_path = Path(args.sheet).expanduser()
    recordings_dir = Path(args.recordings_dir).expanduser()
    retry_statuses = {s.strip() for s in args.retry_status.split(",") if s.strip()}
    save_faces = SAVE_CROPPED_FACES or args.save_faces

    if not workbook_path.exists():
        print(f"表格不存在: {workbook_path}")
        return
    if not recordings_dir.exists():
        print(f"录播目录不存在: {recordings_dir}")
        return

    video_index = build_video_index(recordings_dir)
    if not video_index:
        print("录播目录里没有找到可处理的视频")
        return

    workbook = load_workbook(workbook_path)
    ws = workbook[workbook.sheetnames[0]]
    headers = ensure_process_status_column(ws)
    required = {"influencer_name", "douyin_id", "visual_age", "visual_gender", "process_status"}
    missing = required - set(headers)
    if missing:
        print(f"表格缺少列: {', '.join(sorted(missing))}")
        return

    pending_rows = []
    for row_idx in range(2, ws.max_row + 1):
        name = ws.cell(row_idx, headers["influencer_name"]).value
        douyin_id = ws.cell(row_idx, headers["douyin_id"]).value
        age = ws.cell(row_idx, headers["visual_age"]).value
        gender = ws.cell(row_idx, headers["visual_gender"]).value
        status = str(ws.cell(row_idx, headers["process_status"]).value or "").strip()
        if not should_process(age, gender, status, retry_statuses):
            continue

        video_path = video_index.get(normalize_name(name))
        if not video_path:
            continue

        pending_rows.append((row_idx, str(name or ""), str(douyin_id or ""), video_path))

    if args.limit:
        pending_rows = pending_rows[: args.limit]

    if not pending_rows:
        print("没有找到可处理的已录播账号")
        return

    print(f"找到 {len(pending_rows)} 个已录播账号")
    if MTCNN_DETECTOR is None:
        print("MTCNN 未安装，当前只使用 DeepFace/OpenCV 检测人脸")
    else:
        print("MTCNN 已启用：DeepFace/OpenCV 检测不到时会自动 fallback 到 MTCNN")
    if args.dry_run:
        for row_idx, name, douyin_id, video_path in pending_rows[:10]:
            print(f"- row={row_idx} {name} | {douyin_id} | {video_path.name}")
        if len(pending_rows) > 10:
            print(f"... 其余 {len(pending_rows) - 10} 个已省略")
        return

    backup_path = backup_workbook(workbook_path)
    print(f"已备份表格: {backup_path.name}")

    summary = Counter()
    faces_root = PROJECT_DIR / "face_check_output"

    for idx, (row_idx, name, douyin_id, video_path) in enumerate(pending_rows, start=1):
        face_dir = safe_output_dir(faces_root, name, douyin_id) if save_faces else None
        result = summarize_video(video_path, face_dir)
        write_result(ws, row_idx, headers, result)
        summary[result["status"]] += 1

        try:
            workbook.save(workbook_path)
        except PermissionError:
            print("无法保存表格，请先关闭 Excel 后再运行")
            return

        if result["status"] == "processed":
            print(
                f"[{idx}/{len(pending_rows)}] {name}: age={result['age']}, "
                f"gender={result['gender']}"
            )
        elif result["status"] == "gender_review":
            print(f"[{idx}/{len(pending_rows)}] {name}: age={result['age']}, gender=review")
        else:
            print(f"[{idx}/{len(pending_rows)}] {name}: {result['status']}")

    print(
        "完成:",
        f"processed={summary['processed']}",
        f"gender_review={summary['gender_review']}",
        f"multi_host_review={summary['multi_host_review']}",
        f"host_switch_review={summary['host_switch_review']}",
        f"no_face={summary['no_face']}",
        f"frame_failed={summary['frame_failed']}",
    )


if __name__ == "__main__":
    main()
