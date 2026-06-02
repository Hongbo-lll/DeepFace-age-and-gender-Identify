import cv2
import csv
import math
import shutil
from pathlib import Path

base_dir = Path("/Users/crystal/Douyin_project/DouyinLiveRecorder/downloads/抖音直播")

output_dir = Path("/Users/crystal/Douyin_project/DouyinLiveRecorder/analysis/age_gender_input")

review_dir = Path("/Users/crystal/Douyin_project/DouyinLiveRecorder/analysis/human_review")

low_quality_dir = Path("/Users/crystal/Douyin_project/DouyinLiveRecorder/analysis/low_quality")

manifest_path = Path("/Users/crystal/Douyin_project/DouyinLiveRecorder/analysis/filter_manifest.csv")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

output_dir.mkdir(parents=True, exist_ok=True)
review_dir.mkdir(parents=True, exist_ok=True)
low_quality_dir.mkdir(parents=True, exist_ok=True)
manifest_path.parent.mkdir(parents=True, exist_ok=True)

MIN_FACE_SIZE_RATIO = 0.08

MIN_QUALITY_SCORE = 0.45

MAIN_FACE_MARGIN = 0.18


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def blur_score(gray_crop):
    variance = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
    return clamp(variance / 250.0) if gray_crop.size != 0 else 0.0


def brightness_score(gray_crop):
    if gray_crop.size == 0:
        return 0.0

    mean_brightness = float(gray_crop.mean())
    return clamp(1.0 - abs(mean_brightness - 128.0) / 128.0)


def face_quality_score(img, gray, face):
    x, y, w, h = face
    img_h, img_w = gray.shape[:2]

    face_area = w * h
    image_area = img_w * img_h
    area_ratio = face_area / image_area

    size_score = clamp(area_ratio / 0.25)

    face_cx = x + w / 2
    face_cy = y + h / 2
    img_cx = img_w / 2
    img_cy = img_h / 2
    distance = math.sqrt((face_cx - img_cx) ** 2 + (face_cy - img_cy) ** 2)
    max_distance = math.sqrt(img_cx ** 2 + img_cy ** 2)
    center_score = 1.0 - clamp(distance / max_distance)

    gray_crop = gray[y:y + h, x:x + w]
    sharpness = blur_score(gray_crop)
    exposure = brightness_score(gray_crop)

    quality = (
        0.38 * size_score
        + 0.28 * center_score
        + 0.20 * sharpness
        + 0.14 * exposure
    )

    return {
        "face": face,
        "quality": round(quality, 4),
        "area_ratio": round(area_ratio, 4),
        "size_score": round(size_score, 4),
        "center_score": round(center_score, 4),
        "blur_score": round(sharpness, 4),
        "brightness_score": round(exposure, 4),
    }


def rank_faces(img, gray, faces):
    candidates = []

    for face in faces:
        x, y, w, h = face
        img_h, img_w = gray.shape[:2]
        area_ratio = (w * h) / (img_w * img_h)

        if area_ratio < MIN_FACE_SIZE_RATIO:
            continue

        candidates.append(face_quality_score(img, gray, face))

    candidates.sort(key=lambda item: item["quality"], reverse=True)
    return candidates


def copy_image(src_path, target_root, account_name):
    target_dir = target_root / account_name
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / src_path.name
    shutil.copy2(src_path, target_path)
    return target_path


def crop_main_face(img, face, target_root, account_name, img_name):
    x, y, w, h = face
    img_h, img_w = img.shape[:2]

    pad_x = int(w * 0.25)
    pad_y = int(h * 0.30)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    crop = img[y1:y2, x1:x2]

    target_dir = target_root / account_name
    target_dir.mkdir(parents=True, exist_ok=True)

    crop_name = f"{Path(img_name).stem}_face.png"
    crop_path = target_dir / crop_name
    cv2.imwrite(str(crop_path), crop)

    return crop_path


results = {}

with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "account",
        "image",
        "raw_face_count",
        "usable_face_count",
        "status",
        "quality",
        "area_ratio",
        "center_score",
        "blur_score",
        "brightness_score",
        "output_path",
        "crop_path",
    ])

    for account_dir in sorted(base_dir.iterdir()):
        if not account_dir.is_dir():
            continue

        screenshots_dir = account_dir / "screenshots"
        if not screenshots_dir.is_dir():
            continue

        valid_count = 0
        review_count = 0
        low_quality_count = 0
        no_face_count = 0

        for img_path in sorted(screenshots_dir.glob("*.png")):
            img = cv2.imread(str(img_path))
            if img is None:
                writer.writerow([
                    account_dir.name,
                    img_path.name,
                    0,
                    0,
                    "unreadable",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ])
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=5,
                minSize=(70, 70),
            )

            raw_face_count = len(faces)
            candidates = rank_faces(img, gray, faces)
            usable_face_count = len(candidates)

            if usable_face_count == 0:
                no_face_count += 1
                writer.writerow([
                    account_dir.name,
                    img_path.name,
                    raw_face_count,
                    usable_face_count,
                    "no_usable_face",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ])
                continue

            best = candidates[0]
            second_quality = candidates[1]["quality"] if usable_face_count > 1 else 0.0
            margin = best["quality"] - second_quality

            if usable_face_count == 1:
                if best["quality"] >= MIN_QUALITY_SCORE:
                    target_path = copy_image(img_path, output_dir, account_dir.name)
                    crop_path = crop_main_face(img, best["face"], output_dir, account_dir.name, img_path.name)
                    valid_count += 1
                    status = "valid_single_face"
                else:
                    target_path = copy_image(img_path, low_quality_dir, account_dir.name)
                    crop_path = crop_main_face(img, best["face"], low_quality_dir, account_dir.name, img_path.name)
                    low_quality_count += 1
                    status = "low_quality_single_face"

            else:
                if best["quality"] >= MIN_QUALITY_SCORE and margin >= MAIN_FACE_MARGIN:
                    target_path = copy_image(img_path, output_dir, account_dir.name)
                    crop_path = crop_main_face(img, best["face"], output_dir, account_dir.name, img_path.name)
                    valid_count += 1
                    status = "valid_main_face_from_multiple"
                else:
                    target_path = copy_image(img_path, review_dir, account_dir.name)
                    crop_path = crop_main_face(img, best["face"], review_dir, account_dir.name, img_path.name)
                    review_count += 1
                    status = "human_review_multiple_faces"

            writer.writerow([
                account_dir.name,
                img_path.name,
                raw_face_count,
                usable_face_count,
                status,
                best["quality"],
                best["area_ratio"],
                best["center_score"],
                best["blur_score"],
                best["brightness_score"],
                target_path,
                crop_path,
            ])

        results[account_dir.name] = {
            "valid": valid_count,
            "review": review_count,
            "low_quality": low_quality_count,
            "no_face": no_face_count,
        }

        print(
            f"{account_dir.name}: "
            f"有效 {valid_count} 张, "
            f"人工复核 {review_count} 张, "
            f"低质量 {low_quality_count} 张, "
            f"无可用脸 {no_face_count} 张"
        )

print("\n汇总:")
for name, item in results.items():
    print(
        f"{name}: "
        f"有效 {item['valid']} 张, "
        f"人工复核 {item['review']} 张, "
        f"低质量 {item['low_quality']} 张, "
        f"无可用脸 {item['no_face']} 张"
    )

print(f"\n可用图片目录: {output_dir}")
print(f"人工复核目录: {review_dir}")
print(f"低质量目录: {low_quality_dir}")
print(f"筛选清单: {manifest_path}")
