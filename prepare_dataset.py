# prepare_dataset.py
"""
Công cụ hỗ trợ chuẩn bị dữ liệu cho train_model.py:
1. crop-yolo : Cắt từng vật thể từ dataset tải từ Roboflow (định dạng YOLOv8) ra thành ảnh phân loại theo từng thư mục lớp.
2. split     : Kiểm tra ảnh hợp lệ, cân bằng số lượng và chia dữ liệu từ raw_data/ vào train/ (80%) và test/ (20%).

Ví dụ sử dụng:
  python prepare_dataset.py crop-yolo --yolo-dir "duong_dan_giai_nen_roboflow" --out-dir "raw_data"
  python prepare_dataset.py split --raw-dir "raw_data" --max-per-class 800 --ratio 0.8
"""

import argparse
import ast
import os
import random
import re
import shutil
import sys
from PIL import Image

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
MIN_CROP_SIZE = 24  # Bỏ qua các khung cắt quá nhỏ (nhiễu < 24x24 pixel)


def parse_yolo_data_yaml(yaml_path):
    """Đọc danh sách tên lớp từ file data.yaml của Roboflow (hỗ trợ cả dạng list và dict)."""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Dạng 1: names: ['aluminum', 'copper', 'iron']
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('names:'):
            rhs = stripped.split('names:', 1)[1].strip()
            if rhs.startswith('[') and rhs.endswith(']'):
                parsed = ast.literal_eval(rhs)
                return {i: str(name).strip() for i, name in enumerate(parsed)}

    # Dạng 2:
    # names:
    #   0: aluminum
    #   1: copper
    class_map = {}
    in_names_block = False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if stripped == 'names:':
            in_names_block = True
            continue
        if in_names_block:
            match = re.match(r'^(\d+)\s*:\s*(.+)$', stripped)
            if match:
                idx = int(match.group(1))
                val = match.group(2).strip().strip('"').strip("'")
                class_map[idx] = val
            elif not line.startswith((' ', '\t')):
                break

    if not class_map:
        raise ValueError(f"Không đọc được trường 'names' trong file: {yaml_path}")
    return class_map


def find_matching_image(images_dir, stem):
    """Tìm file ảnh tương ứng với tên file label (.txt)."""
    for ext in IMAGE_EXTS:
        for candidate in (stem + ext, stem + ext.upper()):
            full_path = os.path.join(images_dir, candidate)
            if os.path.isfile(full_path):
                return full_path
    return None


def crop_yolo_dataset(yolo_dir, out_dir, min_size=MIN_CROP_SIZE):
    """Cắt các bounding box trong thư mục YOLOv8 của Roboflow thành ảnh phân loại."""
    yaml_path = os.path.join(yolo_dir, 'data.yaml')
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Không tìm thấy data.yaml trong thư mục: {yolo_dir}")

    class_map = parse_yolo_data_yaml(yaml_path)
    print(f"Đã nhận diện {len(class_map)} lớp từ data.yaml: {list(class_map.values())}")

    os.makedirs(out_dir, exist_ok=True)
    saved_counts = {name: 0 for name in class_map.values()}
    skipped_small = 0
    counter = 0

    for split_name in ('train', 'valid', 'test'):
        images_dir = os.path.join(yolo_dir, split_name, 'images')
        labels_dir = os.path.join(yolo_dir, split_name, 'labels')
        if not os.path.isdir(images_dir) or not os.path.isdir(labels_dir):
            continue

        for label_file in os.listdir(labels_dir):
            if not label_file.endswith('.txt'):
                continue
            stem = os.path.splitext(label_file)[0]
            img_path = find_matching_image(images_dir, stem)
            if not img_path:
                continue

            try:
                with Image.open(img_path) as img:
                    img = img.convert('RGB')
                    img_w, img_h = img.size

                    with open(os.path.join(labels_dir, label_file), 'r', encoding='utf-8') as lf:
                        for line in lf:
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue
                            cls_id = int(float(parts[0]))
                            if cls_id not in class_map:
                                continue

                            if len(parts) == 5:
                                cx, cy, bw, bh = map(float, parts[1:5])
                                x1 = max(0, int((cx - bw / 2.0) * img_w))
                                y1 = max(0, int((cy - bh / 2.0) * img_h))
                                x2 = min(img_w, int((cx + bw / 2.0) * img_w))
                                y2 = min(img_h, int((cy + bh / 2.0) * img_h))
                            else:
                                # Hỗ trợ cả nhãn Segmentation (tọa độ đa giác x1 y1 x2 y2 ...)
                                coords = list(map(float, parts[1:]))
                                xs = coords[0::2]
                                ys = coords[1::2]
                                x1 = max(0, int(min(xs) * img_w))
                                y1 = max(0, int(min(ys) * img_h))
                                x2 = min(img_w, int(max(xs) * img_w))
                                y2 = min(img_h, int(max(ys) * img_h))

                            if (x2 - x1) < min_size or (y2 - y1) < min_size:
                                skipped_small += 1
                                continue

                            cls_name = re.sub(r'[^a-zA-Z0-9_-]+', '_', class_map[cls_id].strip().lower())
                            cls_out_dir = os.path.join(out_dir, cls_name)
                            os.makedirs(cls_out_dir, exist_ok=True)

                            counter += 1
                            crop = img.crop((x1, y1, x2, y2))
                            crop.save(os.path.join(cls_out_dir, f"rf_{cls_name}_{counter:06d}.jpg"), quality=95)
                            saved_counts[class_map[cls_id]] += 1
            except Exception as exc:
                print(f"Cảnh báo: Bỏ qua file lỗi '{img_path}' ({exc})")

    print("\n--- Kết quả cắt ảnh từ Roboflow YOLOv8 ---")
    for cls_name, cnt in saved_counts.items():
        print(f"  {cls_name:<25}: {cnt} ảnh")
    print(f"Đã bỏ qua {skipped_small} vùng cắt quá nhỏ (< {min_size}px).")
    print(f"Toàn bộ ảnh đã lưu vào thư mục: {out_dir}")


def is_valid_image(filepath):
    """Kiểm tra file ảnh có mở được bình thường (không bị hỏng) hay không."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        return True
    except Exception:
        return False


def split_raw_dataset(raw_dir, train_dir, test_dir, ratio=0.8, max_per_class=800, seed=42, clear_dest=False):
    """Chia dữ liệu từ raw_dir thành train/ và test/ theo tỷ lệ, cân bằng và lọc ảnh hỏng."""
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {raw_dir}")

    if clear_dest:
        for d in (train_dir, test_dir):
            if os.path.exists(d):
                shutil.rmtree(d)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    rng = random.Random(seed)
    class_dirs = sorted(
        d for d in os.listdir(raw_dir)
        if os.path.isdir(os.path.join(raw_dir, d))
    )
    if not class_dirs:
        raise ValueError(f"Không tìm thấy thư mục con theo lớp nào trong '{raw_dir}'.")

    print(f"\n--- Đang chia dữ liệu từ '{raw_dir}' -> train/ ({round(ratio*100)}%) & test/ ({round((1-ratio)*100)}%) ---")
    print(f"{'Lớp (Class)':<25} | {'Hợp lệ':>7} | {'Train':>7} | {'Test':>7} | {'Ảnh lỗi':>7}")
    print("-" * 66)

    for cls_name in class_dirs:
        src_cls_dir = os.path.join(raw_dir, cls_name)
        valid_files = []
        corrupt_count = 0

        for root, _, files in os.walk(src_cls_dir):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                    continue
                if is_valid_image(fpath):
                    valid_files.append(fpath)
                else:
                    corrupt_count += 1

        if len(valid_files) < 2:
            print(f"{cls_name:<25} | {len(valid_files):>7} | {'BỎ QUA (quá ít ảnh)':>26}")
            continue

        rng.shuffle(valid_files)
        if max_per_class and max_per_class > 0:
            valid_files = valid_files[:max_per_class]

        split_idx = max(1, min(len(valid_files) - 1, int(len(valid_files) * ratio)))
        train_files = valid_files[:split_idx]
        test_files = valid_files[split_idx:]

        for dest_root, file_list in ((train_dir, train_files), (test_dir, test_files)):
            dest_cls_dir = os.path.join(dest_root, cls_name)
            os.makedirs(dest_cls_dir, exist_ok=True)
            for idx, src_file in enumerate(file_list, start=1):
                ext = os.path.splitext(src_file)[1].lower()
                dest_name = f"{cls_name}_{idx:05d}{ext}"
                shutil.copy2(src_file, os.path.join(dest_cls_dir, dest_name))

        print(f"{cls_name:<25} | {len(valid_files):>7} | {len(train_files):>7} | {len(test_files):>7} | {corrupt_count:>7}")

    print("-" * 66)
    print(f"Hoàn tất! Thư mục train: {train_dir}")
    print(f"Hoàn tất! Thư mục test : {test_dir}")


def main():
    parser = argparse.ArgumentParser(description="Công cụ chuẩn bị dữ liệu phân loại rác")
    subparsers = parser.add_subparsers(dest='command', required=True)

    p_crop = subparsers.add_parser('crop-yolo', help='Cắt vật thể từ bộ YOLOv8 tải từ Roboflow')
    p_crop.add_argument('--yolo-dir', required=True, help='Đường dẫn thư mục giải nén từ Roboflow YOLOv8 (có file data.yaml)')
    p_crop.add_argument('--out-dir', default=os.path.join(BASE_DIR, 'raw_data'), help='Thư mục lưu ảnh đã cắt theo từng lớp')
    p_crop.add_argument('--min-size', type=int, default=MIN_CROP_SIZE, help='Kích thước cạnh tối thiểu (pixel)')

    p_split = subparsers.add_parser('split', help='Chia ảnh từ raw_data/ vào train/ và test/')
    p_split.add_argument('--raw-dir', default=os.path.join(BASE_DIR, 'raw_data'), help='Thư mục chứa các thư mục lớp gốc')
    p_split.add_argument('--train-dir', default=os.path.join(BASE_DIR, 'train'), help='Thư mục train đầu ra')
    p_split.add_argument('--test-dir', default=os.path.join(BASE_DIR, 'test'), help='Thư mục test đầu ra')
    p_split.add_argument('--ratio', type=float, default=0.8, help='Tỷ lệ chia tập train (mặc định 0.8)')
    p_split.add_argument('--max-per-class', type=int, default=800, help='Giới hạn số ảnh tối đa mỗi lớp (0 = không giới hạn)')
    p_split.add_argument('--clear-dest', action='store_true', help='Xóa sạch train/ và test/ cũ trước khi chia')

    args = parser.parse_args()

    if args.command == 'crop-yolo':
        crop_yolo_dataset(args.yolo_dir, args.out_dir, min_size=args.min_size)
    elif args.command == 'split':
        split_raw_dataset(
            args.raw_dir,
            args.train_dir,
            args.test_dir,
            ratio=args.ratio,
            max_per_class=args.max_per_class,
            clear_dest=args.clear_dest,
        )


if __name__ == '__main__':
    main()
