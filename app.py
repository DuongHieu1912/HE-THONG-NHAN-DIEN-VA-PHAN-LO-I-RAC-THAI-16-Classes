#  app.py
import os
import sys
import json
import time
import uuid
import base64
import io
import csv
from datetime import datetime

# Khắc phục lỗi encoding tiếng Việt trên console Windows (cp1252)
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

from flask import (
    Flask, render_template, request, redirect, url_for, flash,
    send_from_directory, jsonify, Response
)
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import tensorflow as tf
from gtts import gTTS

# Xác định thư mục gốc của dự án
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Cấu hình Flask App ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['AUDIO_FOLDER'] = os.path.join(BASE_DIR, 'static', 'audio')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.secret_key = 'supersecretkey_for_flash_messages'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'}

# File lưu trữ lịch sử quét rác
HISTORY_FILE = os.path.join(BASE_DIR, 'history_data.json')

# --- CẤU HÌNH NGƯỠNG TIN CẬY CHO MÔ HÌNH 16 LỚP CHUYÊN SÂU ---
CONFIDENCE_THRESHOLD = 55.0

# --- Cấu hình mô hình AI ---
MODEL_PATH = os.path.join(BASE_DIR, 'trash_classifier_mobilenetv2.h5')
LABELS_PATH = os.path.join(BASE_DIR, 'labels.txt')
IMG_SIZE = (224, 224)

# --- Tải mô hình và nhãn ---
model = None
class_names = []
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, 'r', encoding='utf-8') as f:
        class_names = [line.strip() for line in f if line.strip()]
    print(f"Mô hình và nhãn đã được tải ({len(class_names)} lớp).")
except Exception as e:
    print(f"LỖI: Không thể tải mô hình hoặc nhãn. Lỗi: {e}")
    class_names = ["Lỗi"] * 6

# --- BỘ THÔNG TIN NHÃN CHUYÊN SÂU 16 LỚP (TÊN, NHÓM, TTS, HƯỚNG DẪN XỬ LÝ & HỆ SỐ CO2) ---
CLASS_INFO_MAP = {
    "aluminum": {
        "vi": "Kim loại nhôm", "group": "Kim loại", "tts": "kim loại nhôm",
        "bin": "Thùng Tái Chế (Vàng/Trắng)",
        "guide": "Vỏ lon nhôm có thể tái chế vô hạn. Vui lòng dốc cạn nước, bóp bẹp để tiết kiệm diện tích thu gom.",
        "co2_saved_kg": 0.15, "icon": "🥫"
    },
    "brass": {
        "vi": "Kim loại đồng thau", "group": "Kim loại", "tts": "kim loại đồng thau",
        "bin": "Thùng Tái Chế Kim Loại",
        "guide": "Hợp kim đồng thau có giá trị tái chế cao. Thu gom riêng đưa về vựa phế liệu hoặc xưởng đúc.",
        "co2_saved_kg": 0.35, "icon": "🔩"
    },
    "copper": {
        "vi": "Kim loại đồng", "group": "Kim loại", "tts": "kim loại đồng",
        "bin": "Thùng Tái Chế Kim Loại",
        "guide": "Kim loại đồng nguyên chất rất quý. Tuyệt đối không đốt vỏ nhựa bọc dây điện gây ô nhiễm khí thở.",
        "co2_saved_kg": 0.45, "icon": "🔌"
    },
    "iron": {
        "vi": "Kim loại sắt", "group": "Kim loại", "tts": "kim loại sắt",
        "bin": "Thùng Tái Chế Kim Loại",
        "guide": "Cẩn thận gỉ sét và cạnh sắc nhọn gây đứt tay. Bọc kín đinh/vật nhọn trước khi chuyển đến điểm phế liệu.",
        "co2_saved_kg": 0.20, "icon": "⚙️"
    },
    "steel": {
        "vi": "Kim loại thép", "group": "Kim loại", "tts": "kim loại thép",
        "bin": "Thùng Tái Chế Kim Loại",
        "guide": "Hộp đồ hộp thép cần được rửa sạch dầu mỡ thừa để tránh thu hút côn trùng và bốc mùi hôi.",
        "co2_saved_kg": 0.18, "icon": "🥫"
    },
    "plastic_pet": {
        "vi": "Nhựa PET (Chai nước)", "group": "Nhựa", "tts": "nhựa P E T",
        "bin": "Thùng Tái Chế (Vàng)",
        "guide": "Tháo nắp nhựa, bóc bỏ màng nhãn nilon, súc sạch đáy chai và vặn xoắn/dẫm bẹp trước khi bỏ thùng.",
        "co2_saved_kg": 0.08, "icon": "🧴"
    },
    "plastic_hdpe": {
        "vi": "Nhựa HDPE (Nhựa cứng)", "group": "Nhựa", "tts": "nhựa H D P E",
        "bin": "Thùng Tái Chế (Vàng)",
        "guide": "Chai nước giặt, dầu gội, sữa tắm. Xả sạch hóa chất tẩy rửa bên trong trước khi phân loại tái chế.",
        "co2_saved_kg": 0.12, "icon": "🧴"
    },
    "plastic_bag": {
        "vi": "Túi ni-lông", "group": "Nhựa", "tts": "túi ni lông",
        "bin": "Thùng Rác Vô Cơ / Tái Chế Mềm",
        "guide": "Giũ sạch rác bẩn bám dính, phơi khô. Khuyến khích gom nhiều túi sạch lại để tái sử dụng nhiều lần.",
        "co2_saved_kg": 0.03, "icon": "🛍️"
    },
    "paper_office": {
        "vi": "Giấy văn phòng", "group": "Giấy & Bìa", "tts": "giấy văn phòng",
        "bin": "Thùng Tái Chế Giấy",
        "guide": "Gỡ bỏ ghim sắt, kẹp bấm và bìa nhựa dính kèm. Giữ giấy luôn khô ráo, không bị ướt nước hay dính dầu.",
        "co2_saved_kg": 0.06, "icon": "📄"
    },
    "paper_newspaper": {
        "vi": "Giấy báo / Tạp chí", "group": "Giấy & Bìa", "tts": "giấy báo",
        "bin": "Thùng Tái Chế Giấy",
        "guide": "Xếp phẳng và buộc thành từng bó gọn gàng. Giữ nơi khô ráo để nhà máy dễ dàng nghiền bột giấy mới.",
        "co2_saved_kg": 0.07, "icon": "📰"
    },
    "cardboard": {
        "vi": "Bìa các-tông", "group": "Giấy & Bìa", "tts": "bìa các-tông",
        "bin": "Thùng Tái Chế Giấy",
        "guide": "Thùng carton đóng hàng: Rạch băng dính keo, gấp phẳng các nếp gấp để tiết kiệm không gian thùng rác.",
        "co2_saved_kg": 0.10, "icon": "📦"
    },
    "glass_clear": {
        "vi": "Thủy tinh trong suốt", "group": "Thủy tinh", "tts": "thủy tinh trong suốt",
        "bin": "Thùng Tái Chế Thủy Tinh",
        "guide": "Rửa sạch cặn thực phẩm. Nếu chai/lọ bị vỡ, bọc kỹ bằng nhiều lớp báo để bảo vệ an toàn cho người gom rác.",
        "co2_saved_kg": 0.14, "icon": "🫙"
    },
    "glass_colored": {
        "vi": "Thủy tinh màu", "group": "Thủy tinh", "tts": "thủy tinh màu",
        "bin": "Thùng Tái Chế Thủy Tinh",
        "guide": "Chai bia nâu, chai rượu xanh lục. Phân loại theo màu riêng biệt để tái chế nấu mẻ thủy tinh cùng màu.",
        "co2_saved_kg": 0.14, "icon": "🍾"
    },
    "organic_food": {
        "vi": "Rác hữu cơ thực phẩm", "group": "Hữu cơ", "tts": "rác hữu cơ thực phẩm",
        "bin": "Thùng Rác Hữu Cơ (Xanh Lá)",
        "guide": "Cơm thừa, rau củ, vỏ trứng, bã trà. Dùng làm phân bón hữu cơ (compost) cho cây, KHÔNG bọc túi nilon.",
        "co2_saved_kg": 0.05, "icon": "🍎"
    },
    "e_waste": {
        "vi": "Rác thải điện tử", "group": "Rác điện tử", "tts": "rác thải điện tử",
        "bin": "Thùng Nguy Hại / Điểm Thu Hồi",
        "guide": "Pin, vi mạch, sạc hỏng chứa chì, thủy ngân cực độc. BẮT BUỘC mang tới điểm thu gom chuyên dụng.",
        "co2_saved_kg": 0.50, "icon": "🔋"
    },
    "trash_other": {
        "vi": "Rác thải khác", "group": "Rác khác", "tts": "rác thải khác",
        "bin": "Thùng Rác Còn Lại / Không Tái Chế",
        "guide": "Rác tổng hợp khó tái chế (hộp xốp, tàn thuốc, đồ sứ vỡ). Gom kín vào bao rác xử lý chôn lấp/đốt phát điện.",
        "co2_saved_kg": 0.00, "icon": "🗑️"
    },
    # Giữ tương thích các alias cũ
    "metal": {"vi": "Kim loại", "group": "Kim loại", "tts": "kim loại", "bin": "Thùng Tái Chế Kim Loại", "guide": "Phân loại đưa về cơ sở tái chế kim loại.", "co2_saved_kg": 0.20, "icon": "⚙️"},
    "paper": {"vi": "Giấy", "group": "Giấy & Bìa", "tts": "giấy", "bin": "Thùng Tái Chế Giấy", "guide": "Giữ giấy khô ráo sạch sẽ.", "co2_saved_kg": 0.06, "icon": "📄"},
    "glass": {"vi": "Thủy tinh", "group": "Thủy tinh", "tts": "thủy tinh", "bin": "Thùng Tái Chế Thủy Tinh", "guide": "Rửa sạch và cẩn thận đồ vỡ.", "co2_saved_kg": 0.14, "icon": "🫙"},
    "plastic": {"vi": "Nhựa", "group": "Nhựa", "tts": "nhựa", "bin": "Thùng Tái Chế", "guide": "Súc sạch và dẹp phẳng trước khi bỏ thùng.", "co2_saved_kg": 0.08, "icon": "🧴"},
    "organic": {"vi": "Rác hữu cơ", "group": "Hữu cơ", "tts": "rác hữu cơ", "bin": "Thùng Rác Hữu Cơ", "guide": "Bỏ vào thùng hữu cơ để làm phân bón.", "co2_saved_kg": 0.05, "icon": "🍎"},
    "trash": {"vi": "Rác thải khác", "group": "Rác khác", "tts": "rác thải khác", "bin": "Thùng Rác Còn Lại", "guide": "Bỏ vào thùng rác thông thường.", "co2_saved_kg": 0.00, "icon": "🗑️"},
}

TRANSLATION_MAP = {k: v["tts"] for k, v in CLASS_INFO_MAP.items()}


def get_label_info(label):
    """Lấy tên hiển thị tiếng Việt, nhóm rác, cẩm nang tái chế và phát âm TTS cho một nhãn."""
    key = label.lower()
    if key in CLASS_INFO_MAP:
        return CLASS_INFO_MAP[key]
    readable = label.replace('_', ' ')
    return {
        "vi": readable, "group": "Khác", "tts": readable,
        "bin": "Thùng Rác Thông Thường", "guide": "Thu gom và xử lý rác đúng nơi quy định.",
        "co2_saved_kg": 0.02, "icon": "♻️"
    }


# --- TỰ ĐỘNG DỌN DẸP FILE TẠM (.mp3 và uploads) ---
def cleanup_temp_files(max_files=30, max_age_seconds=86400):
    """
    Tự động xóa bớt các file mp3 và ảnh upload cũ để tránh làm đầy ổ cứng.
    - Giữ tối đa max_files gần nhất.
    - Xóa các file cũ hơn max_age_seconds (mặc định 24h).
    """
    for folder in [app.config['AUDIO_FOLDER'], app.config['UPLOAD_FOLDER']]:
        try:
            if not os.path.exists(folder):
                continue
            files = []
            for fname in os.listdir(folder):
                fpath = os.path.join(folder, fname)
                if os.path.isfile(fpath):
                    files.append((fpath, os.path.getmtime(fpath)))
            
            # Sắp xếp theo thời gian sửa đổi (mới nhất lên đầu)
            files.sort(key=lambda x: x[1], reverse=True)
            now = time.time()
            
            # Xóa các file vượt quá số lượng tối đa hoặc quá cũ
            for idx, (fpath, mtime) in enumerate(files):
                if idx >= max_files or (now - mtime > max_age_seconds):
                    try:
                        os.remove(fpath)
                    except Exception:
                        pass
        except Exception as e:
            print(f"Lỗi khi dọn dẹp thư mục {folder}: {e}")


# --- QUẢN LÝ LỊCH SỬ PHÂN LOẠI (HISTORY LOG) ---
def load_history():
    """Tải lịch sử quét rác từ file JSON."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history_entry(entry):
    """Lưu thêm một bản ghi phân loại vào lịch sử (giữ tối đa 100 bản ghi gần nhất)."""
    history = load_history()
    history.insert(0, entry)  # Mới nhất ở đầu
    if len(history) > 100:
        history = history[:100]
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Lỗi khi lưu lịch sử: {e}")


# --- Các hàm trợ giúp xử lý ảnh & AI ---
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array


def create_speech_audio(text_to_speak):
    try:
        os.makedirs(app.config['AUDIO_FOLDER'], exist_ok=True)
        tts = gTTS(text=text_to_speak, lang='vi')
        filename = f"speech_{uuid.uuid4().hex[:10]}.mp3"
        save_path = os.path.join(app.config['AUDIO_FOLDER'], filename)
        tts.save(save_path)
        return url_for('static', filename=f'audio/{filename}')
    except Exception as e:
        print(f"Lỗi gTTS: {e}")
        return None


def apply_strict_logic(predictions, labels):
    """Phân loại theo ngưỡng CONFIDENCE_THRESHOLD, trả về nhãn cuối và độ tin cậy."""
    predicted_index = int(np.argmax(predictions[0]))
    raw_label = labels[predicted_index]
    confidence_score = float(predictions[0][predicted_index] * 100.0)

    fallback_label = "trash_other" if "trash_other" in labels else "trash"
    if confidence_score < CONFIDENCE_THRESHOLD:
        final_label = fallback_label
    else:
        final_label = raw_label

    return final_label, confidence_score


def analyze_waste_image(image_path, top_k=3):
    """Chạy mô hình AI, trích xuất Top-K dự đoán và tạo âm thanh tiếng Việt."""
    processed_image = preprocess_image(image_path)
    predictions = model.predict(processed_image, verbose=0)
    probs = predictions[0]

    top_indices = np.argsort(probs)[::-1][:min(top_k, len(class_names))]
    top_predictions = []
    for idx in top_indices:
        lbl = class_names[int(idx)]
        score = float(probs[int(idx)] * 100.0)
        info = get_label_info(lbl)
        top_predictions.append({
            "label": lbl,
            "vi_label": info["vi"],
            "group": info["group"],
            "confidence": score,
            "confidence_str": f"{score:.2f}%",
        })

    final_label, top1_confidence = apply_strict_logic(predictions, class_names)
    raw_top1_label = top_predictions[0]["label"]
    is_uncertain = top1_confidence < CONFIDENCE_THRESHOLD

    final_info = get_label_info(final_label)
    confidence_str = f"{top1_confidence:.2f}%"
    spoken_confidence = f"{top1_confidence:.2f}".replace('.', ' phẩy ')

    if is_uncertain:
        raw_info = get_label_info(raw_top1_label)
        text_to_speak = (
            f"Hình ảnh chưa đủ rõ ràng. Nghiêng về {raw_info['tts']}, "
            f"tạm xếp vào {final_info['tts']}."
        )
    else:
        text_to_speak = (
            f"Loại rác được nhận diện: {final_info['tts']}. "
            f"Độ tin cậy: {spoken_confidence} phần trăm."
        )

    audio_url = create_speech_audio(text_to_speak)

    # Tự động dọn dẹp định kỳ
    cleanup_temp_files(max_files=30)

    return {
        "prediction": final_label,
        "vi_label": final_info["vi"],
        "group_name": final_info["group"],
        "confidence": confidence_str,
        "confidence_val": top1_confidence,
        "is_uncertain": is_uncertain,
        "raw_prediction": raw_top1_label,
        "top_predictions": top_predictions,
        "audio_url": audio_url,
        "threshold": CONFIDENCE_THRESHOLD,
    }


# --- Route phục vụ ảnh upload ---
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# --- Tuyến chính (UPLOAD & DASHBOARD) ---
@app.route('/', methods=['GET', 'POST'])
def upload_file_route():
    uploaded_image_url = None
    num_classes = len(class_names) if model is not None else 0

    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)

        if file and allowed_file(file.filename):
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            ext = file.filename.rsplit('.', 1)[1].lower()
            unique_filename = f"upload_{uuid.uuid4().hex[:8]}.{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            uploaded_image_url = url_for('uploaded_file', filename=unique_filename)

            if model is None:
                flash("Lỗi: Không tải được mô hình AI.")
                return render_template(
                    'index.html',
                    result_data=None,
                    uploaded_image_url=uploaded_image_url,
                    num_classes=num_classes,
                    threshold=CONFIDENCE_THRESHOLD,
                    history=load_history()[:15],
                )

            try:
                result_data = analyze_waste_image(filepath)
                # Ghi lịch sử quét
                history_entry = {
                    "id": uuid.uuid4().hex[:8],
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "image_url": uploaded_image_url,
                    "vi_label": result_data["vi_label"],
                    "prediction": result_data["prediction"],
                    "group_name": result_data["group_name"],
                    "confidence": result_data["confidence"],
                    "is_uncertain": result_data["is_uncertain"],
                    "source": "Tải ảnh lên"
                }
                save_history_entry(history_entry)

                return render_template(
                    'index.html',
                    result_data=result_data,
                    uploaded_image_url=uploaded_image_url,
                    num_classes=num_classes,
                    threshold=CONFIDENCE_THRESHOLD,
                    history=load_history()[:15],
                )
            except Exception as e:
                flash(f"Lỗi: {e}")
                return render_template(
                    'index.html',
                    result_data=None,
                    uploaded_image_url=uploaded_image_url,
                    num_classes=num_classes,
                    threshold=CONFIDENCE_THRESHOLD,
                    history=load_history()[:15],
                )

    return render_template(
        'index.html',
        result_data=None,
        uploaded_image_url=None,
        num_classes=num_classes,
        threshold=CONFIDENCE_THRESHOLD,
        history=load_history()[:15],
    )


# --- Tuyến AJAX UPLOAD (Không reload trang & hỗ trợ Kéo/Thả) ---
@app.route('/predict_upload_ajax', methods=['POST'])
def predict_upload_ajax():
    if 'file' not in request.files:
        return jsonify({'error': 'Không có file ảnh nào được gửi lên.'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Tên file rỗng.'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Định dạng file không được hỗ trợ.'}), 400

    if model is None:
        return jsonify({'error': 'Mô hình AI chưa được nạp.'}), 500

    try:
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        ext = file.filename.rsplit('.', 1)[1].lower()
        unique_filename = f"upload_{uuid.uuid4().hex[:8]}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        uploaded_image_url = url_for('uploaded_file', filename=unique_filename)

        result_data = analyze_waste_image(filepath)

        # Ghi lịch sử quét
        history_entry = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_url": uploaded_image_url,
            "vi_label": result_data["vi_label"],
            "prediction": result_data["prediction"],
            "group_name": result_data["group_name"],
            "confidence": result_data["confidence"],
            "is_uncertain": result_data["is_uncertain"],
            "source": "Kéo thả / Upload"
        }
        save_history_entry(history_entry)

        result_data["image_url"] = uploaded_image_url
        result_data["history_entry"] = history_entry
        return jsonify(result_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# --- Tuyến (CAMERA) ---
@app.route('/predict_cam', methods=['POST'])
def predict_cam_route():
    data = request.get_json()
    try:
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        image_data = base64.b64decode(data['image'].split(',')[1])
        image = Image.open(io.BytesIO(image_data)).convert('RGB')

        unique_filename = f"cam_{uuid.uuid4().hex[:8]}.jpg"
        temp_filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        image.save(temp_filepath)
        captured_image_url = url_for('uploaded_file', filename=unique_filename)

        if model is None:
            return jsonify({'error': 'Model error'}), 500

        result_data = analyze_waste_image(temp_filepath)
        
        # Ghi lịch sử quét từ Camera
        history_entry = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_url": captured_image_url,
            "vi_label": result_data["vi_label"],
            "prediction": result_data["prediction"],
            "group_name": result_data["group_name"],
            "confidence": result_data["confidence"],
            "is_uncertain": result_data["is_uncertain"],
            "source": "Camera"
        }
        save_history_entry(history_entry)
        result_data["history_entry"] = history_entry

        return jsonify(result_data)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# --- API THỐNG KÊ DỮ LIỆU CHO CHART.JS ---
@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Trả về thống kê số lượng và tỷ lệ các nhóm rác đã quét."""
    history = load_history()
    group_counts = {}
    total = len(history)

    for item in history:
        grp = item.get("group_name", "Khác")
        group_counts[grp] = group_counts.get(grp, 0) + 1

    labels = list(group_counts.keys())
    counts = [group_counts[k] for k in labels]

    return jsonify({
        "total": total,
        "labels": labels,
        "counts": counts,
        "group_counts": group_counts,
        "recent": history[:15]
    })


# --- XUẤT BÁO CÁO CSV / EXCEL ---
@app.route('/export_csv', methods=['GET'])
def export_csv():
    """Tải xuống toàn bộ lịch sử phân loại định dạng CSV (tương thích Excel tiếng Việt qua UTF-8 BOM)."""
    history = load_history()
    
    output = io.StringIO()
    # Thêm BOM để Microsoft Excel tự nhận diện đúng font tiếng Việt UTF-8
    output.write('\ufeff')
    writer = csv.writer(output)
    
    # Tiêu đề cột
    writer.writerow(["ID", "Thời gian", "Nguồn", "Nhãn nhận diện", "Mã lớp", "Nhóm rác", "Độ tin cậy", "Trạng thái"])
    
    for item in history:
        status_text = "Nghi vấn (dưới ngưỡng)" if item.get("is_uncertain") else "Chính xác"
        writer.writerow([
            item.get("id", ""),
            item.get("timestamp", ""),
            item.get("source", ""),
            item.get("vi_label", ""),
            item.get("prediction", ""),
            item.get("group_name", ""),
            item.get("confidence", ""),
            status_text
        ])
    
    csv_data = output.getvalue()
    filename = f"Bao_cao_phan_loai_rac_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    return Response(
        csv_data,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# --- XÓA LỊCH SỬ ---
@app.route('/clear_history', methods=['POST'])
def clear_history():
    """Xóa trắng lịch sử phân loại khi người dùng yêu cầu."""
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump([], f)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# --- API 3: THƯ VIỆN RÁC (16 LOẠI RÁC CHUYÊN SÂU) ---
@app.route('/api/waste_library', methods=['GET'])
def get_waste_library():
    """Trả về danh sách 16 loại rác có hướng dẫn phân loại và biểu tượng."""
    library_items = []
    # Ưu tiên lấy theo thứ tự 16 lớp chính thức của mô hình
    target_keys = class_names if class_names and class_names[0] != "Lỗi" else list(CLASS_INFO_MAP.keys())[:16]
    for key in target_keys:
        info = get_label_info(key)
        library_items.append({
            "key": key,
            "vi": info.get("vi", key),
            "group": info.get("group", "Khác"),
            "bin": info.get("bin", "Thùng Rác"),
            "guide": info.get("guide", "Phân loại theo quy định."),
            "co2_saved_kg": info.get("co2_saved_kg", 0.05),
            "icon": info.get("icon", "♻️")
        })
    return jsonify(library_items)


# --- API 6: TÁC ĐỘNG MÔI TRƯỜNG (ECO-IMPACT) ---
@app.route('/api/eco_impact', methods=['GET'])
def get_eco_impact():
    """Tính toán tác động tích cực đến môi trường dựa trên lịch sử phân loại rác."""
    history = load_history()
    total_items = len(history)
    co2_saved = 0.0
    group_counts = {}

    for item in history:
        pred = item.get("prediction", "").lower()
        info = get_label_info(pred)
        co2_saved += float(info.get("co2_saved_kg", 0.05))
        grp = item.get("group_name", "Khác")
        group_counts[grp] = group_counts.get(grp, 0) + 1

    # Các chỉ số quy đổi thực tế
    # 1 kg CO2 tương đương ~ 2.5 giờ thắp sáng bóng đèn 60W, hoặc ~ 0.04 cây xanh hấp thụ/năm
    equivalent_bulb_hours = round(co2_saved * 16.5, 1)
    equivalent_tree_days = round(co2_saved * 16.8, 1)

    return jsonify({
        "total_items": total_items,
        "co2_saved_kg": round(co2_saved, 2),
        "bulb_hours": equivalent_bulb_hours,
        "tree_days": equivalent_tree_days,
        "group_counts": group_counts
    })


# --- API 7: TRỢ LÝ TÁI CHẾ GEMINI AI (ECO-CHATBOT) ---
import requests

# Đọc API Key từ biến môi trường hệ thống (không hardcode key lên GitHub để tránh lộ bảo mật)
DEFAULT_GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")

@app.route('/api/gemini_chat', methods=['POST'])
def gemini_chat():
    """Nhận câu hỏi từ người dùng và phản hồi qua Google Gemini API."""
    data = request.get_json() or {}
    user_prompt = data.get("prompt", "").strip()
    api_key = data.get("api_key", "").strip() or DEFAULT_GEMINI_KEY

    if not user_prompt:
        return jsonify({"error": "Vui lòng nhập câu hỏi."}), 400

    if not api_key:
        return jsonify({
            "error": "Chưa có Gemini API Key. Bạn vui lòng nhập API Key từ Google AI Studio (miễn phí) vào ô cài đặt trên giao diện."
        }), 400

    system_instruction = (
        "Bạn là Trợ lý Môi trường & Tái chế Rác thông minh của hệ thống AI Waste Classification. "
        "Hãy trả lời bằng tiếng Việt một cách thân thiện, súc tích, khoa học và thực tế. "
        "Hãy tập trung vào cách phân loại rác, tái chế, tái sử dụng (DIY), an toàn hóa chất rác thải và bảo vệ môi trường."
    )

    # Ưu tiên model nhanh và ổn định nhất (gemini-flash-lite-latest phản hồi ~1-2s)
    models_to_try = [
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
        "gemma-4-26b-a4b-it",
        "gemma-4-31b-it"
    ]

    last_error = "Lỗi kết nối Gemini API."
    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": f"{system_instruction}\n\nNgười dùng hỏi: {user_prompt}"}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.7,
                "maxOutputTokens": 1024
            }
        }

        try:
            resp = requests.post(url, json=payload, timeout=(5, 25))
            res_json = resp.json()

            if resp.status_code == 200:
                candidates = res_json.get("candidates", [])
                if candidates and "content" in candidates[0] and "parts" in candidates[0]["content"]:
                    reply_text = candidates[0]["content"]["parts"][0].get("text", "")
                    return jsonify({"reply": reply_text})
            else:
                last_error = res_json.get("error", {}).get("message", last_error)
        except requests.exceptions.Timeout:
            last_error = "Kết nối tới Google Gemini bị quá thời gian chờ (Timeout). Vui lòng thử lại sau vài giây."
        except requests.exceptions.RequestException as e:
            last_error = f"Lỗi kết nối mạng tới Google Gemini: {str(e)}"
        except Exception as e:
            last_error = str(e)

    return jsonify({"error": last_error}), 400




if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['AUDIO_FOLDER'], exist_ok=True)
    cleanup_temp_files()
    app.run(debug=True, use_reloader=False, threaded=True, host='0.0.0.0', port=5000)
