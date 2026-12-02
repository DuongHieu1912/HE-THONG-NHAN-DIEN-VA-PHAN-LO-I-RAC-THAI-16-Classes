# train_model.py
import os
import sys

# Khắc phục lỗi encoding tiếng Việt trên console Windows (cp1252)
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Lưu biểu đồ ra file ảnh không cần mở cửa sổ GUI chặn terminal
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    Rescaling,
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# --- Cấu hình Đường dẫn & Tham số Huấn luyện ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
TEST_DIR = os.path.join(BASE_DIR, 'test')

MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'trash_classifier_mobilenetv2.h5')
LABELS_PATH = os.path.join(BASE_DIR, 'labels.txt')
HISTORY_CHART_PATH = os.path.join(BASE_DIR, 'training_history_chart.png')
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, 'confusion_matrix.png')
REPORT_PATH = os.path.join(BASE_DIR, 'classification_report.txt')

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
SEED = 42

# Tham số 2 pha huấn luyện
PHASE1_EPOCHS = 15          # Pha 1: Train Custom Head (đóng băng MobileNetV2)
PHASE2_EPOCHS = 25          # Pha 2: Fine-tuning các lớp sâu cuối của MobileNetV2
PHASE1_LR = 1e-3
PHASE2_LR = 1e-5            # Learning rate nhỏ để tinh chỉnh đặc trưng mịn (sắt, đồng, nhôm...)
FINE_TUNE_LAST_LAYERS = 50  # Số tầng cuối của MobileNetV2 được mở khóa ở Pha 2
DROPOUT_RATE = 0.3

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}


def inspect_and_validate_dataset(train_dir, test_dir):
    """Kiểm tra thư mục train/ và test/, đảm bảo các lớp khớp nhau và in thống kê ảnh."""
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {train_dir}")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục test: {test_dir}")

    def count_images_by_class(root_dir):
        counts = {}
        for name in sorted(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, name)
            if os.path.isdir(class_path):
                num_files = sum(
                    1 for f in os.listdir(class_path)
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
                )
                counts[name] = num_files
        return counts

    train_counts = count_images_by_class(train_dir)
    test_counts = count_images_by_class(test_dir)

    if len(train_counts) < 2:
        raise ValueError(f"Cần ít nhất 2 thư mục lớp trong '{train_dir}', hiện chỉ có: {list(train_counts.keys())}")

    train_classes = set(train_counts.keys())
    test_classes = set(test_counts.keys())
    if train_classes != test_classes:
        missing_in_test = sorted(train_classes - test_classes)
        missing_in_train = sorted(test_classes - train_classes)
        raise ValueError(
            "Danh sách thư mục lớp giữa train/ và test/ không khớp nhau!\n"
            f"- Có ở train/ nhưng thiếu ở test/: {missing_in_test}\n"
            f"- Có ở test/ nhưng thiếu ở train/: {missing_in_train}"
        )

    empty_train = [k for k, v in train_counts.items() if v == 0]
    empty_test = [k for k, v in test_counts.items() if v == 0]
    if empty_train or empty_test:
        raise ValueError(
            f"Có thư mục lớp chưa chứa ảnh hợp lệ! train trống: {empty_train}, test trống: {empty_test}"
        )

    print("\n--- Thống kê dữ liệu theo từng lớp ---")
    print(f"{'Tên lớp (Folder)':<25} | {'Train':>8} | {'Test':>8}")
    print("-" * 47)
    for cls_name in sorted(train_counts.keys()):
        print(f"{cls_name:<25} | {train_counts[cls_name]:>8} | {test_counts[cls_name]:>8}")
    print("-" * 47)
    print(f"{'Tổng cộng':<25} | {sum(train_counts.values()):>8} | {sum(test_counts.values()):>8}\n")


def create_data_generators(train_dir, test_dir):
    """Tạo bộ sinh dữ liệu train (có Augmentation nhẹ bảo toàn màu sắc) và validation/test."""
    # Không biến đổi màu/độ sáng quá mạnh để giữ nguyên màu đặc trưng của đồng, sắt, nhôm, nhựa...
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.15,
        fill_mode='nearest',
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=SEED,
    )

    # shuffle=False để tái sử dụng nguyên thứ tự ảnh khi xuất classification_report & confusion_matrix
    validation_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False,
    )

    return train_generator, validation_generator


def save_ordered_labels(class_indices, labels_path):
    """Lưu danh sách nhãn đúng theo thứ tự index đầu ra của lớp Softmax."""
    ordered_labels = [name for name, _ in sorted(class_indices.items(), key=lambda item: item[1])]
    with open(labels_path, 'w', encoding='utf-8') as f:
        for label in ordered_labels:
            f.write(f"{label}\n")
    print(f"Đã lưu {len(ordered_labels)} nhãn vào: {labels_path}")
    return ordered_labels


def compute_balanced_class_weights(train_generator, class_names):
    """Tính class_weight tự động để bù đắp cho các lớp có ít ảnh hơn."""
    y_train = train_generator.classes
    unique_classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=unique_classes, y=y_train)
    class_weight_dict = {int(cls_idx): float(weight) for cls_idx, weight in zip(unique_classes, weights)}

    print("\n--- Trọng số cân bằng lớp (class_weight) ---")
    for idx, weight in class_weight_dict.items():
        print(f"  {class_names[idx]:<25}: {weight:.4f}")
    return class_weight_dict


def build_mobilenetv2_model(num_classes):
    """Xây dựng MobileNetV2 kèm tầng Rescaling nội bộ ([0, 1] -> [-1, 1]) tương thích với app.py."""
    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='input_image')

    # app.py và ImageDataGenerator đưa ảnh về [0, 1], Rescaling chuyển sang [-1, 1] chuẩn MobileNetV2
    x = Rescaling(scale=2.0, offset=-1.0, name='mobilenet_rescaling')(inputs)

    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    )
    base_model.trainable = False

    # Giữ training=False để các tầng BatchNormalization trong MobileNetV2 chạy chế độ inference ổn định
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(DROPOUT_RATE)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(DROPOUT_RATE)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs)
    return model, base_model


def unfreeze_for_fine_tuning(base_model, last_n_layers):
    """Mở khóa các tầng sâu cuối của MobileNetV2, giữ đóng băng BatchNormalization để tránh sai lệch thống kê."""
    base_model.trainable = True
    fine_tune_at = max(0, len(base_model.layers) - last_n_layers)

    trainable_count = 0
    frozen_count = 0
    for i, layer in enumerate(base_model.layers):
        if i < fine_tune_at or isinstance(layer, BatchNormalization):
            layer.trainable = False
            frozen_count += 1
        else:
            layer.trainable = True
            trainable_count += 1

    print(
        f"\n--- Cấu hình Fine-tuning MobileNetV2 ---\n"
        f"  Tổng số tầng gốc: {len(base_model.layers)} | Mở khóa: {trainable_count} | Đóng băng (gồm BN): {frozen_count}"
    )


def create_callbacks(checkpoint_path, initial_threshold=None, patience_es=6, patience_rlr=3):
    """Khởi tạo bộ Callbacks: lưu mô hình tốt nhất, dừng sớm và giảm learning rate tự động."""
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        initial_value_threshold=initial_threshold,
        verbose=1,
    )
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=patience_es,
        restore_best_weights=True,
        mode='max',
        verbose=1,
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=patience_rlr,
        min_lr=1e-7,
        verbose=1,
    )
    return [checkpoint, early_stopping, reduce_lr]


def plot_training_history(history_p1, history_p2, save_path):
    """Vẽ biểu đồ Accuracy và Loss thực tế của cả 2 pha huấn luyện."""
    acc = history_p1.history.get('accuracy', []) + history_p2.history.get('accuracy', [])
    val_acc = history_p1.history.get('val_accuracy', []) + history_p2.history.get('val_accuracy', [])
    loss = history_p1.history.get('loss', []) + history_p2.history.get('loss', [])
    val_loss = history_p1.history.get('val_loss', []) + history_p2.history.get('val_loss', [])

    epochs = np.arange(1, len(acc) + 1)
    phase1_end = len(history_p1.history.get('accuracy', []))

    plt.figure(figsize=(14, 6))

    # Biểu đồ Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, label='Training Accuracy', marker='o', linewidth=2)
    plt.plot(epochs, val_acc, label='Validation Accuracy', marker='o', linewidth=2, linestyle='--')
    if phase1_end > 0 and len(acc) > phase1_end:
        plt.axvline(x=phase1_end + 0.5, color='green', linestyle=':', linewidth=2, label='Bắt đầu Fine-Tuning (Pha 2)')
    plt.title('Độ chính xác thực tế (Accuracy)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)

    # Biểu đồ Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, label='Training Loss', marker='o', color='red', linewidth=2)
    plt.plot(epochs, val_loss, label='Validation Loss', marker='o', color='orange', linewidth=2, linestyle='--')
    if phase1_end > 0 and len(loss) > phase1_end:
        plt.axvline(x=phase1_end + 0.5, color='green', linestyle=':', linewidth=2, label='Bắt đầu Fine-Tuning (Pha 2)')
    plt.title('Hàm mất mát thực tế (Loss)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.suptitle('Quá trình Huấn luyện MobileNetV2 (2 Pha)', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Đã lưu biểu đồ quá trình huấn luyện tại: {save_path}")


def evaluate_and_save_reports(model, val_generator, class_names, report_path, cm_path):
    """Đánh giá chi tiết trên tập test, xuất classification_report và vẽ Confusion Matrix."""
    print("\n--- Đang đánh giá mô hình tốt nhất trên tập Test ---")
    val_generator.reset()
    loss, accuracy = model.evaluate(val_generator, verbose=1)
    print(f"Kết quả tổng thể trên tập Test -> Loss: {loss:.4f} | Accuracy: {accuracy * 100:.2f}%")

    val_generator.reset()
    y_prob = model.predict(val_generator, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = val_generator.classes

    label_indices = list(range(len(class_names)))
    report_str = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\n--- Báo cáo phân loại chi tiết (Classification Report) ---")
    print(report_str)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Test Loss: {loss:.4f}\n")
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write(report_str)
    print(f"Đã lưu báo cáo chi tiết tại: {report_path}")

    # Vẽ Confusion Matrix tự động thích ứng với số lượng lớp
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    fig_size = max(7, len(class_names) * 0.85)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='Nhãn thực tế (True Label)',
        xlabel='Nhãn dự đoán (Predicted Label)',
        title=f'Confusion Matrix (Test Accuracy: {accuracy * 100:.2f}%)',
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], 'd'),
                ha='center', va='center',
                color='white' if cm[i, j] > thresh else 'black',
                fontsize=9 if len(class_names) > 10 else 11,
            )

    plt.tight_layout()
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Đã lưu Ma trận nhầm lẫn (Confusion Matrix) tại: {cm_path}")


def main():
    tf.keras.utils.set_random_seed(SEED)

    print("=== BẮT ĐẦU QUY TRÌNH HUẤN LUYỆN PHÂN LOẠI RÁC CHUYÊN SÂU (MOBILENETV2) ===")
    inspect_and_validate_dataset(TRAIN_DIR, TEST_DIR)

    print("Đang khởi tạo Data Generators...")
    train_generator, validation_generator = create_data_generators(TRAIN_DIR, TEST_DIR)

    class_names = save_ordered_labels(train_generator.class_indices, LABELS_PATH)
    num_classes = len(class_names)
    class_weight_dict = compute_balanced_class_weights(train_generator, class_names)

    print(f"\nĐang xây dựng mô hình MobileNetV2 cho {num_classes} lớp...")
    model, base_model = build_mobilenetv2_model(num_classes)

    # ==========================================================
    # PHA 1: TRAIN CUSTOM HEAD (ĐÓNG BĂNG BASE MODEL)
    # ==========================================================
    print(f"\n=== PHA 1: HUẤN LUYỆN CUSTOM HEAD ({PHASE1_EPOCHS} EPOCHS, LR={PHASE1_LR}) ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    callbacks_p1 = create_callbacks(MODEL_SAVE_PATH, initial_threshold=None, patience_es=5, patience_rlr=2)
    history_p1 = model.fit(
        train_generator,
        epochs=PHASE1_EPOCHS,
        validation_data=validation_generator,
        class_weight=class_weight_dict,
        callbacks=callbacks_p1,
    )

    best_p1_val_acc = max(history_p1.history.get('val_accuracy', [0.0]))
    print(f"\nKết thúc Pha 1. Val Accuracy tốt nhất: {best_p1_val_acc * 100:.2f}%")

    # Nạp lại trọng số tốt nhất của Pha 1 trước khi bước vào Pha 2
    if os.path.exists(MODEL_SAVE_PATH):
        model.load_weights(MODEL_SAVE_PATH)

    # ==========================================================
    # PHA 2: FINE-TUNING CÁC LỚP SÂU CUỐI CỦA MOBILENETV2
    # ==========================================================
    print(f"\n=== PHA 2: FINE-TUNING CHUYÊN SÂU ({PHASE2_EPOCHS} EPOCHS, LR={PHASE2_LR}) ===")
    unfreeze_for_fine_tuning(base_model, FINE_TUNE_LAST_LAYERS)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    callbacks_p2 = create_callbacks(
        MODEL_SAVE_PATH,
        initial_threshold=best_p1_val_acc,
        patience_es=7,
        patience_rlr=3,
    )
    history_p2 = model.fit(
        train_generator,
        epochs=PHASE2_EPOCHS,
        validation_data=validation_generator,
        class_weight=class_weight_dict,
        callbacks=callbacks_p2,
    )

    # Nạp lại mô hình tốt nhất đã được lưu qua ModelCheckpoint để đánh giá chính xác
    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    print(f"\nMô hình tốt nhất đã được lưu tại: {MODEL_SAVE_PATH}")

    plot_training_history(history_p1, history_p2, HISTORY_CHART_PATH)
    evaluate_and_save_reports(best_model, validation_generator, class_names, REPORT_PATH, CONFUSION_MATRIX_PATH)
    print("\n=== HOÀN TẤT QUÁ TRÌNH HUẤN LUYỆN VÀ ĐÁNH GIÁ! ===")


if __name__ == '__main__':
    main()
