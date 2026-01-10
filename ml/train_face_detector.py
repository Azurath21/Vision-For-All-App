import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from pathlib import Path
import json
from datetime import datetime
import cv2
import urllib.request
import zipfile

CONFIG = {
    "input_size": 128,
    "batch_size": 32,
    "epochs": 30,
    "learning_rate": 0.001,
    "num_anchors": 3,
    "grid_sizes": [32, 16, 8],
    "confidence_threshold": 0.5,
    "nms_iou_threshold": 0.3,
    "max_detections": 10,
}
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
ANCHOR_RATIOS = [0.8, 1.0, 1.2]
ANCHOR_SCALES = [0.1, 0.2, 0.4]
WIDER_FACE_URLS = {
    'train_images': 'https://huggingface.co/datasets/wider_face/resolve/main/data/WIDER_train.zip',
    'val_images': 'https://huggingface.co/datasets/wider_face/resolve/main/data/WIDER_val.zip', 
    'annotations': 'http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip'
}

def download_file(url, dest_path, desc="Downloading"):
    if dest_path.exists():
        print(f"  {dest_path.name} already exists, skipping.")
        return True
    print(f"  {desc}: {url}")
    try:
        def progress_hook(count, block_size, total_size):
            if total_size > 0:
                percent = int(count * block_size * 100 / total_size)
                mb_done = count * block_size / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                sys.stdout.write(f"\r    {percent}% ({mb_done:.1f}/{mb_total:.1f} MB)")
                sys.stdout.flush()
        urllib.request.urlretrieve(url, dest_path, progress_hook)
        print()
        return True
    except Exception as e:
        print(f"\n  Failed: {e}")
        return False

def parse_wider_annotations(anno_path):
    annotations = {}
    with open(anno_path, 'r') as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        img_path = lines[i].strip()
        i += 1
        if i >= len(lines):
            break
        num_faces = int(lines[i].strip())
        i += 1
        boxes = []
        for _ in range(max(1, num_faces)):
            if i >= len(lines):
                break
            parts = lines[i].strip().split()
            i += 1
            if len(parts) >= 4 and num_faces > 0:
                x, y, w, h = map(int, parts[:4])
                if w > 0 and h > 0:
                    boxes.append([x, y, w, h])
        annotations[img_path] = boxes
    return annotations

def load_wider_face_dataset(max_train=3000, max_val=500):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    wider_dir = DATA_DIR / "wider_face"
    wider_dir.mkdir(exist_ok=True)
    print("\nWIDER FACE Dataset")
    print("==================")
    print("Source: http://shuoyang1213.me/WIDERFACE/")
    print("32,203 images with 393,703 labeled face bounding boxes")
    print()
    anno_zip = wider_dir / "wider_face_split.zip"
    if not download_file(WIDER_FACE_URLS['annotations'], anno_zip, "Downloading annotations"):
        print("Failed to download annotations. Using synthetic fallback.")
        return None, None, None
    anno_dir = wider_dir / "wider_face_split"
    if not anno_dir.exists():
        print("  Extracting annotations...")
        with zipfile.ZipFile(anno_zip, 'r') as z:
            z.extractall(wider_dir)
    train_anno_file = anno_dir / "wider_face_train_bbx_gt.txt"
    val_anno_file = anno_dir / "wider_face_val_bbx_gt.txt"
    if not train_anno_file.exists() or not val_anno_file.exists():
        print(f"  Annotation files not found. Expected:")
        print(f"    {train_anno_file}")
        print(f"    {val_anno_file}")
        return None, None, None
    print("  Parsing annotations...")
    train_annos = parse_wider_annotations(train_anno_file)
    val_annos = parse_wider_annotations(val_anno_file)
    print(f"    Train: {len(train_annos)} images")
    print(f"    Val: {len(val_annos)} images")
    train_zip = wider_dir / "WIDER_train.zip"
    val_zip = wider_dir / "WIDER_val.zip"
    train_downloaded = download_file(WIDER_FACE_URLS['train_images'], train_zip, "Downloading train images (~1.5GB)")
    val_downloaded = download_file(WIDER_FACE_URLS['val_images'], val_zip, "Downloading val images (~0.4GB)")
    train_img_dir = wider_dir / "WIDER_train" / "images"
    val_img_dir = wider_dir / "WIDER_val" / "images"
    if train_downloaded and train_zip.exists() and not train_img_dir.exists():
        print("  Extracting train images...")
        with zipfile.ZipFile(train_zip, 'r') as z:
            z.extractall(wider_dir)
    if val_downloaded and val_zip.exists() and not val_img_dir.exists():
        print("  Extracting val images...")
        with zipfile.ZipFile(val_zip, 'r') as z:
            z.extractall(wider_dir)
    def build_dataset(annos, img_base_dir, max_samples):
        data = []
        for img_rel_path, boxes in annos.items():
            if len(data) >= max_samples:
                break
            img_path = img_base_dir / img_rel_path
            if img_path.exists() and len(boxes) > 0:
                data.append((str(img_path), boxes))
        return data
    train_data = []
    val_data = []
    if train_img_dir.exists():
        train_data = build_dataset(train_annos, train_img_dir, max_train)
        print(f"  Loaded {len(train_data)} training samples")
    if val_img_dir.exists():
        val_data = build_dataset(val_annos, val_img_dir, max_val)
        print(f"  Loaded {len(val_data)} validation samples")
    if len(train_data) == 0:
        print("\n  Images not available. Using synthetic face data instead.")
        return None, None, None
    info = {
        'train_samples': len(train_data),
        'val_samples': len(val_data),
        'source': 'WIDER FACE',
        'url': 'http://shuoyang1213.me/WIDERFACE/'
    }
    return train_data, val_data, info

def generate_synthetic_face_data(num_samples=2000):
    print("\nGenerating synthetic face detection data...")
    data = []
    for i in range(num_samples):
        img_size = 256
        img = np.random.randint(100, 200, (img_size, img_size, 3), dtype=np.uint8)
        num_faces = np.random.randint(1, 4)
        boxes = []
        for _ in range(num_faces):
            face_size = np.random.randint(40, 120)
            x = np.random.randint(0, img_size - face_size)
            y = np.random.randint(0, img_size - face_size)
            cx, cy = x + face_size // 2, y + face_size // 2
            axes = (face_size // 2 - 5, int(face_size // 2 * 1.2))
            skin = (np.random.randint(180, 240), np.random.randint(140, 200), np.random.randint(100, 160))
            cv2.ellipse(img, (cx, cy), axes, 0, 0, 360, skin, -1)
            eye_y = cy - face_size // 6
            eye_offset = face_size // 5
            cv2.circle(img, (cx - eye_offset, eye_y), face_size // 12, (50, 50, 50), -1)
            cv2.circle(img, (cx + eye_offset, eye_y), face_size // 12, (50, 50, 50), -1)
            mouth_y = cy + face_size // 4
            cv2.ellipse(img, (cx, mouth_y), (face_size // 6, face_size // 12), 0, 0, 180, (150, 100, 100), -1)
            boxes.append([x, y, face_size, face_size])
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        data.append((img, boxes))
        if (i + 1) % 500 == 0:
            print(f"  Generated {i + 1}/{num_samples}")
    print(f"Generated {len(data)} synthetic samples")
    return data

def preprocess_sample_from_path(img_path, boxes, input_size=128, max_boxes=50):
    if isinstance(img_path, str):
        img = cv2.imread(img_path)
        if img is None:
            return None, None, 0
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = img_path
    orig_h, orig_w = img.shape[:2]
    img = cv2.resize(img, (input_size, input_size))
    img = img.astype(np.float32) / 255.0
    norm_boxes = []
    for box in boxes:
        x, y, w, h = box
        x1 = x / orig_w
        y1 = y / orig_h
        x2 = (x + w) / orig_w
        y2 = (y + h) / orig_h
        x1 = np.clip(x1, 0, 1)
        y1 = np.clip(y1, 0, 1)
        x2 = np.clip(x2, 0, 1)
        y2 = np.clip(y2, 0, 1)
        if (x2 - x1) > 0.01 and (y2 - y1) > 0.01:
            norm_boxes.append([x1, y1, x2, y2])
    num_boxes = min(len(norm_boxes), max_boxes)
    while len(norm_boxes) < max_boxes:
        norm_boxes.append([0, 0, 0, 0])
    norm_boxes = norm_boxes[:max_boxes]
    return img, np.array(norm_boxes, dtype=np.float32), num_boxes

def create_data_generator(data, input_size, batch_size, is_training=True):
    indices = list(range(len(data)))
    while True:
        if is_training:
            np.random.shuffle(indices)
        for start_idx in range(0, len(indices), batch_size):
            batch_indices = indices[start_idx:start_idx + batch_size]
            batch_images = []
            batch_boxes = []
            batch_num_boxes = []
            for idx in batch_indices:
                img_path_or_arr, boxes = data[idx]
                img, norm_boxes, num = preprocess_sample_from_path(
                    img_path_or_arr, boxes, input_size
                )
                if img is not None:
                    batch_images.append(img)
                    batch_boxes.append(norm_boxes)
                    batch_num_boxes.append(num)
            if len(batch_images) > 0:
                yield (
                    np.array(batch_images),
                    np.array(batch_boxes),
                    np.array(batch_num_boxes)
                )

def build_feature_extractor(input_shape):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, strides=2, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    def dsconv_block(x, filters, stride=1):
        x = layers.DepthwiseConv2D(3, strides=stride, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 1, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        return x
    x = dsconv_block(x, 64, stride=2)
    x = dsconv_block(x, 64, stride=1)
    out_32 = x
    x = dsconv_block(x, 128, stride=2)
    x = dsconv_block(x, 128, stride=1)
    out_16 = x
    x = dsconv_block(x, 256, stride=2)
    x = dsconv_block(x, 256, stride=1)
    out_8 = x
    return Model(inputs, [out_32, out_16, out_8], name='backbone')

def build_detection_head(num_anchors=3):
    def head(feature_map, name_prefix):
        x = layers.Conv2D(128, 3, padding='same', activation='relu',
                         name=f'{name_prefix}_conv1')(feature_map)
        x = layers.Conv2D(num_anchors * 5, 1, padding='same',
                         name=f'{name_prefix}_output')(x)
        return x
    return head

def build_face_detector(input_shape=(128, 128, 3), num_anchors=3):
    inputs = layers.Input(shape=input_shape, name='image_input')
    backbone = build_feature_extractor(input_shape)
    feat_32, feat_16, feat_8 = backbone(inputs)
    head_fn = build_detection_head(num_anchors)
    det_32 = head_fn(feat_32, 'det_32')
    det_16 = head_fn(feat_16, 'det_16')
    det_8 = head_fn(feat_8, 'det_8')
    model = Model(inputs, [det_32, det_16, det_8], name='FaceDetector')
    return model

def generate_anchors(grid_size, anchor_scales, anchor_ratios, input_size):
    anchors = []
    cell_size = input_size / grid_size
    for i in range(grid_size):
        for j in range(grid_size):
            cx = (j + 0.5) * cell_size / input_size
            cy = (i + 0.5) * cell_size / input_size
            for scale, ratio in zip(anchor_scales, anchor_ratios):
                w = scale * ratio
                h = scale / ratio
                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2
                anchors.append([x1, y1, x2, y2])
    return np.array(anchors, dtype=np.float32)

def compute_iou(boxes1, boxes2):
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / (union + 1e-7)

def encode_targets(gt_boxes, num_boxes, anchors, num_anchors, grid_size):
    batch_size = gt_boxes.shape[0]
    num_cells = grid_size * grid_size
    total_anchors = num_cells * num_anchors
    targets = np.zeros((batch_size, grid_size, grid_size, num_anchors * 5), dtype=np.float32)
    for b in range(batch_size):
        valid_boxes = gt_boxes[b, :num_boxes[b]]
        if len(valid_boxes) == 0:
            continue
        ious = compute_iou(anchors, valid_boxes)
        best_iou = np.max(ious, axis=1)
        best_gt_idx = np.argmax(ious, axis=1)
        for anchor_idx in range(len(anchors)):
            cell_idx = anchor_idx // num_anchors
            anchor_in_cell = anchor_idx % num_anchors
            grid_y = cell_idx // grid_size
            grid_x = cell_idx % grid_size
            if best_iou[anchor_idx] > 0.5:
                gt_box = valid_boxes[best_gt_idx[anchor_idx]]
                anchor_box = anchors[anchor_idx]
                gt_cx = (gt_box[0] + gt_box[2]) / 2
                gt_cy = (gt_box[1] + gt_box[3]) / 2
                gt_w = gt_box[2] - gt_box[0]
                gt_h = gt_box[3] - gt_box[1]
                anchor_cx = (anchor_box[0] + anchor_box[2]) / 2
                anchor_cy = (anchor_box[1] + anchor_box[3]) / 2
                anchor_w = anchor_box[2] - anchor_box[0]
                anchor_h = anchor_box[3] - anchor_box[1]
                tx = (gt_cx - anchor_cx) / (anchor_w + 1e-7)
                ty = (gt_cy - anchor_cy) / (anchor_h + 1e-7)
                tw = np.log(gt_w / (anchor_w + 1e-7) + 1e-7)
                th = np.log(gt_h / (anchor_h + 1e-7) + 1e-7)
                idx = anchor_in_cell * 5
                targets[b, grid_y, grid_x, idx:idx+4] = [tx, ty, tw, th]
                targets[b, grid_y, grid_x, idx+4] = 1.0
    return targets

class FaceDetectionLoss(keras.losses.Loss):
    def __init__(self, num_anchors=3, **kwargs):
        super().__init__(**kwargs)
        self.num_anchors = num_anchors
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)
        self.mse = keras.losses.MeanSquaredError()
    def call(self, y_true, y_pred):
        batch_size = tf.shape(y_true)[0]
        total_loss = 0.0
        for i in range(self.num_anchors):
            idx = i * 5
            true_box = y_true[..., idx:idx+4]
            pred_box = y_pred[..., idx:idx+4]
            true_conf = y_true[..., idx+4:idx+5]
            pred_conf = y_pred[..., idx+4:idx+5]
            obj_mask = true_conf
            box_loss = tf.reduce_sum(obj_mask * tf.square(true_box - pred_box))
            box_loss = box_loss / (tf.reduce_sum(obj_mask) + 1e-7)
            conf_loss = self.bce(true_conf, pred_conf)
            total_loss += box_loss * 5.0 + conf_loss
        return total_loss / self.num_anchors

class FaceDetectorTrainer:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.anchors = {}
        for grid_size in config['grid_sizes']:
            self.anchors[grid_size] = generate_anchors(
                grid_size,
                ANCHOR_SCALES,
                ANCHOR_RATIOS,
                config['input_size']
            )
    def build_model(self):
        self.model = build_face_detector(
            input_shape=(self.config['input_size'], self.config['input_size'], 3),
            num_anchors=self.config['num_anchors']
        )
        losses = [FaceDetectionLoss(self.config['num_anchors']) for _ in range(3)]
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss=losses
        )
        return self.model
    def prepare_batch_np(self, images, boxes, num_boxes):
        targets = []
        for grid_size in self.config['grid_sizes']:
            target = encode_targets(
                boxes, num_boxes,
                self.anchors[grid_size],
                self.config['num_anchors'],
                grid_size
            )
            targets.append(target)
        return images, targets
    def train_with_generator(self, train_gen, val_gen, train_steps, val_steps, epochs):
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 10
        history = {'loss': [], 'val_loss': []}
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            train_losses = []
            for batch_idx in range(train_steps):
                images, boxes, num_boxes = next(train_gen)
                images_np, targets = self.prepare_batch_np(images, boxes, num_boxes)
                loss = self.model.train_on_batch(images_np, targets)
                if isinstance(loss, list):
                    loss = sum(loss)
                train_losses.append(loss)
                if batch_idx % 20 == 0:
                    print(f"  Batch {batch_idx}/{train_steps}, Loss: {np.mean(train_losses):.4f}")
            avg_train_loss = np.mean(train_losses)
            history['loss'].append(avg_train_loss)
            val_losses = []
            for _ in range(val_steps):
                images, boxes, num_boxes = next(val_gen)
                images_np, targets = self.prepare_batch_np(images, boxes, num_boxes)
                loss = self.model.evaluate(images_np, targets, verbose=0)
                if isinstance(loss, list):
                    loss = sum(loss)
                val_losses.append(loss)
            avg_val_loss = np.mean(val_losses) if val_losses else float('inf')
            history['val_loss'].append(avg_val_loss)
            print(f"  Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                self.model.save(str(MODEL_DIR / "face_detector_best.keras"))
                print(f"  Saved best model (val_loss: {best_val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break
        return history

def decode_predictions(predictions, anchors, confidence_threshold=0.5):
    all_boxes = []
    all_scores = []
    for pred, (grid_size, anchor_set) in zip(predictions, anchors.items()):
        batch_size = pred.shape[0]
        num_anchors = pred.shape[-1] // 5
        for b in range(batch_size):
            for i in range(grid_size):
                for j in range(grid_size):
                    for a in range(num_anchors):
                        idx = a * 5
                        tx, ty, tw, th = pred[b, i, j, idx:idx+4]
                        conf = tf.sigmoid(pred[b, i, j, idx+4]).numpy()
                        if conf < confidence_threshold:
                            continue
                        anchor_idx = (i * grid_size + j) * num_anchors + a
                        if anchor_idx >= len(anchor_set):
                            continue
                        anchor = anchor_set[anchor_idx]
                        anchor_cx = (anchor[0] + anchor[2]) / 2
                        anchor_cy = (anchor[1] + anchor[3]) / 2
                        anchor_w = anchor[2] - anchor[0]
                        anchor_h = anchor[3] - anchor[1]
                        cx = tx * anchor_w + anchor_cx
                        cy = ty * anchor_h + anchor_cy
                        w = np.exp(tw) * anchor_w
                        h = np.exp(th) * anchor_h
                        x1 = cx - w / 2
                        y1 = cy - h / 2
                        x2 = cx + w / 2
                        y2 = cy + h / 2
                        all_boxes.append([x1, y1, x2, y2])
                        all_scores.append(conf)
    return np.array(all_boxes), np.array(all_scores)

def non_max_suppression(boxes, scores, iou_threshold=0.3, max_detections=10):
    if len(boxes) == 0:
        return [], []
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order) > 0 and len(keep) < max_detections:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        remaining = order[1:]
        ious = compute_iou(boxes[i:i+1], boxes[remaining])[0]
        order = remaining[ious < iou_threshold]
    return boxes[keep], scores[keep]

def evaluate_model_generator(model, val_gen, trainer, num_batches=10):
    print("\nEvaluating model...")
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    sample_count = 0
    for batch_idx in range(num_batches):
        images, boxes, num_boxes = next(val_gen)
        predictions = model.predict(images, verbose=0)
        batch_size = images.shape[0]
        for b in range(batch_size):
            batch_preds = [p[b:b+1] for p in predictions]
            pred_boxes, pred_scores = decode_predictions(
                batch_preds, trainer.anchors,
                confidence_threshold=0.3
            )
            if len(pred_boxes) > 0:
                pred_boxes, pred_scores = non_max_suppression(
                    pred_boxes, pred_scores,
                    iou_threshold=0.3
                )
            n = int(num_boxes[b])
            gt_boxes = boxes[b, :n]
            matched_gt = set()
            for pred_box in pred_boxes:
                if len(gt_boxes) == 0:
                    false_positives += 1
                    continue
                ious = compute_iou(pred_box.reshape(1, 4), gt_boxes)[0]
                best_iou_idx = np.argmax(ious)
                best_iou = ious[best_iou_idx]
                if best_iou > 0.5 and best_iou_idx not in matched_gt:
                    true_positives += 1
                    matched_gt.add(best_iou_idx)
                else:
                    false_positives += 1
            false_negatives += len(gt_boxes) - len(matched_gt)
            sample_count += 1
    precision = true_positives / (true_positives + false_positives + 1e-7)
    recall = true_positives / (true_positives + false_negatives + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    results = {
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'true_positives': int(true_positives),
        'false_positives': int(false_positives),
        'false_negatives': int(false_negatives),
        'samples_evaluated': sample_count
    }
    print(f"\nResults on {sample_count} samples:")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall: {recall:.3f}")
    print(f"  F1 Score: {f1:.3f}")
    return results

def main():
    print("=" * 60)
    print("FACE DETECTION CNN - TRAINING FROM SCRATCH")
    print("=" * 60)
    print(f"\nData Source: WIDER FACE Dataset")
    print(f"  - Website: http://shuoyang1213.me/WIDERFACE/")
    print(f"  - 32,203 images, 393,703 labeled faces")
    print(f"  - Bounding box annotations")
    print()
    print("[1/4] Loading WIDER FACE dataset...")
    train_data, val_data, info = load_wider_face_dataset(max_train=3000, max_val=500)
    if train_data is None:
        print("\nUsing synthetic face data (download failed)")
        synthetic_data = generate_synthetic_face_data(2500)
        train_data = synthetic_data[:2000]
        val_data = synthetic_data[2000:]
        info = {
            'train_samples': len(train_data),
            'val_samples': len(val_data),
            'source': 'Synthetic',
            'url': 'Generated locally'
        }
    print("\n[2/4] Preparing data pipeline...")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")
    train_gen = create_data_generator(
        train_data,
        CONFIG['input_size'],
        CONFIG['batch_size'],
        is_training=True
    )
    val_gen = create_data_generator(
        val_data,
        CONFIG['input_size'],
        CONFIG['batch_size'],
        is_training=False
    )
    train_steps = len(train_data) // CONFIG['batch_size']
    val_steps = max(1, len(val_data) // CONFIG['batch_size'])
    print("\n[3/4] Building and training model...")
    trainer = FaceDetectorTrainer(CONFIG)
    model = trainer.build_model()
    model.summary()
    history = trainer.train_with_generator(
        train_gen, val_gen, 
        train_steps, val_steps,
        CONFIG['epochs']
    )
    print("\n[4/4] Evaluating model...")
    try:
        model = keras.models.load_model(
            str(MODEL_DIR / "face_detector_best.keras"),
            custom_objects={'FaceDetectionLoss': FaceDetectionLoss}
        )
    except:
        pass
    val_gen_eval = create_data_generator(
        val_data,
        CONFIG['input_size'],
        CONFIG['batch_size'],
        is_training=False
    )
    results = evaluate_model_generator(model, val_gen_eval, trainer, num_batches=val_steps)
    results['config'] = CONFIG
    results['timestamp'] = datetime.now().isoformat()
    results['data_source'] = info
    with open(MODEL_DIR / "face_detector_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Model saved to: {MODEL_DIR / 'face_detector_best.keras'}")
    print(f"Results saved to: {MODEL_DIR / 'face_detector_results.json'}")
    return model, results
if __name__ == "__main__":
    model, results = main()