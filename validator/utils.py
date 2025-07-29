import os
import cv2
import numpy as np
from PIL import Image, ImageStat
import mediapipe as mp
from transformers import CLIPProcessor, CLIPModel
from deepface import DeepFace
import pandas as pd
from dotenv import load_dotenv
import tensorflow as tf

# --- Initial Setup ---
load_dotenv()

# Load models once to improve performance
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

NSFW_MODEL_PATH = os.getenv("NSFW_MODEL_PATH", "validator/saved_model")
if os.path.exists(NSFW_MODEL_PATH):
    nsfw_model = tf.keras.models.load_model(NSFW_MODEL_PATH)
else:
    nsfw_model = None
    print(f"--- [WARNING] NSFW model not found at: {NSFW_MODEL_PATH}. Nudity check will be skipped.")

# --- Celebrity Detection Configuration ---
# IMPROVED: Using SFace model which is lightweight and accurate.
# The distance metric for SFace is cosine similarity, so a lower value means more similar.
CELEB_DB_PATH = os.getenv("CELEB_DB_PATH", "AgainstRules")
CELEB_THRESHOLD = float(os.getenv("CELEB_THRESHOLD", 0.593))  # Recommended threshold for SFace
CELEB_MODEL = "SFace"
CELEB_DETECTOR = "mtcnn"


# --- Validation Functions (No changes in the functions below until check_celebrity_similarity) ---

def check_dimensions(image_path, max_width=3000, max_height=3000):
    """Checks if the image dimensions are within the allowed limits."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            if width > max_width or height > max_height:
                return False, f"Rule 3 Violated: Image dimensions ({width}x{height}) exceed the maximum of {max_width}x{max_height} pixels."
            return True, "Dimensions are within limits."
    except Exception as e:
        return False, f"Technical Error: Could not verify image dimensions. Details: {str(e)}"


def check_file_size(image_path, max_size_mb=5):
    """Checks if the file size is within the allowed limit."""
    try:
        size_bytes = os.path.getsize(image_path)
        size_in_mb = size_bytes / (1024 * 1024)
        if size_in_mb > max_size_mb:
            return False, f"Rule 3 Violated: File size ({size_in_mb:.2f}MB) exceeds the maximum limit of {max_size_mb}MB."
        return True, "File size is acceptable."
    except Exception as e:
        return False, f"Technical Error: Could not verify file size. Details: {str(e)}"


def check_face_and_eye(image_path):
    """Performs multiple checks related to face detection, orientation, and features."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return False, ["Rule 1 Violated: The image file could not be read or is corrupted."]

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        face_detection = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        detection_results = face_detection.process(rgb_image)
        if not detection_results.detections:
            return False, ["Rule 1 Violated: A clear, visible face could not be detected."]
        if len(detection_results.detections) > 1:
            return False, ["Rule 2 Violated: More than one person was detected in the image."]

        face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                                    min_detection_confidence=0.5)
        mesh_results = face_mesh.process(rgb_image)
        if not mesh_results.multi_face_landmarks:
            return False, ["Rule 1 Violated: Facial features could not be analyzed clearly."]

        landmarks = mesh_results.multi_face_landmarks[0].landmark

        left_eye_top, left_eye_bottom = landmarks[386], landmarks[374]
        right_eye_top, right_eye_bottom = landmarks[159], landmarks[145]
        left_eye_openness = abs(left_eye_top.y - left_eye_bottom.y)
        right_eye_openness = abs(right_eye_top.y - right_eye_bottom.y)
        eye_open_threshold = 0.01
        if left_eye_openness < eye_open_threshold and right_eye_openness < eye_open_threshold:
            return False, ["Rule 1 Violated: Both eyes must be open and clearly visible."]

        left_cheek, right_cheek = landmarks[234], landmarks[454]
        dx = abs(left_cheek.x - right_cheek.x)
        dy = abs(left_cheek.y - right_cheek.y)
        if dx == 0 or (dy / dx) > 0.15:
            return False, ["Rule 1 Violated: The face must be oriented forward, looking towards the camera."]

        return True, ["All face and eye checks passed."]
    except Exception as e:
        return False, [f"Technical Error: An issue occurred during face analysis. Details: {str(e)}"]


def check_image_quality(image_path):
    """Checks for basic quality metrics like brightness and contrast."""
    try:
        img = Image.open(image_path).convert('L')
        stats = ImageStat.Stat(img)
        if stats.mean[0] < 40:
            return False, "Rule 3 Violated: The image is too dark."
        if stats.stddev[0] < 20:
            return False, "Rule 3 Violated: The image has very low contrast."
        return True, "Image quality is acceptable."
    except Exception as e:
        return False, f"Technical Error: Could not analyze image quality. Details: {str(e)}"


def detect_exaggerated_filters(image_path):
    """A simple check for overly saturated or artistic filters."""
    try:
        img = Image.open(image_path).convert('RGB')
        stddev = sum(ImageStat.Stat(img).stddev)
        if stddev > 200:
            return False, "Rule 4 Violated: Exaggerated artistic filters or effects were detected."
        return True, "No heavy filters detected."
    except Exception as e:
        return False, f"Technical Error: Could not analyze for filters. Details: {str(e)}"


# --- THIS IS THE UPDATED FUNCTION ---

# --- [اصلاح] تابع کمکی برای چاپ امن در کنسول ---
def safe_print(data):
    """
    داده‌ها را به صورت امن در کنسول چاپ می‌کند و کاراکترهای غیرقابل نمایش را جایگزین می‌کند.
    """
    try:
        # هر نوع داده‌ای را به رشته تبدیل می‌کند
        text_to_print = str(data)
        # رشته را با کدگذاری کنسول و با جایگزینی خطاها، آماده چاپ می‌کند
        encoded_text = text_to_print.encode(sys.stdout.encoding, errors='replace')
        safe_text = encoded_text.decode(sys.stdout.encoding)
        print(safe_text)
    except Exception:
        # در صورت بروز هر خطای دیگری، از یک نمایش امن استفاده می‌کند
        print(repr(data))

# --- تابع اصلی شما با استفاده از چاپ امن ---
def check_celebrity_similarity(image_path, db_path=CELEB_DB_PATH, threshold=CELEB_THRESHOLD):
    """
    بررسی می‌کند که آیا چهره با یک سلبریتی شناخته‌شده مطابقت دارد یا خیر.
    """
    try:
        if not os.path.exists(image_path):
            return False, [{"code": -1, "message_en": f"Technical Error: Image file not found at {image_path}."}]
        if not os.path.exists(db_path) or not os.listdir(db_path):
            safe_print(f"--- [INFO] Celebrity database not found or is empty at {db_path}. Skipping check.")
            return True, []

        safe_print(f"--- [DEBUG] Starting celebrity check for: {image_path}")
        safe_print(f"--- [DEBUG] Using Model: {CELEB_MODEL}, Detector: {CELEB_DETECTOR}, Threshold: {threshold}")

        found_dfs = DeepFace.find(
            img_path=image_path,
            db_path=db_path,
            model_name=CELEB_MODEL,
            detector_backend=CELEB_DETECTOR,
            enforce_detection=True,
            silent=True
        )

        # --- [اصلاح] استفاده از تابع چاپ امن ---
        safe_print(f"--- [DEBUG] DeepFace.find result: {found_dfs}")

        if found_dfs and isinstance(found_dfs, list):
            for df in found_dfs:
                if isinstance(df, pd.DataFrame) and not df.empty:
                    matches = df[df['distance'] <= threshold]
                    if not matches.empty:
                        best_match = matches.iloc[0]
                        # --- [اصلاح] استفاده از تابع چاپ امن ---
                        safe_print(
                            f"--- [DEBUG] Match FOUND! Best match: {best_match['identity']} with distance {best_match['distance']}")
                        return False, [{"code": 5, "message_en": "Rule 5 Violated: The image appears to be of a known public figure or celebrity."}]

        safe_print("--- [DEBUG] No celebrity match found below the threshold.")
        return True, []
    except ValueError as ve:
        # --- [اصلاح] استفاده از تابع چاپ امن ---
        safe_print(f"--- [DEBUG] ValueError during celebrity check: {ve}")
        if "Face could not be detected" in str(ve) or "cannot be aligned" in str(ve):
            return True, []
        return False, [{"code": -1, "message_en": f"Technical Error during celebrity check: {str(ve)}"}]
    except Exception as e:
        # --- [اصلاح] استفاده از تابع چاپ امن ---
        safe_print(f"--- [DEBUG] General Exception during celebrity check: {e}")
        return False, [{"code": -1, "message_en": f"Technical Error during celebrity check: {str(e)}"}]


def detect_prohibited_content(image_path, threshold=0.6):
    """Detects nudity or suggestive content using a pre-trained model."""
    if not nsfw_model:
        return True, ["NSFW check skipped as model is not loaded."]
    try:
        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        numpy_array = np.frombuffer(image_bytes, np.uint8)
        img_cv2 = cv2.imdecode(numpy_array, cv2.IMREAD_COLOR)

        if img_cv2 is None:
            return False, "Technical Error: Image could not be loaded for content analysis."

        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_array = np.expand_dims(img_resized / 255.0, axis=0)

        predictions = nsfw_model.predict(img_array, verbose=0)[0]
        nsfw_classes = ['drawings', 'hentai', 'neutral', 'porn', 'sexy']

        for cls, prob in zip(nsfw_classes, predictions):
            if cls in ['porn', 'sexy', 'hentai'] and prob >= threshold:
                return False, f"Rule 6 Violated: Prohibited content ({cls}) was detected in the image."

        return True, "No prohibited content detected."
    except Exception as e:
        return False, f"Technical Error during content analysis: {str(e)}"


def detect_violence(image_path, threshold=0.75):
    """Detects violent content using CLIP model."""
    try:
        image = Image.open(image_path).convert("RGB")
        texts = ["a photo of graphic violence, weapons, or blood", "a normal, peaceful portrait of a person"]

        inputs = clip_processor(text=texts, images=image, return_tensors="pt", padding=True)
        outputs = clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1).detach().numpy()[0]

        if probs[0] > threshold:
            return False, "Rule 6 Violated: The image appears to contain violent content, weapons, or gore."
        return True, "No violent content detected."
    except Exception as e:
        return False, f"Technical Error during violence detection: {str(e)}"


def translate_to_tr(english_message):
    """Translates known English violation messages to Turkish."""
    english_message = english_message.lower()
    if "dimensions" in english_message:
        return "Görüntü boyutları izin verilen sınırı aşıyor."
    if "file size" in english_message:
        return "Dosya boyutu izin verilen sınırı aşıyor."
    if "more than one person" in english_message:
        return "Fotoğrafta birden fazla kişi tespit edildi."
    if "face could not be detected" in english_message:
        return "Resimde net bir yüz tespit edilemedi."
    if "eyes must be open" in english_message:
        return "Her iki göz de açık ve net bir şekilde görünür olmalıdır."
    if "face must be oriented forward" in english_message:
        return "Yüz kameraya dönük olmalıdır."
    if "too dark" in english_message:
        return "Görüntü çok karanlık."
    if "low contrast" in english_message:
        return "Görüntünün kontrastı çok düşük."
    if "exaggerated artistic filters" in english_message:
        return "Aşırı sanatsal filtreler veya efektler algılandı."
    if "public figure or celebrity" in english_message:
        return "Resmin tanınmış bir kişiye veya ünlüye ait olduğu görülüyor."
    if "prohibited content" in english_message:
        return "Yasaklanmış içerik (çıplaklık vb.) tespit edildi."
    if "violent content" in english_message:
        return "Görüntüde şiddet içeren içerik, silah veya kan görünüyor."
    if "technical error" in english_message:
        return "Teknik bir hata oluştu. Lütfen tekrar deneyin."
    return "Kural ihlali tespit edildi."


def validate_image(image_path):
    """
    Runs all local validators and formats the output to match the legacy API structure.
    """
    if not os.path.exists(image_path):
        return {"validation_result": {"status": "error", "reasons": [
            {"code": -1, "message_en": "File could not be processed.", "message_tr": "Dosya işlenemedi."}]}}

    checks = [
        check_dimensions, check_file_size, check_face_and_eye,
        check_image_quality, detect_exaggerated_filters, check_celebrity_similarity,
        detect_prohibited_content, detect_violence
    ]
    violated_reasons = []

    rule_mapping = {
        'check_dimensions': 3, 'check_file_size': 3, 'check_face_and_eye': [1, 2],
        'check_image_quality': 3, 'detect_exaggerated_filters': 4, 'check_celebrity_similarity': 5,
        'detect_prohibited_content': 6, 'detect_violence': 6
    }

    for func in checks:
        try:
            passed, messages = func(image_path)
            if passed:
                continue

            if not isinstance(messages, list): messages = [messages]

            for msg in messages:
                clean_msg = msg.strip()
                rule_code_in_msg = None
                if clean_msg.lower().startswith('rule'):
                    try:
                        rule_code_in_msg = int(clean_msg.split()[1])
                    except (ValueError, IndexError):
                        pass

                default_codes = rule_mapping.get(func.__name__, [0])
                final_code = rule_code_in_msg if rule_code_in_msg is not None else default_codes[0] if isinstance(
                    default_codes, list) else default_codes

                if not any(d.get('code') == final_code for d in violated_reasons):
                    violated_reasons.append({
                        "code": final_code,
                        "message_en": clean_msg,
                        "message_tr": translate_to_tr(clean_msg)
                    })
        except Exception as e:
            if not any(d.get('code') == -1 for d in violated_reasons):
                violated_reasons.append(
                    {"code": -1, "message_en": f"A critical error occurred during validation: {str(e)}",
                     "message_tr": "Doğrulama sırasında kritik bir hata oluştu."})

    final_status = "rejected" if violated_reasons else "approved"
    return {"validation_result": {"status": final_status, "reasons": violated_reasons}}

