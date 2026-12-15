import ast
import io
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

app = FastAPI(title="AGRIGUARD Diagnostic API", version="5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

session = ort.InferenceSession("best.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

# Fallback alphabetical mapping matching Ultralytics training order
DEFAULT_CLASSES = {
    0: "Cabbage___Alternaria_leaf_spot",
    1: "Cabbage___healthy",
    2: "Potato___Early_blight",
    3: "Potato___Late_blight",
    4: "Potato___healthy",
    5: "Tomato___Early_blight",
    6: "Tomato___Late_blight",
    7: "Tomato___healthy",
}

def load_onnx_class_names(sess) -> dict:
    meta_names = sess.get_modelmeta().custom_metadata_map.get("names")
    if meta_names:
        try:
            parsed = ast.literal_eval(meta_names)
            if isinstance(parsed, dict) and len(parsed) == len(DEFAULT_CLASSES):
                return {int(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass
    return DEFAULT_CLASSES

CLASSES = load_onnx_class_names(session)

# Map Android crop_type values to model class prefixes
CROP_PREFIX_MAP = {
    "cabbage": "Cabbage___",
    "kobis": "Cabbage___",
    "kubis": "Cabbage___",
    "potato": "Potato___",
    "kentang": "Potato___",
    "tomato": "Tomato___",
}

DISEASE_INFO = {
    "Cabbage___Alternaria_leaf_spot": {
        "disease_name": {"en": "Cabbage Alternaria Leaf Spot", "bm": "Bintik Daun Alternaria Kobis"},
        "severity": {"en": "Moderate", "bm": "Sederhana"},
        "summary": {
            "en": "Fungal infection causing dark brown circular spots with target-like concentric rings on cabbage leaves.",
            "bm": "Jangkitan kulat yang menyebabkan bintik bulat perang gelap dengan lingkaran bersasar pada daun kobis."
        },
        "treatment_today": {
            "en": [
                "Remove and destroy heavily spotted outer leaves immediately.",
                "Avoid overhead watering late in the evening to keep foliage dry.",
                "Apply copper-based fungicide or chlorothalonil spray in dry weather."
            ],
            "bm": [
                "Buang dan musnahkan daun luar yang berbintik teruk dengan segera.",
                "Elakkan penyiraman dari atas pada lewat petang untuk kekalkan daun kering.",
                "Sembur racun kulat berasaskan kuprum atau chlorothalonil semasa cuaca kering."
            ]
        }
    },
    "Cabbage___healthy": {
        "disease_name": {"en": "Healthy Cabbage Plant", "bm": "Pokok Kobis Sihat"},
        "severity": {"en": "Healthy", "bm": "Sihat"},
        "summary": {
            "en": "Cabbage leaf is firm and healthy with no signs of fungal spots or rot.",
            "bm": "Daun kobis segar dan sihat tanpa tanda bintik kulat atau reput."
        },
        "treatment_today": {
            "en": [
                "Maintain steady watering at soil level.",
                "Check leaf undersides weekly for caterpillars and aphids."
            ],
            "bm": [
                "Kekalkan penyiraman berkala pada aras tanah.",
                "Periksa bahagian bawah daun setiap minggu untuk ulat dan kutu daun."
            ]
        }
    },
    "Potato___Early_blight": {
        "disease_name": {"en": "Potato Early Blight", "bm": "Hawar Awal Kentang"},
        "severity": {"en": "Moderate", "bm": "Sederhana"},
        "summary": {
            "en": "Fungal infection causing dark concentric spots on older leaves.",
            "bm": "Jangkitan kulat yang menyebabkan bintik-bintik gelap bulat pada daun tua."
        },
        "treatment_today": {
            "en": [
                "Remove and destroy infected lower leaves immediately.",
                "Avoid overhead irrigation to keep leaves dry.",
                "Apply copper-based fungicide spray if rainfall is not expected."
            ],
            "bm": [
                "Buang dan musnahkan daun bawah yang dijangkiti dengan segera.",
                "Elakkan penyiraman dari atas untuk memastikan daun sentiasa kering.",
                "Sembur racun kulat berasaskan kuprum jika hujan tidak dijangka."
            ]
        }
    },
    "Potato___Late_blight": {
        "disease_name": {"en": "Potato Late Blight", "bm": "Hawar Lewat Kentang"},
        "severity": {"en": "High / Critical", "bm": "Bahaya / Kritikal"},
        "summary": {
            "en": "Severe water-soaked lesions that can destroy crops rapidly in damp conditions.",
            "bm": "Luka basah teruk yang boleh memusnahkan tanaman dengan cepat dalam keadaan lembap."
        },
        "treatment_today": {
            "en": [
                "Isolate affected plants immediately.",
                "Apply systemic fungicide (e.g., Mancozeb) immediately.",
                "Do not harvest tubers during wet conditions to prevent rot spread."
            ],
            "bm": [
                "Asingkan tumbuhan yang terjejas dengan serta-merta.",
                "Sembur racun kulat sistemik (contoh: Mancozeb) dengan segera.",
                "Jangan dituai semasa keadaan basah untuk elak penyebaran reput."
            ]
        }
    },
    "Potato___healthy": {
        "disease_name": {"en": "Healthy Potato Plant", "bm": "Pokok Kentang Sihat"},
        "severity": {"en": "Healthy", "bm": "Sihat"},
        "summary": {
            "en": "Leaf appears healthy with no signs of fungal or bacterial infection.",
            "bm": "Daun kelihatan sihat tanpa sebarang tanda jangkitan kulat atau bakteria."
        },
        "treatment_today": {
            "en": [
                "Maintain regular watering at soil level.",
                "Continue standard fertilizer application schedule."
            ],
            "bm": [
                "Kekalkan penyiraman berkala pada aras tanah.",
                "Teruskan jadual pemupukan standard."
            ]
        }
    },
    "Tomato___Early_blight": {
        "disease_name": {"en": "Tomato Early Blight", "bm": "Hawar Awal Tomato"},
        "severity": {"en": "Moderate", "bm": "Sederhana"},
        "summary": {
            "en": "Fungal infection causing target-like dark spots with yellow halos on leaves.",
            "bm": "Jangkitan kulat yang menyebabkan bintik gelap bersasar dengan lingkaran kuning."
        },
        "treatment_today": {
            "en": [
                "Prune lower infected branches to improve air circulation.",
                "Apply copper-based fungicide spray in dry weather.",
                "Mulch soil to prevent fungal spores from splashing onto leaves."
            ],
            "bm": [
                "Pangkas dahan bawah yang dijangkiti untuk tingkatkan pengaliran udara.",
                "Sembur racun kulat berasaskan kuprum semasa cuaca kering.",
                "Lapiskan sungkupan tanah untuk elak spora kulat mericik ke daun."
            ]
        }
    },
    "Tomato___Late_blight": {
        "disease_name": {"en": "Tomato Late Blight", "bm": "Hawar Lewat Tomato"},
        "severity": {"en": "High / Critical", "bm": "Bahaya / Kritikal"},
        "summary": {
            "en": "Rapidly spreading water-soaked dark lesions affecting leaves and fruit stems.",
            "bm": "Luka gelap basah yang merebak pantas menjejaskan daun dan batang buah."
        },
        "treatment_today": {
            "en": [
                "Destroy infected tomato plants immediately to prevent field spread.",
                "Spray systemic fungicide (e.g., Chlorothalonil or Mancozeb).",
                "Ensure strict crop rotation for the next planting season."
            ],
            "bm": [
                "Musnahkan pokok tomato terjejas dengan segera untuk elak sebaran.",
                "Sembur racun kulat sistemik (contoh: Chlorothalonil atau Mancozeb).",
                "Pastikan penggiliran tanaman secara ketat untuk musim depan."
            ]
        }
    },
    "Tomato___healthy": {
        "disease_name": {"en": "Healthy Tomato Plant", "bm": "Pokok Tomato Sihat"},
        "severity": {"en": "Healthy", "bm": "Sihat"},
        "summary": {
            "en": "Tomato leaf surface is clean with vibrant green coloration and no lesions.",
            "bm": "Permukaan daun tomato sihat dengan warna hijau cerah tanpa sebarang luka."
        },
        "treatment_today": {
            "en": [
                "Maintain consistent drip irrigation.",
                "Apply balanced NPK fertilizer."
            ],
            "bm": [
                "Kekalkan penyiraman titis berkala.",
                "Gunakan baja NPK seimbang."
            ]
        }
    }
}

def preprocess_yolov8_cls(image_bytes: bytes, imgsz: int = 224) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    m = min(w, h)
    img = img.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
    img = img.resize((imgsz, imgsz), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)

def to_probabilities(raw_out: np.ndarray) -> np.ndarray:
    if np.all(raw_out >= 0.0) and np.isclose(float(np.sum(raw_out)), 1.0, atol=1e-2):
        return raw_out
    shifted = raw_out - np.max(raw_out)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)

def get_certainty_labels(confidence_pct: float):
    if confidence_pct >= 85.0:
        return {"en": "Very Certain", "bm": "Sangat Yakin"}
    elif confidence_pct >= 65.0:
        return {"en": "Likely", "bm": "Kemungkinan Besar"}
    else:
        return {"en": "Uncertain", "bm": "Tidak Pasti"}

@app.get("/")
def health_check():
    return {"status": "ok", "model_classes": CLASSES}

@app.post("/predict")
async def predict_leaf_disease(
    file: UploadFile = File(...),
    crop_type: str = Form("potato")
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

    image_bytes = await file.read()
    tensor = preprocess_yolov8_cls(image_bytes)

    raw_out = session.run(None, {input_name: tensor})[0][0]
    probs = to_probabilities(raw_out)

    crop_key = crop_type.strip().lower()
    prefix = CROP_PREFIX_MAP.get(crop_key)

    if prefix:
        crop_indices = [i for i, name in CLASSES.items() if name.startswith(prefix)]
    else:
        crop_indices = list(CLASSES.keys())

    crop_prob_mass = float(sum(probs[i] for i in crop_indices))
    top_idx = max(crop_indices, key=lambda i: float(probs[i]))
    top_class = CLASSES[top_idx]

    # Conditional probability P(Disease | Crop), guarded against wrong-crop or non-leaf photos
    if prefix and crop_prob_mass >= 0.35:
        confidence_pct = (float(probs[top_idx]) / crop_prob_mass) * 100.0
    else:
        confidence_pct = float(probs[top_idx]) * 100.0

    all_scores = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}
    print(f"CROP={crop_key} | MASS={crop_prob_mass:.3f} | TOP={top_class} ({confidence_pct:.1f}%) | SCORES={all_scores}")

    details = DISEASE_INFO[top_class]
    certainty = get_certainty_labels(confidence_pct)

    return {
        "raw_class": top_class,
        "selected_crop": crop_type,
        "confidence_score": round(confidence_pct, 2),
        "disease_name": details["disease_name"],
        "certainty_level": certainty,
        "severity": details["severity"],
        "summary": details["summary"],
        "treatment_today": details["treatment_today"]
    }
