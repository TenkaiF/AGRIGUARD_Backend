import ast
import io
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

app = FastAPI(title="AGRIGUARD Specialist Diagnostic API", version="6.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Keep ONNX Runtime thread and RAM footprint low on Render free tier
sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 1
sess_opts.inter_op_num_threads = 1

MODEL_CONFIG = {
    "potato": {
        "path": "potato.onnx",
        "fallback_classes": {
            0: "Potato___Early_blight",
            1: "Potato___Late_blight",
            2: "Potato___healthy",
        },
    },
    "tomato": {
        "path": "tomato.onnx",
        "fallback_classes": {
            0: "Tomato___Early_blight",
            1: "Tomato___Late_blight",
            2: "Tomato___healthy",
        },
    },
    "cabbage": {
        "path": "cabbage.onnx",
        "fallback_classes": {
            0: "Cabbage___Alternaria_leaf_spot",
            1: "Cabbage___healthy",
        },
    },
}

CROP_ALIAS_MAP = {
    "potato": "potato",
    "kentang": "potato",
    "tomato": "tomato",
    "cabbage": "cabbage",
    "kobis": "cabbage",
    "kubis": "cabbage",
}

def load_specialist(path: str, fallback: dict) -> dict:
    sess = ort.InferenceSession(path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    classes = fallback
    meta_names = sess.get_modelmeta().custom_metadata_map.get("names")
    if meta_names:
        try:
            parsed = ast.literal_eval(meta_names)
            if isinstance(parsed, dict) and len(parsed) == len(fallback):
                classes = {int(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass
    return {"session": sess, "input_name": in_name, "classes": classes}

SPECIALISTS = {
    crop: load_specialist(cfg["path"], cfg["fallback_classes"])
    for crop, cfg in MODEL_CONFIG.items()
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
    return {
        "status": "ok",
        "architecture": "crop_routed_specialists",
        "models": {crop: cfg["classes"] for crop, cfg in SPECIALISTS.items()},
    }

@app.post("/predict")
async def predict_leaf_disease(
    file: UploadFile = File(...),
    crop_type: str = Form("potato")
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

    crop_key = CROP_ALIAS_MAP.get(crop_type.strip().lower())
    if not crop_key:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported crop_type '{crop_type}'. Use potato, tomato, or cabbage."
        )

    specialist = SPECIALISTS[crop_key]
    classes = specialist["classes"]

    image_bytes = await file.read()
    tensor = preprocess_yolov8_cls(image_bytes)

    raw_out = specialist["session"].run(None, {specialist["input_name"]: tensor})[0][0]
    probs = to_probabilities(raw_out)

    top_idx = int(np.argmax(probs))
    top_class = classes[top_idx]
    confidence_pct = float(probs[top_idx]) * 100.0

    all_scores = {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))}
    print(f"ROUTER={crop_key} | TOP={top_class} ({confidence_pct:.1f}%) | SCORES={all_scores}")

    details = DISEASE_INFO[top_class]
    certainty = get_certainty_labels(confidence_pct)

    return {
        "raw_class": top_class,
        "selected_crop": crop_key,
        "confidence_score": round(confidence_pct, 2),
        "disease_name": details["disease_name"],
        "certainty_level": certainty,
        "severity": details["severity"],
        "summary": details["summary"],
        "treatment_today": details["treatment_today"]
    }
