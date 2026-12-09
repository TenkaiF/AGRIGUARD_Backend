from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
from PIL import Image
import io

app = FastAPI(title="AGRIGUARD API", version="3.6")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load lightweight ONNX model session
session = ort.InferenceSession("best.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# 8-Class Mapping matching dataset structure
CLASSES = {
    0: "Potato___Early_blight",
    1: "Potato___Late_blight",
    2: "Potato___healthy",
    3: "Tomato___Early_blight",
    4: "Tomato___Late_blight",
    5: "Tomato___healthy",
    6: "Sawi___Leaf_spot",
    7: "Sawi___healthy"
}

DISEASE_INFO = {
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
            "en": ["Maintain consistent drip irrigation.", "Apply balanced NPK fertilizer."],
            "bm": ["Kekalkan penyiraman titis berkala.", "Gunakan baja NPK seimbang."]
        }
    },
    "Sawi___Leaf_spot": {
        "disease_name": {"en": "Sawi Black Spot / Leaf Spot", "bm": "Bintik Hitam Daun Sawi"},
        "severity": {"en": "Moderate", "bm": "Sederhana"},
        "summary": {
            "en": "Fungal spot disease causing circular brown/black lesions on mustard greens.",
            "bm": "Penyakit bintik kulat yang menyebabkan luka bulat coklat/hitam pada daun sawi."
        },
        "treatment_today": {
            "en": [
                "Harvest outer affected leaves to limit fungal spread.",
                "Avoid late evening overhead watering.",
                "Apply organic bio-fungicide or neem oil solution."
            ],
            "bm": [
                "Tuai daun luar yang terjejas untuk hadkan sebaran kulat.",
                "Elakkan penyiraman dari atas pada lewat petang.",
                "Gunakan racun kulat bio-organik atau larutan minyak mambu (neem)."
            ]
        }
    },
    "Sawi___healthy": {
        "disease_name": {"en": "Healthy Sawi Plant", "bm": "Pokok Sawi Sihat"},
        "severity": {"en": "Healthy", "bm": "Sihat"},
        "summary": {
            "en": "Mustard green leaf is crisp and healthy without bacterial/fungal spots.",
            "bm": "Daun sawi segar dan sihat tanpa bintik bakteria atau kulat."
        },
        "treatment_today": {
            "en": ["Provide adequate sunlight and soil moisture.", "Monitor for flea beetles."],
            "bm": ["Sediakan cahaya matahari dan kelembapan tanah cukup.", "Pantau kumbang lompat."]
        }
    }
}

def get_certainty_labels(confidence_pct: float):
    # Calibrated for ONNX multi-class output distributions
    if confidence_pct >= 40.0:
        return {"en": "Very Certain", "bm": "Sangat Yakin"}
    elif confidence_pct >= 25.0:
        return {"en": "Likely", "bm": "Kemungkinan Besar"}
    else:
        return {"en": "Uncertain", "bm": "Tidak Pasti"}

@app.get("/")
def root():
    return {"status": "AGRIGUARD Cloud API Active"}

@app.post("/predict")
async def predict_leaf_disease(
    file: UploadFile = File(...),
    crop_type: str = Form("potato")
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")
    
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # 1. Resize image
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    
    # 2. Convert to float32 array scaled to [0.0, 1.0]
    img_np = np.array(image, dtype=np.float32) / 255.0
    
    # 3. Transpose HWC [224, 224, 3] -> CHW [3, 224, 224] & Add Batch Dimension [1, 3, 224, 224]
    img_np = np.transpose(img_np, (2, 0, 1))
    img_np = np.expand_dims(img_np, axis=0)
    
    # 4. Execute ONNX Inference
    outputs = session.run(None, {input_name: img_np})
    raw_output = outputs[0][0]
    
    # 5. Numerically stable Softmax calculation
    exp_logits = np.exp(raw_output - np.max(raw_output))
    softmax_probs = exp_logits / exp_logits.sum()
    
    # 6. Filter index matching selected crop to prevent cross-crop misclassification
    crop_prefix = crop_type.capitalize()
    valid_indices = [idx for idx, name in CLASSES.items() if name.startswith(crop_prefix)]
    
    if valid_indices:
        sub_probs = [softmax_probs[idx] for idx in valid_indices]
        best_sub_idx = int(np.argmax(sub_probs))
        top1_index = valid_indices[best_sub_idx]
        confidence = float(softmax_probs[top1_index]) * 100
    else:
        top1_index = int(np.argmax(softmax_probs))
        confidence = float(softmax_probs[top1_index]) * 100

    raw_class_name = CLASSES.get(top1_index, f"{crop_prefix}___healthy")
    
    details = DISEASE_INFO.get(raw_class_name, {
        "disease_name": {"en": f"{crop_type.title()} Condition", "bm": f"Keadaan {crop_type.title()}"},
        "severity": {"en": "Healthy", "bm": "Sihat"},
        "summary": {"en": "Leaf appears healthy.", "bm": "Daun kelihatan sihat."},
        "treatment_today": {"en": ["Maintain regular plant care."], "bm": ["Kekalkan penjagaan tumbuhan berkala."]}
    })
    
    certainty = get_certainty_labels(confidence)
    
    return {
        "raw_class": raw_class_name,
        "selected_crop": crop_type,
        "confidence_score": round(confidence, 2),
        "disease_name": details["disease_name"],
        "certainty_level": certainty,
        "severity": details["severity"],
        "summary": details["summary"],
        "treatment_today": details["treatment_today"]
    }
