"""Project 2 API: serves Week 6 image model + Week 7 text evidence."""
import io, os, re, time
from contextlib import asynccontextmanager

import torch, torch.nn as nn, torch.nn.functional as F
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from torchvision import models, transforms

# ✅ TUMHARI FILE KA NAAM YAHAN SET HAI
MODEL_PATH = os.getenv('MODEL_PATH', 'pneumonia_resnet18_small.pth') 
POSITIVE   = os.getenv('POSITIVE', 'PNEUMONIA')          
URGENT     = ['fever', 'breath', 'cough', 'chest pain', 'spreading', 'crack']  

THRESHOLD = float(os.getenv('THRESHOLD', '0.5'))
API_KEY   = os.getenv('API_KEY')
MAX_BYTES = 5 * 1024 * 1024

PATTERNS = {
    'cnic':   r'\b\d{5}-\d{7}-\d\b',
    'mobile': r'(?:\+92[- ]?|\b0)3\d{2}[- ]?\d{7}\b',
    'amount': r'(?:PKR|Rs\.?)\s?([\d,]+(?:\.\d{1,2})?)',
    'date':   r'\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b',
}

state = {}

@asynccontextmanager
async def lifespan(app):
    # Model load karna
    ck = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    
    # Check karna ke file mein kya kya hai
    classes = ck.get('classes', ['NORMAL', 'PNEUMONIA'])
    state_dict = ck.get('state_dict', ck) # Agar sirf weights hain to direct use karo
    
    # ResNet18 model setup karna
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(state_dict)
    model.eval()
    
    state['ck'] = {'classes': classes}
    state['model'] = model
    
    # Transform setup karna (Standard ResNet ke liye 224x224 aur RGB)
    state['tf'] = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    yield
    state.clear()

app = FastAPI(title='Project 2 Vision + Text API', version='1.0', lifespan=lifespan)

class Prediction(BaseModel):
    label: str
    probabilities: dict[str, float]
    latency_ms: float

class CaseRecord(BaseModel):
    prediction: Prediction
    note_masked: str
    fields: dict[str, list[str]]
    urgent_terms: list[str]
    decision: str
    reasons: list[str]
    disclaimer: str

def check_key(x_api_key):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, 'Invalid or missing API key')

async def read_image(file: UploadFile):
    if file.content_type not in ('image/jpeg', 'image/png'):
        raise HTTPException(415, 'Upload a JPEG or PNG image')
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'Image larger than 5 MB')
    try:
        img = Image.open(io.BytesIO(data)); img.load(); return img
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, 'File is not a readable image')

def classify(img):
    t0 = time.perf_counter()
    # Image ko RGB mein convert karke transform lagana
    x = state['tf'](img.convert('RGB'))
    with torch.inference_mode():
        p = F.softmax(state['model'](x.unsqueeze(0)), dim=1)[0].tolist()
    probs = {c: round(v, 4) for c, v in zip(state['ck']['classes'], p)}
    return Prediction(label=max(probs, key=probs.get), probabilities=probs,
                      latency_ms=round((time.perf_counter() - t0) * 1000, 1))

def mask_pii(text):
    for key, tag in [('cnic', '[CNIC]'), ('mobile', '[PHONE]')]:
        text = re.sub(PATTERNS[key], tag, text)
    return text

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': 'model' in state,
            'classes': state['ck']['classes'], 'positive': POSITIVE}

@app.post('/predict', response_model=Prediction)
async def predict(file: UploadFile = File(...), x_api_key: str | None = Header(None)):
    check_key(x_api_key)
    img = await read_image(file)
    return await run_in_threadpool(classify, img)

@app.post('/analyze', response_model=CaseRecord)
async def analyze(file: UploadFile = File(...), note: str = Form(...),
                  x_api_key: str | None = Header(None)):
    check_key(x_api_key)
    if len(note) > 2000:
        raise HTTPException(422, 'Note longer than 2,000 characters')
    pred = await run_in_threadpool(classify, await read_image(file))
    safe = mask_pii(note)
    fields = {k: re.findall(p, safe, flags=re.IGNORECASE) for k, p in PATTERNS.items()}
    urgent = [w for w in URGENT if w in safe.lower()]
    reasons = []
    if pred.probabilities.get(POSITIVE, 0) >= THRESHOLD:
        reasons.append(f'image: P({POSITIVE}) = {pred.probabilities[POSITIVE]:.2f}')
    if urgent:
        reasons.append('note mentions: ' + ', '.join(urgent))
    return CaseRecord(prediction=pred, note_masked=safe,
        fields={k: v for k, v in fields.items() if v},
        urgent_terms=urgent, decision='REFER' if reasons else 'ROUTINE',
        reasons=reasons,
        disclaimer='Decision support only; a qualified human decides.')