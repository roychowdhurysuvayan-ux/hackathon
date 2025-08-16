import io
import os
import time
import json
import hashlib
import threading
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image, ExifTags
import imagehash
import piexif

# Database & vector store
from sqlalchemy import create_engine, Column, Integer, String, LargeBinary, Float
from sqlalchemy.orm import declarative_base, sessionmaker

# Faiss and CLIP
try:
    import faiss
    import torch
    from transformers import CLIPProcessor, CLIPModel
except Exception:
    faiss = None
    torch = None
    CLIPProcessor = None
    CLIPModel = None

DB_PATH = "./listings.db"
VECTOR_DIM = 512  # CLIP ViT-B/32 gives 512-dim by default
VECTOR_INDEX_PATH = "./faiss_index.idx"

Base = declarative_base()

class ImageEntry(Base):
    __tablename__ = 'images'
    id = Column(Integer, primary_key=True)
    listing_id = Column(String, index=True)
    filename = Column(String)
    phash = Column(String, index=True)
    exif_json = Column(String)
    embedding = Column(LargeBinary)  # raw bytes of float32 array
    created_at = Column(Float, default=time.time)

engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base.metadata.create_all(engine)

# Global model objects (lazy init)
_model_lock = threading.Lock()
_clip_model = None
_clip_processor = None
_faiss_index = None

app = FastAPI(title="AI Listing Verification Prototype")


# -------------------- Utilities --------------------

def init_clip():
    global _clip_model, _clip_processor, _faiss_index
    with _model_lock:
        if _clip_model is None:
            if CLIPModel is None:
                raise RuntimeError("CLIP/torch/faiss not available. Install dependencies.")
            print("Loading CLIP model... (this may take a while) ")
            _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            _clip_model.eval()
        # load or create faiss index
        if faiss is None:
            raise RuntimeError("faiss not installed")
        if os.path.exists(VECTOR_INDEX_PATH):
            try:
                _faiss_index = faiss.read_index(VECTOR_INDEX_PATH)
            except Exception:
                print("Could not read faiss index. Creating new index.")
                _faiss_index = faiss.IndexFlatIP(VECTOR_DIM)
        else:
            _faiss_index = faiss.IndexFlatIP(VECTOR_DIM)


def compute_phash(pil_image: Image.Image) -> str:
    ph = imagehash.phash(pil_image)
    return str(ph)


def extract_exif_bytes(pil_image: Image.Image, raw_bytes: bytes) -> Dict[str, Any]:
    # Try piexif first (works if image had exif)
    exif_data = {}
    try:
        exif_dict = piexif.load(raw_bytes)
        # convert to readable keys
        for ifd_name in exif_dict:
            if ifd_name == 'thumbnail':
                continue
            for tag, val in exif_dict[ifd_name].items():
                try:
                    tagname = piexif.TAGS[ifd_name][tag]["name"]
                except Exception:
                    tagname = str(tag)
                exif_data[tagname] = val
    except Exception:
        # fall back to PIL _getexif()
        try:
            raw_exif = pil_image._getexif()
            if raw_exif:
                for k, v in raw_exif.items():
                    tag = ExifTags.TAGS.get(k, k)
                    exif_data[tag] = v
        except Exception:
            pass
    return exif_data


def compute_clip_embedding(pil_image: Image.Image) -> Optional[List[float]]:
    init_clip()
    # CLIP expects RGB
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')
    inputs = _clip_processor(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        outputs = _clip_model.get_image_features(**inputs)
    emb = outputs[0].cpu().numpy().astype('float32')
    # normalize
    norm = (emb / (np.linalg.norm(emb) + 1e-10)).astype('float32')
    return norm


# numpy import guarded for environments without torch
import numpy as np


def embedding_to_bytes(arr: np.ndarray) -> bytes:
    return arr.tobytes()


def bytes_to_embedding(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype='float32')


# -------------------- Indexing helpers --------------------

def index_image_to_db(listing_id: str, filename: str, pil_img: Image.Image, raw_bytes: bytes):
    phash = compute_phash(pil_img)
    exif = extract_exif_bytes(pil_img, raw_bytes)
    emb = compute_clip_embedding(pil_img)
    if emb is None:
        raise RuntimeError("Embedding failed")
    emb_bytes = embedding_to_bytes(emb)

    db = SessionLocal()
    entry = ImageEntry(listing_id=listing_id, filename=filename, phash=phash,
                       exif_json=json.dumps(exif, default=str), embedding=emb_bytes)
    db.add(entry)
    db.commit()
    db.refresh(entry)
    db.close()

    # add to faiss index
    global _faiss_index
    if _faiss_index is None:
        init_clip()
    _faiss_index.add(emb)
    # persist index
    try:
        faiss.write_index(_faiss_index, VECTOR_INDEX_PATH)
    except Exception as e:
        print("Warning: could not save faiss index:", e)
    return entry.id


# -------------------- Heuristics --------------------

def phash_distance(ph1: str, ph2: str) -> int:
    # imagehash hex -> ImageHash object
    h1 = imagehash.hex_to_hash(ph1)
    h2 = imagehash.hex_to_hash(ph2)
    return h1 - h2


def simple_exif_tamper_checks(exif: Dict[str, Any]) -> List[str]:
    flags = []
    # Example checks
    if not exif:
        flags.append("no_exif")
    else:
        # camera model mismatch heuristic (e.g., improbable model)
        if 'Make' in exif and 'Model' in exif:
            make = str(exif.get('Make', '')).lower()
            model = str(exif.get('Model', '')).lower()
            if 'unknown' in model or 'unknown' in make:
                flags.append('unknown_camera')
        # check DateTime fields
        if 'DateTime' not in exif and 'DateTimeOriginal' not in exif:
            flags.append('no_datetime')
    return flags


# -------------------- API Endpoints --------------------

class VerifyResponse(BaseModel):
    risk_score: float
    reasons: List[str]
    similar_matches: List[Dict[str, Any]] = []


@app.get('/health')
def health():
    return {"status": "ok"}


@app.post('/index')
async def api_index_image(listing_id: str = Form(...), file: UploadFile = File(...)):
    """Index an image into the local DB so future verifications can detect duplicates."""
    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    entry_id = index_image_to_db(listing_id, file.filename, img, content)
    return {"indexed_id": entry_id}


@app.post('/verify', response_model=VerifyResponse)
async def api_verify_image(listing_id: Optional[str] = Form(None), file: UploadFile = File(...)):
    """Verify an uploaded image; returns a risk_score 0..1 and reasons why it might be stolen/duplicated."""
    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    ph = compute_phash(img)
    exif = extract_exif_bytes(img, content)
    exif_flags = simple_exif_tamper_checks(exif)

    reasons = []
    score = 0.0

    if 'no_exif' in exif_flags:
        reasons.append('no exif data')
        score += 0.15
    if 'no_datetime' in exif_flags:
        reasons.append('no datetime in exif')
        score += 0.05
    if 'unknown_camera' in exif_flags:
        reasons.append('unknown or suspicious camera make/model')
        score += 0.05

    # pHash duplicate search
    db = SessionLocal()
    candidates = db.query(ImageEntry).filter(ImageEntry.listing_id != listing_id)[:50]
    ph_matches = []
    for c in candidates:
        try:
            d = phash_distance(ph, c.phash)
        except Exception:
            continue
        if d <= 6:  # small hamming distance -> likely duplicate
            ph_matches.append({'id': c.id, 'listing_id': c.listing_id, 'distance': int(d)})
    if ph_matches:
        reasons.append(f"perceptual-hash duplicates found: {len(ph_matches)}")
        score += min(0.6, 0.2 + 0.1 * len(ph_matches))

    # CLIP embedding similarity
    emb = compute_clip_embedding(img)
    similar = []
    if emb is not None and faiss is not None:
        if _faiss_index is None:
            init_clip()
        # query top-k
        k = 5
        D, I = _faiss_index.search(emb, k)
        # D are cos similarity scores if index normalized; these might be inner-product raw
        # fetch corresponding DB entries by id order is not stored, so we store sequential mapping
        # In this simple prototype, we assume index ordering matches DB insertion order (FAISS + DB might diverge in prod)
        db_entries = db.query(ImageEntry).order_by(ImageEntry.id).all()
        for idx, score_val in zip(I[0], D[0]):
            if idx < 0 or idx >= len(db_entries):
                continue
            e = db_entries[idx]
            similar.append({'id': e.id, 'listing_id': e.listing_id, 'similarity': float(score_val)})
        # bump risk if high-similarity found
        for s in similar:
            if s['similarity'] > 0.32:
                score += 0.08
            if s['similarity'] > 0.5:
                score += 0.15
    
    db.close()

    # clamp score
    score = min(1.0, score)

    # add final reason if score is high
    if score >= 0.6:
        reasons.append('high risk: likely duplicate/stolen')
    elif score >= 0.3:
        reasons.append('medium risk: needs manual review')
    else:
        reasons.append('low risk')

    return VerifyResponse(risk_score=round(score, 3), reasons=reasons, similar_matches=similar)


# -------------------- Simple CLI: index folder --------------------
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Index images folder into DB for prototype')
    parser.add_argument('--folder', required=True, help='folder with images (will use filename as listing id)')
    args = parser.parse_args()
    files = [os.path.join(args.folder, f) for f in os.listdir(args.folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Indexing {len(files)} images...")
    for fpath in files:
        with open(fpath, 'rb') as fh:
            b = fh.read()
        try:
            im = Image.open(io.BytesIO(b))
            listing_id = os.path.basename(fpath).split('_')[0]
            index_image_to_db(listing_id, os.path.basename(fpath), im, b)
            print(f"Indexed {fpath}")
        except Exception as e:
            print(f"Skipping {fpath}: {e}")

