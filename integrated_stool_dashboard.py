# -*- coding: utf-8 -*-
"""
STOOL IMAGE ANALYSIS PIPELINE  -  dashboard (똥시안3.png layout)

Important (also shown inside the 3D Visualization panel):
- 이미지의 색상이나 Bristol 분류만으로 출혈이나 질환을 확진하는 구조로 만들지는 않겠습니다.
- Color-category classification (갈색/황색/녹색/흑색/적색/회백색) is an image-classification aid, not a diagnosis.
  Stool color also changes with food, supplements and medication (e.g. iron, bismuth, beets).
- Regional scores are exploratory patch-level estimates. A model trained with
  whole-image labels is not validated for patch-level clinical interpretation.
- The 3D surface is an image-intensity visualization, NOT measured stool geometry.
- Stool-region extraction (segment_stool / prepare_image) removes the white porcelain, non-white toilet seat/cover and
  white noise from the photo before training and analysis.  It is a classical colour/connectivity method validated only on
  synthetic composites: always check the result with the "대변 영역 확인" window.

Run:  python integrated_stool_dashboard.py
Needs: numpy, pillow, matplotlib (GUI)  |  torch, torchvision, scikit-learn (training / analysis)
       opencv-python-headless (recommended): GrabCut stool-region extraction for photos with textured backgrounds
                                             (asphalt, soil, tiles). Without it a colour-palette method is used.
Conservative research GUI: the summary card is a "reference mark" (표시 없음 / 확인 권고 / 의료진 확인 권고), never a diagnosis
or an urgency triage.  Search-query / caption colour hints are metadata only (they never change a colour decision) and
CLIP / rule scores are shown as uncalibrated scores, not probabilities.
Fun layer (non-medical): 컨디션 스칼라 0.0~1.0 -> model id 0~49 -> Tier 1~5 -> girl / monster morph parameters + gacha card.

Seed-first pipeline (prevents self-reinforcing labelling errors):
  1) "1. 데이터셋 만들기": only HUMAN-VERIFIED seed images (갈색/황색/녹색/흑색/적색/회백색 + 비대변) become training data
  2) "4. 모델 학습/저장": initial model (colour class + stool/non-stool) trained on seed only, validated on a fixed holdout
     (confusion matrix, misclassified list, calibrated confidence thresholds)
  3) "2. 이미지 다운로드": downloads are filtered by the validated model -> candidate pool (never used for training directly)
  4) candidate pool: 색상 folders + 검토필요 + 제외(비대변); unsure images go to review
  5) "3. 데이터셋 점검" -> 후보 검토: only images a human confirmed are promoted to training data (manifest: seed/reviewed/...)
Auto-sorting of downloaded images: stool / non-stool judgement (chairs, 3D renders, cartoons ... are rejected) + colour class,
       rule based by default, optionally CLIP (pip install transformers) and the trained model.  Low confidence -> '검토필요'.
Image collection ("2. 이미지 다운로드") - all optional:
       PubMed/PMC figures : stdlib only (E-utilities + the PMC AWS bucket; NCBI email required, strong request delay)
       DuckDuckGo         : pip install -U ddgs
       Public datasets    : Zenodo (stdlib) / Kaggle (pip install kaggle + ~/.kaggle/kaggle.json) / URL / local ZIP
       Bing (legacy)      : pip install -U icrawler
"""

from __future__ import annotations

import os
import queue
import time
import logging
import json
import math
import random
import io
import re
import csv
import shutil
import zipfile
import hashlib
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import threading
import traceback
from functools import lru_cache
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageDraw, ImageFont, ImageFilter, ImageChops, ImageTk

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, LightSource

# Core ML imports are optional at GUI startup.
try:                                  # 선택: 있으면 GrabCut으로 대변 영역을 훨씬 정확하게 분리 (pip install opencv-python-headless)
    import cv2 as _cv2
except Exception:
    _cv2 = None

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset, Subset
    from torchvision import transforms, models
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    DataLoader = None
    Dataset = object
    Subset = None
    transforms = None
    models = None
    train_test_split = None
    roc_auc_score = None


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "stool_dataset"
DOWNLOAD_DIR = APP_DIR / "download_candidates"
SEED_DIR = APP_DIR / "seed_images"          # 사람이 확인한 Seed 이미지를 넣어 두는 폴더 (색상별 + 비대변)
MODEL_DIR = APP_DIR / "models"
MODEL_PATH = MODEL_DIR / "stool_best_auc.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
SETTINGS_PATH = APP_DIR / "dashboard_settings.json"

IMAGE_SIZE = 224

# 대변 색상 상태 category.  key(내부) -> 한글 이름(폴더 이름·화면 표시), 짧은 표기, 스와치 색, Bing 검색어
COLOR_INFO = {
    "brown":  dict(ko="갈색",   short="갈", rgb=(176, 120, 76),  query="normal brown human feces photo -chair -furniture -3d"),
    "yellow": dict(ko="황색",   short="황", rgb=(236, 196, 70),  query="yellow human feces photo -chair -furniture -3d"),
    "green":  dict(ko="녹색",   short="녹", rgb=(120, 176, 96),  query="green human feces photo -chair -furniture -3d"),
    "black":  dict(ko="흑색",   short="흑", rgb=(74, 70, 78),    query="black tarry feces melena photo -chair -furniture -3d"),
    "red":    dict(ko="적색",   short="적", rgb=(206, 84, 88),   query="red bloody feces hematochezia photo -chair -furniture -3d"),
    "pale":   dict(ko="회백색", short="백", rgb=(220, 216, 206), query="pale clay colored feces acholic photo -chair -furniture -3d"),
}
COLOR_CLASSES = list(COLOR_INFO)
COLOR_ALIASES = {
    "brown": "brown", "갈색": "brown", "갈색변": "brown", "정상": "brown",
    "yellow": "yellow", "황색": "yellow", "황색변": "yellow", "노란색": "yellow", "노랑": "yellow",
    "green": "green", "녹색": "green", "녹변": "green", "초록": "green", "초록색": "green",
    "black": "black", "흑색": "black", "흑색변": "black", "검정": "black", "검정색": "black", "검은색": "black",
    "red": "red", "적색": "red", "붉은색": "red", "빨간색": "red", "혈변": "red",
    "pale": "pale", "회백색": "pale", "백색": "pale", "회색": "pale", "점토색": "pale",
}


NONSTOOL_KEY = "nonstool"               # 대변이 아닌 이미지 (의자/3D/그래프/동물/배경만 등) - 대변 여부 학습용
NONSTOOL_KO = "비대변"
ALL_CLASSES = COLOR_CLASSES + [NONSTOOL_KEY]
NONSTOOL_ALIASES = ("비대변", "nonstool", "non_stool", "notstool", "negative", "negatives", "제외", "대변아님")


def color_ko(key) -> str:
    if key == NONSTOOL_KEY:
        return NONSTOOL_KO
    return COLOR_INFO[key]["ko"] if key in COLOR_INFO else str(key)


def normalize_color_key(name: str) -> Optional[str]:
    return COLOR_ALIASES.get(str(name).strip().lower().replace(" ", "").replace("_", ""))


def color_dir(root: Path, key: str) -> Path:
    return root / (NONSTOOL_KO if key == NONSTOOL_KEY else COLOR_INFO[key]["ko"])


class_dir = color_dir


def normalize_class_key(name: str) -> Optional[str]:
    """폴더 이름 -> 6개 색상 key 또는 'nonstool'"""
    k = normalize_color_key(name)
    if k:
        return k
    n = str(name).strip().lower().replace(" ", "").replace("_", "")
    return NONSTOOL_KEY if n in [a.replace("_", "") for a in NONSTOOL_ALIASES] else None

RANDOM_SEED = 42

# 3D Visualization 패널에 반드시 들어가야 하는 고지 문구
DISCLAIMER_KO = "이미지의 색상이나 Bristol 분류만으로 출혈이나 질환을 확진하는 구조로 만들지는 않겠습니다."
CAPTION_3D = "개인정보 보호형 3D 표면 패턴 (최적)"

for _folder in (DATA_DIR, DOWNLOAD_DIR, MODEL_DIR):
    _folder.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Core helpers
# =============================================================================
def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(data: dict):
    try:
        SETTINGS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def list_image_files(folder: Path) -> List[Path]:
    valid = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in valid]


def safe_rgb_image(path: Path) -> Image.Image:
    image = Image.open(path)
    return ImageOps.exif_transpose(image).convert("RGB")


def preprocess_image(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    """
    Conservative image normalization only.
    This intentionally avoids claiming that heuristic color thresholding is
    reliable stool segmentation in water, glare, or variable illumination.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)
    return ImageEnhance.Contrast(image).enhance(1.05)


# =============================================================================
# 대변 영역 추출 (변기 도기의 흰 부분 / 흰색이 아닌 변기 커버·시트 / 흰 노이즈 제거)
# =============================================================================
def _rgb_to_lab(a: np.ndarray) -> np.ndarray:
    """a: float RGB 0..1 (H,W,3) -> CIE Lab (D65)."""
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], np.float32)
    xyz = a @ m.T
    xyz /= np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    return np.stack([L, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def _label(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """4-연결 성분 라벨링 (scipy 없이)."""
    h, w = mask.shape
    labels = np.zeros((h, w), np.int32)
    n = 0
    for sy, sx in zip(*np.nonzero(mask)):
        if labels[sy, sx]:
            continue
        n += 1
        labels[sy, sx] = n
        stack = [(sy, sx)]
        while stack:
            y, x = stack.pop()
            for ny_, nx_ in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny_ < h and 0 <= nx_ < w and mask[ny_, nx_] and not labels[ny_, nx_]:
                    labels[ny_, nx_] = n
                    stack.append((ny_, nx_))
    return labels, n


def _kmeans(X: np.ndarray, k: int = 3, iters: int = 12):
    """간단한 k-means (밝기 분위수로 초기화). returns centers, spreads, weights"""
    order = np.argsort(X[:, 0])
    centers = np.stack([X[order[int((i + 0.5) / k * (len(X) - 1))]] for i in range(k)])
    for _ in range(iters):
        d = np.linalg.norm(X[:, None, :] - centers[None], axis=2)
        lab = d.argmin(1)
        for i in range(k):
            if np.any(lab == i):
                centers[i] = X[lab == i].mean(0)
    d = np.linalg.norm(X[:, None, :] - centers[None], axis=2)
    lab = d.argmin(1)
    spread = np.array([d[lab == i, i].mean() if np.any(lab == i) else 0.0 for i in range(k)])
    weight = np.array([(lab == i).mean() for i in range(k)])
    return centers, spread, weight


def _mask_filter(mask: np.ndarray, op: str, size: int) -> np.ndarray:
    img = Image.fromarray((mask.astype(np.uint8)) * 255)
    img = img.filter(ImageFilter.MinFilter(size) if op == "erode" else ImageFilter.MaxFilter(size))
    return np.asarray(img) > 127


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    inv = ~mask
    labels, n = _label(inv)
    out = mask.copy()
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist())
    for i in range(1, n + 1):
        if i not in border:
            out[labels == i] = True
    return out


def _grabcut_segment(img: Image.Image, work: int = 360) -> Optional[Tuple[np.ndarray, Optional[tuple]]]:
    """
    OpenCV GrabCut: 가운데=대변 가정, 가장자리=배경 가정으로 시작해 색 모델을 반복 개선한다.
    흰 도기/흰 노이즈(가장자리와 연결된 흰 영역)는 확실한 배경으로 고정.  returns bool mask (작업 해상도)
    """
    w0, h0 = img.size
    sc = min(1.0, work / max(w0, h0))
    small = np.asarray(img.resize((max(16, int(w0 * sc)), max(16, int(h0 * sc))), Image.Resampling.LANCZOS))
    h, w = small.shape[:2]
    gc = np.full((h, w), _cv2.GC_PR_BGD, np.uint8)
    gc[int(h * 0.08):int(h * 0.92), int(w * 0.08):int(w * 0.92)] = _cv2.GC_PR_FGD
    b = max(2, int(0.04 * min(h, w)))
    gc[:b, :] = gc[-b:, :] = _cv2.GC_BGD
    gc[:, :b] = gc[:, -b:] = _cv2.GC_BGD
    hsv = np.asarray(Image.fromarray(small).convert("HSV"), np.float32) / 255.0
    white = ((hsv[..., 2] > 0.88) & (hsv[..., 1] < 0.15)).astype(np.uint8)       # 가장자리와 이어진 흰 영역 = 확실한 배경
    nw, labw = _cv2.connectedComponents(white, connectivity=4)
    edge_ids = set(np.unique(np.concatenate([labw[0], labw[-1], labw[:, 0], labw[:, -1]])).tolist()) - {0}
    wb = np.isin(labw, list(edge_ids)) if edge_ids else np.zeros((h, w), bool)
    gc[wb] = _cv2.GC_BGD
    yy, xx = np.mgrid[0:h, 0:w]
    core = np.hypot(xx - w / 2.0, yy - h / 2.0) < 0.07 * min(h, w)
    gc[core] = _cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        _cv2.grabCut(_cv2.cvtColor(small, _cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 4, _cv2.GC_INIT_WITH_MASK)
    except Exception:
        return None
    fg = (gc == _cv2.GC_FGD) | (gc == _cv2.GC_PR_FGD)
    k = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (max(3, int(0.015 * min(h, w)) | 1),) * 2)
    fg8 = _cv2.morphologyEx(fg.astype(np.uint8), _cv2.MORPH_OPEN, k)
    fg8 = _cv2.morphologyEx(fg8, _cv2.MORPH_CLOSE, k)
    n, lab = _cv2.connectedComponents(fg8, connectivity=4)               # 가운데를 포함하는 덩어리만
    if n <= 1:
        return None
    ids = np.bincount(lab[core].ravel(), minlength=n)[1:]
    best = int(ids.argmax()) + 1 if ids.max() > 0 else int(np.bincount(lab.ravel(), minlength=n)[1:].argmax()) + 1
    comp = (lab == best).astype(np.uint8)
    inv = (1 - comp).astype(np.uint8)                                      # 구멍 메우기
    n2, lab2 = _cv2.connectedComponents(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])).tolist())
    holes = np.isin(lab2, [i for i in range(1, n2) if i not in border])
    ref = tuple(float(v) for v in small[wb].mean(axis=0)) if wb.sum() > 50 else None
    return (comp.astype(bool) | holes), ref


def _solidity(mask: np.ndarray) -> float:
    """마스크 면적 / 볼록 껍질 면적 (1에 가까울수록 매끈한 덩어리, 낮으면 경계가 들쭉날쭉해 불확실)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return 0.0
    pts = sorted(set(zip(xs.tolist(), ys.tolist())))

    def half(points):
        hull = []
        for q in points:
            while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1]) - \
                    (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]) <= 0:
                hull.pop()
            hull.append(q)
        return hull
    lower, upper = half(pts), half(pts[::-1])
    poly = lower[:-1] + upper[:-1]
    area = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        area += x1 * y2 - x2 * y1
    return float(min(1.0, mask.sum() / max(abs(area) / 2.0, 1.0)))


def _segment_palette(image: Image.Image, work: int = 220):
    """
    사진에서 대변 영역 마스크를 찾는다. (고전적 색 모델 + 연결성, 딥러닝/OpenCV 불필요)
      1) 사진 가장자리의 색들(흰 도기, 시트/커버, 바닥 등 - 색이 무엇이든)을 배경 팔레트로 학습
      2) 가장자리와 연결된 배경 유사 영역 + 아주 밝은 흰색 영역을 제거
      3) 가운데에서 시작해 대변 색과 비슷한 영역만 남기고, 구멍을 메움
    returns (mask HxW bool at original size | None, info dict)
    """
    img = ImageOps.exif_transpose(image).convert("RGB")
    W0, H0 = img.size
    info = {"ok": False, "full": False, "fraction": 1.0, "note": "", "bg_colors": []}
    sc = min(1.0, work / max(W0, H0))
    small = img.resize((max(16, int(W0 * sc)), max(16, int(H0 * sc))), Image.Resampling.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(1.2))                  # 노이즈 완화
    a = np.asarray(small, np.float32) / 255.0
    h, w = a.shape[:2]
    lab = _rgb_to_lab(a)
    hsv = np.asarray(small.convert("HSV"), np.float32) / 255.0
    S, V = hsv[..., 1], hsv[..., 2]
    yy, xx = np.mgrid[0:h, 0:w]
    nx, ny = (xx + 0.5) / w, (yy + 0.5) / h
    ring = np.minimum(np.minimum(nx, 1 - nx), np.minimum(ny, 1 - ny)) < 0.10
    core_disk = np.hypot((nx - 0.5) * w, (ny - 0.5) * h) < 0.12 * min(h, w)

    core_lab = np.median(lab[core_disk], axis=0)
    centers, spread, weight = _kmeans(lab[ring], k=3)
    keep = []
    for i in range(len(centers)):                  # 가운데 대변 색과 같은 색의 가장자리 클러스터는 배경이 아님
        if weight[i] < 0.03:
            continue
        if np.linalg.norm(centers[i] - core_lab) < 10.0:
            continue
        keep.append(i)
    white_like = (V > 0.88) & (S < 0.15)
    bg_like = white_like.copy()
    for i in keep:
        dk = np.linalg.norm(lab - centers[i], axis=2) / (spread[i] + 4.0)
        bg_like |= dk < 2.5
    bg_like &= ~core_disk

    # 가장자리와 연결된 배경만 제거 (대변 안쪽의 흰 반사/노이즈는 남김 -> 나중에 보정)
    labels, n = _label(bg_like)
    edge_ids = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist()) - {0}
    bg = np.isin(labels, list(edge_ids)) if edge_ids else np.zeros_like(bg_like)
    if not keep and not white_like[ring].any():
        info.update(ok=True, full=True, fraction=1.0, note="배경이 거의 없어 사진 전체를 사용")
        return None, info

    if not keep and white_like[ring].mean() > 0.4 and white_like[core_disk].mean() > 0.4:   # 가운데도 가장자리와 같은 흰색뿐
        info["note"] = "대변 영역을 찾지 못함 (가운데가 흰색)"
        return None, info
    fg = ~bg
    # 대변 코어 색과 가까운 픽셀만 (밝기 L은 가중치를 낮춰 음영 허용)
    wL = np.array([0.5, 1.0, 1.0], np.float32)
    core_pix = lab[core_disk]
    core_sd = np.linalg.norm((core_pix - core_lab) * wL, axis=1).mean()
    T = max(26.0, 3.0 * core_sd)
    close = np.linalg.norm((lab - core_lab) * wL, axis=2) < T
    fg &= (close | core_disk)
    fg = _mask_filter(_mask_filter(fg, "erode", 3), "dilate", 3)            # 얇은 선/시트 가장자리 제거
    fg = _mask_filter(_mask_filter(fg, "dilate", 3), "erode", 3)
    labels, n = _label(fg)
    if n == 0:
        info["note"] = "대변 영역을 찾지 못함"
        return None, info
    cid = np.bincount(labels[core_disk].ravel(), minlength=n + 1)[1:]
    if cid.max() > 0:
        best = int(cid.argmax()) + 1
    else:
        areas = np.bincount(labels.ravel(), minlength=n + 1)[1:]
        best = int(areas.argmax()) + 1
    fg = labels == best
    # 가운데 보호 원을 넘어서는 영역이 실제로 있어야 "대변을 찾았다"고 본다 (원 자체는 가정일 뿐)
    beyond = (fg & ~core_disk).sum() / max(core_disk.sum(), 1)
    if beyond < 0.25:
        info["note"] = "대변 영역을 찾지 못함 (배경과 구분되는 덩어리가 없음)"
        return None, info
    k = max(5, (int(0.05 * min(h, w)) | 1))                      # 큰 closing: 밝은 하이라이트로 잘린 윤곽 복원
    fg = _mask_filter(_mask_filter(fg, "dilate", k), "erode", k)
    fg = _fill_holes(fg)
    frac = float(fg.mean())
    info["fraction"] = frac
    info["bg_colors"] = [tuple(int(v) for v in (np.asarray(_lab_to_rgb(centers[i])) * 255)) for i in keep]
    if frac < 0.03:
        info["note"] = "추출된 영역이 너무 작음"
        return None, info
    if frac > 0.92:
        info.update(ok=True, full=True, note="대변이 화면을 가득 채움 - 사진 전체를 사용")
        return None, info
    sol = _solidity(fg)
    ref = bg & white_like                               # 흰 도기 픽셀 = 화이트밸런스 기준
    if ref.sum() > 50:
        info["white_ref"] = tuple(float(v) for v in (a[ref].mean(axis=0) * 255.0))
    info.update(ok=True, solidity=sol, uncertain=sol < 0.80,
                note=f"대변 영역 {frac:.0%} 추출 (배경 색 {len(keep)}종 + 흰 영역 제거)"
                     + (" · 경계 불확실" if sol < 0.80 else ""))
    big = Image.fromarray(fg.astype(np.uint8) * 255).resize((W0, H0), Image.Resampling.BILINEAR)
    return np.asarray(big) > 127, info


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab
    fy = (L + 16.0) / 116.0
    fx, fz = fy + a / 500.0, fy - b / 200.0
    f = np.array([fx, fy, fz])
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    rgb = m @ xyz
    rgb = np.where(rgb > 0.0031308, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - 0.055, 12.92 * rgb)
    return np.clip(rgb, 0, 1)


def _repair_glare(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """대변 영역 안의 흰 반사/흰 노이즈를 주변 대변 색으로 메움 (2회 반복해 큰 반사도 보정)."""
    h, w = mask.shape
    r = max(3.0, 0.04 * min(h, w))
    out = arr.copy()
    ok = mask.copy()                                   # 아직 '믿을 수 있는' 대변 픽셀
    for _ in range(2):
        m = ok.astype(np.float32)
        bl_m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0
        chans = []
        for ch in range(3):
            c = Image.fromarray(np.clip(out[..., ch] * m, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
            chans.append(np.asarray(c, np.float32))
        local = np.stack(chans, axis=-1) / np.maximum(bl_m[..., None], 1e-3)
        hsv = np.asarray(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).convert("HSV"), np.float32) / 255.0
        lhsv = np.asarray(Image.fromarray(np.clip(local, 0, 255).astype(np.uint8)).convert("HSV"), np.float32) / 255.0
        v, ls = hsv[..., 2], lhsv[..., 2]
        glare = mask & (((v - ls > 0.12) & (hsv[..., 1] < 0.35)) | ((v > 0.93) & (hsv[..., 1] < 0.12)))
        glare = _mask_filter(glare, "dilate", 5) & mask
        out[glare] = local[glare]
        ok = mask & ~glare
    return out


def segment_stool(image: Image.Image, work: int = 220):
    """
    대변 영역 분리.  1) 배경 팔레트 방식(흰 도기·시트·물처럼 단순한 배경에 강함)을 먼저 쓰고,
    2) 결과가 불확실하거나 윤곽이 복잡하면(아스팔트·흙·타일 같은 질감 있는 배경) OpenCV GrabCut으로 다시 분리한다.
       (OpenCV가 없으면 1)의 결과를 그대로 사용: pip install opencv-python-headless)
    """
    mask, info = _segment_palette(image, work)
    clean = info.get("ok") and not info.get("full") and info.get("solidity", 0.0) >= 0.80 and not info.get("uncertain")
    if clean or info.get("full") or "가운데가 흰색" in info.get("note", "") or _cv2 is None:
        info["method"] = "palette"
        return mask, info
    img = ImageOps.exif_transpose(image).convert("RGB")
    res = _grabcut_segment(img)
    if res is None:
        info["method"] = "palette"
        return mask, info
    gc, ref = res
    frac = float(gc.mean())
    if frac < 0.03 or frac > 0.92:
        info["method"] = "palette"
        return mask, info
    sol = _solidity(gc)
    gi = {"ok": True, "full": False, "fraction": frac, "method": "grabcut", "solidity": sol, "bg_colors": [],
          "uncertain": frac < 0.05 or frac > 0.80,
          "note": f"대변 영역 {frac:.0%} 추출 (GrabCut)" + (" · 경계 불확실" if (frac < 0.05 or frac > 0.80) else "")}
    if ref is not None:
        gi["white_ref"] = ref
    W0, H0 = img.size
    big = Image.fromarray(gc.astype(np.uint8) * 255).resize((W0, H0), Image.Resampling.BILINEAR)
    return np.asarray(big) > 127, gi


def prepare_image(image: Image.Image, size: int = IMAGE_SIZE, extract: bool = True):
    """
    모델/분석에 넣을 이미지를 준비한다.
    extract=True  : 변기 배경을 지우고 대변만 남김 (대변 bbox를 정사각형으로 맞추고 배경은 대변 평균색으로 채움)
    extract=False : 이전 방식(가운데 정사각형 crop)
    returns (PIL RGB size x size, mask PIL 'L' size x size | None, info dict)
    """
    img = ImageOps.exif_transpose(image).convert("RGB")
    info = {"ok": False, "full": False, "fraction": 1.0, "note": "자동 추출 꺼짐", "bg_colors": [], "extracted": False}
    mask = None
    if extract:
        mask, info = segment_stool(img)
        info["extracted"] = mask is not None
    if mask is None:
        out = preprocess_image(img, size)
        return out, None, info
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    padx, pady = int(0.06 * (x1 - x0)), int(0.06 * (y1 - y0))
    x0, x1 = max(0, x0 - padx), min(img.width, x1 + padx)
    y0, y1 = max(0, y0 - pady), min(img.height, y1 + pady)
    arr = np.asarray(img, np.float32)[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    arr = _repair_glare(arr, m)
    fill = np.median(arr[m], axis=0)
    arr = np.where(m[..., None], arr, fill[None, None, :])
    side = max(arr.shape[0], arr.shape[1])
    canvas = np.empty((side, side, 3), np.float32)
    canvas[:] = fill
    mcanvas = np.zeros((side, side), bool)
    oy, ox = (side - arr.shape[0]) // 2, (side - arr.shape[1]) // 2
    canvas[oy:oy + arr.shape[0], ox:ox + arr.shape[1]] = arr
    mcanvas[oy:oy + arr.shape[0], ox:ox + arr.shape[1]] = m
    out = Image.fromarray(np.clip(canvas + 0.5, 0, 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
    out = ImageEnhance.Contrast(out).enhance(1.05)
    mk = Image.fromarray(mcanvas.astype(np.uint8) * 255).resize((size, size), Image.Resampling.BILINEAR)
    info["bbox"] = (int(x0), int(y0), int(x1), int(y1))
    info["mask_full"] = mask
    return out, mk, info


def image_to_features(image: Image.Image) -> Dict[str, float]:
    # (fix) removed the dead "LAB" branch: PIL has no LAB mode, so it never ran.
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    return {
        "mean_red": float(arr[:, :, 0].mean()),
        "mean_green": float(arr[:, :, 1].mean()),
        "mean_blue": float(arr[:, :, 2].mean()),
        "mean_hue": float(hsv[:, :, 0].mean()),
        "mean_saturation": float(hsv[:, :, 1].mean()),
        "mean_value": float(hsv[:, :, 2].mean()),
        "brightness_sd": float(np.mean(np.std(arr, axis=(0, 1)))),
    }


# =============================================================================
# Dataset
# =============================================================================
class DatasetManager:
    def __init__(self):
        self.data_dir = DATA_DIR
        self.download_dir = DOWNLOAD_DIR
        for key in ALL_CLASSES:
            color_dir(self.data_dir, key).mkdir(parents=True, exist_ok=True)
            color_dir(SEED_DIR, key).mkdir(parents=True, exist_ok=True)
        for key in COLOR_CLASSES:
            color_dir(self.download_dir, key).mkdir(parents=True, exist_ok=True)

    def import_images(self, source_dir: str, extract: bool = True, label_source: str = "seed") -> Tuple[int, int]:
        """
        폴더 구조: source/갈색/..., source/황색/..., 녹색, 흑색, 적색, 회백색 (영문 brown, yellow ... 도 인식).
        extract=True 이면 변기 배경을 지우고 대변만 남겨 저장한다 (학습과 분석의 전처리를 동일하게 유지).
        파일 이름: <해시>_ex.jpg(대변 추출) / <해시>_fb.jpg(추출 실패 -> 가운데 crop).
        추출 전(구버전) <해시>.jpg 가 있으면 새 파일을 저장하면서 자동으로 교체한다.
        """
        source = Path(source_dir)
        imported, skipped = 0, 0
        self.last_import = {"extracted": 0, "fallback": 0}
        for class_dir in source.iterdir():
            if not class_dir.is_dir():
                continue
            key = normalize_class_key(class_dir.name)
            if key is None:
                skipped += len(list_image_files(class_dir))
                continue
            dest_dir = color_dir(self.data_dir, key)
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src in list_image_files(class_dir):
                try:
                    digest = hashlib.sha1(src.read_bytes()).hexdigest()[:16]
                    if extract and (dest_dir / f"{digest}_ex.jpg").exists():
                        skipped += 1
                        continue
                    if not extract and (dest_dir / f"{digest}_fb.jpg").exists():
                        skipped += 1
                        continue
                    img, _mask, info, cues = analyze_for_pipeline(safe_rgb_image(src), extract)
                    tag = "ex" if info.get("extracted") else "fb"
                    img.save(dest_dir / f"{digest}_{tag}.jpg", quality=95)
                    manifest_add(f"{dest_dir.name}/{digest}_{tag}.jpg", key, label_source, cues)
                    for old in (dest_dir / f"{digest}.jpg", dest_dir / f"{digest}_{'fb' if tag == 'ex' else 'ex'}.jpg"):
                        if old.exists():
                            old.unlink()
                    self.last_import["extracted" if tag == "ex" else "fallback"] += 1
                    imported += 1
                except Exception:
                    skipped += 1
        return imported, skipped

    def legacy_count(self) -> int:
        """대변 추출 전(구버전)으로 저장된 이미지 수 (파일 이름에 _ex/_fb 가 없는 것)."""
        n = 0
        for key in COLOR_CLASSES:
            n += sum(1 for f in list_image_files(color_dir(self.data_dir, key))
                     if not (f.stem.endswith("_ex") or f.stem.endswith("_fb")))
        return n

    def audit(self) -> Dict[str, int]:
        return {key: len(list_image_files(color_dir(self.data_dir, key))) for key in COLOR_CLASSES}

    def audit_all(self) -> Dict[str, int]:
        return {key: len(list_image_files(color_dir(self.data_dir, key))) for key in ALL_CLASSES}

    def source_counts(self) -> Dict[str, int]:
        """출처별 학습 데이터 수 (seed / reviewed / external_trusted / legacy)."""
        out: Dict[str, int] = {}
        for _f, _k, src, _c in verified_samples():
            out[src] = out.get(src, 0) + 1
        return out

    def known_hashes(self) -> set:
        """이미 학습 데이터에 있는 이미지의 해시(파일 이름 앞부분) - 후보와의 중복 확인용."""
        return {f.stem.split("_")[0] for k in ALL_CLASSES for f in list_image_files(color_dir(self.data_dir, k))}

    def add_verified(self, src_file: Path, key: str, source: str = "reviewed", extract: bool = True) -> bool:
        """사람이 확인한 이미지 1장을 학습 데이터로 승격 (원본 파일 -> 처리된 이미지 + manifest)."""
        digest = hashlib.sha1(Path(src_file).read_bytes()).hexdigest()[:16]
        dest_dir = color_dir(self.data_dir, key)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for k2 in ALL_CLASSES:                                   # 같은 이미지가 다른 라벨로 이미 있으면 라벨을 바꿈
            for old in color_dir(self.data_dir, k2).glob(f"{digest}_*.jpg"):
                if k2 != key:
                    old.unlink()
        img, _m, info, cues = analyze_for_pipeline(safe_rgb_image(Path(src_file)), extract)
        tag = "ex" if info.get("extracted") else "fb"
        dest = dest_dir / f"{digest}_{tag}.jpg"
        existed = dest.exists()
        img.save(dest, quality=95)
        manifest_add(f"{dest_dir.name}/{dest.name}", key, source, cues)
        return not existed

    @staticmethod
    def _dedupe_folder(folder: Path) -> int:
        """내용이 완전히 같은 중복 파일 삭제 (Bing은 같은 사진을 반복해서 돌려주는 경우가 많음)."""
        seen, removed = set(), 0
        for f in sorted(list_image_files(folder)):
            try:
                digest = hashlib.sha1(f.read_bytes()).hexdigest()
            except Exception:
                continue
            if digest in seen:
                f.unlink()
                removed += 1
            else:
                seen.add(digest)
        return removed

    def download_bing_images(self, target_dir, per_class: int = 30, progress=None):
        """
        Bing에서 <target_dir>/갈색, 황색, 녹색, 흑색, 적색, 회백색 폴더로 후보 이미지를 내려받음.
        학습 데이터에는 자동으로 들어가지 않으며, 직접 검토한 뒤 "1. 데이터셋 만들기"로 가져와야 함.
        """
        try:
            from icrawler.builtin import BingImageCrawler
        except Exception as exc:
            raise RuntimeError("icrawler가 설치되어 있지 않습니다.  pip install -U icrawler") from exc

        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)
        result: Dict[str, int] = {}
        for idx, key in enumerate(COLOR_CLASSES, start=1):
            folder = color_dir(target, key)
            folder.mkdir(parents=True, exist_ok=True)
            before = len(list_image_files(folder))
            if progress:
                progress(f"Bing 다운로드: {color_ko(key)} ({idx}/{len(COLOR_CLASSES)})")
            crawler = BingImageCrawler(storage={"root_dir": str(folder)}, downloader_threads=4,
                                       log_level=logging.ERROR)
            crawler.crawl(keyword=COLOR_INFO[key]["query"], max_num=per_class,
                          min_size=(200, 200), file_idx_offset="auto")
            purge_non_images(folder)                         # 3D mesh/압축/깨진 파일 삭제
            self._dedupe_folder(folder)
            result[key] = max(0, len(list_image_files(folder)) - before)
        return target, result


class StoolFolderDataset(Dataset):
    """(fix) replaces ImageFolder: ImageFolder raises when a class folder (e.g. type_6) is empty."""
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = safe_rgb_image(Path(path))
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def collect_samples() -> Tuple[List[str], List[Tuple[str, int]], Dict[str, int]]:
    counts = {k: len(list_image_files(color_dir(DATA_DIR, k))) for k in ALL_CLASSES}
    classes = [k for k in ALL_CLASSES if counts[k] > 0]
    samples = []
    for idx, key in enumerate(classes):
        samples += [(str(p), idx) for p in sorted(list_image_files(color_dir(DATA_DIR, key)))]
    return classes, samples, counts


def macro_ovr_auc(y_true, y_prob) -> float:
    """(fix) macro one-vs-rest AUC over the classes that actually occur in the validation split
    (sklearn's multi_class='ovr' raises if any class is missing from y_true)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    aucs = []
    for c in range(y_prob.shape[1]):
        pos = y_true == c
        if pos.sum() == 0 or pos.sum() == len(pos):
            continue
        aucs.append(roc_auc_score(pos.astype(int), y_prob[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


# =============================================================================
# Model
# =============================================================================
class StoolModel:
    def __init__(self):
        if not TORCH_AVAILABLE:
            raise RuntimeError("모델 학습/분석에는 PyTorch, torchvision, scikit-learn이 필요합니다.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.class_names = None
        self._eval_tf = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def build(self, num_classes: int):
        try:
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        except Exception:
            model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    def train_on(self, train_samples, val_samples, classes: List[str], epochs=25, batch_size=8, patience=5, callback=None):
        """
        미리 나눈 학습/검증(holdout) 샘플로 학습.  samples = [(경로, 클래스 인덱스)].
        검증 데이터는 학습에 쓰이지 않는다.  best 검증 AUC 체크포인트를 MODEL_PATH 에 저장한다.
        (이 CNN 경로는 torch 환경에서만 실행됨)
        """
        set_seed()
        train_tf = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.08, contrast=0.05),     # 색이 단서이므로 hue/채도는 변형하지 않음
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.class_names = list(classes)
        n_cls = len(classes)
        train_loader = DataLoader(StoolFolderDataset(train_samples, train_tf), batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(StoolFolderDataset(val_samples, self._eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
        labels = np.array([y for _, y in train_samples])
        counts = np.bincount(labels, minlength=n_cls).astype(np.float32)
        weights = counts.sum() / (n_cls * np.maximum(counts, 1.0))        # 드문 category가 무시되지 않도록
        self.model = self.build(n_cls).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=self.device))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        best_auc, best_epoch, no_improve = -1.0, 0, 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            running = 0.0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(x), y)
                loss.backward()
                optimizer.step()
                running += float(loss.item())
            self.model.eval()
            y_true, y_prob = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    y_prob.extend(torch.softmax(self.model(x.to(self.device)), dim=1).cpu().numpy())
                    y_true.extend(y.numpy())
            try:
                auc = macro_ovr_auc(y_true, y_prob)
            except Exception:
                auc = float("nan")
            if callback:
                callback(f"CNN 에폭 {epoch}/{epochs} | 손실={running / max(1, len(train_loader)):.4f} | 검증 AUC={auc:.4f}")
            if np.isfinite(auc):
                scheduler.step(auc)
                if auc > best_auc:
                    best_auc, best_epoch, no_improve = float(auc), epoch, 0
                    MODEL_DIR.mkdir(exist_ok=True)
                    torch.save({"model_state_dict": self.model.state_dict(), "class_names": self.class_names,
                                "image_size": IMAGE_SIZE, "best_auc": best_auc, "best_epoch": best_epoch}, MODEL_PATH)
                    CLASS_NAMES_PATH.write_text(json.dumps(self.class_names, indent=2, ensure_ascii=False), encoding="utf-8")
                else:
                    no_improve += 1
            else:
                no_improve += 1
            if no_improve >= patience:
                break
        if best_epoch == 0:
            raise RuntimeError("유효한 검증 ROC-AUC가 계산되지 않아 CNN 체크포인트를 저장하지 못했습니다.")
        return {"best_auc": best_auc, "best_epoch": best_epoch, "device": str(self.device)}

    def load_best(self):
        return self.load()

    def load(self):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch를 사용할 수 없습니다.")
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"모델 파일이 없습니다: {MODEL_PATH}")
        try:
            checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        except TypeError:  # weights_only를 지원하지 않는 이전 torch
            checkpoint = torch.load(MODEL_PATH, map_location="cpu")
        names = list(checkpoint["class_names"])
        if not names or any(n not in ALL_CLASSES for n in names):
            raise RuntimeError("이전 방식(Bristol type_1~7) 모델입니다. 색상 category로 다시 학습해 주세요.\n"
                               f"(저장된 category: {names})")
        self.class_names = names
        self.model = self.build(len(names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        return checkpoint

    def predict_many(self, images: List[Image.Image]) -> np.ndarray:
        if self.model is None:
            self.load()
        self.model.eval()
        x = torch.stack([self._eval_tf(im.convert("RGB")) for im in images]).to(self.device)
        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1).cpu().numpy()

    def predict(self, image: Image.Image):
        probs = self.predict_many([image])[0]
        order = np.argsort(probs)[::-1]
        return [(self.class_names[i], float(probs[i])) for i in order]


# =============================================================================
# Clinical checklist (screening flag only, never a diagnosis)
# =============================================================================
URGENT_KEYS = ["visible_blood", "black_tarry", "severe_pain", "fainting"]
RISK_KEYS = ["persistent_diarrhea", "persistent_constipation", "unintentional_weight_loss", "fever"]
CLINICAL_KEYS = [
    ("혈변", "visible_blood"), ("타르변", "black_tarry"),
    ("복통", "severe_pain"), ("실신", "fainting"),
    ("설사", "persistent_diarrhea"), ("변비", "persistent_constipation"),
    ("체중감소", "unintentional_weight_loss"), ("발열", "fever"),
]
SYMPTOM_LABELS = [
    ("눈에 보이는 혈변", "visible_blood"), ("검고 끈적한 변 (타르변)", "black_tarry"),
    ("심한 복통", "severe_pain"), ("실신 / 어지러움", "fainting"),
    ("지속되는 설사", "persistent_diarrhea"), ("지속되는 변비", "persistent_constipation"),
    ("의도치 않은 체중 감소", "unintentional_weight_loss"), ("발열", "fever"),
]


# 대변 경직도(단단한 정도) 토글: 하나만 켤 수 있고, 모두 꺼져 있으면 "보통"
CONSIST_KEYS = {"stool_hard": "hard", "stool_loose": "loose", "stool_watery": "watery"}
CONSIST_KO = {"normal": "보통", "hard": "딱딱함", "loose": "무름", "watery": "물설사"}


def josa_ro(word: str) -> str:
    """'~으로/로' 조사 선택 (받침이 있고 ㄹ이 아니면 '으로')."""
    ch = word[-1]
    if "가" <= ch <= "힣":
        jong = (ord(ch) - 0xAC00) % 28
        return word + ("으로" if jong not in (0, 8) else "로")
    return word + "로"


def current_consistency(answers: Dict[str, bool]) -> str:
    for key, name in CONSIST_KEYS.items():
        if answers.get(key, False):
            return name
    return "normal"


# ---------------------------------------------------------------------------
# 음식·음료·보충제 색소 침착도 (대변 색에 물들일 가능성).
#   값 = 해당 색으로 대변이 물들 가능성의 정성적 추정치 (0~1).  문헌·임상 상식 기반의 대략적인 값이며
#   개인차가 크고 임상 검증이 필요함 -> 연구/데모용으로 자유롭게 조정할 것.
#   {색상 key: 침착도}   그룹: drink(음료) / food(음식) / supp(보충제·약·검사)
# ---------------------------------------------------------------------------
FOOD_PIGMENTS = {
    "beet_juice":   ("비트 주스",                "drink", {"red": 0.85}),
    "tomato_juice": ("토마토 주스·케첩",          "drink", {"red": 0.50}),
    "red_dye_drink": ("붉은 색소 음료 (펀치·젤리)", "drink", {"red": 0.65}),
    "green_juice":  ("녹즙·시금치 주스",          "drink", {"green": 0.80, "black": 0.20}),
    "blue_dye_drink": ("파란 색소 음료",          "drink", {"green": 0.55}),
    "berry_juice":  ("블루베리·아로니아 주스",     "drink", {"black": 0.50, "green": 0.25}),
    "coffee_cocoa": ("진한 커피·코코아",           "drink", {"brown": 0.40, "black": 0.25}),
    "beet":         ("비트",                    "food",  {"red": 0.85}),
    "dragonfruit":  ("레드 용과",                "food",  {"red": 0.80}),
    "red_candy":    ("붉은 색소 사탕·케이크",      "food",  {"red": 0.60}),
    "watermelon":   ("수박",                    "food",  {"red": 0.30}),
    "spinach":      ("시금치·케일 등 녹색 채소",   "food",  {"green": 0.75, "black": 0.20}),
    "green_dye":    ("녹색 색소 과자·아이싱",      "food",  {"green": 0.55}),
    "carrot":       ("당근·고구마·단호박",         "food",  {"yellow": 0.60}),
    "curry":        ("카레·강황",                "food",  {"yellow": 0.75}),
    "yellow_dye":   ("황색 색소 음식",            "food",  {"yellow": 0.50}),
    "blueberry":    ("블루베리·블랙베리·오디",     "food",  {"black": 0.50, "green": 0.25}),
    "squid_ink":    ("오징어 먹물",              "food",  {"black": 0.80}),
    "licorice":     ("블랙 감초 사탕",            "food",  {"black": 0.55}),
    "chocolate":    ("다크 초콜릿",              "food",  {"brown": 0.40, "black": 0.25}),
    "iron":         ("철분제",                  "supp",  {"black": 0.85, "green": 0.35}),
    "charcoal":     ("활성탄(숯) 제품",           "supp",  {"black": 0.85}),
    "bismuth":      ("비스무트 위장약",           "supp",  {"black": 0.80}),
    "spirulina":    ("스피룰리나·클로렐라",        "supp",  {"green": 0.75, "black": 0.25}),
    "barium":       ("바륨 조영 검사 직후",        "supp",  {"pale": 0.85}),
    "antacid_al":   ("알루미늄 제산제",           "supp",  {"pale": 0.50}),
}
FOOD_GROUPS = [("drink", "음료"), ("food", "음식"), ("supp", "보충제 · 약 · 검사")]


def pigment_level(score: float) -> str:
    return "높음" if score >= 0.7 else ("중간" if score >= 0.4 else ("낮음" if score > 0 else "없음"))


def pigment_effect(selected: Dict[str, bool], color: Optional[str]) -> Tuple[float, List[str]]:
    """선택한 음식·음료가 `color` 색으로 대변을 물들일 가능성 (noisy-OR) 과 기여 항목 이름(침착도 큰 순)."""
    if color is None:
        return 0.0, []
    items = []
    for key, on in selected.items():
        if on and key in FOOD_PIGMENTS:
            deg = FOOD_PIGMENTS[key][2].get(color, 0.0)
            if deg > 0:
                items.append((deg, FOOD_PIGMENTS[key][0]))
    if not items:
        return 0.0, []
    miss = 1.0
    for deg, _ in items:
        miss *= (1.0 - deg)
    items.sort(reverse=True)
    return 1.0 - miss, [name for _, name in items]


def food_affinity_text(key: str) -> str:
    deg = FOOD_PIGMENTS[key][2]
    return ", ".join(f"{color_ko(c)} {pigment_level(v)}" for c, v in sorted(deg.items(), key=lambda kv: -kv[1]))


class ClinicalTriage:
    """
    경고 증상은 식이/약물 요인으로 낮추어 평가하지 않음 (스크리닝 표시일 뿐 진단이 아님).
    경직도는 한 번의 대변만으로는 흔하므로 단독으로는 점수를 올리지 않고,
    같은 방향의 지속 증상(설사/변비/발열)과 함께 있을 때만 근거를 보강한다.
    """
    def evaluate(self, answers: Dict[str, bool]) -> Tuple[str, float, List[str]]:
        urgent = [k for k in URGENT_KEYS if answers.get(k, False)]
        if urgent:
            return "URGENT", 1.0, urgent
        risk_count = sum(bool(answers.get(k, False)) for k in RISK_KEYS)
        cons = current_consistency(answers)
        if cons in ("loose", "watery") and answers.get("persistent_diarrhea", False):
            risk_count += 1
        if cons == "hard" and answers.get("persistent_constipation", False):
            risk_count += 1
        if cons == "watery" and answers.get("fever", False):
            risk_count += 1
        score = min(0.75, 0.15 * risk_count)
        if risk_count >= 2:
            return "MODERATE", score, []
        return "LOW", score, []


# 내부 키(LOW/MODERATE/URGENT)는 유지하되 화면에는 진단·응급도처럼 보이지 않는 '참고 표시'만 쓴다
TRIAGE_TEXT = {"LOW": "표시 없음", "MODERATE": "확인 권고", "URGENT": "의료진 확인 권고"}


# (색상, 경직도) 조합별 2번째 줄 + 표정.  색 기반 참고 정보이며 진단이 아님.
COMBO_LINE2 = {
    ("brown", "hard"): ("수분과 식이섬유를 조금 늘려 보면 도움이 될 수 있어요~", "worried"),
    ("brown", "loose"): ("며칠 지켜보면서 수분을 충분히 마셔요~", "worried"),
    ("brown", "watery"): ("탈수되지 않게 수분을 챙기고, 계속되면 의료진에게 문의해 보세요.", "worried"),
    ("yellow", "hard"): ("식사 습관을 점검하고, 계속되면 의료진에게 확인해 보세요.", "worried"),
    ("yellow", "loose"): ("기름진 설사일 수 있어요. 며칠 계속되면 의료진에게 확인해 보세요.", "worried"),
    ("yellow", "watery"): ("수분을 챙기고, 계속되거나 열이 나면 의료진에게 문의해 보세요.", "worried"),
    ("green", "hard"): ("흔하지 않은 조합이에요. 식단을 확인하고 계속되면 상담해 보세요.", "worried"),
    ("green", "loose"): ("장이 빨리 움직였을 수 있어요. 수분을 챙겨요~", "worried"),
    ("green", "watery"): ("수분 보충이 중요해요. 하루 넘게 계속되면 의료진에게 문의해 보세요.", "worried"),
    ("black", "hard"): ("철분제 영향일 수 있지만, 계속되면 의료진 확인을 권해요. (참고 표시)", "worried"),
    ("black", "loose"): ("검고 무른 변이 계속되면 의료진 확인을 권해요. (참고 표시, 진단 아님)", "worried"),
    ("black", "watery"): ("검은 물설사가 계속되면 의료진 확인을 권해요. (참고 표시, 진단 아님)", "worried"),
    ("red", "hard"): ("딱딱한 변 때문일 수도 있어요. 붉은 기가 계속되면 의료진 확인을 권해요.", "worried"),
    ("red", "loose"): ("붉고 무른 변이 계속되면 의료진 확인을 권해요. (참고 표시, 진단 아님)", "worried"),
    ("red", "watery"): ("붉은 물설사가 계속되면 의료진 확인을 권해요. (참고 표시, 진단 아님)", "worried"),
    ("pale", "hard"): ("색이 옅고 딱딱한 상태가 계속되면 의료진에게 상담해 보세요.", "worried"),
    ("pale", "loose"): ("옅고 무른 변이 계속되면 의료진 확인을 권해요. (참고 표시)", "worried"),
    ("pale", "watery"): ("옅은 물설사가 계속되면 탈수가 걱정돼요. 의료진 확인을 권해요.", "worried"),
}


def avatar_message(color: Optional[str], prob: float, level: str, urgent: List[str],
                   consistency: str = "normal", pigment: Optional[Tuple[float, List[str]]] = None,
                   extraction: Optional[str] = None) -> Tuple[str, str, str]:
    """
    분석 결과(색상) + 사용자가 켠 경직도 토글을 합쳐 아바타(물방울) 말투로 2줄 요약.
    returns (1줄, 2줄, 표정 mood).  mood: happy | worried | alert.  진단이 아님.
    """
    if urgent:
        return ("체크하신 증상은 의료진 상담이 필요한 신호일 수 있어요.",
                "사진 분석과 상관없이 의료진에게 문의해 보세요. (진단이 아니에요)", "alert")
    if color is None:
        return ("분석 결과를 가져오지 못했어요.", "사진을 다시 골라서 분석해 볼까요?", "worried")
    name = color_ko(color)
    p = f"점수 {prob:.0%}"                                  # 확률/보정된 신뢰도가 아니라 모델 점수
    cons_ko = CONSIST_KO.get(consistency, "보통")
    if prob < 0.5:
        tail = "" if consistency == "normal" else f" (경도: {cons_ko})"
        return (f"아직 확신이 낮아요 ({p}). {name} 쪽으로 보이긴 해요.{tail}",
                "밝은 자연광에서 다시 찍어 주면 더 잘 볼 수 있어요!", "worried")
    if consistency != "normal" and (color, consistency) in COMBO_LINE2:
        l2, mood = COMBO_LINE2[(color, consistency)]
        l1 = f"{name} 계열이고 {cons_ko} 상태예요 ({p})."
        if consistency == "hard" and pigment and pigment[0] >= 0.4 and color != "brown":
            l2 = _pigment_line2(pigment)       # 묽은 변(무름/물설사)일 때는 색소로 설명하지 않고 그대로 경고
            mood = "worried"
        return l1, l2, mood
    msgs = {
        "brown": (f"{name} 계열로 보여요 ({p})! 색은 편안한 편이에요~",
                  "지금처럼 물 많이 마시고 규칙적으로 지내요!", "happy"),
        "yellow": (f"노란빛이 도는 {name}이에요 ({p}). 기름진 음식 영향일 수 있어요.",
                   "며칠 이어지거나 배가 불편하면 의료진에게 확인해 보세요~", "worried"),
        "green": (f"초록빛이 보여요 ({p})! 채소나 빠른 장 운동 때문일 수 있어요.",
                  "설사가 함께라면 수분을 챙기고 상태를 지켜봐요~", "worried"),
        "black": (f"색이 많이 어두워요 ({p}). 철분제나 음식 영향일 수도 있어요.",
                  "검고 끈적하거나 어지러운 증상이 있으면 의료진에게 문의해 보세요. (참고 표시)", "worried"),
        "red": (f"붉은 기가 보여요 ({p}). 음식 때문일 수도 있지만 출혈도 배제할 수 없어요.",
                "피가 보이거나 통증이 있으면 의료진에게 문의해 보세요. (참고 표시)", "worried"),
        "pale": (f"색이 아주 옅은 {name}이에요 ({p}).",
                 "계속되면 의료진에게 상담해 보세요. (참고 표시)", "worried"),
    }
    l1, l2, mood = msgs.get(color, (f"{name}으로 보여요 ({p}).", "참고용이에요. 걱정되면 의료진과 상담해 보세요.", "worried"))
    if level == "MODERATE" and mood == "happy":
        l2, mood = "체크한 증상이 있으니 며칠 지켜보고 의료진 상담도 생각해 보세요.", "worried"
    if pigment and pigment[0] >= 0.4 and color != "brown":
        l2 = _pigment_line2(pigment)               # 음식·약 색소로 설명될 수 있는 색
        if mood == "alert" and pigment[0] >= 0.6:
            mood = "worried"
    if extraction and mood != "alert":             # 대변 영역 추출이 불확실하면 결과를 참고용으로만
        if extraction == "fail":
            l1 = f"대변 영역을 못 찾아 사진 전체로 봤어요 ({name} {p})."
            l2 = "변기 배경이 섞였을 수 있어요. 대변이 가운데 오게 다시 찍어 주세요!"
        else:
            l2 = "대변 영역 경계가 불확실해서 참고만 해 주세요. 다시 찍으면 더 정확해요!"
        mood = "worried"
    return l1, l2, mood


def _pigment_line2(pigment: Tuple[float, List[str]]) -> str:
    names = ", ".join(pigment[1][:2])
    return f"{names} 영향으로 색이 달라졌을 수 있어요 (침착도 {pigment_level(pigment[0])}). 이틀 뒤에도 같으면 의료진 확인을 권해요."


# =============================================================================
# Rendering engine  (pure PIL / numpy -> everything is drawn in the 2576x1438
# coordinate space of the design image "똥시안3.png" and scaled to the window)
# =============================================================================
MW, MH = 2576, 1438          # design-image size
SS = 3                       # super-sampling for shape masks


@lru_cache(maxsize=96)
def get_font(px: int, bold: bool = True):
    win = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    bold_c = [os.path.join(win, "malgunbd.ttf"), "/System/Library/Fonts/AppleSDGothicNeo.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
              os.path.join(win, "segoeuib.ttf"), os.path.join(win, "arialbd.ttf"),
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
    reg_c = [os.path.join(win, "malgun.ttf"), "/System/Library/Fonts/AppleSDGothicNeo.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
             os.path.join(win, "segoeui.ttf"), os.path.join(win, "arial.ttf"),
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for path in (bold_c if bold else reg_c):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, px)
            except Exception:
                continue
    try:
        return ImageFont.load_default(px)
    except Exception:
        return ImageFont.load_default()


def wrap_text(text: str, font, max_px: float) -> List[str]:
    lines, cur = [], ""
    for word in text.split(" "):
        trial = (cur + " " + word).strip()
        if font.getlength(trial) <= max_px:
            cur = trial
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if font.getlength(word) <= max_px:
            cur = word
        else:  # very long token (e.g. Korean without spaces): break by character
            piece = ""
            for ch in word:
                if font.getlength(piece + ch) > max_px and piece:
                    lines.append(piece)
                    piece = ch
                else:
                    piece += ch
            cur = piece
    if cur:
        lines.append(cur)
    return lines


# ---- primitive constructors (all in design-image coordinates) ---------------
def RR(x0, y0, x1, y1, r):
    return ("rr", x0, y0, x1, y1, r)


def EL(x0, y0, x1, y1):
    return ("el", x0, y0, x1, y1)


def PG(pts):
    return ("poly", list(pts))


def LN(pts, w):
    return ("ln", list(pts), w)


def CI(cx, cy, r):
    return EL(cx - r, cy - r, cx + r, cy + r)


def star4(cx, cy, R, k=0.30):
    pts = []
    for i in range(8):
        a = math.radians(-90 + i * 45)
        rr = R if i % 2 == 0 else R * k
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def star5(cx, cy, R, k=0.5):
    pts = []
    for i in range(10):
        a = math.radians(-90 + i * 36)
        rr = R if i % 2 == 0 else R * k
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def heart(cx, cy, size):
    t = np.linspace(0, 2 * math.pi, 64)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    k = size / 34.0
    return [(cx + xi * k, cy + yi * k) for xi, yi in zip(x, y)]


def leaf(x, y, length, width, ang):
    u = np.linspace(0, 1, 16)
    half = width / 2 * np.sin(np.pi * u) ** 0.8
    up = [(ui * length, -hi) for ui, hi in zip(u, half)]
    lo = [(ui * length, hi) for ui, hi in zip(u[::-1], half[::-1])]
    a = math.radians(ang)
    ca, sa = math.cos(a), math.sin(a)
    return [(x + px * ca - py * sa, y + px * sa + py * ca) for px, py in up + lo]


def _bbox(prims):
    xs, ys = [], []
    for p in prims:
        t = p[0]
        if t in ("rr", "el"):
            xs += [p[1], p[3]]
            ys += [p[2], p[4]]
        elif t == "poly":
            xs += [q[0] for q in p[1]]
            ys += [q[1] for q in p[1]]
        elif t == "ln":
            w = p[2] / 2
            xs += [q[0] - w for q in p[1]] + [q[0] + w for q in p[1]]
            ys += [q[1] - w for q in p[1]] + [q[1] + w for q in p[1]]
    return min(xs), min(ys), max(xs), max(ys)


class Stage:
    """Maps design-image coordinates to window pixels (aspect-preserving, centered)."""
    def __init__(self, W: int, H: int):
        self.W, self.H = W, H
        self.s = min(W / MW, H / MH)
        self.ox = (W - MW * self.s) / 2
        self.oy = (H - MH * self.s) / 2

    def rect_px(self, r):
        x0 = int(math.floor(self.ox + r[0] * self.s))
        y0 = int(math.floor(self.oy + r[1] * self.s))
        x1 = int(math.ceil(self.ox + r[2] * self.s))
        y1 = int(math.ceil(self.oy + r[3] * self.s))
        return max(0, x0), max(0, y0), min(self.W, x1), min(self.H, y1)


class Canvas2D:
    """RGBA image + vector-style painting in design-image coordinates."""
    def __init__(self, stage: Stage, img: Image.Image, off=(0, 0)):
        self.st, self.img, self.off = stage, img, off

    def _P(self, x, y):
        return (self.st.ox + x * self.st.s - self.off[0], self.st.oy + y * self.st.s - self.off[1])

    # -- masks -------------------------------------------------------------
    def _mask(self, prims, wl, wt, w, h, inset_px):
        s = self.st.s
        m = Image.new("L", (w * SS, h * SS), 0)
        d = ImageDraw.Draw(m)
        k = inset_px * SS
        for p in prims:
            t = p[0]
            if t in ("rr", "el"):
                x0, y0 = self._P(p[1], p[2])
                x1, y1 = self._P(p[3], p[4])
                x0, y0 = (x0 - wl) * SS + k, (y0 - wt) * SS + k
                x1, y1 = (x1 - wl) * SS - k, (y1 - wt) * SS - k
                if x1 <= x0 or y1 <= y0:
                    continue
                if t == "rr":
                    d.rounded_rectangle((x0, y0, x1, y1), radius=max(0.0, p[5] * s * SS - k), fill=255)
                else:
                    d.ellipse((x0, y0, x1, y1), fill=255)
            elif t == "poly":
                d.polygon([((self._P(*q)[0] - wl) * SS, (self._P(*q)[1] - wt) * SS) for q in p[1]], fill=255)
            elif t == "ln":
                pts = [((self._P(*q)[0] - wl) * SS, (self._P(*q)[1] - wt) * SS) for q in p[1]]
                wd = max(1, int(p[2] * s * SS))
                d.line(pts, fill=255, width=wd, joint="curve")
                for (qx, qy) in (pts[0], pts[-1]):
                    d.ellipse((qx - wd / 2, qy - wd / 2, qx + wd / 2, qy + wd / 2), fill=255)
        return m.resize((w, h), Image.Resampling.LANCZOS)

    def _blend(self, wl, wt, rgb, a):
        h, w = a.shape
        dst = np.asarray(self.img.crop((wl, wt, wl + w, wt + h)), dtype=np.float32)
        da = dst[..., 3:4] / 255.0
        sa = a[..., None]
        oa = sa + da * (1 - sa)
        orgb = (rgb * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6)
        out = np.concatenate([orgb, oa * 255.0], axis=2)
        self.img.paste(Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGBA"), (wl, wt))

    @staticmethod
    def _fill_arrays(fill, h, w, wt, top_px, bot_px):
        if fill[0] == "g":
            t = np.clip((wt + np.arange(h) + 0.5 - top_px) / max(1.0, bot_px - top_px), 0, 1).astype(np.float32)
            a = np.array(fill[1], np.float32)
            b = np.array(fill[2], np.float32)
            if a.size == 3:
                a = np.append(a, 255.0)
            if b.size == 3:
                b = np.append(b, 255.0)
            col = a[None, :] * (1 - t[:, None]) + b[None, :] * t[:, None]
            rgb = np.broadcast_to(col[:, None, :3], (h, w, 3))
            al = np.broadcast_to(col[:, None, 3] / 255.0, (h, w))
        else:
            c = np.array(fill, np.float32)
            rgb = np.broadcast_to(c[:3], (h, w, 3))
            al = np.full((h, w), (c[3] / 255.0) if c.size > 3 else 1.0, np.float32)
        return rgb, al

    # -- public painting API --------------------------------------------------
    def paint(self, prims, fill=None, outline=None, ow=0.0, shadow=None, opacity=1.0):
        s = self.st.s
        bx0, by0, bx1, by1 = _bbox(prims)
        pad = ow + 3 + ((shadow[2] * 3 + max(abs(shadow[0]), abs(shadow[1]))) if shadow else 0)
        gx0, gy0 = self._P(bx0 - pad, by0 - pad)
        gx1, gy1 = self._P(bx1 + pad, by1 + pad)
        W, H = self.img.size
        wl, wt = max(int(math.floor(gx0)), 0), max(int(math.floor(gy0)), 0)
        wr, wb = min(int(math.ceil(gx1)), W), min(int(math.ceil(gy1)), H)
        w, h = wr - wl, wb - wt
        if w <= 0 or h <= 0:
            return
        top_px, bot_px = self._P(bx0, by0)[1], self._P(bx1, by1)[1]
        outer = self._mask(prims, wl, wt, w, h, 0.0)
        if shadow:
            dx, dy, blur, col = shadow
            sh = ImageChops.offset(outer, int(round(dx * s)), int(round(dy * s)))
            sh = sh.filter(ImageFilter.GaussianBlur(max(0.1, blur * s)))
            a = np.asarray(sh, np.float32) / 255.0 * ((col[3] / 255.0) if len(col) > 3 else 1.0) * opacity
            self._blend(wl, wt, np.broadcast_to(np.array(col[:3], np.float32), (h, w, 3)), a)
        o = np.asarray(outer, np.float32) / 255.0
        fillmask = o
        if outline is not None and ow > 0:
            inner = np.asarray(self._mask(prims, wl, wt, w, h, ow * s), np.float32) / 255.0
            oa = (outline[3] / 255.0) if len(outline) > 3 else 1.0
            self._blend(wl, wt, np.broadcast_to(np.array(outline[:3], np.float32), (h, w, 3)),
                        np.clip(o - inner, 0, 1) * oa * opacity)
            fillmask = inner
        if fill is not None:
            rgb, fa = self._fill_arrays(fill, h, w, wt, top_px, bot_px)
            self._blend(wl, wt, rgb, fillmask * fa * opacity)

    def text(self, xy, txt, size, fill, bold=True, anchor="mm", stroke=None, max_w=None):
        s = self.st.s
        sz = size
        if max_w:
            while sz > 10:
                if get_font(max(6, int(round(sz * s))), bold).getlength(txt) <= max_w * s:
                    break
                sz -= 2
        font = get_font(max(6, int(round(sz * s))), bold)
        x, y = self._P(*xy)
        kw = {}
        if stroke:
            kw = dict(stroke_width=max(1, int(round(stroke[1] * s))), stroke_fill=stroke[0])
        ImageDraw.Draw(self.img).text((x, y), txt, font=font, fill=tuple(fill[:3]), anchor=anchor, **kw)

    def lines(self, cx, y_first, gap, lines, size, fill, bold=False, anchor="mm"):
        for i, ln in enumerate(lines):
            self.text((cx, y_first + i * gap), ln, size, fill, bold=bold, anchor=anchor)


# =============================================================================
# Static scene (background + frames + decorations)
# =============================================================================
def make_background(W: int, H: int) -> Image.Image:
    ys = np.linspace(0, 1, H)
    stops = [(0.0, (245, 217, 246)), (0.28, (208, 192, 243)), (0.55, (178, 174, 234)),
             (0.80, (198, 180, 238)), (1.0, (240, 210, 247))]
    col = np.stack([np.interp(ys, [p[0] for p in stops], [p[1][ch] for p in stops]) for ch in range(3)], axis=1)
    arr = np.repeat(col[:, None, :], W, axis=1)
    xs = np.abs(np.linspace(-1, 1, W))[None, :, None]
    pink = np.array([246, 214, 240], np.float32)[None, None, :]
    arr = arr * (1 - 0.22 * xs ** 2) + pink * (0.22 * xs ** 2)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def sparkle(c: Canvas2D, x, y, R, color=(255, 226, 120)):
    c.paint([CI(x, y, R * 1.1)], fill=(255, 246, 200, 70))
    c.paint([PG(star4(x, y, R))], fill=color)


def draw_background_decor(c: Canvas2D):
    cl = (252, 232, 250, 150)
    c.paint([EL(-200, -150, 420, 230), EL(80, -120, 500, 160)], fill=(246, 214, 244, 200))
    c.paint([EL(2090, -120, 2800, 210), EL(2250, -80, 2700, 250)], fill=(238, 214, 246, 190))
    for (x0, y0, x1, y1) in [(-120, 1180, 360, 1500), (200, 1330, 640, 1560), (760, 1330, 1240, 1560),
                             (1300, 1360, 1800, 1580), (1760, 1300, 2260, 1560), (2160, 1250, 2700, 1560)]:
        c.paint([EL(x0, y0, x1, y1)], fill=cl)
    for (x0, y0, x1, y1) in [(1780, 760, 2200, 1100), (2000, 640, 2680, 1000), (1700, 1000, 2200, 1280)]:
        c.paint([EL(x0, y0, x1, y1)], fill=(214, 204, 246, 120))
    c.paint([EL(-160, 760, 330, 1100), EL(-60, 900, 260, 1180)], fill=(232, 214, 250, 130))
    for (x, y, R) in [(170, 222, 38), (525, 155, 32), (912, 340, 50), (870, 425, 32), (835, 295, 22),
                      (2093, 155, 48), (2160, 195, 26), (1812, 648, 34), (825, 1362, 40),
                      (2475, 1380, 38), (2532, 352, 22), (2310, 1215, 22)]:
        sparkle(c, x, y, R)
    for (x, y, R) in [(55, 325, 22), (1583, 268, 20)]:
        c.paint([PG(star4(x, y, R))], fill=(248, 190, 214))
    for (x, y, r) in [(462, 122, 7), (1886, 265, 6), (58, 632, 8), (864, 676, 7), (1690, 656, 6), (2118, 1236, 8), (1496, 548, 6)]:
        c.paint([CI(x, y, r)], fill=(255, 255, 255, 220))


def draw_header(c: Canvas2D, device_lines: Tuple[str, str]):
    prims = [RR(480, -120, 2095, 150, 60)] + [EL(cx - 150, 95, cx + 150, 222) for cx in (590, 840, 1090, 1340, 1590, 1840, 1990)]
    c.paint(prims, fill=("g", (228, 214, 249), (206, 188, 240)), outline=(186, 160, 230), ow=6,
            shadow=(0, 8, 14, (120, 90, 170, 70)))
    c.text((1288, 92), "대변 이미지 분석 파이프라인", 84, (74, 34, 126), stroke=((255, 255, 255), 5), max_w=1290)
    # device chip
    c.paint([RR(2205, 22, 2545, 135, 34)], fill=(222, 214, 247), outline=(190, 175, 235), ow=4,
            shadow=(0, 5, 8, (110, 80, 160, 60)))
    c.paint([RR(2240, 44, 2306, 110, 10)], fill=("g", (170, 226, 186), (128, 200, 150)), outline=(80, 140, 110), ow=3)
    for i in range(4):
        c.paint([RR(2248 + i * 14, 34, 2254 + i * 14, 44, 2)], fill=(90, 150, 120))
        c.paint([RR(2248 + i * 14, 110, 2254 + i * 14, 120, 2)], fill=(90, 150, 120))
    c.text((2273, 78), "GPU", 24, (46, 100, 72))
    c.text((2328, 62), device_lines[0], 34, (86, 52, 140), anchor="lm", max_w=205)
    c.text((2328, 104), device_lines[1], 34, (86, 52, 140), anchor="lm", max_w=205)


BTN_X = (187, 708)
BTN_Y = [511, 637, 763, 889, 1015, 1141]
BTN_LABELS = ["1. 데이터셋 만들기", "2. 이미지 다운로드", "3. 데이터셋 점검",
              "4. 모델 학습 / 저장", "5. 이미지 선택", "6. 이미지 분석"]
BTN_ICON = {0: "poop", 2: "clip", 5: "scan"}


def draw_left_panel(c: Canvas2D):
    outer = [RR(97, 300, 800, 1330, 92), RR(205, 190, 690, 440, 130)]
    c.paint(outer, fill=("g", (247, 208, 238), (240, 184, 226)), outline=(218, 142, 202), ow=5,
            shadow=(0, 12, 16, (110, 70, 140, 70)))
    c.paint([RR(112, 425, 783, 1312, 62)], fill=(254, 240, 253), outline=(236, 204, 236), ow=3)
    c.text((447, 372), "데이터셋 & 모델", 56, (59, 22, 80), stroke=((255, 255, 255), 3), max_w=540)
    # status box frame (text is dynamic)
    c.paint([RR(240, 1210, 645, 1298, 24)], fill=(255, 247, 255), outline=(228, 194, 238), ow=3)
    # sleepy stars + moon
    c.paint([PG(star5(150, 1262, 40))], fill=("g", (176, 214, 242), (140, 194, 232)), outline=(100, 158, 206), ow=3)
    c.paint([LN([(136, 1262), (146, 1268), (156, 1262)], 3)], fill=(70, 100, 150))
    c.paint([PG(star5(212, 1352, 50))], fill=("g", (255, 230, 120), (250, 205, 90)), outline=(222, 160, 60), ow=3)
    c.paint([LN([(196, 1352), (206, 1360), (218, 1352)], 3)], fill=(150, 100, 40))
    c.text((300, 1352), "z", 40, (120, 84, 170), anchor="mm")
    c.text((332, 1330), "z", 30, (120, 84, 170), anchor="mm")
    c.paint([CI(705, 1255, 42)], fill=("g", (255, 232, 130), (250, 206, 96)), outline=(224, 170, 70), ow=3)
    c.paint([CI(727, 1244, 36)], fill=(254, 240, 253))
    c.text((738, 1222), "+", 24, (120, 84, 170))


def lantern(c: Canvas2D, x, y_top, y_body_top, y_body_bot, half_w):
    brown = (146, 104, 78)
    c.paint([LN([(x, y_top), (x, y_body_top)], 4)], fill=(150, 108, 84))
    c.paint([RR(x - 24, y_body_top - 6, x + 24, y_body_top + 16, 7)], fill=brown)
    c.paint([EL(x - half_w, y_body_top + 6, x + half_w, y_body_bot - 12)],
            fill=("g", (255, 226, 168), (240, 160, 84)), outline=(160, 108, 74), ow=4,
            shadow=(0, 6, 10, (140, 90, 60, 60)))
    c.paint([EL(x - half_w * 0.55, y_body_top + 34, x + half_w * 0.55, y_body_bot - 44)], fill=(255, 246, 206, 230))
    c.paint([EL(x - half_w * 0.8, y_body_top + 22, x - half_w * 0.45, y_body_top + 56)], fill=(255, 255, 255, 150))
    c.paint([RR(x - 22, y_body_bot - 22, x + 22, y_body_bot - 2, 7)], fill=brown)
    c.paint([LN([(x, y_body_bot - 2), (x, y_body_bot + 22)], 5)], fill=(210, 150, 110))
    c.paint([CI(x, y_body_bot + 26, 8)], fill=(214, 150, 112))


def draw_lanterns(c: Canvas2D):
    lantern(c, 1683, 222, 292, 445, 50)
    lantern(c, 1797, 190, 396, 570, 56)


def potted(c: Canvas2D, x, pot_top, pot_w, pot_h, pot_col, leaves):
    for (lx, ly, ll, lw, la, col) in leaves:
        c.paint([PG(leaf(lx, ly, ll, lw, la))], fill=col, outline=(90, 140, 90), ow=1.5)
    c.paint([RR(x - pot_w / 2, pot_top, x + pot_w / 2, pot_top + pot_h, 14)],
            fill=("g", pot_col, tuple(max(0, v - 22) for v in pot_col)), outline=(188, 168, 188), ow=3)


def draw_plants(c: Canvas2D):
    g1, g2 = (112, 172, 112), (150, 202, 132)
    # tall plant (left of the pedestal)
    leaves = [(892, 1146, 150, 44, -98, g1), (892, 1146, 130, 40, -76, g2), (892, 1146, 120, 38, -122, g2),
              (892, 1146, 100, 34, -58, g1), (892, 1146, 98, 34, -140, g1), (892, 1146, 80, 30, -38, g2)]
    potted(c, 892, 1140, 84, 92, (224, 210, 230), leaves)
    # succulent
    leaves = [(948, 1252, 62, 30, a, (126, 188, 132) if i % 2 else (150, 204, 150)) for i, a in enumerate(range(-170, 10, 22))]
    potted(c, 948, 1250, 86, 52, (236, 226, 216), leaves)


def draw_plant_right(c: Canvas2D):
    g1, g2 = (112, 172, 112), (150, 202, 132)
    leaves = [(1898, 1300, 96, 34, -100, g1), (1898, 1300, 86, 32, -72, g2), (1898, 1300, 84, 32, -128, g2),
              (1898, 1300, 70, 28, -48, g1), (1898, 1300, 70, 28, -152, g1)]
    potted(c, 1898, 1296, 80, 80, (236, 214, 200), leaves)


def draw_dome_scene(c: Canvas2D):
    # pedestal
    c.paint([RR(962, 1070, 1614, 1275, 48)], fill=("g", (228, 176, 134), (196, 134, 98)), outline=(170, 112, 86), ow=4,
            shadow=(0, 10, 14, (110, 70, 90, 80)))
    c.paint([EL(950, 990, 1626, 1150)], fill=("g", (246, 208, 168), (226, 174, 134)), outline=(190, 130, 100), ow=4)
    c.paint([EL(995, 1010, 1581, 1122)], fill=("g", (255, 232, 198), (255, 206, 160)))
    c.paint([EL(1070, 1034, 1506, 1096)], fill=(255, 242, 220, 200))
    c.paint([PG(star5(1288, 1180, 34, 0.62))], fill=("g", (255, 246, 200), (255, 226, 150)), outline=(240, 200, 120), ow=2)
    for x in (1214, 1362):
        c.paint([CI(x, 1180, 10)], fill=(255, 226, 150))
    c.paint([RR(*EXTRACT_PILL, 19)], fill=("g", (255, 248, 236), (248, 228, 206)), outline=(205, 150, 120), ow=3)
    c.text(((EXTRACT_PILL[0] + EXTRACT_PILL[2]) / 2, (EXTRACT_PILL[1] + EXTRACT_PILL[3]) / 2 + 1), "대변 영역 확인  >", 24, (120, 70, 44), max_w=196)
    # glass dome (back part)
    dome = [EL(960, 262, 1616, 918), RR(960, 590, 1616, 1068, 0), EL(960, 1000, 1616, 1136)]
    c.paint(dome, fill=("g", (224, 230, 253, 85), (255, 228, 246, 125)), outline=(178, 192, 240, 235), ow=6)
    c.paint([EL(1000, 985, 1576, 1095)], fill=(255, 255, 255, 60))
    c.text((1288, 362), "3D 시각화", 48, (58, 42, 122), stroke=((255, 255, 255), 3), max_w=520)
    # bubbles
    for (x, y, r) in [(898, 750, 22), (866, 800, 17), (894, 850, 28), (1730, 778, 20), (1805, 985, 24), (1780, 1050, 16)]:
        c.paint([CI(x, y, r)], fill=(255, 255, 255, 40), outline=(255, 255, 255, 190), ow=2.5)


def build_front(stage: Stage, region_px) -> Image.Image:
    """Glass highlights drawn IN FRONT of the 3D surface (transparent RGBA)."""
    w, h = region_px[2] - region_px[0], region_px[3] - region_px[1]
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    c = Canvas2D(stage, img, off=(region_px[0], region_px[1]))
    white = (255, 255, 255)
    c.paint([RR(1000, 560, 1050, 1010, 25)], fill=white + (70,))
    c.paint([RR(1004, 470, 1028, 520, 12)], fill=white + (95,))
    arc = [(1288 + 318 * math.cos(math.radians(a)), 590 + 318 * math.sin(math.radians(a))) for a in range(205, 252, 5)]
    c.paint([LN(arc, 16)], fill=white + (105,))
    c.paint([LN([(1572, 640), (1580, 900)], 12)], fill=white + (60,))
    c.paint([CI(1500, 470, 9)], fill=white + (130,))
    c.paint([CI(1458, 440, 5)], fill=white + (130,))
    return img


def draw_mascot(c: Canvas2D, t: float = 0.0, mode: str = "idle", jump: Optional[float] = None, cx: float = 1735):
    """
    Animated water-drop mascot (drawn every frame in its own region).
    mode: idle | busy (hopping, sweating) | cheer (big hops, hearts) | worried | alert ("!")
    jump = 0..1 progress of a click-triggered hop.
    """
    tau = 2 * math.pi
    ground = 1290.0
    if mode == "busy":
        lift = 30 * abs(math.sin(math.pi * ((t / 0.62) % 1.0)))
    elif mode == "cheer":
        lift = 38 * abs(math.sin(math.pi * ((t / 0.5) % 1.0)))
    elif mode == "alert":
        lift = 8 * abs(math.sin(math.pi * ((t / 0.45) % 1.0)))
        cx += 3.0 * math.sin(tau * t * 7)
    elif mode == "worried":
        lift = 2 + 2 * math.sin(tau * t / 2.0)
        cx += 1.6 * math.sin(tau * t * 5)
    else:
        lift = 3 + 3 * math.sin(tau * t / 2.4)
    if jump is not None and 0.0 < jump < 1.0:
        lift += 80 * math.sin(math.pi * jump)
    air = min(1.0, lift / 30.0)
    breathe = math.sin(tau * t / 2.4 + 1.0)
    sy = (0.93 + 0.09 * air) + 0.014 * breathe
    sx = (1.05 - 0.07 * air) - 0.010 * breathe

    def X(x): return cx + (x - cx) * sx
    def Y(y): return ground + (y - ground) * sy - lift
    def el(x0, y0, x1, y1): return EL(X(x0), Y(y0), X(x1), Y(y1))
    def ci(x, y, r): return EL(X(x - r), Y(y - r), X(x + r), Y(y + r))
    def rr(x0, y0, x1, y1, r): return RR(X(x0), Y(y0), X(x1), Y(y1), r * min(sx, sy))
    def pg(pts): return PG([(X(a), Y(b)) for a, b in pts])
    def ln(pts, w): return LN([(X(a), Y(b)) for a, b in pts], w)

    blue1, blue2, edge, ink = (172, 226, 250), (108, 172, 228), (84, 140, 204), (70, 34, 62)
    if mode == "alert":
        blue1, blue2 = (186, 224, 246), (128, 172, 222)
    # ground shadow (shrinks while airborne)
    sw = 120 * (1 - 0.18 * air)
    c.paint([EL(cx - sw, ground - 7, cx + sw, ground + 15)], fill=(70, 60, 120, int(70 - 35 * air)))
    # tip, body, feet
    c.paint([pg([(cx - 6, 912), (cx - 70, 1050), (cx + 62, 1050)]), ci(cx - 4, 926, 22)], fill=blue1)
    c.paint([el(cx - 135, 1030, cx + 135, 1278)], fill=("g", blue1, blue2), outline=edge, ow=4)
    foot = 6 * math.sin(tau * t / 1.2) if mode == "idle" else 0.0
    c.paint([el(cx - 112, 1246 + foot * 0.3, cx - 30, 1290), el(cx + 30, 1246 - foot * 0.3, cx + 112, 1290)],
            fill=blue2, outline=edge, ow=3)
    c.paint([el(cx - 98, 1070, cx - 62, 1128)], fill=(255, 255, 255, 140))
    # towel
    c.paint([rr(cx - 100, 985, cx + 58, 1066, 32)], fill=("g", (252, 228, 232), (244, 206, 216)), outline=(222, 172, 188), ow=4)
    c.paint([ln([(cx - 84, 1012), (cx + 42, 1012)], 5)], fill=(236, 190, 204))
    # leaf on the head (wobbles)
    c.paint([pg(leaf(cx + 52, 968, 70, 34, -52 + 14 * math.sin(tau * t / 1.3)))], fill=(120, 184, 120), outline=(80, 140, 90), ow=2)
    # eyes: look around, blink every ~3.8 s, happy ^ ^ when cheering
    look = 3 * math.sin(tau * t / 5.0)
    blink = (t % 3.8) > 3.65
    lx, rx = cx - 60 + look, cx + 42 + look
    if mode == "cheer" or (blink and mode not in ("alert",)):
        for ex, ey in ((lx, 1133), (rx, 1141)):
            pts = [(ex - 13, ey + 7), (ex, ey - (12 if mode == "cheer" else -5)), (ex + 13, ey + 7)]
            c.paint([ln(pts, 5)], fill=ink)
    else:
        big = 4 if mode == "alert" else 0
        c.paint([el(lx - 12 - big, 1120 - big, lx + 12 + big, 1148 + big),
                 el(rx - 12 - big, 1128 - big, rx + 12 + big, 1156 + big)], fill=ink)
        c.paint([ci(lx + 3, 1128, 5 + big / 2), ci(rx + 3, 1136, 5 + big / 2)], fill=(255, 255, 255))
    if mode in ("worried", "alert"):   # eyebrows
        up = 0 if mode == "worried" else -6
        c.paint([ln([(lx - 15, 1112 + up), (lx + 13, 1100 + up)], 4),
                 ln([(rx - 13, 1108 + up), (rx + 15, 1120 + up)], 4)], fill=ink)
    # blush + mouth
    ba = {"cheer": 190, "alert": 70, "worried": 110}.get(mode, 150)
    c.paint([el(cx - 104, 1150, cx - 62, 1176), el(cx + 58, 1158, cx + 100, 1184)], fill=(248, 150, 170, ba))
    if mode == "cheer":
        c.paint([el(cx - 15, 1152, cx + 15, 1180)], fill=(214, 84, 112), outline=ink, ow=3)
    elif mode == "alert":
        c.paint([el(cx - 10, 1156, cx + 10, 1182)], fill=ink)
    elif mode == "worried":
        c.paint([ln([(cx - 13, 1170), (cx - 5, 1162), (cx + 5, 1168), (cx + 13, 1160)], 4)], fill=ink)
    elif mode == "busy":
        c.paint([el(cx - 8, 1156, cx + 8, 1172)], fill=ink)
    else:
        c.paint([ln([(cx - 14, 1158), (cx - 6, 1168), (cx + 2, 1158), (cx + 10, 1168), (cx + 18, 1158)], 4)], fill=ink)
    # arm + leaf in hands (waves)
    c.paint([pg(leaf(cx - 40, 1236, 78, 42, -28 + 10 * math.sin(tau * t / 1.6 + 0.8)))], fill=(118, 182, 118), outline=(80, 140, 90), ow=2)
    c.paint([ci(cx - 52, 1226, 14), ci(cx + 18, 1214, 14)], fill=blue2, outline=edge, ow=3)
    # extras
    if mode in ("busy", "worried"):
        ph = (t / 0.9) % 1.0
        c.paint([EL(cx + 104, Y(1040) + 46 * ph, cx + 122, Y(1040) + 46 * ph + 26)],
                fill=(190, 226, 255, int(230 * (1 - ph))))
    if mode == "alert":   # "!" mark pops above the head
        pop = 1.0 + 0.12 * math.sin(tau * t * 3)
        bx, by = cx + 118, Y(960)
        c.paint([RR(bx - 8 * pop, by - 46 * pop, bx + 8 * pop, by + 4, 6)], fill=(232, 72, 92), outline=(255, 255, 255), ow=2.5)
        c.paint([CI(bx, by + 24, 8 * pop)], fill=(232, 72, 92), outline=(255, 255, 255), ow=2.5)
    if mode == "cheer":
        for k in range(3):
            ph = (t * 0.9 + k / 3.0) % 1.0
            hx = cx - 70 + k * 70 + 14 * math.sin(tau * (ph * 2 + k))
            c.paint([PG(heart(hx, 930 - 110 * ph, 30 * (1 - 0.4 * ph)))], fill=(246, 150, 184), opacity=1 - ph)


BUBBLE_BODY = (1500, 556, 1895, 830)


def draw_bubble(c: Canvas2D, line1: str, line2: str, reveal: int, mood: str = "happy"):
    """아바타 말풍선 (투명 RGBA 레이어에 그림). reveal = 지금까지 보여줄 글자 수 (타자 효과)."""
    edge = {"happy": (150, 124, 214), "worried": (222, 164, 84), "alert": (222, 92, 108)}.get(mood, (150, 124, 214))
    c1 = {"happy": (84, 52, 128), "worried": (140, 88, 24), "alert": (176, 40, 64)}.get(mood, (84, 52, 128))
    x0, y0, x1, y1 = BUBBLE_BODY
    c.paint([RR(x0, y0, x1, y1, 38), PG([(1690, y1 - 6), (1768, y1 - 6), (1735, 886)])], fill=edge,
            shadow=(0, 6, 10, (70, 50, 120, 80)))
    c.paint([RR(x0 + 4, y0 + 4, x1 - 4, y1 - 4, 34), PG([(1698, y1 - 8), (1760, y1 - 8), (1734, 872)])],
            fill=(255, 252, 246))
    s_ = c.st.s
    maxw = (x1 - x0 - 52) * s_
    cap = (y1 - y0 - 56)                       # 글자가 들어갈 수 있는 높이 (디자인 좌표)
    for size in (26, 24, 22, 20, 18):          # 넘치면 글자 크기를 줄여서 맞춤
        gap = size + 9
        f1 = get_font(max(6, int(round(size * s_))), True)
        f2 = get_font(max(6, int(round((size - 2) * s_))), False)
        r1, r2 = wrap_text(line1, f1, maxw), wrap_text(line2, f2, maxw)
        if (len(r1) + len(r2)) * gap + 12 <= cap:
            break
    rows = [(t_, size, c1, True) for t_ in r1] + [(t_, size - 2, (96, 66, 40), False) for t_ in r2]
    n1 = len(r1)
    y = y0 + 34
    left = reveal
    for i, (txt, sz, col, bold) in enumerate(rows):
        if left <= 0:
            break
        shown = txt[:left]
        left -= len(txt)
        if i == n1:
            y += 12                       # 두 줄 사이 간격
        c.text((x0 + 26, y), shown, sz, col, bold=bold, anchor="lm")
        y += gap


def draw_card(c: Canvas2D, box, tab, title):
    edge = (222, 190, 160)
    x0, y0, x1, y1 = box
    c.paint([RR(x0, y0, x1, y1, 62)], fill=("g", (254, 244, 232), (250, 234, 214)), outline=edge, ow=5,
            shadow=(0, 10, 14, (100, 70, 120, 60)))
    tx0, ty0, tx1, ty1 = tab
    c.paint([RR(tx0, ty0, tx1, ty1, (ty1 - ty0) / 2)], fill=("g", (254, 246, 236), (246, 226, 204)), outline=edge, ow=5)
    c.text(((tx0 + tx1) / 2, (ty0 + ty1) / 2 + 2), title, 42, (88, 56, 28), max_w=(tx1 - tx0) - 56)


CARD1 = (1900, 285, 2490, 585)
CARD2 = (1900, 645, 2490, 920)
CARD3 = (1900, 1000, 2490, 1330)
TOG_ROWS = [("딱딱함 (경직)", "stool_hard", 392), ("무름 (연변)", "stool_loose", 450),
            ("물설사 (수양변)", "stool_watery", 508)]
TOG_X = (2362, 2448)
SYM_PILL = (2150, 536, 2452, 578)
FOOD_PILL = (1926, 538, 2136, 578)
EXTRACT_PILL = (1178, 1222, 1398, 1260)


def draw_cards_static(c: Canvas2D):
    brown = (60, 36, 16)
    # --- Anamnesis checklist
    draw_card(c, CARD1, (1962, 250, 2430, 335), "경직도 체크리스트")
    for label, _k, y in TOG_ROWS:
        c.text((2098, y), label, 35, brown, anchor="lm", max_w=250)
    c.paint([RR(*SYM_PILL, 21)], fill=("g", (255, 247, 236), (248, 230, 208)), outline=(214, 176, 140), ow=3)
    c.text(((SYM_PILL[0] + SYM_PILL[2]) / 2, (SYM_PILL[1] + SYM_PILL[3]) / 2 + 1), "위험 증상 체크  >", 26, (110, 70, 36), max_w=260)
    c.paint([RR(*FOOD_PILL, 21)], fill=("g", (255, 240, 244), (250, 218, 226)), outline=(222, 160, 170), ow=3)
    c.text(((FOOD_PILL[0] + FOOD_PILL[2]) / 2, (FOOD_PILL[1] + FOOD_PILL[3]) / 2 + 1), "음식·음료 색소  >", 26, (130, 60, 70), max_w=186)
    # teacup
    c.paint([EL(1934, 486, 2076, 534)], fill=("g", (250, 232, 226), (236, 206, 200)), outline=(222, 184, 176), ow=3)
    c.paint([PG([(1958, 430), (2054, 430), (2040, 506), (1972, 506)]), EL(1954, 500, 2058, 524)],
            fill=("g", (253, 238, 234), (244, 216, 210)), outline=(222, 184, 176), ow=3)
    c.paint([EL(1954, 418, 2058, 446)], fill=(250, 226, 220), outline=(222, 184, 176), ow=3)
    c.paint([EL(1962, 423, 2050, 441)], fill=(200, 132, 70))
    c.paint([LN([(2056, 440), (2082, 444), (2072, 478), (2046, 486)], 8)], fill=(244, 216, 210))
    for sx in (1988, 2008, 2028):
        c.paint([LN([(sx, 408), (sx - 8, 392), (sx + 6, 376), (sx - 2, 362)], 4)], fill=(255, 255, 255, 190))
    c.paint([PG(leaf(1938, 508, 52, 26, -160)), PG(leaf(1948, 520, 46, 24, 150))], fill=(120, 180, 120), outline=(80, 140, 90), ow=1.5)
    # sprig on the right edge
    c.paint([LN([(2476, 560), (2484, 510), (2500, 440)], 4)], fill=(110, 150, 100))
    for i, (px, py, a) in enumerate([(2500, 446, -105), (2494, 478, -150), (2502, 490, -40), (2486, 520, -160), (2494, 532, -30), (2480, 550, -150)]):
        c.paint([PG(leaf(px, py, 56, 22, a))], fill=(106, 164, 108) if i % 2 else (140, 192, 128))
    # --- Wellness summary card (cloud itself is dynamic)
    draw_card(c, CARD2, (1942, 612, 2450, 700), "참고 요약 카드")
    for (hx, hy, hs) in [(1905, 780, 60), (1943, 858, 44), (2443, 752, 52)]:
        c.paint([PG(heart(hx, hy, hs))], fill=("g", (250, 176, 200), (238, 134, 170)), outline=(214, 100, 140), ow=2)
    for k in range(5):
        a = math.radians(-90 + k * 72)
        c.paint([CI(2477 + 18 * math.cos(a), 845 + 18 * math.sin(a), 14)], fill=(248, 170, 190), outline=(220, 120, 150), ow=1.5)
    c.paint([CI(2477, 845, 9)], fill=(255, 226, 130))
    for k in range(5):
        a = math.radians(-90 + k * 72)
        c.paint([CI(2430 + 10 * math.cos(a), 897 + 10 * math.sin(a), 8)], fill=(200, 176, 236), outline=(160, 130, 210), ow=1.2)
    # --- Clinical & regional analysis
    draw_card(c, CARD3, (1920, 955, 2478, 1040), "임상 & 부위별 분석")
    axis = (150, 108, 86)
    for (ytop, ybase) in [(1060, 1162), (1182, 1290)]:
        c.paint([LN([(1948, ytop), (1948, ybase), (2240, ybase)], 3)], fill=axis)
    c.text((2236, 1068), "위험 증상", 26, (110, 70, 36), anchor="rm")
    c.text((2236, 1196), "부위별 지표", 26, (110, 70, 36), anchor="rm")
    c.text((2362, 1078), "부위별 색상 분류", 26, (110, 70, 36), max_w=210)


def build_base(stage: Stage, device_lines) -> Image.Image:
    base = make_background(stage.W, stage.H)
    c = Canvas2D(stage, base)
    draw_background_decor(c)
    draw_header(c, device_lines)
    draw_left_panel(c)
    draw_lanterns(c)
    draw_dome_scene(c)
    draw_plants(c)
    draw_cards_static(c)
    draw_plant_right(c)
    # caption pill: mockup caption + the required Korean disclaimer
    px0, py0, px1, py1 = 918, 1298, 1658, 1428
    c.paint([RR(px0, py0, px1, py1, 44)], fill=("g", (246, 240, 255), (236, 226, 252)), outline=(165, 138, 214), ow=4,
            shadow=(0, 6, 10, (90, 60, 140, 60)))
    c.text(((px0 + px1) / 2, 1331), CAPTION_3D, 32, (59, 42, 85), max_w=690)
    f = get_font(max(6, int(round(24 * stage.s))), False)
    for i, ln in enumerate(wrap_text(DISCLAIMER_KO, f, 680 * stage.s)[:2]):
        c.text(((px0 + px1) / 2, 1370 + i * 30), ln, 24, (84, 60, 110), bold=False)
    return base


# =============================================================================
# Dynamic layers
# =============================================================================
REGIONS = {
    "btn": (150, 440, 745, 1200),
    "status": (232, 1200, 652, 1306),
    "view3d": (950, 330, 1630, 1100),
    "tog": (2340, 352, 2470, 545),
    "tri": (1925, 684, 2470, 915),
    "chart": (1935, 1052, 2470, 1312),
    "mascot": (1585, 780, 1890, 1318),
    "bubble": (1490, 540, 1905, 900),
}
SURF_RECT = (1000, 430, 1580, 1070)   # where the 3D surface image is placed (design coords)
DOME_RECT = (960, 262, 1616, 1080)


def _icon_poop(c, cx, cy):
    brown, edge = ("g", (176, 122, 76), (140, 90, 52)), (104, 66, 38)
    c.paint([EL(cx - 36, cy + 2, cx + 36, cy + 34)], fill=brown, outline=edge, ow=3)
    c.paint([EL(cx - 27, cy - 18, cx + 27, cy + 12)], fill=brown, outline=edge, ow=3)
    c.paint([EL(cx - 17, cy - 36, cx + 17, cy - 8)], fill=brown, outline=edge, ow=3)
    c.paint([EL(cx - 22, cy + 6, cx - 8, cy + 14)], fill=(255, 255, 255, 120))


def _icon_clip(c, cx, cy):
    c.paint([RR(cx - 26, cy - 34, cx + 26, cy + 34, 8)], fill=(255, 255, 255), outline=(150, 150, 176), ow=3)
    c.paint([RR(cx - 12, cy - 40, cx + 12, cy - 26, 4)], fill=(170, 170, 200))
    for yy in (cy - 14, cy, cy + 14):
        c.paint([LN([(cx - 16, yy), (cx + 8, yy)], 3)], fill=(190, 190, 214))
    c.paint([CI(cx + 20, cy + 22, 16)], fill=(110, 200, 130), outline=(70, 150, 90), ow=2)
    c.paint([LN([(cx + 12, cy + 22), (cx + 18, cy + 28), (cx + 28, cy + 16)], 4)], fill=(255, 255, 255))


def _icon_scan(c, cx, cy):
    c.paint([EL(cx - 30, cy - 28, cx + 30, cy + 30)], fill=("g", (250, 184, 214), (240, 150, 190)), outline=(200, 100, 150), ow=3)
    c.paint([CI(cx - 4, cy - 2, 12)], fill=(255, 255, 255, 170), outline=(255, 255, 255), ow=3)
    c.paint([LN([(cx + 5, cy + 7), (cx + 17, cy + 19)], 6)], fill=(255, 255, 255))


def draw_buttons(c: Canvas2D, hover=None, pressed=None):
    for i, (label, y) in enumerate(zip(BTN_LABELS, BTN_Y)):
        purple = (i % 2 == 0)
        top, bot, edge = (((196, 178, 250), (142, 122, 220), (106, 86, 186)) if purple
                          else ((255, 182, 218), (238, 112, 172), (200, 72, 136)))
        if hover == i:
            top = tuple(min(255, v + 16) for v in top)
            bot = tuple(min(255, v + 16) for v in bot)
        dy = 3 if pressed == i else 0
        x0, x1 = BTN_X
        c.paint([RR(x0, y - 49 + dy, x1, y + 49 + dy, 49)], fill=("g", top, bot), outline=edge, ow=4,
                shadow=(0, 4 if pressed == i else 8, 8, (84, 54, 124, 90)))
        c.paint([RR(x0 + 26, y - 40 + dy, x1 - 26, y - 12 + dy, 14)], fill=(255, 255, 255, 46))
        c.paint([EL(x0 + 34, y - 38 + dy, x0 + 104, y - 22 + dy)], fill=(255, 255, 255, 170))
        has_icon = i in BTN_ICON
        cx = 432 if has_icon else 447
        c.text((cx, y + dy + 2), label, 44, (255, 255, 255), stroke=((84, 44, 134), 4), max_w=330 if has_icon else 420)
        if has_icon:
            {"poop": _icon_poop, "clip": _icon_clip, "scan": _icon_scan}[BTN_ICON[i]](c, 652, y + dy)


def draw_status(c: Canvas2D, text: str):
    s = c.st.s
    font = get_font(max(6, int(round(22 * s))), False)
    lines = wrap_text(text, font, 372 * s)
    if len(lines) > 3:
        lines = lines[:3]
        lines[-1] = lines[-1][:-1] + "…"
    n = len(lines)
    y0 = 1254 - (n - 1) * 13
    for i, ln in enumerate(lines):
        c.text((442, y0 + i * 26), ln, 22, (84, 52, 120), bold=False)


def draw_toggles(c: Canvas2D, answers: Dict[str, bool]):
    x0, x1 = TOG_X
    for _label, key, y in TOG_ROWS:
        on = bool(answers.get(key, False))
        c.paint([RR(x0, y - 23, x1, y + 23, 23)],
                fill=("g", (136, 208, 152), (104, 184, 128)) if on else ("g", (170, 148, 128), (148, 126, 108)),
                outline=(112, 150, 112) if on else (112, 90, 72), ow=3)
        kx = (x1 - 24) if on else (x0 + 24)
        c.paint([CI(kx, y, 17)], fill=("g", (255, 255, 255), (238, 232, 226)), shadow=(0, 3, 4, (60, 40, 20, 80)))


TRI_THEMES = {
    "idle": (("g", (200, 238, 210), (170, 222, 190)), (140, 200, 160), (70, 140, 116)),
    "LOW": (("g", (222, 218, 246), (204, 198, 238)), (170, 160, 215), (86, 70, 140)),
    "MODERATE": (("g", (252, 232, 194), (246, 208, 156)), (222, 172, 112), (140, 92, 34)),
    "URGENT": (("g", (250, 202, 202), (240, 164, 164)), (210, 112, 112), (140, 32, 44)),
}


def draw_triage(c: Canvas2D, theme: str, level_text: str, detail: List[str]):
    fill, edge, txt = TRI_THEMES[theme]
    cloud = [RR(1995, 740, 2400, 840, 50), EL(2020, 705, 2170, 810), EL(2120, 690, 2310, 800), EL(2260, 715, 2395, 815)]
    c.paint(cloud, fill=fill, outline=edge, ow=4, shadow=(0, 6, 9, (80, 120, 100, 70)))
    c.text((2197, 752), "참고 표시 (진단 아님):", 36, txt, max_w=340)
    c.text((2197, 797), level_text, 40, txt, max_w=340)
    for i, ln in enumerate(detail[:2]):
        c.text((2197, 868 + i * 30), ln, 23, (96, 66, 40), bold=False, max_w=500)



def _smooth(vals, n=90):
    v = np.asarray(vals, np.float32)
    xs = np.linspace(0, len(v) - 1, n)
    y = np.interp(xs, np.arange(len(v)), v)
    k = np.exp(-np.linspace(-2, 2, 17) ** 2)
    k /= k.sum()
    pad = np.pad(y, (8, 8), mode="edge")
    return xs, np.clip(np.convolve(pad, k, mode="valid")[: n], 0, 1)


def draw_charts(c: Canvas2D, answers, region_scores: List[float], region_types: List[Optional[str]]):
    # chart 1: checklist flags (urgent group = pink, risk group = yellow)
    base_y, col_w, left = 1160, 34.0, 1956
    any_flag = False
    for i, (_lbl, key) in enumerate(CLINICAL_KEYS):
        on = bool(answers.get(key, False))
        any_flag |= on
        x0 = left + i * col_w
        color = (244, 150, 184) if i < 4 else (246, 206, 110)
        if on:
            c.paint([RR(x0 + 3, base_y - 66, x0 + col_w - 3, base_y, 8)], fill=("g", tuple(min(255, v + 18) for v in color), color),
                    outline=tuple(max(0, v - 50) for v in color), ow=2)
        else:
            c.paint([CI(x0 + col_w / 2, base_y - 7, 5)], fill=(214, 196, 182))
    if not any_flag:
        c.text((2092, 1112), "체크한 증상 없음", 24, (170, 140, 120), bold=False)
    # chart 2: regional visual-feature index (9 grid regions)
    b2, h2, x_a, x_b = 1288, 84, 1956, 2230
    if region_scores:
        xs, ys = _smooth(region_scores)
        px = [x_a + (x_b - x_a) * x / (len(region_scores) - 1) for x in xs]
        pts = [(x, b2 - h2 * y) for x, y in zip(px, ys)]
        c.paint([PG([(px[0], b2)] + pts + [(px[-1], b2)])], fill=("g", (206, 176, 238, 210), (236, 218, 250, 150)))
        c.paint([LN(pts, 4)], fill=(150, 108, 200))
        for i, v in enumerate(region_scores):
            c.paint([CI(x_a + (x_b - x_a) * i / (len(region_scores) - 1), b2 - h2 * float(np.clip(v, 0, 1)), 5)],
                    fill=(255, 255, 255), outline=(150, 108, 200), ow=2)
    else:
        c.text((2092, 1252), "이미지를 분석해 주세요", 24, (170, 140, 120), bold=False)
    # 3x3 swatches: 부위별 색상 category 예측 (탐색용)
    xs0, ys0, step, sw = 2270, 1108, 66, 54
    for idx in range(9):
        r, k = divmod(idx, 3)
        x, y = xs0 + k * step, ys0 + r * step
        key = region_types[idx] if idx < len(region_types) else None
        info = COLOR_INFO.get(key)
        col = info["rgb"] if info else (238, 228, 242)
        dark = sum(col) < 330
        c.paint([RR(x, y, x + sw, y + sw, 14)], fill=("g", tuple(min(255, v + 14) for v in col), col),
                outline=tuple(max(0, v - 44) for v in col), ow=2.5)
        c.text((x + sw / 2, y + sw / 2 + 1), info["short"] if info else "-", 28,
               (255, 255, 255) if dark else (80, 56, 70))


# =============================================================================
# 3D surface (image-intensity visualization, NOT physical stool geometry)
# =============================================================================
AMBER = LinearSegmentedColormap.from_list("amber_glass", [(0.0, (0.40, 0.17, 0.05)), (0.35, (0.78, 0.38, 0.10)),
                                                          (0.68, (0.95, 0.62, 0.22)), (1.0, (1.0, 0.89, 0.58))])


def droplet_envelope(X, Y):
    dA = np.hypot(X + 0.04, Y + 0.14) - 0.70
    dB = np.hypot(X - 0.36, Y - 0.64) - 0.24
    k = 0.35
    h = np.clip(0.5 + 0.5 * (dB - dA) / k, 0, 1)
    d = dB * (1 - h) + dA * h - k * h * (1 - h)
    return np.sqrt(np.clip(-d / 0.30, 0, 1))


def placeholder_gray(n=64) -> np.ndarray:
    u = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(u, u)
    return np.clip(0.62 - 0.38 * Y + 0.10 * np.sin(3.2 * X + 1.0), 0, 1).astype(np.float32)


def image_to_gray_surface(image: Image.Image, n=64, mask: Optional[Image.Image] = None) -> np.ndarray:
    """Privacy protection: down-sampled + blurred grayscale intensity only. mask가 있으면 대변 영역만 사용."""
    g = image.convert("L").resize((n, n), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(1.6))
    arr = np.asarray(g, np.float32) / 255.0
    sel = np.ones_like(arr, bool)
    if mask is not None:
        m = np.asarray(mask.resize((n, n), Image.Resampling.BILINEAR)) > 127
        if m.sum() > 10:
            sel = m
    lo, hi = float(arr[sel].min()), float(arr[sel].max())
    out = ((arr - lo) / (hi - lo)) if hi - lo > 1e-6 else np.full_like(arr, 0.5)
    out = np.clip(out, 0, 1)
    out[~sel] = float(out[sel].mean())
    return out


def render_surface_rgba(gray: np.ndarray, w: int, h: int, elev: float, azim: float, n: int = 200, ss: int = 2) -> Image.Image:
    w, h = max(40, w), max(40, h)
    g = Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8)).resize((n, n), Image.Resampling.BILINEAR)
    g = np.asarray(g, np.float32)[::-1] / 255.0
    u = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(u, u)
    env = droplet_envelope(X, Y) ** 1.7
    Z = env * (0.35 + 0.60 * g)
    ls = LightSource(azdeg=300, altdeg=50)
    rgba = ls.shade(Z, cmap=AMBER, vert_exag=0.15, dx=2.0 / (n - 1), dy=2.0 / (n - 1), blend_mode="soft")
    rgba = np.array(rgba, dtype=float)
    rgba[..., 3] = (env > 0.04).astype(float)
    fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100 * ss)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    ax.plot_surface(X, Y, Z, facecolors=rgba, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)
    ax.set_zlim(0, 1.5)
    try:
        ax.set_box_aspect((1, 1, 0.34), zoom=1.55)
    except TypeError:
        ax.set_box_aspect((1, 1, 0.34))
    ax.view_init(elev=elev, azim=azim)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    out = Image.fromarray(np.asarray(canvas.buffer_rgba()).copy(), "RGBA")
    if out.size != (w, h):          # super-sampled -> smooth silhouette
        out = out.resize((w, h), Image.Resampling.LANCZOS)
    return out


# =============================================================================
# 이미지 수집: PubMed/PMC 논문 그림 · DuckDuckGo · 공개 데이터셋(Zenodo / Kaggle / URL / 로컬 ZIP)
#   Google/Bing 크롤링이 막힐 때를 위한 대안.  모든 요청에는 요청 간격(RateLimiter)과
#   429/503 재시도(Retry-After 존중 + 지수 백오프)가 적용된다.
# =============================================================================
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PMC_S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com"     # 2026-08 이후 PMC 논문 파일 배포처 (FTP/OA web service 종료)
ZENODO_API = "https://zenodo.org/api"
NCBI_TOOL = "StoolDashboard"
USER_AGENT = "StoolDashboard/1.0 (research use; contact via NCBI email parameter)"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff")

# 색상별 PMC 검색식 / DuckDuckGo 검색어 (자유롭게 수정)
PMC_QUERIES = {
    "brown":  '(stool OR feces OR faeces) AND (photograph OR "macroscopic appearance") AND (brown OR "normal colour" OR "normal color")',
    "yellow": '(steatorrhea OR "yellow stool" OR "yellow feces" OR "greasy stool")',
    "green":  '("green stool" OR "green feces" OR "green faeces")',
    "black":  '(melena OR melaena OR "black stool" OR "tarry stool" OR "black feces")',
    "red":    '(hematochezia OR haematochezia OR "bloody stool" OR "red stool" OR "blood in stool")',
    "pale":   '("acholic stool" OR "pale stool" OR "clay-colored stool" OR "clay-coloured stool" OR "white stool")',
}
DDG_QUERIES = {   # 'stool'은 의자로 검색되므로 feces/fecal/bowel movement + 제외어(-chair ...) 사용
    "brown":  ["normal brown human feces photo -chair -furniture -3d", "healthy bowel movement feces in toilet photo -chair -3d"],
    "yellow": ["yellow human feces photo -chair -furniture -3d", "steatorrhea fatty feces photo -chair -3d"],
    "green":  ["green human feces photo -chair -furniture -3d", "green poop in toilet photo -chair -3d"],
    "black":  ["black tarry feces melena photo -chair -furniture -3d", "black poop in toilet photo -chair -3d"],
    "red":    ["red bloody feces hematochezia photo -chair -furniture -3d", "blood in poop toilet photo -chair -3d"],
    "pale":   ["pale clay colored feces acholic photo -chair -furniture -3d", "white pale poop toilet photo -chair -3d"],
}

class DownloadCancelled(Exception):
    pass


class DownloadError(Exception):
    pass


def _sleep(sec: float, cancel=None):
    end = time.time() + sec
    while time.time() < end:
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled()
        time.sleep(min(0.2, max(0.0, end - time.time())))


class RateLimiter:
    """요청 사이 최소 간격(+약간의 무작위)을 보장. 429를 받으면 slow_down()으로 간격을 늘린다."""
    def __init__(self, min_interval: float, jitter: float = 0.25):
        self.min_interval = float(min_interval)
        self.jitter = jitter
        self._last = 0.0

    def wait(self, cancel=None):
        gap = self.min_interval * (1.0 + random.uniform(0.0, self.jitter))
        remain = self._last + gap - time.time()
        if remain > 0:
            _sleep(remain, cancel)
        self._last = time.time()

    def slow_down(self, factor: float = 2.0, cap: float = 30.0):
        self.min_interval = min(cap, self.min_interval * factor)


def _urlopen_retry(url: str, headers=None, timeout: float = 30, retries: int = 5, limiter=None, cancel=None, on_retry=None):
    """HTTP GET. 429/5xx는 Retry-After(없으면 5,10,20,... 초)만큼 기다렸다가 재시도. 호출자가 응답을 닫아야 함."""
    hdr = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    hdr.update(headers or {})
    delay = 5.0
    for attempt in range(retries + 1):
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled()
        if limiter is not None:
            limiter.wait(cancel)
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    wait = float(ra) if ra else delay
                except ValueError:
                    wait = delay
                wait = min(max(wait, 1.0), 120.0)
                if limiter is not None and e.code == 429:
                    limiter.slow_down()
                if on_retry:
                    on_retry(e.code, wait, attempt + 1)
                _sleep(wait, cancel)
                delay = min(delay * 2, 120.0)
                continue
            raise DownloadError(f"HTTP {e.code}: {url[:90]}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if attempt < retries:
                _sleep(delay, cancel)
                delay = min(delay * 2, 60.0)
                continue
            raise DownloadError(f"연결 실패: {e}") from e
    raise DownloadError("재시도 횟수를 초과했습니다")


def http_get(url: str, *, max_bytes: Optional[int] = None, **kw) -> bytes:
    resp = _urlopen_retry(url, **kw)
    try:
        if max_bytes is not None:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                raise DownloadError(f"파일이 너무 큽니다 ({int(cl) / 1e6:.0f}MB)")
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise DownloadError("파일이 너무 큽니다")
            return data
        return resp.read()
    finally:
        resp.close()


def http_download(url: str, dest: Path, progress=None, **kw) -> Path:
    """큰 파일을 디스크로 스트리밍 저장."""
    cancel = kw.get("cancel")
    resp = _urlopen_retry(url, **kw)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        total = int(resp.headers.get("Content-Length") or 0)
        got, last = 0, 0.0
        with open(tmp, "wb") as fh:
            while True:
                if cancel is not None and cancel.is_set():
                    raise DownloadCancelled()
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                got += len(chunk)
                if progress and time.time() - last > 0.5:
                    last = time.time()
                    progress(f"{dest.name} 다운로드 중 {got / 1e6:.0f}MB" + (f" / {total / 1e6:.0f}MB" if total else ""))
        tmp.replace(dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    finally:
        resp.close()
    return dest


# ---------------------------------------------------------------------------
# 사진 여부 / 캡션 필터 (인포그래픽·만화·동물·현미경 사진 걸러내기)
# ---------------------------------------------------------------------------
STOOL_WORDS = re.compile(r"\b(stool|stools|feces|faeces|fecal|faecal|melena|melaena|hematochezia|haematochezia|bowel movements?|excrement)\b", re.I)
# 외형(사진)을 설명하는 단서가 있어야 함 - 'alpha diversity of fecal samples' 같은 통계 그림 캡션을 걸러냄
APPEARANCE_CUE = re.compile(
    r"\b(photograph\w*|photo|photos|picture|pictures|macroscopic\w*|gross\w*|appearance|appeared|colou?r\w*|"
    r"(black|red|green|yellow|pale|clay|white|bloody|tarry|watery|loose|formed|greasy|mucoid|maroon)|melena|melaena|hematochezia|haematochezia|"
    r"images? of (the |a |his |her )?(stools?|feces|faeces)|bristol)\b", re.I)
EXCLUDE_CAPTION = re.compile(
    r"\b(mouse|mice|murine|rats?|dogs?|canine|cats?|feline|pigs?|porcine|piglets?|calf|calves|bovine|cattle|horses?|equine|"
    r"chickens?|poultry|rabbits?|zebrafish|monkeys?|primates?|schematic|diagram|flow ?chart|flowchart|illustrations?|cartoon|"
    r"infographic|algorithm|graph|plots?|histograms?|pathways?|mechanisms?|workflow|microscop\w*|histolog\w*|stain\w*|PCR|"
    r"sequenc\w*|cultures?|colony|colonies|ova|eggs?|larva\w*|cysts?|endoscop\w*|colonoscop\w*|CT|MRI|ultrasound|"
    r"radiograph\w*|X-ray|heat ?map|curves?|ROC|chairs?|seat\w*|furniture|ergonom\w*|footstool|step stool|"
    r"diversity|richness|shannon|simpson|abundance|abundances|taxa|taxonom\w*|OTUs?|ASVs?|16S|metagenom\w*|microbio\w*|microbiota|"
    r"PCoA|PCA|ordination|dendrogram|box ?plots?|violin|bar ?(plot|chart|graph)s?|scatter\w*|regression|correlat\w*|"
    r"prevalence|incidence|significan\w*|differential\w*|enrichment|network|phylogen\w*|genus|genera|species|phylum|"
    r"cohort|prisma|consort|kaplan|forest plot|volcano|lefse|eukaryot\w*|bacteri\w*|virus\w*|viral|metabolom\w*|proteom\w*)\b"
    r"|Bristol (stool )?(form )?(scale|chart)|\bmean\b.{0,20}\bSD\b|P ?[<=] ?0\.", re.I)
COLOR_CAPTION_HINTS = [
    ("black", r"melena|melaena|black|tarry|tar-like"),
    ("red", r"hematochezia|haematochezia|bloody|blood|\bred\b|maroon"),
    ("pale", r"acholic|pale|clay|white|gr[ae]y|light-colou?red"),
    ("green", r"green"),
    ("yellow", r"yellow|steatorrh|greasy|fatty|orange"),
    ("brown", r"brown|normal"),
]


def caption_ok(caption: str) -> bool:
    """대변 단어 + 외형(사진) 단서가 있고, 통계/미생물/동물/도표 단어가 없어야 통과."""
    return bool(STOOL_WORDS.search(caption)) and bool(APPEARANCE_CUE.search(caption)) and not EXCLUDE_CAPTION.search(caption)


def suggest_color(caption: str) -> Optional[str]:
    for key, pat in COLOR_CAPTION_HINTS:
        if re.search(pat, caption, re.I):
            return key
    return None


def looks_like_chart(img: Image.Image) -> Tuple[bool, str]:
    """
    통계 그래프/도표 판별: 흰 배경이 넓고(white), 경계의 대부분이 가로/세로 축에 평행하며(axis),
    색이 몇 가지로 몰려 있으면(top8) 그래프로 본다.  (실제 대변 사진은 경계 방향이 제각각이고 색이 다양하다.)
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    sc = min(1.0, 480.0 / max(w, h))
    sm = rgb.resize((max(8, int(w * sc)), max(8, int(h * sc))), Image.Resampling.BILINEAR)
    a = np.asarray(sm, np.float32)
    g = np.asarray(sm.convert("L"), np.float32)
    white = float((a.min(axis=2) > 235).mean())
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    strong = mag > max(25.0, float(np.percentile(mag, 90)))
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    axis_aligned = (ang < 10) | (ang > 170) | (np.abs(ang - 90) < 10)
    axis = float((strong & axis_aligned).sum() / max(int(strong.sum()), 1))
    q = a.astype(np.int32) >> 4
    code = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    _v, counts = np.unique(code, return_counts=True)
    top8 = float(np.sort(counts)[::-1][:8].sum() / code.size)
    if white >= 0.5 and axis >= 0.60 and top8 >= 0.60:
        return True, f"통계 그래프/도표로 보임 (흰 배경 {white:.0%}, 축 평행 경계 {axis:.0%})"
    return False, ""


def looks_like_photo(img: Image.Image, min_side: int = 200, check_chart: bool = True) -> Tuple[bool, str]:
    """
    도표/만화/인포그래픽과 사진을 구분하는 간단한 휴리스틱.
    그림은 색 종류가 아주 적고(정확히 같은 색의 큰 면) 사진은 센서 노이즈/그라데이션 때문에 색 종류가 많다.
    통계 그래프는 흰 배경 + 축에 평행한 경계가 특징이다 (looks_like_chart).
    """
    if min(img.size) < min_side:
        return False, "너무 작음"
    if check_chart:
        chart, why = looks_like_chart(img)
        if chart:
            return False, why
    rgb = img.convert("RGB")
    w, h = rgb.size
    step_x, step_y = max(1, w // 160), max(1, h // 160)
    a = np.asarray(rgb)[::step_y, ::step_x].reshape(-1, 3).astype(np.int64)      # 보간 없이 샘플링
    n_unique = len(np.unique(a[:, 0] * 65536 + a[:, 1] * 256 + a[:, 2]))
    if n_unique < 800:
        return False, f"색 종류가 적음 ({n_unique}) - 그림/도표"
    return True, ""


def _save_candidate(data: bytes, folder: Path, prefix: str = "") -> Tuple[Optional[Path], str]:
    """이미지 바이트를 검증(사진 여부)한 뒤 해시 이름으로 저장. returns (경로|None, 사유)"""
    if not is_image_bytes(data):                    # 3D mesh/zip/html 등 이미지가 아닌 파일 차단
        return None, "이미지가 아님"
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        return None, "이미지가 아님"
    ok, why = looks_like_photo(img)
    if not ok:
        return None, why
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{prefix}{hashlib.sha1(data).hexdigest()[:12]}.jpg"
    if dest.exists():
        return None, "중복"
    img.save(dest, quality=95)
    return dest, ""


def _append_csv(path: Path, header: List[str], row: List[str]):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1]


# ---------------------------------------------------------------------------
# 방법 1: PubMed/PMC  (E-utilities 검색 + PMC 클라우드(AWS S3) 논문 파일)
# ---------------------------------------------------------------------------
class PMCFigureHarvester:
    """
    PMC Open Access 논문의 그림(Figure)과 캡션을 모은다.
      eSearch(db=pmc)로 PMCID 검색 -> S3 목록 조회 -> JATS XML에서 <fig> 캡션/그래픽 이름 -> 그림 파일 다운로드
    * NCBI 요청은 delay(초) 간격을 지키고 429를 받으면 자동으로 간격을 늘려 재시도한다.
    * 라이선스(CC)는 metadata JSON/검색 필터로 확인하며 index.csv 에 PMCID·라이선스·캡션·URL을 함께 기록한다.
    """
    def __init__(self, email: str, api_key: Optional[str] = None, delay: float = 1.5, commercial_only: bool = True,
                 progress=None, cancel=None, eutils_base: str = EUTILS_BASE, s3_base: str = PMC_S3_BASE):
        self.email, self.api_key = email.strip(), (api_key or "").strip()
        self.commercial_only = commercial_only
        self.progress, self.cancel = progress, cancel
        self.eutils, self.s3 = eutils_base.rstrip("/"), s3_base.rstrip("/")
        self.ncbi_limiter = RateLimiter(max(0.15 if self.api_key else 0.5, float(delay)))
        self.s3_limiter = RateLimiter(0.3)

    def _p(self, msg: str):
        if self.progress:
            self.progress(msg)

    def _retry_note(self, what: str):
        return lambda code, wait, n: self._p(f"{what}: HTTP {code} - {wait:.0f}초 기다린 뒤 재시도 ({n}회)")

    def search(self, query: str, retmax: int = 20, retstart: int = 0) -> List[str]:
        if self.commercial_only:
            lic = "(cc0 license[filter] OR cc by license[filter] OR cc by-sa license[filter] OR cc by-nd license[filter])"
        else:
            lic = "open access[filter]"
        term = f"({query}) AND {lic} NOT pmc embargo[filter]"
        params = {"db": "pmc", "term": term, "retmax": int(retmax), "retstart": int(retstart), "retmode": "json", "tool": NCBI_TOOL}
        if self.email:                       # 이메일/API 키는 선택 (없어도 로그인 없이 동작, 대신 요청 간격을 지킴)
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        raw = http_get(f"{self.eutils}/esearch.fcgi?{urllib.parse.urlencode(params)}", limiter=self.ncbi_limiter,
                       cancel=self.cancel, on_retry=self._retry_note("PubMed 검색"))
        ids = json.loads(raw.decode("utf-8"))["esearchresult"].get("idlist", [])
        return [f"PMC{i}" for i in ids]

    def _list_keys(self, pmcid: str) -> List[str]:
        keys, token = [], None
        while True:
            params = {"list-type": "2", "prefix": f"{pmcid}."}
            if token:
                params["continuation-token"] = token
            raw = http_get(f"{self.s3}/?{urllib.parse.urlencode(params)}", limiter=self.s3_limiter, cancel=self.cancel,
                           on_retry=self._retry_note("PMC 파일 목록"))
            root = ET.fromstring(raw)
            keys += [e.text for e in root.iter() if _local(e.tag) == "Key" and e.text]
            trunc = next((e.text for e in root.iter() if _local(e.tag) == "IsTruncated"), "false")
            token = next((e.text for e in root.iter() if _local(e.tag) == "NextContinuationToken"), None)
            if str(trunc).lower() != "true" or not token:
                return keys

    @staticmethod
    def _find_license(obj, strict: bool = True) -> str:
        names = ("license", "license_type", "licensetype", "license_name", "licensename", "license_code")
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                ok = (kl in names) if strict else ("license" in kl and "url" not in kl)
                if ok and isinstance(v, (str, int, float)) and str(v).strip():
                    return str(v)
            for v in obj.values():
                r = PMCFigureHarvester._find_license(v, strict)
                if r:
                    return r
        elif isinstance(obj, list):
            for v in obj:
                r = PMCFigureHarvester._find_license(v, strict)
                if r:
                    return r
        return ""

    def article_figures(self, pmcid: str) -> Tuple[str, str, str, List[dict]]:
        """returns (version prefix, 제목, 라이선스, [ {label, caption, key} ])"""
        keys = self._list_keys(pmcid)
        versions = {}
        for k in keys:
            versions.setdefault(k.split("/", 1)[0], []).append(k)
        usable = [v for v, ks in versions.items() if any(k.lower().endswith(".xml") for k in ks)]
        if not usable:
            return "", "", "", []

        def ver_num(v):
            try:
                return int(v.rsplit(".", 1)[1])
            except Exception:
                return 0
        prefix = max(usable, key=ver_num)
        vkeys = versions[prefix]
        xml_key = min((k for k in vkeys if k.lower().endswith(".xml")), key=len)
        root = ET.fromstring(http_get(f"{self.s3}/{urllib.parse.quote(xml_key)}", limiter=self.s3_limiter, cancel=self.cancel,
                                      max_bytes=60_000_000, on_retry=self._retry_note("논문 XML")))
        title = ""
        for e in root.iter():
            if _local(e.tag) == "article-title":
                title = " ".join("".join(e.itertext()).split())
                break
        license_ = ""
        try:
            meta = http_get(f"{self.s3}/metadata/{prefix}.json", limiter=self.s3_limiter, cancel=self.cancel, retries=1,
                            max_bytes=5_000_000)
            mj = json.loads(meta.decode("utf-8"))
            license_ = self._find_license(mj, True) or self._find_license(mj, False)
        except DownloadCancelled:
            raise
        except Exception:
            pass
        by_stem: Dict[str, List[str]] = {}
        for k in vkeys:
            if k.lower().endswith(IMG_EXTS):
                by_stem.setdefault(Path(k).stem.lower(), []).append(k)
        pri = {e: i for i, e in enumerate((".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff"))}
        figs = []
        for fig in root.iter():
            if _local(fig.tag) != "fig":
                continue
            label = next(("".join(c.itertext()).strip() for c in fig if _local(c.tag) == "label"), "")
            cap = next((" ".join("".join(c.itertext()).split()) for c in fig if _local(c.tag) == "caption"), "")
            href = ""
            for g in fig.iter():
                if _local(g.tag) == "graphic":
                    href = next((v for k2, v in g.attrib.items() if k2.endswith("href")), "")
                    if href:
                        break
            if not href:
                continue
            stem = Path(href).stem.lower()
            cands = by_stem.get(stem) or [k for s_, ks in by_stem.items() if s_.startswith(stem) for k in ks]
            if not cands:
                continue
            key = sorted(cands, key=lambda k: pri.get(Path(k).suffix.lower(), 9))[0]
            figs.append({"label": label or Path(href).stem, "caption": cap, "key": key})
        return prefix, title, license_, figs

    def harvest(self, color_keys: List[str], per_color: int, target_dir, max_articles: int = 80) -> dict:
        """색상별로 per_color 장(그림)을 채울 때까지 검색 결과를 20편씩 넘겨 가며 확인 (색상당 최대 max_articles 편)."""
        out_dir = Path(target_dir) / "PMC_논문그림"
        pool = out_dir / "미분류"
        pool.mkdir(parents=True, exist_ok=True)
        index = out_dir / "index.csv"
        header = ["file", "pmcid", "version", "figure", "caption_color_hint", "license", "article_title", "caption", "image_url"]
        stats = {"saved": 0, "articles": 0, "no_stool_caption": 0, "not_photo": 0, "errors": 0, "per_color": {},
                 "folder": str(out_dir), "index": str(index), "pool": str(pool)}
        seen = set()
        for ci, ck in enumerate(color_keys, start=1):
            got, checked, start, pages = 0, 0, 0, 0
            self._p(f"PubMed 검색: {color_ko(ck)} ({ci}/{len(color_keys)})")
            while got < per_color and checked < max_articles and pages < 30:
                pages += 1
                try:
                    ids = self.search(PMC_QUERIES[ck], 20, start)
                except DownloadCancelled:
                    raise
                except Exception as exc:
                    stats["errors"] += 1
                    self._p(f"{color_ko(ck)} 검색 실패: {exc}")
                    break
                if not ids or all(i in seen for i in ids):       # 더 이상 새 논문이 없음 (무한 반복 방지)
                    break
                start += len(ids)
                for pmcid in ids:
                    if got >= per_color or checked >= max_articles:
                        break
                    if pmcid in seen:
                        continue
                    seen.add(pmcid)
                    checked += 1
                    if self.cancel is not None and self.cancel.is_set():
                        raise DownloadCancelled()
                    self._p(f"{color_ko(ck)} {pmcid} 확인 중 (논문 {checked}편 / 그림 {got}/{per_color}장)")
                    try:
                        prefix, title, lic, figs = self.article_figures(pmcid)
                        stats["articles"] += 1
                        for f in figs:
                            if not caption_ok(f["caption"]):
                                stats["no_stool_caption"] += 1
                                continue
                            data = http_get(f"{self.s3}/{urllib.parse.quote(f['key'])}", limiter=self.s3_limiter, cancel=self.cancel,
                                            max_bytes=20_000_000, on_retry=self._retry_note("그림 파일"))
                            sug = suggest_color(f["caption"]) or ""            # 캡션 키워드 힌트 - 기록용(분류에 사용 안 함)
                            dest, why = _save_candidate(data, pool, f"{pmcid}_")
                            if dest is None:
                                if why != "중복":
                                    stats["not_photo"] += 1
                                continue
                            stats["saved"] += 1
                            got += 1
                            _append_csv(index, header, [dest.name, pmcid, prefix, f["label"], sug, lic, title, f["caption"],
                                                       f"{self.s3}/{f['key']}"])
                    except DownloadCancelled:
                        raise
                    except Exception as exc:
                        stats["errors"] += 1
                        self._p(f"{pmcid} 건너뜀: {exc}")
            stats["per_color"][ck] = got
        return stats


# ---------------------------------------------------------------------------
# 방법 2: DuckDuckGo 이미지 검색 (ddgs / duckduckgo_search)
# ---------------------------------------------------------------------------
def _load_ddgs():
    try:
        from ddgs import DDGS                       # 새 이름 (pip install -U ddgs)
        return DDGS
    except Exception:
        try:
            from duckduckgo_search import DDGS      # 이전 이름
            return DDGS
        except Exception as exc:
            raise DownloadError("ddgs 패키지가 없습니다.  pip install -U ddgs") from exc


def _ddg_search(DDGS, query: str, n: int, cancel=None, progress=None) -> List[dict]:
    """검색은 가끔 rate limit(202/Ratelimit)에 걸리므로 30초부터 늘려 가며 재시도."""
    wait = 30.0
    for attempt in range(4):
        try:
            with DDGS() as d:
                try:
                    return list(d.images(query, max_results=n))
                except TypeError:
                    return list(d.images(keywords=query, max_results=n))
        except DownloadCancelled:
            raise
        except Exception as exc:
            name = type(exc).__name__.lower()
            limited = "ratelimit" in name or "202" in str(exc) or "429" in str(exc)
            if attempt < 3 and (limited or "timeout" in name):
                if progress:
                    progress(f"DuckDuckGo 요청 제한 - {wait:.0f}초 기다린 뒤 재시도 ({attempt + 1}/3)")
                _sleep(wait, cancel)
                wait *= 2
                continue
            raise DownloadError(f"DuckDuckGo 검색 실패: {exc}") from exc
    return []


def download_ddg_images(target_dir, per_class: int = 30, color_keys: Optional[List[str]] = None, progress=None,
                        cancel=None, search_fn=None) -> dict:
    """색상 폴더(갈색/황색/...)에 후보 이미지를 저장. 검토 후 '1. 데이터셋 만들기'로 가져온다."""
    DDGS = None if search_fn else _load_ddgs()
    keys = color_keys or COLOR_CLASSES
    target = Path(target_dir)
    limiter = RateLimiter(0.7)
    stats = {"saved": {}, "rejected": 0, "failed": 0, "folder": str(target)}
    for ci, ck in enumerate(keys, start=1):
        folder = color_dir(target, ck)
        saved = 0
        for qi, q in enumerate(DDG_QUERIES[ck]):
            if saved >= per_class:
                break
            if progress:
                progress(f"DuckDuckGo: {color_ko(ck)} 검색 ({ci}/{len(keys)}) '{q}'")
            results = (search_fn(q, per_class * 3) if search_fn else _ddg_search(DDGS, q, per_class * 3, cancel, progress))
            for r in results:
                if saved >= per_class:
                    break
                url = r.get("image") or r.get("thumbnail")
                if not url:
                    continue
                meta_text = f"{r.get('title', '')} {url} {r.get('url', '')}"
                if NON_STOOL_URL_TEXT.search(meta_text) or urllib.parse.urlparse(url).path.lower().endswith(MESH_EXTS):
                    stats["rejected"] += 1            # 의자/가구/3D 모델/그래픽 사이트 등은 내려받지 않음
                    continue
                try:
                    data = http_get(url, limiter=limiter, cancel=cancel, timeout=20, retries=1, max_bytes=15_000_000)
                except DownloadCancelled:
                    raise
                except Exception:
                    stats["failed"] += 1
                    continue
                dest, why = _save_candidate(data, folder, "ddg_")
                if dest is None:
                    if why != "중복":
                        stats["rejected"] += 1
                    continue
                saved += 1
                _append_csv(target / "DuckDuckGo_출처.csv", ["file", "color", "query", "image_url", "page_url", "title"],
                            [f"{color_ko(ck)}/{dest.name}", color_ko(ck), q, url, r.get("url", ""), r.get("title", "")])
            _sleep(random.uniform(3.0, 6.0), cancel)                 # 검색 사이 간격
        stats["saved"][ck] = saved
    return stats


# ---------------------------------------------------------------------------
# 방법 3: 공개 데이터셋 (Zenodo 검색/다운로드, Kaggle, URL, 로컬 ZIP/폴더)
# ---------------------------------------------------------------------------
def zenodo_search(query: str, size: int = 15, cancel=None, base: str = ZENODO_API) -> List[dict]:
    url = f"{base.rstrip('/')}/records?" + urllib.parse.urlencode({"q": query, "type": "dataset", "size": min(size, 25), "sort": "bestmatch"})
    data = json.loads(http_get(url, limiter=RateLimiter(1.2), cancel=cancel).decode("utf-8"))
    out = []
    for h in data.get("hits", {}).get("hits", []):
        md = h.get("metadata", {}) or {}
        files = []
        for f in h.get("files", []) or []:
            link = (f.get("links") or {}).get("self") or (f.get("links") or {}).get("download")
            if link:
                files.append({"name": f.get("key") or f.get("filename") or "file", "size": int(f.get("size") or 0), "url": link})
        lic = md.get("license")
        out.append({"source": "zenodo", "id": str(h.get("id")), "title": md.get("title") or "(제목 없음)",
                    "license": (lic.get("id") if isinstance(lic, dict) else lic) or "", "files": files,
                    "size": sum(f["size"] for f in files)})
    return out


def kaggle_search(query: str) -> List[dict]:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except (Exception, SystemExit) as exc:
        raise DownloadError("Kaggle을 쓰려면 'pip install kaggle' 후 계정의 API 토큰(kaggle.json)을 "
                            "~/.kaggle/ 에 두어야 합니다.") from exc
    out = []
    for d in list(api.dataset_list(search=query))[:20]:
        out.append({"source": "kaggle", "id": str(getattr(d, "ref", "")), "title": str(getattr(d, "title", "")),
                    "license": str(getattr(d, "license_name", "") or getattr(d, "licenseName", "")),
                    "files": [], "size": int(getattr(d, "total_bytes", 0) or getattr(d, "size", 0) or 0)})
    return out


def kaggle_download(ref: str, dest: Path, progress=None) -> Path:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except (Exception, SystemExit) as exc:
        raise DownloadError("Kaggle 인증에 실패했습니다 (kaggle.json 확인).") from exc
    dest.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(f"Kaggle 다운로드 중: {ref}")
    api.dataset_download_files(ref, path=str(dest), unzip=True, quiet=True)
    return dest


def _safe_extract_zip(zpath: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            out = (dest / m.filename).resolve()
            if root != out and root not in out.parents:       # zip-slip 방지
                raise DownloadError("ZIP 안에 안전하지 않은 경로가 있습니다.")
        z.extractall(dest)
    return dest


def download_dataset_record(rec: dict, target_dir, progress=None, cancel=None) -> Path:
    """Zenodo 레코드의 파일을 받아 풀어 둔다 (ZIP은 자동 해제). returns 폴더"""
    dest = Path(target_dir) / f"{rec['source']}_{re.sub(r'[^0-9A-Za-z_-]+', '_', rec['id'])}"
    if rec["source"] == "kaggle":
        return kaggle_download(rec["id"], dest, progress)
    limiter = RateLimiter(1.2)
    for f in rec["files"]:
        name = re.sub(r'[\\/:*?"<>|]+', "_", f["name"])
        path = dest / name
        if progress:
            progress(f"받는 중: {name}")
        http_download(f["url"], path, progress=progress, limiter=limiter, cancel=cancel, timeout=60)
        if path.suffix.lower() == ".zip":
            _safe_extract_zip(path, dest / path.stem)
    return dest


def download_url_file(url: str, target_dir, progress=None, cancel=None) -> Path:
    name = Path(urllib.parse.urlparse(url).path).name or "download.bin"
    dest = Path(target_dir) / "URL_다운로드"
    path = http_download(url, dest / name, progress=progress, limiter=RateLimiter(1.0), cancel=cancel, timeout=60)
    if path.suffix.lower() == ".zip":
        return _safe_extract_zip(path, dest / path.stem)
    return dest


LABEL_GUESS = [
    ("black", r"melena|melaena|tarry|black|흑색|검정|검은"),
    ("red", r"hematochezia|haematochezia|bloody|blood|혈변|적색|붉은|빨간|\bred\b"),
    ("pale", r"acholic|pale|clay|회백|점토|\bwhite\b|gr[ae]y"),
    ("green", r"green|녹색|초록|녹변"),
    ("yellow", r"yellow|황색|노란"),
    ("brown", r"\bbrown\b|갈색"),
]


def guess_label(folder_name: str) -> Optional[str]:
    """폴더 이름에서 색상 category 추정. 'normal/abnormal', Bristol type 같은 경직도 라벨은 추정하지 않음(None)."""
    for key, pat in LABEL_GUESS:
        if re.search(pat, folder_name, re.I):
            return key
    return None


def scan_image_folders(root: Path) -> List[Tuple[Path, int]]:
    """이미지가 직접 들어 있는 모든 하위 폴더와 장수."""
    found: Dict[Path, int] = {}
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            found[p.parent] = found.get(p.parent, 0) + 1
    return sorted(found.items(), key=lambda kv: str(kv[0]))


def stage_labeled_images(mapping: Dict[Path, Optional[str]], staging_dir) -> Dict[str, int]:
    """{폴더: 색상key|None} 매핑대로 이미지를 staging/<색상>/ 에 해시 이름으로 복사."""
    staging = Path(staging_dir)
    counts: Dict[str, int] = {}
    for folder, key in mapping.items():
        if key is None:
            continue
        dest = color_dir(staging, key)
        dest.mkdir(parents=True, exist_ok=True)
        for f in folder.iterdir():
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                try:
                    d = hashlib.sha1(f.read_bytes()).hexdigest()[:16]
                    out = dest / f"{d}{f.suffix.lower()}"
                    if not out.exists():
                        shutil.copy2(f, out)
                        counts[key] = counts.get(key, 0) + 1
                except Exception:
                    continue
    return counts


# =============================================================================
# Seed 기반 파이프라인
#   1) 사람이 확인한 seed(대변 색상 + 비대변) 이미지만 학습 데이터(stool_dataset)에 들어간다
#   2) 초기 모델을 학습하고, 학습에 쓰지 않은 holdout 이미지로 검증 (오분류 목록/혼동행렬)
#   3) 다운로드 이미지는 모델이 대변 후보만 골라 색상 폴더 + '검토필요'로 배치 (후보 풀)
#   4) 후보는 사람이 검토(검토 도구)해서 확정한 것만 학습 데이터로 승격 -> 자기강화 오류 방지
#   manifest(_manifest.csv)에 이미지별 출처(seed / reviewed / external_trusted / legacy)를 기록한다.
# =============================================================================
MANIFEST_COLS = ["file", "label", "source", "added_at", "frac", "solidity", "extracted", "ok", "white", "axis", "top8",
                 "texture", "uniq", "sat", "val"]
CUE_KEYS = ["frac", "solidity", "extracted", "ok", "white", "axis", "top8", "texture", "uniq", "sat", "val"]
TRAIN_SOURCES = ("seed", "reviewed", "external_trusted", "legacy")      # 학습에 쓸 수 있는 출처 (자동 분류 결과는 없음)
MIN_PER_CLASS_FOR_HOLDOUT = 5


def manifest_path() -> Path:
    return DATA_DIR / "_manifest.csv"


def manifest_read() -> Dict[str, dict]:
    p = manifest_path()
    if not p.exists():
        return {}
    try:
        with open(p, encoding="utf-8-sig", newline="") as fh:
            return {r["file"]: r for r in csv.DictReader(fh)}
    except Exception:
        return {}


def manifest_add(file_rel: str, label: str, source: str, cues: Optional[dict] = None):
    cues = cues or {}
    row = [file_rel, label, source, time.strftime("%Y-%m-%d %H:%M:%S")] + [f"{float(cues.get(k, 0.0)):.5f}" for k in CUE_KEYS]
    _append_csv(manifest_path(), MANIFEST_COLS, row)


def chart_metrics(img: Image.Image) -> dict:
    rgb = img.convert("RGB")
    w, h = rgb.size
    sc = min(1.0, 480.0 / max(w, h))
    sm = rgb.resize((max(8, int(w * sc)), max(8, int(h * sc))), Image.Resampling.BILINEAR)
    a = np.asarray(sm, np.float32)
    g = np.asarray(sm.convert("L"), np.float32)
    white = float((a.min(axis=2) > 235).mean())
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    strong = mag > max(25.0, float(np.percentile(mag, 90)))
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    axis_aligned = (ang < 10) | (ang > 170) | (np.abs(ang - 90) < 10)
    axis = float((strong & axis_aligned).sum() / max(int(strong.sum()), 1))
    q = a.astype(np.int32) >> 4
    code = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    _v, counts = np.unique(code, return_counts=True)
    return {"white": white, "axis": axis, "top8": float(np.sort(counts)[::-1][:8].sum() / code.size)}


def _unique_color_count(img: Image.Image) -> int:
    rgb = img.convert("RGB")
    w, h = rgb.size
    a = np.asarray(rgb)[::max(1, h // 160), ::max(1, w // 160)].reshape(-1, 3).astype(np.int64)
    return int(len(np.unique(a[:, 0] * 65536 + a[:, 1] * 256 + a[:, 2])))


def pipeline_cues(img: Image.Image, info: dict) -> dict:
    cm = chart_metrics(img)
    tex = _texture_level(img, info.get("mask_full"))
    hsv = np.asarray(img.convert("RGB").resize((64, 64)).convert("HSV"), np.float32) / 255.0
    return {"frac": float(info.get("fraction", 1.0)), "solidity": float(info.get("solidity", 1.0)),
            "extracted": float(bool(info.get("extracted"))), "ok": float(bool(info.get("ok"))),
            "white": cm["white"], "axis": cm["axis"], "top8": cm["top8"], "texture": float(tex or 0.0),
            "uniq": min(_unique_color_count(img) / 3000.0, 1.0), "sat": float(hsv[..., 1].mean()), "val": float(hsv[..., 2].mean())}


def analyze_for_pipeline(image: Image.Image, extract: bool = True):
    """학습/분류/분석이 모두 같은 전처리를 거치도록 하는 단일 진입점. returns (처리된 224 이미지, 마스크, info, cues)"""
    img = ImageOps.exif_transpose(image).convert("RGB")
    out, mask_sq, info = prepare_image(img, IMAGE_SIZE, extract)
    return out, mask_sq, info, pipeline_cues(img, info)


def feature_vector(out_img: Image.Image, cues: dict) -> np.ndarray:
    """처리된 이미지의 색/질감 통계 + 파이프라인 단서(대변 영역 크기, 그래프 지표 등)."""
    arr = np.asarray(out_img.convert("RGB"), np.float32).reshape(-1, 3)
    if len(arr) > 6000:
        arr = arr[::len(arr) // 6000]
    lab = _rgb_to_lab(arr[None] / 255.0)[0]
    st: List[float] = []
    for ch in range(3):
        v = lab[:, ch]
        st += [float(v.mean()), float(v.std()), *[float(x) for x in np.percentile(v, [10, 50, 90])]]
    hsv = np.asarray(Image.fromarray(arr.reshape(1, -1, 3).astype(np.uint8)).convert("HSV"), np.float32).reshape(-1, 3) / 255.0
    hue = np.histogram(hsv[:, 0], bins=12, range=(0, 1), weights=hsv[:, 1])[0]
    hue = hue / (hue.sum() + 1e-6)
    pc = classify_color_pixels(arr)
    return np.array(st + list(hue) + [float(hsv[:, 1].mean()), float(hsv[:, 2].mean())]
                    + [pc[k] for k in COLOR_CLASSES] + [float(cues.get(k, 0.0)) for k in CUE_KEYS], np.float32)


def verified_samples() -> List[Tuple[Path, str, str, dict]]:
    """학습에 쓸 수 있는 (경로, 라벨, 출처, cues). manifest에 없는 기존 파일은 legacy(사람이 넣은 것으로 간주)."""
    man = manifest_read()
    out = []
    for key in ALL_CLASSES:
        folder = class_dir(DATA_DIR, key)
        for f in sorted(list_image_files(folder)):
            rel = f"{folder.name}/{f.name}"
            row = man.get(rel)
            src = row["source"] if row else "legacy"
            if src not in TRAIN_SOURCES:
                continue
            cues = {k: float(row[k]) for k in CUE_KEYS if row and row.get(k) not in (None, "")} if row else {}
            out.append((f, key, src, cues))
    return out


def holdout_path() -> Path:
    return MODEL_DIR / "holdout.json"


def split_holdout(items: List[Tuple[Path, str]], frac: float = 0.2, seed: int = RANDOM_SEED):
    """
    학습에 쓰지 않을 holdout을 고정해 두고 재학습 때도 유지한다 (모델 간/시점 간 비교 가능).
    새로 추가된 이미지만 frac 비율로 holdout에 배정. 클래스당 5장 미만이면 holdout을 만들지 않는다.
    """
    hold = set()
    try:
        hold = set(json.loads(holdout_path().read_text(encoding="utf-8")).get("files", []))
    except Exception:
        pass
    rng = random.Random(seed)
    by_cls: Dict[str, List[Path]] = {}
    for f, k in items:
        by_cls.setdefault(k, []).append(f)
    for k, files in by_cls.items():
        fresh = [f for f in files if f.name not in hold]
        if len(files) >= MIN_PER_CLASS_FOR_HOLDOUT:
            n_have = sum(1 for f in files if f.name in hold)
            need = max(1, int(round(frac * len(files)))) - n_have
            rng.shuffle(fresh)
            for f in fresh[:max(0, need)]:
                hold.add(f.name)
    try:
        MODEL_DIR.mkdir(exist_ok=True)
        holdout_path().write_text(json.dumps({"files": sorted(hold)}, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    train = [(f, k) for f, k in items if f.name not in hold]
    val = [(f, k) for f, k in items if f.name in hold]
    return train, val


def evaluate_predictions(files: List[Path], y_true: List[str], probs: List[Dict[str, float]], classes: List[str]) -> dict:
    n = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((n, n), int)
    mis = []
    preds, confs = [], []
    for f, t, p in zip(files, y_true, probs):
        pk = max(p, key=p.get)
        preds.append(pk)
        confs.append(p[pk])
        if t in idx and pk in idx:
            cm[idx[t], idx[pk]] += 1
        if pk != t:
            mis.append({"file": str(f), "true": t, "pred": pk, "conf": round(float(p[pk]), 3)})
    per = {}
    f1s = []
    for c in classes:
        i = idx[c]
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": round(float(prec), 3), "recall": round(float(rec), 3), "f1": round(float(f1), 3), "support": int(cm[i, :].sum())}
        if cm[i, :].sum() > 0:
            f1s.append(f1)
    total = len(y_true)
    acc = float(sum(1 for t, p in zip(y_true, preds) if t == p) / max(total, 1))
    rep = {"classes": classes, "n_val": total, "accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
           "confusion": cm.tolist(), "per_class": per, "misclassified": mis}
    if NONSTOOL_KEY in idx:                                   # 대변 여부(이진) 성능
        is_stool_true = [t != NONSTOOL_KEY for t in y_true]
        is_stool_pred = [p != NONSTOOL_KEY for p in preds]
        tp = sum(1 for a, b in zip(is_stool_true, is_stool_pred) if a and b)
        fp = sum(1 for a, b in zip(is_stool_true, is_stool_pred) if (not a) and b)
        fn = sum(1 for a, b in zip(is_stool_true, is_stool_pred) if a and (not b))
        rep["stool_detect"] = {"precision": round(tp / (tp + fp), 3) if tp + fp else 0.0, "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0}
    thr, thr_basis = {}, {}
    for c in classes:                                         # 정밀도 90%를 만족하는 최소 신뢰도 (자동 확정 기준)
        thr[c], thr_basis[c] = 0.75, "holdout 부족 - 보수적 기본값"
        for t in np.arange(0.5, 0.951, 0.05):
            sel = [(tt == c) for tt, pp, cf in zip(y_true, preds, confs) if pp == c and cf >= t]
            if len(sel) >= 3 and sum(sel) / len(sel) >= 0.9:
                thr[c], thr_basis[c] = round(float(t), 2), f"holdout {len(sel)}건 기준 정밀도 {sum(sel) / len(sel):.0%}"
                break
    rep["thresholds"] = thr
    rep["threshold_basis"] = thr_basis
    return rep


class FeatureModel:
    """scikit-learn RandomForest on color/texture/pipeline features - 적은 seed로도 학습되고 torch가 필요 없다."""
    @staticmethod
    def path() -> Path:
        return MODEL_DIR / "feature_model.pkl"

    def __init__(self):
        self.clf, self.class_names = None, []

    def fit(self, X: np.ndarray, y: List[str]):
        from sklearn.ensemble import RandomForestClassifier
        self.class_names = sorted(set(y), key=lambda c: ALL_CLASSES.index(c))
        self.clf = RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=1)
        self.clf.fit(X, [self.class_names.index(v) for v in y])
        return self

    def predict_dict(self, out_img: Image.Image, cues: dict) -> Dict[str, float]:
        p = self.clf.predict_proba(feature_vector(out_img, cues)[None])[0]
        res = {c: 0.0 for c in self.class_names}
        for i, c in enumerate(self.clf.classes_):
            res[self.class_names[int(c)]] = float(p[i])
        return res

    def save(self):
        import pickle
        MODEL_DIR.mkdir(exist_ok=True)
        with open(self.path(), "wb") as fh:
            pickle.dump({"clf": self.clf, "classes": self.class_names}, fh)

    @classmethod
    def load(cls):
        import pickle
        with open(cls.path(), "rb") as fh:
            d = pickle.load(fh)
        m_ = cls()
        m_.clf, m_.class_names = d["clf"], d["classes"]
        return m_


def active_model_path() -> Path:
    return MODEL_DIR / "active_model.json"


def validation_path() -> Path:
    return MODEL_DIR / "validation.json"


def train_initial_models(progress=None, epochs: int = 25) -> dict:
    """
    seed(사람이 확인한 이미지)만으로 초기 모델을 학습하고 holdout으로 검증한다.
    feature 모델(항상)과 CNN(torch가 있을 때)을 모두 학습해 holdout macro-F1이 높은 쪽을 active 로 저장한다.
    """
    items = verified_samples()
    counts: Dict[str, int] = {}
    for _f, k, _s, _c in items:
        counts[k] = counts.get(k, 0) + 1
    classes = [k for k in ALL_CLASSES if counts.get(k, 0) >= 2]
    if len(classes) < 2:
        raise RuntimeError("학습하려면 사람이 확인한 이미지가 있는 category가 2개 이상 필요하고 각각 2장 이상이어야 합니다.\n"
                           f"현재: { {color_ko(k): v for k, v in counts.items()} }")
    items = [it for it in items if it[1] in classes]
    train, val = split_holdout([(f, k) for f, k, _s, _c in items])
    cues_by_file = {f: c for f, _k, _s, c in items}
    if not val:
        raise RuntimeError("검증(holdout)용 이미지가 없습니다. category마다 최소 5장 이상의 seed가 필요합니다 "
                           "(학습에 쓰지 않은 이미지로 오분류를 확인하기 위해).")
    reports: Dict[str, dict] = {}
    # ---- feature 모델
    if progress:
        progress("초기 모델(특징 기반) 학습 중...")
    have = [(f, k) for f, k in train if cues_by_file.get(f)]
    skipped_nocue = len(train) - len(have)
    if len({k for _f, k in have}) >= 2:
        X = np.stack([feature_vector(safe_rgb_image(f), cues_by_file[f]) for f, _k in have])
        fm = FeatureModel().fit(X, [k for _f, k in have])
        vfiles = [(f, k) for f, k in val if cues_by_file.get(f)]
        probs = []
        for f, _k in vfiles:
            d = fm.predict_dict(safe_rgb_image(f), cues_by_file[f])
            probs.append({c: d.get(c, 0.0) for c in fm.class_names})
        rep = evaluate_predictions([f for f, _k in vfiles], [k for _f, k in vfiles], probs, fm.class_names)
        rep.update(backend="feature", n_train=len(have), skipped_without_cues=skipped_nocue)
        fm.save()
        reports["feature"] = rep
    # ---- CNN
    if TORCH_AVAILABLE:
        try:
            if progress:
                progress("초기 모델(CNN) 학습 중...")
            cnn = StoolModel()
            idx = {k: i for i, k in enumerate(classes)}
            cnn.train_on([(str(f), idx[k]) for f, k in train], [(str(f), idx[k]) for f, k in val], classes, epochs=epochs,
                         callback=progress)
            cv = cnn.load_best()
            probs = []
            for f, _k in val:
                p = cnn.predict_many([safe_rgb_image(f)])[0]
                probs.append({c: float(p[i]) for i, c in enumerate(cnn.class_names)})
            rep = evaluate_predictions([f for f, _k in val], [k for _f, k in val], probs, cnn.class_names)
            rep.update(backend="cnn", n_train=len(train), best_auc=cv.get("best_auc"))
            reports["cnn"] = rep
        except Exception as exc:
            reports["cnn_error"] = {"error": str(exc)}
    ok = {k: v for k, v in reports.items() if "macro_f1" in v}
    if not ok:
        raise RuntimeError("학습에 성공한 모델이 없습니다. " + str(reports.get("cnn_error", {}).get("error", "")))
    best = max(ok, key=lambda k: (ok[k]["macro_f1"], k == "feature"))
    chosen = ok[best]
    MODEL_DIR.mkdir(exist_ok=True)
    active_model_path().write_text(json.dumps({"backend": best, "classes": chosen["classes"], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                               "n_train": chosen["n_train"]}, ensure_ascii=False), encoding="utf-8")
    full = dict(chosen)
    full["all_backends"] = {k: {"macro_f1": v["macro_f1"], "accuracy": v["accuracy"]} for k, v in ok.items()}
    full["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    validation_path().write_text(json.dumps(full, ensure_ascii=False, indent=1), encoding="utf-8")
    return full


class SeedPredictor:
    """활성 초기 모델(feature 또는 CNN) 래퍼. 색상 + 비대변 확률을 돌려준다."""
    def __init__(self):
        self.backend, self.classes, self.thr, self.report = None, [], {}, {}
        self.fm = self.cnn = None
        try:
            info = json.loads(active_model_path().read_text(encoding="utf-8"))
            self.backend, self.classes = info["backend"], info["classes"]
            if self.backend == "feature":
                self.fm = FeatureModel.load()
            elif self.backend == "cnn" and TORCH_AVAILABLE:
                self.cnn = StoolModel()
                self.cnn.load()
            else:
                self.backend = None
            self.report = json.loads(validation_path().read_text(encoding="utf-8")) if validation_path().exists() else {}
            self.thr = self.report.get("thresholds", {})
        except Exception:
            self.backend = None

    @property
    def ok(self) -> bool:
        return self.backend is not None

    @staticmethod
    def available() -> bool:
        return active_model_path().exists()

    @property
    def class_names(self) -> List[str]:
        return [c for c in self.classes if c in COLOR_CLASSES]

    def probs(self, out_img: Image.Image, cues: dict) -> Dict[str, float]:
        if self.fm is not None:
            return self.fm.predict_dict(out_img, cues)
        p = self.cnn.predict_many([out_img])[0]
        return {c: float(p[i]) for i, c in enumerate(self.cnn.class_names)}

    def split(self, probs: Dict[str, float]) -> Tuple[Dict[str, float], float]:
        """(색상 확률 - 재정규화, 비대변 확률)"""
        pn = float(probs.get(NONSTOOL_KEY, 0.0))
        col = {k: probs.get(k, 0.0) for k in COLOR_CLASSES}
        tot = sum(col.values())
        col = {k: (v / tot if tot > 0 else 1.0 / len(COLOR_CLASSES)) for k, v in col.items()}
        return col, pn

    def predict(self, image: Image.Image, cues: Optional[dict] = None):
        """색상 category 예측 (비대변 제외) -> [(key, prob)] 내림차순. image는 처리된(224) 이미지."""
        col, _pn = self.split(self.probs(image, cues or {}))
        return sorted(col.items(), key=lambda kv: -kv[1])

    def predict_many(self, images: List[Image.Image], cues: Optional[dict] = None) -> np.ndarray:
        rows = []
        for im in images:
            col, _pn = self.split(self.probs(im, cues or {}))
            rows.append([col[k] for k in COLOR_CLASSES])
        return np.array(rows)


# =============================================================================
# 자동 분류: (1) 대변 사진인지 판별(의자/3D/만화/동물 등 제외) (2) 색상 category 자동 지정
#   - 기본: 변기 배경 제거 후 대변 픽셀의 Lab 색을 6개 색상 prototype과 비교 (추가 설치 불필요)
#   - 선택: CLIP(transformers) zero-shot 으로 '대변 사진인지'와 색상을 함께 판단 (처음 한 번 모델 다운로드)
#   - 선택: 이미 학습한 EfficientNet 모델이 있으면 색상 판단에 함께 사용 (self-training)
#   확신이 낮은 이미지는 '검토필요' 폴더로 보내 사람이 확인한다.
# =============================================================================
# 색상별 대표 RGB (여러 밝기/채도). Lab으로 바꿔 prototype 으로 사용
COLOR_PROTO_RGB = {
    "brown":  [(150, 100, 60), (120, 80, 50), (90, 60, 40), (170, 125, 80), (110, 75, 55), (140, 105, 75)],
    "yellow": [(215, 175, 70), (230, 200, 100), (200, 160, 60), (235, 220, 150), (190, 160, 80)],
    "green":  [(95, 130, 60), (70, 100, 50), (60, 90, 60), (120, 150, 70), (80, 110, 70)],
    "black":  [(40, 35, 35), (25, 25, 28), (50, 45, 45), (32, 30, 34)],
    "red":    [(170, 40, 45), (120, 25, 30), (200, 60, 60), (150, 40, 40), (185, 75, 70)],
    "pale":   [(188, 180, 165), (210, 205, 195), (170, 170, 165), (225, 220, 210), (200, 195, 180)],
}
_PROTO_CACHE: Dict[str, np.ndarray] = {}
NON_STOOL_URL_TEXT = re.compile(
    r"chair|furniture|bar ?stool|step ?stool|foot ?stool|wooden stool|\b3d\b|mesh|\b(obj|stl|glb|gltf|fbx|blend)\b|render|sketchfab|"
    r"cgtrader|turbosquid|clipart|vector|\bicon\b|emoji|cartoon|drawing|illustration|logo|ikea|wayfair|etsy", re.I)
MESH_EXTS = (".obj", ".stl", ".glb", ".gltf", ".fbx", ".blend", ".3ds", ".ply", ".dae", ".usdz", ".zip", ".rar", ".7z")


def color_protos() -> Dict[str, np.ndarray]:
    if not _PROTO_CACHE:
        for k, rgbs in COLOR_PROTO_RGB.items():
            _PROTO_CACHE[k] = _rgb_to_lab(np.array(rgbs, np.float32)[None] / 255.0)[0]
    return _PROTO_CACHE


def is_image_bytes(data: bytes) -> bool:
    """확장자가 아니라 파일 머리(magic bytes)로 진짜 이미지인지 확인 (3D mesh/zip 등 제외)."""
    h = data[:12]
    return (h[:3] == b"\xff\xd8\xff" or h[:8] == b"\x89PNG\r\n\x1a\n" or h[:6] in (b"GIF87a", b"GIF89a")
            or (h[:4] == b"RIFF" and data[8:12] == b"WEBP") or h[:2] == b"BM" or h[:4] in (b"II*\x00", b"MM\x00*"))


def purge_non_images(folder: Path) -> int:
    """폴더에서 3D mesh/압축/깨진 파일 등 이미지가 아닌 것을 삭제 (Bing/icrawler 결과 정리용)."""
    removed = 0
    for f in list(Path(folder).rglob("*")):
        if not f.is_file():
            continue
        bad = f.suffix.lower() in MESH_EXTS
        if not bad:
            try:
                with open(f, "rb") as fh:
                    head = fh.read(16)
                bad = not is_image_bytes(head + b"\x00" * 16)
                if not bad:
                    with Image.open(f) as im:
                        im.verify()
            except Exception:
                bad = True
        if bad:
            try:
                f.unlink()
                removed += 1
            except Exception:
                pass
    return removed


def classify_color_pixels(rgb_pixels: np.ndarray, white_ref=None) -> Dict[str, float]:
    """대변 픽셀(N,3 / 0..255)의 색상 category 확률. 중앙값 거리 + 픽셀별 최근접 prototype 투표를 섞는다."""
    px = np.asarray(rgb_pixels, np.float32).reshape(-1, 3)
    if len(px) == 0:
        return {k: 1.0 / len(COLOR_CLASSES) for k in COLOR_CLASSES}
    if white_ref is not None:                                   # 흰 도기가 중립이 되도록 화이트밸런스 보정
        ref = np.asarray(white_ref, np.float32)
        if ref.min() > 120 and (ref.max() - ref.min()) < 60:
            gain = np.clip(float(ref.mean()) / np.maximum(ref, 1.0), 0.8, 1.25)
            px = np.clip(px * gain[None, :], 0, 255)
    if len(px) > 3000:
        px = px[np.random.default_rng(0).choice(len(px), 3000, replace=False)]
    lab = _rgb_to_lab(px[None] / 255.0)[0]
    w = np.array([0.6, 1.0, 1.0], np.float32)                  # 밝기는 조명 영향이 커서 가중치를 낮춤
    protos = color_protos()
    names = list(protos)
    flat = np.concatenate([protos[k] for k in names])
    owner = np.concatenate([[i] * len(protos[k]) for i, k in enumerate(names)])
    d_all = np.linalg.norm((lab[:, None, :] - flat[None]) * w, axis=2)           # (N, P)
    d_cls = np.stack([d_all[:, owner == i].min(axis=1) for i in range(len(names))], axis=1)   # (N, K)
    votes = np.bincount(d_cls.argmin(axis=1), minlength=len(names)) / len(lab)
    med = np.median(lab, axis=0)
    d_med = np.array([np.linalg.norm((protos[k] - med) * w, axis=1).min() for k in names])
    soft = np.exp(-(d_med - d_med.min()) / 7.0)
    soft /= soft.sum()
    p = 0.5 * soft + 0.5 * votes
    p = p / p.sum()
    return {k: float(p[i]) for i, k in enumerate(names)}


def _texture_level(img: Image.Image, mask) -> Optional[float]:
    """대변 영역(또는 전체) 안의 미세 질감/센서 노이즈 크기 (원본과 3x3 median 의 평균 절대차)."""
    try:
        g = img.convert("L")
        w, h = g.size
        sc = min(1.0, 400.0 / max(w, h))
        if sc < 1.0:
            g = g.resize((max(8, int(w * sc)), max(8, int(h * sc))), Image.Resampling.BILINEAR)
        a = np.asarray(g, np.float32)
        d = np.abs(a - np.asarray(g.filter(ImageFilter.MedianFilter(3)), np.float32))
        if mask is not None:
            m_small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(g.size, Image.Resampling.NEAREST)) > 127
            m_small = _mask_filter(m_small, "erode", 5)
            if m_small.sum() > 100:
                return float(d[m_small].mean())
        return float(d.mean())
    except Exception:
        return None


def stool_likeness(img: Image.Image, mask, info: dict, color_med_rgb) -> Tuple[float, List[str]]:
    """CLIP이 없을 때 쓰는 규칙 기반 '대변 사진일 가능성' (0~1). 의자·3D·만화·파란/보라 물체 등을 낮게 평가."""
    score, why = 1.0, []
    ok, reason = looks_like_photo(img, check_chart=False)
    if not ok:
        score *= 0.2
        why.append(reason)
    chart, creason = looks_like_chart(img)       # 직선 배경(시트/타일)이 있는 실제 사진 오판을 줄이려고 감점만 하고 단독으로 제외하지 않음
    if chart:
        score *= 0.35
        why.append(creason)
    if not info.get("ok"):
        score *= 0.4
        why.append("대변 영역을 못 찾음")
    elif mask is not None:
        frac = info.get("fraction", 0.0)
        if frac < 0.04 or frac > 0.85:
            score *= 0.6
            why.append(f"영역 크기가 이상함 ({frac:.0%})")
        if info.get("solidity", 1.0) < 0.72 and info.get("method") != "grabcut":      # 무더기/여러 조각 대변은 윤곽이 복잡한 게 정상
            score *= 0.55
            why.append("윤곽이 복잡함 (의자/물체?)")
    tex = _texture_level(img, mask)
    if tex is not None and tex < 0.45:
        score *= 0.4
        why.append(f"질감/노이즈가 거의 없음 ({tex:.2f}) - 3D 렌더/그래픽?")
    r, g, b = [float(v) / 255.0 for v in color_med_rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    sat = 0.0 if mx == 0 else (mx - mn) / mx
    if sat > 0.25 and mx > 0.28:                          # 아주 어두운 색은 색조가 의미 없음 (흑색변 보호)
        d = mx - mn
        hue = (60 * (((g - b) / d) % 6) if mx == r else 60 * ((b - r) / d + 2) if mx == g else 60 * ((r - g) / d + 4)) % 360
        if 190 <= hue <= 335:
            score *= 0.12
            why.append("대변에 없는 색(파랑/보라/분홍)")
    if sat > 0.92 and mx > 0.9:
        score *= 0.3
        why.append("원색 (만화/그래픽?)")
    return float(score), why


CLIP_COLOR_PROMPTS = {
    "brown":  "a photo of brown human feces in a toilet",
    "yellow": "a photo of yellow human feces in a toilet",
    "green":  "a photo of green human feces in a toilet",
    "black":  "a photo of black tarry human feces in a toilet",
    "red":    "a photo of bloody red human feces in a toilet",
    "pale":   "a photo of pale clay-colored human feces in a toilet",
}
CLIP_NEG_PROMPTS = ["a photo of a chair", "a photo of wooden furniture", "a 3d render", "a cartoon illustration", "a diagram or chart",
                    "a photo of an animal", "a photo of a person", "a photo of food", "an empty clean toilet bowl",
                    "a page of text", "a medical scan", "a microscope image", "a logo or icon"]


class ClipJudge:
    """CLIP zero-shot: '대변 사진인가' + 색상. transformers/torch 가 없거나 모델을 못 받으면 available=False."""
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.ok, self.error = False, ""
        try:
            import torch as _t
            from transformers import CLIPModel, CLIPProcessor
            self._torch = _t
            self.model = CLIPModel.from_pretrained(model_name).eval()
            self.proc = CLIPProcessor.from_pretrained(model_name)
            self.prompts = list(CLIP_COLOR_PROMPTS.values()) + CLIP_NEG_PROMPTS
            self.ok = True
        except Exception as exc:
            self.error = str(exc)

    def judge(self, img: Image.Image) -> Tuple[float, Dict[str, float]]:
        t = self._torch
        inp = self.proc(text=self.prompts, images=img.convert("RGB"), return_tensors="pt", padding=True)
        with t.no_grad():
            logits = self.model(**inp).logits_per_image[0]
            probs = t.softmax(logits, dim=0).numpy()
        n = len(COLOR_CLASSES)
        stool_p = float(probs[:n].sum())
        cp = probs[:n] / max(probs[:n].sum(), 1e-9)
        return stool_p, {k: float(cp[i]) for i, k in enumerate(CLIP_COLOR_PROMPTS)}


class AutoSorter:
    """다운로드한 후보 이미지를 [색상 폴더 / 검토필요 / 제외(비대변)] 로 나눈다 (후보 풀 - 학습 데이터가 아님)."""
    ACCEPT_STOOL, REJECT_STOOL, ACCEPT_COLOR = 0.60, 0.30, 0.50

    def __init__(self, use_clip: bool = True, use_model: bool = True, progress=None, cancel=None, predictor=None):
        self.progress, self.cancel = progress, cancel
        self.clip = None
        self.note = []
        if use_clip:
            c = ClipJudge()
            if c.ok:
                self.clip = c
                self.note.append("CLIP 사용")
            else:
                self.note.append("CLIP 없음")
        self.pred = None
        if use_model:
            pr = predictor or SeedPredictor()
            if pr.ok:
                self.pred = pr
                self.note.append(f"seed 모델({pr.backend}, holdout F1 {pr.report.get('macro_f1', 0):.2f}) 사용")
        if self.pred is None:
            self.note.append("seed 모델 없음 - 규칙 기반 (자기강화 위험은 없지만 정확도가 낮아요)")

    def classify(self, image: Image.Image, hint: Optional[str] = None) -> dict:
        img = ImageOps.exif_transpose(image).convert("RGB")
        out_img, mask_sq, info, cues = analyze_for_pipeline(img, True)
        arr = np.asarray(out_img, np.float32)
        if mask_sq is not None:
            sel = np.asarray(mask_sq) > 127
            px = arr[sel] if sel.sum() > 30 else arr.reshape(-1, 3)
        else:
            px = arr.reshape(-1, 3)
        probs = classify_color_pixels(px, info.get("white_ref"))
        med = np.median(px, axis=0)
        reasons: List[str] = []
        likeness, why = stool_likeness(img, info.get("mask_full"), info, med)
        reasons += why
        stool_p = likeness
        thr = self.ACCEPT_COLOR
        if self.pred is not None:
            mp = self.pred.probs(out_img, cues)
            col, pn = self.pred.split(mp)
            if NONSTOOL_KEY in self.pred.classes:
                stool_p = 0.7 * (1.0 - pn) + 0.3 * likeness
                reasons.append(f"모델: 비대변 {pn:.0%}")
            probs = {k: 0.85 * col[k] + 0.15 * probs[k] for k in probs}
        else:
            if self.clip is not None:
                try:
                    cp, cprobs = self.clip.judge(img)
                    stool_p = 0.7 * cp + 0.3 * likeness
                    probs = {k: 0.6 * probs[k] + 0.4 * cprobs[k] for k in probs}
                    reasons.append(f"CLIP 유사도 {cp:.0%} (softmax 값 - 확률/보정된 신뢰도가 아님)")
                except Exception:
                    pass
            # 검색어/캡션의 색상 힌트는 색상 판정에 사용하지 않는다 (기록용 메타데이터일 뿐, 점수에 곱하지 않음)
        tot = sum(probs.values())
        probs = {k: v / tot for k, v in probs.items()}
        color = max(probs, key=probs.get)
        conf = probs[color]
        if self.pred is not None:
            thr = float(np.clip(self.pred.thr.get(color, 0.75), self.ACCEPT_COLOR, 0.9))
        if stool_p < self.REJECT_STOOL:
            decision = "reject"
        elif stool_p >= self.ACCEPT_STOOL and conf >= thr:
            decision = "color"
        else:
            decision = "review"
        if decision == "review" and conf < thr:
            reasons.append(f"색상 확신 낮음 ({conf:.0%} < 기준 {thr:.0%})")
        if self.pred is not None:
            basis = f"seed 모델({self.pred.backend}) holdout 기준 임계값 - 표본이 작으면 불안정"
        elif self.clip is not None:
            basis = "규칙 + CLIP 유사도 - 보정 안 됨 (확률 아님)"
        else:
            basis = "규칙 기반 점수 - 보정 안 됨 (확률 아님)"
        return {"decision": decision, "color": color, "conf": conf, "stool_p": stool_p, "probs": probs, "basis": basis,
                "hint": hint if hint in COLOR_INFO else None,
                "reasons": reasons, "extracted": bool(info.get("extracted")), "model": self.pred is not None}

    def sort_files(self, files: List[Path], out_dir, hints: Optional[Dict[str, str]] = None, skip_hashes: Optional[set] = None) -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stats = {"color": {}, "review": 0, "reject": 0, "error": 0, "known": 0, "duplicate": 0, "folder": str(out)}
        csv_path = out / "자동분류_결과.csv"
        header = ["file", "decision", "color", "color_score", "stool_score", "score_basis", "source_hint", "reasons"]
        for i, f in enumerate(files, start=1):
            if self.cancel is not None and self.cancel.is_set():
                raise DownloadCancelled()
            if self.progress and (i == 1 or i % 5 == 0 or i == len(files)):
                self.progress(f"자동 분류 중 {i}/{len(files)} ...")
            try:
                if skip_hashes and hashlib.sha1(f.read_bytes()).hexdigest()[:16] in skip_hashes:
                    stats["known"] += 1                      # 이미 학습 데이터에 있는 이미지는 후보에서 제외
                    continue
                with Image.open(f) as im:
                    img = im.convert("RGB")
                res = self.classify(img, (hints or {}).get(str(f)) or (hints or {}).get(f.name))
                if res["decision"] == "color":
                    dest_dir = color_dir(out, res["color"])
                    stats["color"][res["color"]] = stats["color"].get(res["color"], 0) + 1
                elif res["decision"] == "review":
                    dest_dir = out / "검토필요"
                    stats["review"] += 1
                else:
                    dest_dir = out / "제외(비대변)"
                    stats["reject"] += 1
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / f"{hashlib.sha1(f.read_bytes()).hexdigest()[:8]}_{f.name}"
                if dest.exists():                                    # 이미 후보 풀에 있는 이미지 (재실행 시 중복 방지)
                    stats["duplicate"] += 1
                    if res["decision"] == "color":
                        stats["color"][res["color"]] -= 1
                    elif res["decision"] == "review":
                        stats["review"] -= 1
                    else:
                        stats["reject"] -= 1
                    continue
                shutil.copy2(f, dest)                                # 원본은 건드리지 않고 복사만 한다
                _append_csv(csv_path, header, [f"{dest_dir.name}/{dest.name}", res["decision"], color_ko(res["color"]),
                                              f"{res['conf']:.2f}", f"{res['stool_p']:.2f}", res["basis"],
                                              color_ko(res["hint"]) if res["hint"] else "", "; ".join(res["reasons"])])
            except DownloadCancelled:
                raise
            except Exception as exc:
                stats["error"] += 1
                _append_csv(csv_path, header, [f.name, "error", "", "", "", "", "", str(exc)])
        return stats

    def sort_folder(self, src_dir, out_dir, hints: Optional[Dict[str, str]] = None) -> dict:
        files = [p for p in list_image_files(Path(src_dir)) if "자동분류" not in str(p) ]
        return self.sort_files(files, out_dir, hints)


def auto_sort_files(target_dir, files: List[Path], hints: Optional[Dict[str, str]], use_clip: bool, progress=None, cancel=None) -> dict:
    """임의의 이미지 파일 목록을 <target>/자동분류/ (후보 풀)로 분류. hints = {전체 경로 또는 파일 이름: 색상 key} - 기록용, 판정에 미사용."""
    sorter = AutoSorter(use_clip=use_clip, use_model=True, progress=progress, cancel=cancel)
    out = Path(target_dir) / "자동분류"
    known = set()
    try:
        known = {f.stem.split("_")[0] for k in ALL_CLASSES for f in list_image_files(color_dir(DATA_DIR, k))}
    except Exception:
        pass
    st = sorter.sort_files(files, out, hints, skip_hashes=known)
    st["engine"] = " + ".join(sorter.note)
    return st


def auto_sort_downloads(target_dir, groups: List[Tuple[Path, Optional[str]]], use_clip: bool, progress=None, cancel=None,
                        extra_hints: Optional[Dict[str, str]] = None) -> dict:
    """groups = [(폴더, 색상 힌트 key|None)]  -> <target>/자동분류/ 로 분류."""
    out = Path(target_dir) / "자동분류"
    files, hints = [], dict(extra_hints or {})
    for folder, hint in groups:
        for f in list_image_files(Path(folder)):
            if out in f.parents:
                continue
            files.append(f)
            if hint:
                hints.setdefault(f.name, hint)
    return auto_sort_files(target_dir, files, hints, use_clip, progress, cancel)


def sorter_summary_lines(st: dict) -> List[str]:
    lines = [f"자동 분류 결과 ({st.get('engine', '')})"]
    lines += [f"  {color_ko(k)}: {v}장" for k, v in st["color"].items()]
    lines += [f"  검토필요: {st['review']}장 (확신이 낮아 사람이 확인)", f"  제외(비대변): {st['reject']}장 (의자/3D/만화/동물 등)"]
    if st.get("known"):
        lines.append(f"  이미 학습 데이터에 있어 제외: {st['known']}장")
    if st.get("duplicate"):
        lines.append(f"  이미 후보 풀에 있어 건너뜀: {st['duplicate']}장")
    if st["error"]:
        lines.append(f"  열 수 없는 파일: {st['error']}장 (HEIC 등 지원하지 않는 형식이거나 손상된 파일)")
    lines.append("※ 점수는 확률이나 보정된 신뢰도가 아니며, 검색어/캡션의 색상 힌트는 색상 판정에 쓰이지 않습니다.")
    lines.append(f"저장 위치: {st['folder']}  (자동분류_결과.csv 에 판단 근거가 있어요)")
    return lines


# =============================================================================
# 가챠 / 50단계 캐릭터·몬스터 변형 시스템  (재미용 연출 - 의료 판정·진단이 아님)
#   컨디션 스칼라 S(0.0~1.0) -> 모델 ID 0~49 -> Tier 1~5(10단계씩) -> 미소녀 / 몬스터 변형 계수
#   * S 는 색상 분류 점수·경직도·체크한 증상·음식 색소를 합친 '재미용 휴리스틱'이며 임상적 근거가 없다.
# =============================================================================
GACHA_IDS = 50
GACHA_GIRL_MIN_ID = 25                     # ID >= 25 -> 미소녀 폼,  < 25 -> 몬스터 폼
GACHA_RARITY = ["N", "R", "SR", "SSR", "UR"]
GACHA_GIRL_NAMES = {3: "달빛 소녀", 4: "별빛 소녀", 5: "오로라 여신"}
GACHA_MONSTER_NAMES = {1: "거대 괴수", 2: "오라 드래곤", 3: "뿔난 슬라임"}
# 재미용 가중치 (의학적 의미 없음 - 단순한 연출 규칙)
GACHA_COLOR_BASE = {"brown": 1.0, "yellow": 0.70, "green": 0.65, "pale": 0.40, "red": 0.30, "black": 0.25}
GACHA_CONS_FACTOR = {"normal": 1.0, "hard": 0.85, "loose": 0.80, "watery": 0.60}
GACHA_BODY_BY_CONS = {"normal": 0.50, "hard": 0.22, "loose": 0.72, "watery": 0.88}


def compute_gacha(color_probs: Dict[str, float], consistency: str = "normal", answers: Optional[Dict[str, bool]] = None,
                  pigment: Optional[Tuple[float, List[str]]] = None, image_key: str = "") -> dict:
    """색상 점수·경직도·증상 체크·음식 색소 -> 컨디션 스칼라 / 모델 ID(0~49) / Tier / 변형 계수."""
    answers = answers or {}
    tot = sum(color_probs.get(k, 0.0) for k in COLOR_CLASSES) or 1.0
    cp = {k: color_probs.get(k, 0.0) / tot for k in COLOR_CLASSES}
    top = max(cp, key=cp.get)
    base = sum(cp[k] * GACHA_COLOR_BASE[k] for k in COLOR_CLASSES)
    pig = pigment[0] if pigment else 0.0
    if top != "brown" and pig > 0:                          # 음식·약 색소로 설명될 수 있는 색은 점수를 일부 회복
        base = base + (1.0 - base) * 0.4 * pig
    cons_f = GACHA_CONS_FACTOR.get(consistency, 1.0)
    n_urgent = sum(bool(answers.get(k, False)) for k in URGENT_KEYS)
    n_risk = sum(bool(answers.get(k, False)) for k in RISK_KEYS)
    sym_f = (0.5 if n_urgent else 1.0) * (0.92 ** n_risk)
    s = base * cons_f * sym_f
    if cp[top] < 0.5:                                       # 확신이 낮으면 중간값 쪽으로 당김
        s = 0.5 * s + 0.5 * 0.6
    s = float(np.clip(s, 0.0, 1.0))
    mid = min(GACHA_IDS - 1, int(s * GACHA_IDS))
    tier, step = mid // 10 + 1, mid % 10 + 1
    seed = int(hashlib.sha1((image_key or "x").encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    archetype = "girl" if mid >= GACHA_GIRL_MIN_ID else "monster"
    girl = {"body": float(np.clip(GACHA_BODY_BY_CONS.get(consistency, 0.5) + rng.uniform(-0.05, 0.05), 0, 1)),
            "pallor": float(np.clip(0.65 * cp["pale"] + 0.35 * (1.0 - s), 0, 1)),
            "glow": float(s ** 2)}
    monster = {"scale": round(1.0 + 2.0 * (1.0 - s), 2), "horns": int(round(4 * (1.0 - s))),
               "horn_len": float(np.clip((1.0 - s) * 1.2, 0, 1)), "aura": float(np.clip((1.0 - s) * 1.1, 0, 1)),
               "aura_color": top}
    name = (GACHA_GIRL_NAMES.get(tier, "별빛 소녀") if archetype == "girl" else GACHA_MONSTER_NAMES.get(tier, "뿔난 슬라임"))
    return {"scalar": s, "model_id": mid, "tier": tier, "step": step, "rarity": GACHA_RARITY[tier - 1], "archetype": archetype,
            "name": name, "girl": girl, "monster": monster, "seed": seed, "top_color": top,
            "parts": {"color": base, "consistency": cons_f, "symptom": sym_f}}


class FlatStage:
    """카드처럼 설계 좌표 = 픽셀인 단순 좌표계 (Canvas2D 재사용용)."""
    def __init__(self, W: int, H: int):
        self.W, self.H, self.s, self.ox, self.oy = W, H, 1.0, 0.0, 0.0


def _lerp_rgb(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _star_poly(cx, cy, R):
    return star5(cx, cy, R)


def _draw_girl(c: Canvas2D, cx: float, cy: float, g: dict):
    p, tier, rng = g["girl"], g["tier"], random.Random(g["seed"])
    skin = _lerp_rgb((255, 228, 212), (232, 234, 250), p["pallor"])
    hair_pal = [(130, 90, 64), (242, 150, 190), (172, 132, 232), (110, 208, 232), (255, 212, 110)]
    accent_pal = [(150, 200, 120), (248, 140, 180), (150, 120, 230), (90, 190, 230), (255, 190, 80)]
    hair = hair_pal[min(tier, 5) - 1]
    accent = accent_pal[min(tier, 5) - 1]
    glow = p["glow"]
    for k, (rr_, al) in enumerate([(210, 0.10), (170, 0.16), (130, 0.22)]):                  # 발광
        c.paint([CI(cx, cy - 10, rr_)], fill=(255, 244, 200, int(255 * al * (0.3 + 1.4 * glow))))
    if tier >= 5:                                                                           # 날개
        for sgn in (-1, 1):
            c.paint([PG([(cx + sgn * 30, cy + 10), (cx + sgn * 170, cy - 90), (cx + sgn * 150, cy + 40), (cx + sgn * 40, cy + 70)])],
                    fill=(255, 255, 255, 170), outline=(255, 214, 140), ow=2)
    bw = 70 + 70 * p["body"]
    c.paint([PG([(cx - bw * 0.45, cy + 30), (cx + bw * 0.45, cy + 30), (cx + bw, cy + 175), (cx - bw, cy + 175)])],
            fill=("g", accent, tuple(max(0, v - 45) for v in accent)), outline=tuple(max(0, v - 70) for v in accent), ow=3)
    c.paint([RR(cx - bw * 0.46, cy + 26, cx + bw * 0.46, cy + 44, 8)], fill=tuple(min(255, v + 30) for v in accent))
    c.paint([EL(cx - 62, cy - 112, cx + 62, cy + 28)], fill=hair)                          # 뒷머리
    for sgn in (-1, 1):                                                                     # 양갈래
        c.paint([EL(cx + sgn * 62 - 22, cy - 20, cx + sgn * 62 + 22, cy + 110)], fill=hair)
    c.paint([CI(cx, cy - 55, 66)], fill=("g", skin, tuple(max(0, v - 14) for v in skin)), outline=tuple(max(0, v - 60) for v in skin), ow=3)
    c.paint([PG([(cx - 70, cy - 70), (cx - 30, cy - 118), (cx + 10, cy - 78), (cx + 40, cy - 112), (cx + 70, cy - 66), (cx + 60, cy - 100), (cx, cy - 128), (cx - 62, cy - 100)])], fill=hair)
    for ex in (cx - 26, cx + 26):                                                           # 눈
        c.paint([EL(ex - 14, cy - 64, ex + 14, cy - 28)], fill=(60, 40, 70))
        c.paint([EL(ex - 11, cy - 58, ex + 11, cy - 32)], fill=accent)
        c.paint([CI(ex - 4, cy - 52, 5), CI(ex + 4, cy - 40, 2.5)], fill=(255, 255, 255))
    c.paint([EL(cx - 52, cy - 36, cx - 30, cy - 22), EL(cx + 30, cy - 36, cx + 52, cy - 22)], fill=(250, 150, 170, 150))
    c.paint([LN([(cx - 9, cy - 20), (cx, cy - 12), (cx + 9, cy - 20)], 3.5)], fill=(190, 80, 100))
    if tier >= 4:                                                                           # 티아라
        for k in range(5):
            h = 16 if k == 2 else 10
            c.paint([PG([(cx - 30 + k * 15, cy - 114), (cx - 22 + k * 15, cy - 114 - h), (cx - 14 + k * 15, cy - 114)])],
                    fill=(255, 214, 90), outline=(214, 160, 40), ow=1.5)
    else:                                                                                   # 리본
        c.paint([PG([(cx + 40, cy - 112), (cx + 70, cy - 126), (cx + 70, cy - 98)]), PG([(cx + 40, cy - 112), (cx + 8, cy - 126), (cx + 8, cy - 98)])],
                fill=accent, outline=tuple(max(0, v - 70) for v in accent), ow=2)
    for _ in range(tier * 2 + 2):                                                           # 반짝이
        sx, sy = cx + rng.uniform(-190, 190), cy + rng.uniform(-150, 160)
        c.paint([PG(star4(sx, sy, rng.uniform(6, 13)))], fill=(255, 240, 160, int(120 + 135 * glow)))


def _draw_monster(c: Canvas2D, cx: float, cy: float, g: dict):
    m_, tier, rng = g["monster"], g["tier"], random.Random(g["seed"])
    col = COLOR_INFO.get(m_["aura_color"], COLOR_INFO["brown"])["rgb"]
    scale = float(m_["scale"])
    R = min(150.0, 52.0 * (0.9 + 0.55 * scale))
    for k, (f_, al) in enumerate([(1.95, 0.10), (1.6, 0.16), (1.3, 0.24)]):                # 오라
        c.paint([EL(cx - R * f_, cy - R * f_ * 0.9, cx + R * f_, cy + R * f_ * 0.9)],
                fill=tuple(min(255, v + 40) for v in col) + (int(255 * al * (0.2 + 1.6 * m_["aura"])),))
    body = _lerp_rgb(col, (118, 92, 168), 0.55)
    for sgn in (-1, 1):                                                                     # 발
        c.paint([EL(cx + sgn * R * 0.55 - R * 0.28, cy + R * 0.7, cx + sgn * R * 0.55 + R * 0.28, cy + R * 1.05)], fill=tuple(max(0, v - 30) for v in body), outline=(60, 40, 90), ow=3)
    c.paint([EL(cx - R, cy - R * 0.9, cx + R, cy + R * 0.95)], fill=("g", tuple(min(255, v + 30) for v in body), tuple(max(0, v - 35) for v in body)),
            outline=(60, 40, 90), ow=4)
    n = int(m_["horns"])
    hl = 22 + 70 * m_["horn_len"] * min(1.0, scale / 2.0)
    for k in range(n):
        t = (k + 1) / (n + 1) if n else 0.5
        hx = cx - R * 0.8 + 1.6 * R * t
        lean = (t - 0.5) * 40
        c.paint([PG([(hx - 15, cy - R * 0.62 + 6 * abs(t - 0.5) * 8), (hx + lean, cy - R * 0.62 - hl), (hx + 15, cy - R * 0.62 + 6 * abs(t - 0.5) * 8)])],
                fill=("g", (255, 244, 220), (214, 196, 150)), outline=(110, 90, 60), ow=2.5)
    ey = cy - R * 0.2
    for sgn in (-1, 1):                                                                     # 눈
        c.paint([EL(cx + sgn * R * 0.38 - R * 0.2, ey - R * 0.22, cx + sgn * R * 0.38 + R * 0.2, ey + R * 0.22)], fill=(255, 255, 255), outline=(60, 40, 90), ow=2.5)
        c.paint([CI(cx + sgn * R * 0.38 + 2, ey + 2, R * 0.1)], fill=(40, 20, 50))
        c.paint([LN([(cx + sgn * R * 0.38 - R * 0.24, ey - R * 0.32 - sgn * 6), (cx + sgn * R * 0.38 + R * 0.22, ey - R * 0.22 + sgn * 6)], 5)], fill=(60, 40, 90))
    c.paint([EL(cx - R * 0.42, cy + R * 0.2, cx + R * 0.42, cy + R * 0.62)], fill=(90, 30, 60), outline=(60, 40, 90), ow=3)    # 입
    for sgn in (-1, 1):
        c.paint([PG([(cx + sgn * R * 0.24 - 8, cy + R * 0.2), (cx + sgn * R * 0.24 + 8, cy + R * 0.2), (cx + sgn * R * 0.24, cy + R * 0.36)])], fill=(255, 255, 255))
    for _ in range(tier + 2):
        sx, sy = cx + rng.uniform(-200, 200), cy + rng.uniform(-150, 160)
        c.paint([CI(sx, sy, rng.uniform(3, 7))], fill=(255, 255, 255, 110))


RARITY_STYLE = {"N": ((150, 156, 170), (200, 204, 214)), "R": ((90, 150, 230), (170, 205, 250)),
                "SR": ((150, 100, 220), (214, 190, 250)), "SSR": ((230, 170, 40), (255, 232, 150)),
                "UR": ((236, 110, 180), (150, 220, 250))}


def render_gacha_card(g: dict, back: bool = False, size=(520, 740)) -> Image.Image:
    W, H = size
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    c = Canvas2D(FlatStage(W, H), img)
    top, bot = RARITY_STYLE[g["rarity"]]
    c.paint([RR(6, 6, W - 6, H - 6, 34)], fill=("g", top, bot), outline=tuple(max(0, v - 70) for v in top), ow=5, shadow=(0, 8, 10, (60, 40, 90, 90)))
    if back:
        c.paint([RR(30, 30, W - 30, H - 30, 24)], fill=("g", (255, 250, 240), (246, 236, 224)), outline=(255, 255, 255, 200), ow=3)
        for k in range(14):
            c.paint([PG(star4(70 + (k * 97) % 380, 90 + (k * 151) % 560, 10 + (k % 3) * 5))], fill=top + (120,))
        c.paint([CI(W / 2, H / 2, 90)], fill=("g", bot, top), outline=(255, 255, 255), ow=4)
        c.text((W / 2, H / 2 - 4), "?", 120, (255, 255, 255), stroke=(tuple(max(0, v - 80) for v in top), 5))
        c.text((W / 2, H - 80), "캐릭터 뽑는 중...", 30, (110, 80, 60))
        return img
    c.paint([RR(24, 24, W - 24, H - 24, 26)], fill=(255, 251, 244))
    c.paint([RR(34, 34, 134, 74, 16)], fill=("g", top, tuple(max(0, v - 40) for v in top)), outline=(255, 255, 255), ow=2)
    c.text((84, 55), g["rarity"], 30, (255, 255, 255), stroke=(tuple(max(0, v - 90) for v in top), 3))
    for k in range(5):                                                                      # Tier 별
        on = k < g["tier"]
        c.paint([PG(_star_poly(W - 164 + k * 30, 54, 13))], fill=(255, 205, 60) if on else (222, 214, 204), outline=(200, 150, 30) if on else (190, 180, 170), ow=1.5)
    c.text((W / 2, 102), f"{g['name']}  ·  {g['step']}단계", 36, (74, 44, 110))
    c.text((W / 2, 136), f"Tier {g['tier']}  ·  모델 ID {g['model_id']:02d} / 49", 22, (120, 96, 140), bold=False)
    art = (40, 156, W - 40, 452)
    sky = _lerp_rgb((236, 226, 252), (255, 236, 244), 0.4) if g["archetype"] == "girl" else _lerp_rgb((220, 214, 240), (240, 224, 216), 0.5)
    c.paint([RR(*art, 22)], fill=("g", sky, tuple(max(0, v - 28) for v in sky)), outline=top, ow=3)
    # 캐릭터는 art 영역 안에서 그려지도록 별도 레이어에 그린 뒤 합성
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    lc = Canvas2D(FlatStage(W, H), layer)
    (_draw_girl if g["archetype"] == "girl" else _draw_monster)(lc, W / 2, 292, g)
    clip = Image.new("L", (W, H), 0)
    ImageDraw.Draw(clip).rounded_rectangle(art, radius=22, fill=255)
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), clip))
    img.alpha_composite(layer)
    rows = ([("체형", g["girl"]["body"], f"{g['girl']['body']:.2f}"), ("창백도", g["girl"]["pallor"], f"{g['girl']['pallor']:.2f}"),
             ("발광", g["girl"]["glow"], f"{g['girl']['glow']:.2f}")] if g["archetype"] == "girl" else
            [("거대 스케일", (g["monster"]["scale"] - 1.0) / 2.0, f"×{g['monster']['scale']:.2f}"),
             ("뿔", g["monster"]["horn_len"], f"{g['monster']['horns']}개"), ("오라", g["monster"]["aura"], f"{g['monster']['aura']:.2f}")])
    y = 478
    for name, val, txt in rows:
        c.text((50, y), name, 24, (80, 56, 100), anchor="lm")
        c.paint([RR(170, y - 9, 400, y + 9, 9)], fill=(232, 224, 240))
        c.paint([RR(170, y - 9, 170 + max(10.0, 230 * float(np.clip(val, 0, 1))), y + 9, 9)], fill=("g", top, bot))
        c.text((470, y), txt, 22, (80, 56, 100), anchor="rm", bold=False)
        y += 36
    pt = g["parts"]
    c.text((W / 2, 604), f"컨디션 점수(재미용) {g['scalar']:.2f}", 28, (74, 44, 110))
    c.text((W / 2, 634), f"색상 {pt['color']:.2f} × 경도 {pt['consistency']:.2f} × 증상 {pt['symptom']:.2f}", 21, (120, 96, 140), bold=False)
    c.text((W / 2, 678), "재미용 연출이에요 · 의료 판정·진단이 아니에요", 20, (150, 70, 90))
    c.text((W / 2, 704), "증상이 걱정되면 의료진과 상담해 보세요", 20, (150, 70, 90), bold=False)
    return img


# =============================================================================
# Application
# =============================================================================
GREETING = ("안녕하세요, 저는 물방울이에요!", "사진을 고르고 분석해 보세요~")
MOOD_MODE = {"happy": "idle", "worried": "worried", "alert": "alert"}


class StoolDashboard(tk.Tk):
    BG = "#b9b0ee"
    CREAM = "#fff1df"
    DARK = "#45254f"
    DEFAULT_ELEV, DEFAULT_AZIM = 56.0, -82.0

    def __init__(self):
        super().__init__()
        self.title("대변 이미지 분석 파이프라인")
        self.geometry("1500x860")
        self.minsize(1100, 630)
        self.configure(bg=self.BG)
        self.canvas = tk.Canvas(self, highlightthickness=0, bd=0, bg=self.BG)
        self.canvas.pack(fill="both", expand=True)
        self._build_menu()

        self.dataset = DatasetManager()
        self.model: Optional["SeedPredictor"] = None          # 활성 초기 모델 (feature 또는 CNN)
        self.cues: dict = {}
        self.gacha: Optional[dict] = None
        self.gacha_win: Optional[tk.Toplevel] = None
        self._gacha_job = None
        self.hub_win: Optional[tk.Toplevel] = None
        self.nonstool_p = 0.0
        self.training = False
        self.downloading = False
        self._cancel = threading.Event()
        self._auto_opts = {"auto": True, "clip": True}
        self.selected_path: Optional[Path] = None
        self.current_image: Optional[Image.Image] = None
        self.predictions: List[Tuple[str, float]] = []
        self.region_results: List[dict] = []
        self.analyzed = False
        self.answers = {
            "visible_blood": False, "black_tarry": False, "severe_pain": False,
            "fainting": False, "persistent_diarrhea": False,
            "persistent_constipation": False, "unintentional_weight_loss": False,
            "fever": False, "stool_hard": False, "stool_loose": False,
            "stool_watery": False,
        }
        self.foods: Dict[str, bool] = {k: False for k in FOOD_PIGMENTS}   # 최근 섭취한 음식·음료·보충제
        self.food_win: Optional[tk.Toplevel] = None
        self.extract_win: Optional[tk.Toplevel] = None
        self.original_image: Optional[Image.Image] = None     # 원본 사진 (대변 추출 전)
        self.stool_mask: Optional[Image.Image] = None          # 224x224 대변 마스크 ('L')
        self.extract_info: dict = {}
        self.status_text = "준비 완료"
        self.gray = placeholder_gray()
        self.elev, self.azim = self.DEFAULT_ELEV, self.DEFAULT_AZIM
        self.settings = load_settings()
        self.use_extraction = bool(self.settings.get("use_extraction", True))

        # avatar state
        self.mood = "idle"                      # idle | worried | alert
        self.bubble: Optional[Tuple[str, str, str]] = (GREETING[0], GREETING[1], "happy")
        self.bubble_t0 = time.time()
        self.cheer_until = 0.0
        self.jump_start = -10.0

        self.hover_btn: Optional[int] = None
        self.pressed: Optional[int] = None
        self.drag = None
        self.stage: Optional[Stage] = None
        self.base: Optional[Image.Image] = None
        self.front: Optional[Image.Image] = None
        self._surf_img: Optional[Image.Image] = None
        self._items: Dict[str, int] = {}
        self._photos: Dict[str, ImageTk.PhotoImage] = {}
        self._base_photo = None
        self._rects: Dict[str, Tuple[int, int, int, int]] = {}
        self._hits: List[Tuple[str, Tuple[int, int, int, int]]] = []
        self._resize_job = None
        self._drag_job = None
        self._anim_job = None
        self.symptom_win: Optional[tk.Toplevel] = None
        self._queue: "queue.Queue" = queue.Queue()
        self._t0 = time.time()
        self.device_lines = self._device_lines()

        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", self._on_leave)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.after(100, self._poll_queue)
        self._anim_job = self.after(200, self._animate)

    # ------------------------------------------------------------------ 메뉴 (버튼 6개 디자인은 그대로, 보조 기능은 메뉴로)
    def _build_menu(self):
        mb = tk.Menu(self, tearoff=0)
        tools = tk.Menu(mb, tearoff=0)
        tools.add_command(label="미리 받은 Feces 이미지 분류…        Ctrl+O", command=self._open_local_sort_dialog)
        tools.add_separator()
        tools.add_command(label="후보 검토…", command=self._open_review_tool)
        tools.add_command(label="파이프라인 현황…", command=self._open_hub)
        tools.add_command(label="초기 모델 검증 보고서…", command=lambda: self._show_validation_report())
        tools.add_separator()
        tools.add_command(label="대변 영역 확인…", command=self._open_extract_view)
        tools.add_command(label="캐릭터 카드 다시 보기", command=lambda: self._show_gacha(animate=True))
        mb.add_cascade(label="도구", menu=tools)
        self.config(menu=mb)
        self.bind_all("<Control-o>", lambda _e: self._open_local_sort_dialog())

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _device_lines() -> Tuple[str, str]:
        if TORCH_AVAILABLE and torch.cuda.is_available():
            return "장치: GPU", "(연결됨)"
        if TORCH_AVAILABLE:
            return "장치: CPU", "(PyTorch 사용 가능)"
        return "장치: GUI 전용", "(PyTorch 없음)"

    def _post(self, fn):
        """스레드 안전: 작업 스레드는 Tk 스레드에서 실행할 함수를 큐에 넣는다."""
        self._queue.put(fn)

    def _poll_queue(self):
        try:
            while True:
                self._queue.get_nowait()()
        except queue.Empty:
            pass
        except Exception:
            traceback.print_exc()
        self.after(100, self._poll_queue)

    def _animate(self):
        try:
            if self.stage is not None and self.state() != "iconic" and not self.drag:
                self._refresh("mascot")
                if self.bubble and self._reveal_count() < len(self.bubble[0]) + len(self.bubble[1]):
                    self._refresh("bubble")
        except Exception:
            traceback.print_exc()
        self._anim_job = self.after(70, self._animate)

    def _cheer(self, seconds=2.4):
        self.cheer_until = time.time() + seconds

    def _say(self, line1: str, line2: str, mood: str = "happy"):
        """아바타 말풍선 2줄 (타자 효과로 표시)."""
        self.bubble = (line1, line2, mood)
        self.bubble_t0 = time.time()
        self.mood = MOOD_MODE.get(mood, "idle")
        self._refresh("bubble")

    def _reveal_count(self) -> int:
        return int((time.time() - self.bubble_t0) * 32)

    def _set_status(self, message):
        self.status_text = str(message)
        self._refresh("status")

    # ------------------------------------------------------------------ drawing
    def _on_configure(self, _event):
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._rebuild)

    def _rebuild(self):
        self._resize_job = None
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        if W < 300 or H < 200:
            return
        self.stage = Stage(W, H)
        self.base = build_base(self.stage, self.device_lines)
        self._rects = {k: self.stage.rect_px(r) for k, r in REGIONS.items()}
        self.front = build_front(self.stage, self._rects["view3d"])
        self.canvas.delete("all")
        self._items.clear()
        self._photos.clear()
        self._base_photo = ImageTk.PhotoImage(self.base)
        self.canvas.create_image(0, 0, anchor="nw", image=self._base_photo)
        for key, r in self._rects.items():          # REGIONS 순서 = 쌓이는 순서 (bubble이 맨 위)
            self._items[key] = self.canvas.create_image(r[0], r[1], anchor="nw")
        self._build_hits()
        self._render_surface(fast=False)
        for key in ("btn", "status", "tog", "tri", "chart", "mascot", "bubble"):
            self._refresh(key)

    def _build_hits(self):
        st = self.stage
        hits = []
        for i, y in enumerate(BTN_Y):
            hits.append((f"btn:{i}", st.rect_px((BTN_X[0], y - 49, BTN_X[1], y + 49))))
        for _label, key, y in TOG_ROWS:
            hits.append((f"tog:{key}", st.rect_px((2090, y - 28, 2455, y + 28))))
        hits.append(("sym", st.rect_px(SYM_PILL)))
        hits.append(("food", st.rect_px(FOOD_PILL)))
        hits.append(("extract", st.rect_px(EXTRACT_PILL)))
        hits.append(("gacha", st.rect_px((1990, 696, 2410, 846))))
        hits.append(("mascot", st.rect_px((1600, 930, 1870, 1290))))
        hits.append(("view", st.rect_px(DOME_RECT)))
        self._hits = hits

    def _hit(self, x, y) -> Optional[str]:
        for name, (x0, y0, x1, y1) in self._hits:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return None

    def _consistency(self) -> str:
        return current_consistency(self.answers)

    def _effective_triage(self):
        """
        체크리스트 + 경직도 + 이미지 색상 + 음식·음료 색소를 합친 '참고 표시' 단계 (진단/응급도 판정이 아님).
        returns (level, score, urgent, flag, combo, pig)   pig = (색소 영향 가능성, 항목 이름들)
        - urgent: 사용자가 직접 체크한 경고 증상 -> '의료진 확인 권고' (증상 체크 기준)
        - flag  : 적색/흑색/회백색 이미지 점수 50% 이상 -> 최대 '확인 권고' (음식·약 색소로 설명될 가능성이 높으면 올리지 않음)
        - combo : 적색/흑색 + 무른/물설사 조합 -> 검증되지 않은 규칙이므로 '확인 권고'까지만 (긴급 단계로 올리지 않음)
        """
        level, score, urgent = ClinicalTriage().evaluate(self.answers)
        flag, combo, pig = None, False, (0.0, [])
        if self.analyzed and self.predictions:
            cls, prob = self.predictions[0]
            pig = pigment_effect(self.foods, cls)
            if cls in ("red", "black", "pale") and prob >= 0.5:
                flag = cls
            if cls in ("red", "black") and prob >= 0.5 and self._consistency() in ("loose", "watery"):
                combo = True
        if combo and level == "LOW":
            level = "MODERATE"
        elif flag and level == "LOW" and pig[0] < 0.6:
            level = "MODERATE"
        return level, score, urgent, flag, combo, pig

    def _triage_view(self):
        cons = self._consistency()
        symptom_any = any(self.answers.get(k, False) for k in URGENT_KEYS + RISK_KEYS + list(CONSIST_KEYS))
        if not self.analyzed and not symptom_any:
            return "idle", "분석 전", ["이미지 분석 후 체크리스트를 확인하세요.", ""]
        level, score, urgent, flag, combo, pig = self._effective_triage()
        names = {k: lbl for lbl, k in SYMPTOM_LABELS}
        color = self.predictions[0][0] if (self.analyzed and self.predictions) else None
        if urgent:
            detail = ["체크한 증상: " + ", ".join(names[k] for k in urgent),
                      "의료진 상담을 권고합니다 (진단·응급도 판정 아님)."]
        elif combo:
            detail = [f"{color_ko(color)} 색상 + {CONSIST_KO[cons]} 조합 · 검증 안 된 참고 표시", ""]
        elif pig[0] >= 0.4 and color not in (None, "brown"):
            detail = [f"색소 영향 가능: {', '.join(pig[1][:2])} (침착도 {pigment_level(pig[0])})", ""]
        elif flag:
            detail = [f"이미지 색상 주의: {color_ko(flag)} 계열 (확진 아님)", ""]
        else:
            detail = [f"체크리스트 점수 {score:.2f} (진단 아님)", ""]
        if not urgent:
            parts = []
            if self.predictions:
                cls, prob = self.predictions[0]
                parts.append(f"이미지 점수: {color_ko(cls)} {prob:.0%}")
            parts.append(f"경도: {CONSIST_KO[cons]}")
            detail[1] = " · ".join(parts)
        return level, TRIAGE_TEXT[level], detail

    def _refresh(self, key):
        if self.base is None or self.stage is None or key not in self._rects or key not in self._items:
            return
        r = self._rects[key]
        if key == "bubble":
            crop = Image.new("RGBA", (r[2] - r[0], r[3] - r[1]), (0, 0, 0, 0))
        else:
            crop = self.base.crop(r)
        c = Canvas2D(self.stage, crop, off=(r[0], r[1]))
        if key == "btn":
            draw_buttons(c, self.hover_btn, self.pressed)
        elif key == "status":
            draw_status(c, self.status_text)
        elif key == "tog":
            draw_toggles(c, self.answers)
        elif key == "tri":
            theme, level_text, detail = self._triage_view()
            draw_triage(c, theme, level_text, detail)
        elif key == "chart":
            draw_charts(c, self.answers, [x["score"] for x in self.region_results],
                        [x["class_name"] for x in self.region_results])
        elif key == "mascot":
            now = time.time()
            if self.training or self.downloading:
                mode = "busy"
            elif now < self.cheer_until:
                mode = "cheer"
            else:
                mode = self.mood
            jp = (now - self.jump_start) / 0.8
            draw_mascot(c, now - self._t0, mode, jp if 0.0 <= jp <= 1.0 else None)
        elif key == "bubble":
            if self.bubble:
                l1, l2, mood = self.bubble
                draw_bubble(c, l1, l2, self._reveal_count(), mood)
        elif key == "view3d":
            sr = self.stage.rect_px(SURF_RECT)
            layer = Image.new("RGBA", crop.size, (0, 0, 0, 0))
            if self._surf_img is not None:
                layer.paste(self._surf_img, (sr[0] - r[0], sr[1] - r[1]))
            crop = Image.alpha_composite(Image.alpha_composite(crop, layer), self.front)
        photo = ImageTk.PhotoImage(crop)
        self._photos[key] = photo
        self.canvas.itemconfigure(self._items[key], image=photo)

    def _render_surface(self, fast=False):
        if self.stage is None:
            return
        sr = self.stage.rect_px(SURF_RECT)
        try:
            self._surf_img = render_surface_rgba(self.gray, sr[2] - sr[0], sr[3] - sr[1],
                                                 self.elev, self.azim, n=48 if fast else 200, ss=1 if fast else 2)
        except Exception:
            traceback.print_exc()
            self._surf_img = None
        self._refresh("view3d")

    # ------------------------------------------------------------------ events
    def _on_motion(self, e):
        if self.drag:
            return
        name = self._hit(e.x, e.y)
        hb = int(name.split(":")[1]) if name and name.startswith("btn:") else None
        if hb != self.hover_btn:
            self.hover_btn = hb
            self._refresh("btn")
        if name and (name.startswith(("btn:", "tog:")) or name in ("sym", "food", "extract", "gacha", "mascot")):
            cur = "hand2"
        else:
            cur = "fleur" if name == "view" else ""
        self.canvas.configure(cursor=cur)

    def _on_leave(self, _e):
        if self.hover_btn is not None:
            self.hover_btn = None
            self._refresh("btn")

    def _on_press(self, e):
        name = self._hit(e.x, e.y)
        if not name:
            return
        if name.startswith("btn:"):
            i = int(name.split(":")[1])
            self.pressed = i
            self._refresh("btn")
            self.after(110, lambda: self._fire_button(i))
        elif name.startswith("tog:"):
            key = name.split(":", 1)[1]
            self._set_answer(key, not self.answers.get(key, False))
        elif name == "sym":
            self._open_symptoms()
        elif name == "food":
            self._open_foods()
        elif name == "extract":
            self._open_extract_view()
        elif name == "gacha":
            self._show_gacha(animate=True)
        elif name == "mascot":
            self.jump_start = time.time()
        elif name == "view":
            self.drag = (e.x, e.y, self.elev, self.azim)

    def _on_drag(self, e):
        if not self.drag:
            return
        x0, y0, el0, az0 = self.drag
        self.azim = az0 - (e.x - x0) * 0.45
        self.elev = float(np.clip(el0 + (e.y - y0) * 0.30, 8, 88))
        if self._drag_job is None:
            self._drag_job = self.after(45, self._drag_render)

    def _drag_render(self):
        self._drag_job = None
        if self.drag:
            self._render_surface(fast=True)

    def _on_release(self, _e):
        if self.drag:
            self.drag = None
            if self._drag_job is not None:
                self.after_cancel(self._drag_job)
                self._drag_job = None
            self._render_surface(fast=False)

    def _fire_button(self, i):
        self.pressed = None
        self._refresh("btn")
        [self.build_dataset, self.download_images, self.audit_dataset,
         self.train_model, self.select_image, self.analyze_image][i]()

    # ------------------------------------------------------------------ checklist
    def _set_answer(self, key, value):
        value = bool(value)
        if key in CONSIST_KEYS and value:               # 경직도 토글은 하나만 켤 수 있음
            for other in CONSIST_KEYS:
                self.answers[other] = (other == key)
        else:
            self.answers[key] = value
        self._refresh("tog")
        self._refresh("tri")
        self._refresh("chart")
        if key in URGENT_KEYS + RISK_KEYS or key in CONSIST_KEYS:
            self._say_result(changed=key)

    def _say_result(self, changed: Optional[str] = None):
        """분석 결과 + 경직도 + 체크리스트를 합쳐 아바타가 2줄로 말해 줌."""
        level, _score, urgent, _flag, _combo, pig = self._effective_triage()
        cons = self._consistency()
        if self.analyzed and self.predictions:
            color, prob = self.predictions[0]
        elif urgent:
            color, prob = None, 0.0
        elif changed in CONSIST_KEYS:                   # 분석 전에 경직도만 기록한 경우
            self._say(f"경도를 '{josa_ro(CONSIST_KO[cons])}'".replace("'", "") + " 기록했어요." if cons != "normal" else "경도를 '보통'으로 돌려놨어요.",
                      "사진 분석 결과와 함께 살펴볼게요~", "happy")
            return
        else:
            self._say(GREETING[0], GREETING[1] if not self.current_image else "6번 '이미지 분석'을 눌러 주세요~", "happy")
            return
        l1, l2, mood = avatar_message(color, prob, level, urgent, cons, pig, self._extraction_state())
        self._say(l1, l2, mood)
        if self.gacha_win is not None and self.gacha_win.winfo_exists():
            self._show_gacha(animate=False)
        if mood == "happy":
            self._cheer()

    # ------------------------------------------------------------------ 가챠 카드 (재미용)
    def _compute_gacha_now(self) -> Optional[dict]:
        if not self.analyzed or not self.predictions or self.current_image is None:
            return None
        top = self.predictions[0][0]
        key = hashlib.sha1(self.current_image.tobytes()[:30000]).hexdigest()
        return compute_gacha(dict(self.predictions), self._consistency(), self.answers, pigment_effect(self.foods, top), key)

    def _show_gacha(self, animate: bool = True):
        g = self._compute_gacha_now()
        if g is None:
            messagebox.showinfo("캐릭터 카드", "이미지를 분석하면 카드가 만들어져요. (5번으로 이미지 선택 → 6번 분석)")
            return
        self.gacha = g
        front = render_gacha_card(g)
        back = render_gacha_card(g, back=True)
        scale = 0.8
        sz = (int(front.width * scale), int(front.height * scale))
        front, back = front.resize(sz, Image.Resampling.LANCZOS), back.resize(sz, Image.Resampling.LANCZOS)
        if self.gacha_win is None or not self.gacha_win.winfo_exists():
            win = tk.Toplevel(self)
            self.gacha_win = win
            win.title("캐릭터 카드 (재미용)")
            win.configure(bg="#2e2547")
            win.transient(self)
            win.resizable(False, False)
            win._label = tk.Label(win, bg="#2e2547")
            win._label.pack(padx=10, pady=(10, 4))
            var = tk.BooleanVar(value=bool(self.settings.get("gacha_auto", True)))

            def toggle():
                self.settings["gacha_auto"] = bool(var.get())
                save_settings(self.settings)
            tk.Checkbutton(win, text="분석 후 자동으로 카드 열기", variable=var, command=toggle, bg="#2e2547", fg="#e8def8",
                           activebackground="#2e2547", activeforeground="#ffffff", selectcolor="#463a66",
                           font=("Malgun Gothic", 9)).pack()
            tk.Button(win, text="닫기", command=win.destroy, relief="flat", bg="#f4c8e5", fg=self.DARK, padx=20, pady=3,
                      font=("Malgun Gothic", 10, "bold")).pack(pady=(4, 10))
            win.geometry(f"+{self.winfo_rootx() + self.winfo_width() // 2 - sz[0] // 2}+{self.winfo_rooty() + 20}")
        win = self.gacha_win
        if self._gacha_job is not None:
            try:
                win.after_cancel(self._gacha_job)
            except Exception:
                pass
            self._gacha_job = None

        def put(im):
            ph = ImageTk.PhotoImage(im)
            win._label.configure(image=ph)
            win._label.image = ph

        if not animate:
            put(front)
            return
        frames = 22

        def step(i=0):
            if not win.winfo_exists():
                return
            ph = i / (frames - 1)
            wfac = max(0.04, abs(math.cos(math.pi * ph)))
            base = back if ph < 0.5 else front
            frame = Image.new("RGBA", sz, (46, 37, 71, 255))
            im = base.resize((max(2, int(sz[0] * wfac)), sz[1]), Image.Resampling.BILINEAR)
            frame.alpha_composite(im, ((sz[0] - im.width) // 2, 0))
            put(frame)
            if i < frames - 1:
                self._gacha_job = win.after(38, lambda: step(i + 1))
            else:
                put(front)
                self._gacha_job = None
        step()

    def _open_symptoms(self):
        if self.symptom_win is not None and self.symptom_win.winfo_exists():
            self.symptom_win.lift()
            return
        win = tk.Toplevel(self)
        self.symptom_win = win
        win.title("위험 증상 체크")
        win.configure(bg=self.CREAM)
        win.transient(self)
        win.resizable(False, False)
        tk.Label(win, text="임상 위험 증상 체크", bg=self.CREAM, fg="#5b3a1e",
                 font=("Malgun Gothic", 12, "bold")).pack(anchor="w", padx=18, pady=(14, 4))
        tk.Label(win, text="체크리스트일 뿐 진단이 아닙니다. 경고 증상은 낮추어 평가하지 않아요.",
                 bg=self.CREAM, fg="#7a5a3a", font=("Malgun Gothic", 9)).pack(anchor="w", padx=18, pady=(0, 8))
        for label, key in SYMPTOM_LABELS:
            var = tk.BooleanVar(value=self.answers.get(key, False))
            tk.Checkbutton(win, text=label, variable=var, bg=self.CREAM, fg="#3c2410",
                           activebackground=self.CREAM, selectcolor="#ffffff",
                           font=("Malgun Gothic", 10),
                           command=lambda k=key, v=var: self._set_answer(k, v.get())).pack(anchor="w", padx=22, pady=1)
        tk.Button(win, text="닫기", command=win.destroy, bg="#f4c8e5", fg=self.DARK, relief="flat",
                  padx=18, pady=4, font=("Malgun Gothic", 10, "bold")).pack(pady=14)
        win.geometry(f"+{self.winfo_rootx() + 80}+{self.winfo_rooty() + 120}")

    def _set_food(self, key: str, value: bool):
        self.foods[key] = bool(value)
        self._refresh("tri")
        if self.analyzed and self.predictions:
            self._say_result()                      # 분석 후에는 색소 영향을 반영해 다시 설명
        elif value:
            self._say(f"{FOOD_PIGMENTS[key][0]} 기록 완료!", "사진 결과와 같이 살펴볼게요~", "happy")
        elif not any(self.foods.values()):
            self._say(GREETING[0], GREETING[1] if not self.current_image else "6번 '이미지 분석'을 눌러 주세요~", "happy")

    def _open_foods(self):
        if self.food_win is not None and self.food_win.winfo_exists():
            self.food_win.lift()
            return
        win = tk.Toplevel(self)
        self.food_win = win
        win.title("음식·음료 색소 체크")
        win.configure(bg=self.CREAM)
        win.transient(self)
        tk.Label(win, text="최근 먹거나 마신 것 (색소 침착도)", bg=self.CREAM, fg="#5b3a1e",
                 font=("Malgun Gothic", 12, "bold")).pack(anchor="w", padx=18, pady=(14, 2))
        tk.Label(win, text="침착도는 대변이 해당 색으로 물들 가능성의 정성적 추정치이며 개인차가 큽니다.\n"
                           "경고 증상이나 묽은 변이 있으면 음식 때문이라고 단정하지 마세요.",
                 bg=self.CREAM, fg="#7a5a3a", font=("Malgun Gothic", 9), justify="left").pack(anchor="w", padx=18, pady=(0, 8))
        cols = tk.Frame(win, bg=self.CREAM)
        cols.pack(padx=14)
        summary = tk.StringVar()

        def update_summary():
            parts = []
            for ck in COLOR_CLASSES:
                sc, items = pigment_effect(self.foods, ck)
                if sc > 0:
                    parts.append(f"{color_ko(ck)} {pigment_level(sc)} ({items[0]}{' 외' if len(items) > 1 else ''})")
            summary.set("색소 영향 가능성: " + (" / ".join(parts) if parts else "선택한 항목 없음"))

        def toggle(k, v):
            self._set_food(k, v.get())
            update_summary()

        for gkey, gname in FOOD_GROUPS:
            box = tk.LabelFrame(cols, text=gname, bg=self.CREAM, fg="#8a4a5a", font=("Malgun Gothic", 10, "bold"),
                                labelanchor="n", padx=8, pady=4)
            box.pack(side="left", padx=6, anchor="n")
            for fk, (fname, fgroup, _deg) in FOOD_PIGMENTS.items():
                if fgroup != gkey:
                    continue
                var = tk.BooleanVar(value=self.foods.get(fk, False))
                tk.Checkbutton(box, text=f"{fname}  [{food_affinity_text(fk)}]", variable=var, bg=self.CREAM,
                               fg="#3c2410", activebackground=self.CREAM, selectcolor="#ffffff", anchor="w",
                               font=("Malgun Gothic", 9), command=lambda k=fk, v=var: toggle(k, v)).pack(anchor="w", pady=1)
        update_summary()
        tk.Label(win, textvariable=summary, bg=self.CREAM, fg="#8a3a4a", font=("Malgun Gothic", 10, "bold"),
                 wraplength=900, justify="left").pack(anchor="w", padx=18, pady=(10, 2))
        tk.Button(win, text="닫기", command=win.destroy, bg="#f4c8e5", fg=self.DARK, relief="flat",
                  padx=18, pady=4, font=("Malgun Gothic", 10, "bold")).pack(pady=12)
        win.geometry(f"+{self.winfo_rootx() + 60}+{self.winfo_rooty() + 80}")

    def _ask_count(self, title, prompt, initial, lo, hi) -> Optional[int]:
        """한글 버튼(확인/취소)을 쓰는 숫자 입력창."""
        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=self.CREAM)
        win.transient(self)
        win.resizable(False, False)
        result: List[Optional[int]] = [None]
        tk.Label(win, text=prompt, bg=self.CREAM, fg="#5b3a1e", font=("Malgun Gothic", 10)).pack(padx=20, pady=(16, 8))
        var = tk.StringVar(value=str(initial))
        tk.Spinbox(win, from_=lo, to=hi, textvariable=var, width=8, font=("Malgun Gothic", 11)).pack(pady=4)

        def ok():
            try:
                v = int(var.get())
            except ValueError:
                v = -1
            if lo <= v <= hi:
                result[0] = v
                win.destroy()
            else:
                messagebox.showwarning("입력 오류", f"{lo}~{hi} 사이의 숫자를 입력해 주세요.", parent=win)
        row = tk.Frame(win, bg=self.CREAM)
        row.pack(pady=14)
        tk.Button(row, text="확인", command=ok, bg="#f4c8e5", fg=self.DARK, relief="flat", padx=16,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        tk.Button(row, text="취소", command=win.destroy, bg="#e4dcf5", fg=self.DARK, relief="flat", padx=16,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        win.geometry(f"+{self.winfo_rootx() + 200}+{self.winfo_rooty() + 200}")
        win.grab_set()
        self.wait_window(win)
        return result[0]

    # ------------------------------------------------------------------ actions
    # ------------------------------------------------------------------ Seed 파이프라인 (1 → 4 → 2 → 검토 → 추가 학습)
    def build_dataset(self):
        """1단계: 사람이 확인한 Seed 이미지(색상 폴더 + 비대변 폴더)만 학습 데이터로 가져온다."""
        start = self.settings.get("seed_dir") or str(SEED_DIR)
        source = filedialog.askdirectory(
            title="사람이 확인한 Seed 폴더 선택 (갈색·황색·녹색·흑색·적색·회백색·비대변 폴더)",
            initialdir=start if start and Path(start).exists() else str(DOWNLOAD_DIR))
        if not source:
            return
        src_path = Path(source)
        if (src_path / "자동분류_결과.csv").exists() or "자동분류" in src_path.parts:
            messagebox.showwarning("Seed 가져오기", "이 폴더는 자동 분류 결과(후보)입니다.\n사람이 확인하지 않은 결과를 바로 학습에 넣으면 모델의 "
                                                   "오류가 다시 학습되는 '자기강화 오류'가 생깁니다.\n\n'3. 데이터셋 점검'의 '후보 검토'에서 "
                                                   "확인한 이미지만 학습 데이터에 추가됩니다.")
            self._open_hub()
            return
        has_dirs = any(normalize_class_key(d.name) for d in src_path.iterdir() if d.is_dir())
        if not has_dirs and list_image_files(src_path):
            if messagebox.askyesno("색상 폴더 없음", "이 폴더에는 색상/비대변 폴더가 없어 Seed로 가져올 수 없습니다.\n"
                                                    "이미지를 '후보 풀'로 자동 분류할까요? (학습에는 바로 들어가지 않고, 검토 후 추가됩니다)"):
                self._auto_opts = {"auto": True, "clip": True}
                tgt = self.settings.get("download_dir") or str(DOWNLOAD_DIR)
                self._run_job("이미지 자동 분류", lambda prog, cancel: self._job_sort_folder(src_path, tgt, prog, cancel))
            return
        if not messagebox.askyesno(
                "Seed 확인", "이 폴더의 색상 / 비대변 분류는 사람이 직접 확인한 것이 맞나요?\n\n"
                             "· 맞다면 '예' → 학습·검증에 쓰는 기준 데이터(seed)로 가져옵니다.\n"
                             "· 자동 분류 결과이거나 확인하지 않았다면 '아니오'를 누르세요."):
            return
        try:
            self.settings["seed_dir"] = str(source)
            save_settings(self.settings)
            imported, skipped = self.dataset.import_images(source, extract=self.use_extraction, label_source="seed")
            li = getattr(self.dataset, "last_import", {"extracted": 0, "fallback": 0})
            counts = self.dataset.audit_all()
            self._cheer()
            self._say("Seed를 담았어요!", f"새 이미지 {imported}장이에요. 4번으로 초기 모델을 학습해 봐요~", "happy")
            self._set_status(f"Seed 가져오기: {imported}장 추가, {skipped}장 건너뜀")
            messagebox.showinfo("Seed 가져오기",
                                f"추가: {imported}장 (대변 추출 {li['extracted']}장 / 추출 실패 후 가운데 crop {li['fallback']}장)\n"
                                f"건너뜀: {skipped}장 (중복 또는 인식 못한 폴더)\n\n현재: " +
                                ", ".join(f"{color_ko(k)} {v}" for k, v in counts.items()) +
                                "\n\n다음: 4번으로 초기 모델 학습·검증 (category마다 5장 이상, 권장 20장 이상)")
        except Exception as exc:
            messagebox.showerror("Seed 가져오기 오류", str(exc))

    def audit_dataset(self):
        """3단계: 파이프라인 현황판 (seed / 모델 / 후보 풀 / 검토 / 추가 학습)."""
        self._open_hub()

    def _candidate_dir(self) -> Optional[Path]:
        d = self.settings.get("candidate_dir")
        return Path(d) if d and (Path(d) / "자동분류_결과.csv").exists() else None

    def _review_stats(self, cand: Optional[Path]) -> dict:
        out = {"total": 0, "pending": 0, "done": 0, "agree": 0, "disagree": 0}
        if cand is None:
            return out
        try:
            with open(cand / "자동분류_결과.csv", encoding="utf-8-sig") as fh:
                rows = [r for r in csv.DictReader(fh) if r.get("decision") in ("color", "review", "reject")]
        except Exception:
            rows = []
        done = {}
        log = cand / "검토기록.csv"
        if log.exists():
            try:
                with open(log, encoding="utf-8-sig") as fh:
                    for r in csv.DictReader(fh):
                        done[r["file"]] = r
            except Exception:
                pass
        out["total"] = len(rows)
        for r in rows:
            d = done.get(r["file"])
            if d and d.get("status") == "verified":
                out["done"] += 1
                out["agree" if d.get("predicted") == d.get("final") else "disagree"] += 1
            elif not d:
                out["pending"] += 1
        return out

    def _open_hub(self):
        if getattr(self, "hub_win", None) is not None and self.hub_win.winfo_exists():
            self.hub_win.destroy()
        win = tk.Toplevel(self)
        self.hub_win = win
        win.title("Seed 파이프라인 현황")
        win.configure(bg=self.CREAM)
        win.transient(self)
        f10, f9 = ("Malgun Gothic", 10), ("Malgun Gothic", 9)
        counts = self.dataset.audit_all()
        src_rows = {}
        for _f, k, src, _c in verified_samples():
            src_rows.setdefault(k, {}).setdefault(src, 0)
            src_rows[k][src] += 1
        pred = SeedPredictor()
        cand = self._candidate_dir()
        rs = self._review_stats(cand)
        tk.Label(win, text="① Seed → ② 초기 모델 검증 → ③ 다운로드·자동 분류 → ④ 후보 검토 → ⑤ 검토한 것만 추가 학습", bg=self.CREAM,
                 fg="#5b3a1e", font=("Malgun Gothic", 11, "bold")).pack(anchor="w", padx=16, pady=(12, 2))
        tk.Label(win, text="자동 분류된 이미지는 사람이 검토하기 전에는 학습에 들어가지 않습니다 (자기강화 오류 방지).", bg=self.CREAM,
                 fg="#7a5a3a", font=f9).pack(anchor="w", padx=16, pady=(0, 6))
        tv = ttk.Treeview(win, columns=("seed", "reviewed", "other", "total", "state"), show="tree headings", height=8)
        tv.heading("#0", text="category")
        for c, t, w in (("seed", "seed", 70), ("reviewed", "검토 승격", 80), ("other", "기타", 60), ("total", "합계", 60), ("state", "상태", 230)):
            tv.heading(c, text=t)
            tv.column(c, width=w, anchor="center")
        tv.column("#0", width=110)
        warn = []
        for k in ALL_CLASSES:
            r = src_rows.get(k, {})
            tot = counts.get(k, 0)
            other = tot - r.get("seed", 0) - r.get("reviewed", 0)
            state = "충분" if tot >= 20 else ("부족 (권장 20장 이상)" if tot >= 5 else ("매우 부족 (holdout 불가)" if tot > 0 else "없음"))
            if tot < 20:
                warn.append(color_ko(k))
            tv.insert("", "end", text=color_ko(k), values=(r.get("seed", 0), r.get("reviewed", 0), other, tot, state))
        tv.pack(fill="x", padx=16, pady=4)
        status = []
        if pred.ok:
            rep = pred.report
            status.append(f"② 초기 모델: {pred.backend} | holdout {rep.get('n_val', '?')}장 | 정확도 {rep.get('accuracy', 0):.0%} | "
                          f"macro-F1 {rep.get('macro_f1', 0):.2f}" + (f" | 대변 판별 정밀도 {rep['stool_detect']['precision']:.0%} / 재현율 "
                                                                    f"{rep['stool_detect']['recall']:.0%}" if rep.get("stool_detect") else ""))
        else:
            status.append("② 초기 모델: 아직 없음 → 4번(모델 학습·검증)을 먼저 실행하세요")
        status.append(f"③ 후보 풀: {cand if cand else '없음'}" + (f" (총 {rs['total']}장)" if cand else ""))
        status.append(f"④ 검토: 완료 {rs['done']}장 / 대기 {rs['pending']}장" +
                      (f" | 자동 분류와 사람 판단 일치율 {rs['agree'] / max(rs['done'], 1):.0%}" if rs["done"] else ""))
        total_now = sum(counts.values())
        trained_at = int(self.settings.get("last_train_total", 0))
        status.append(f"⑤ 추가 학습 대기: 마지막 학습 이후 사람이 확인한 이미지 {max(0, total_now - trained_at)}장 늘었어요")
        if warn:
            status.append("주의: 데이터가 부족한 category - " + ", ".join(warn))
        legacy_n = self.dataset.source_counts().get("legacy", 0)
        if legacy_n:
            status.append(f"참고: 출처 기록이 없는 기존 이미지 {legacy_n}장은 사람이 넣은 것으로 간주해 학습에 포함합니다.")
        for line in status:
            tk.Label(win, text=line, bg=self.CREAM, fg="#3c2410", font=f9, justify="left", anchor="w", wraplength=780).pack(anchor="w", padx=16, pady=1)
        row = tk.Frame(win, bg=self.CREAM)
        row.pack(pady=12)

        def btn(text, cmd, color="#f4c8e5"):
            tk.Button(row, text=text, command=cmd, relief="flat", bg=color, fg=self.DARK, padx=12, pady=4, font=f9).pack(side="left", padx=4)
        btn("초기 모델 학습·검증 (4번)", lambda: (win.destroy(), self.train_model()))
        btn("검증 보고서 보기", lambda: self._show_validation_report(), "#e4dcf5")
        btn("미리 받은 이미지 분류", lambda: (win.destroy(), self._open_local_sort_dialog()), "#e8f0c8")
        btn("후보 검토 시작", lambda: (win.destroy(), self._open_review_tool()), "#c8e8d0")
        btn("닫기", win.destroy, "#e4dcf5")
        win.geometry(f"+{self.winfo_rootx() + 50}+{self.winfo_rooty() + 40}")

    def train_model(self):
        """2단계: seed(사람이 확인한 이미지)만으로 초기 모델 학습 + holdout 검증."""
        if self.training:
            messagebox.showinfo("학습", "이미 학습이 진행 중입니다.")
            return
        self.training = True
        self._say("열심히 공부하는 중이에요...", "사람이 확인한 이미지로만 배우고 있어요!", "worried")
        self._set_status("초기 모델 학습 시작 (사람이 확인한 이미지만 사용)...")

        def task():
            try:
                result = train_initial_models(progress=lambda msg: self._post(lambda m=msg: self._set_status(m)))

                def done():
                    self.training = False
                    self.model = None
                    self.settings["last_train_total"] = sum(self.dataset.audit_all().values())
                    save_settings(self.settings)
                    self._cheer()
                    self._say("초기 모델 학습이 끝났어요!", f"holdout 정확도 {result['accuracy']:.0%}, F1 {result['macro_f1']:.2f}예요. 오분류를 확인해요~",
                              "happy" if result["macro_f1"] >= 0.8 else "worried")
                    self._set_status(f"학습 완료 | {result['backend']} | holdout {result['n_val']}장 정확도 {result['accuracy']:.0%}")
                    self._show_validation_report(result)
                self._post(done)
            except Exception as exc:
                detail = traceback.format_exc()

                def fail(e=str(exc), d=detail):
                    self.training = False
                    self._say("앗, 학습할 수 없었어요.", "Seed 이미지 수를 확인해 주세요!", "alert")
                    self._set_status("학습 실패")
                    messagebox.showerror("학습 오류", e + "\n\n" + d[-1200:])
                self._post(fail)
        threading.Thread(target=task, daemon=True).start()

    def _show_validation_report(self, report: Optional[dict] = None):
        """학습에 쓰지 않은 holdout 이미지의 검증 결과: 혼동행렬 + 오분류 목록."""
        if report is None:
            try:
                report = json.loads(validation_path().read_text(encoding="utf-8"))
            except Exception:
                messagebox.showinfo("검증 보고서", "아직 학습·검증 결과가 없습니다. 4번으로 초기 모델을 학습해 주세요.")
                return
        win = tk.Toplevel(self)
        win.title("초기 모델 검증 보고서 (학습에 쓰지 않은 holdout)")
        win.configure(bg=self.CREAM)
        win.transient(self)
        f9 = ("Malgun Gothic", 9)
        classes = report["classes"]
        head = (f"모델: {report.get('backend')}  |  학습 {report.get('n_train')}장 / 검증(holdout) {report.get('n_val')}장  |  "
                f"정확도 {report['accuracy']:.0%}  macro-F1 {report['macro_f1']:.2f}")
        if report.get("stool_detect"):
            head += f"\n대변 여부 판별: 정밀도 {report['stool_detect']['precision']:.0%}, 재현율 {report['stool_detect']['recall']:.0%}"
        if report.get("all_backends"):
            head += "\n비교: " + ", ".join(f"{k} F1 {v['macro_f1']:.2f}" for k, v in report["all_backends"].items())
        tk.Label(win, text=head, bg=self.CREAM, fg="#5b3a1e", font=("Malgun Gothic", 10, "bold"), justify="left").pack(anchor="w", padx=14, pady=(12, 4))
        small = [color_ko(c) for c in classes if report["per_class"][c]["support"] < 10]
        if small:
            tk.Label(win, text="⚠ holdout이 작아(" + ", ".join(small) + " 각 10장 미만) 정확도·신뢰도 기준이 불안정할 수 있습니다. Seed를 더 모아 주세요.",
                     bg=self.CREAM, fg="#a05a30", font=f9).pack(anchor="w", padx=14)
        cmf = tk.Frame(win, bg=self.CREAM)
        cmf.pack(padx=14, pady=6, anchor="w")
        tk.Label(cmf, text="정답 \\ 예측", bg=self.CREAM, font=f9).grid(row=0, column=0)
        for j, c in enumerate(classes):
            tk.Label(cmf, text=color_ko(c), bg=self.CREAM, font=f9, width=6).grid(row=0, column=j + 1)
        tk.Label(cmf, text="재현율", bg=self.CREAM, font=f9, width=7).grid(row=0, column=len(classes) + 1)
        tk.Label(cmf, text="기준(신뢰도)", bg=self.CREAM, font=f9, width=11).grid(row=0, column=len(classes) + 2)
        for i, c in enumerate(classes):
            tk.Label(cmf, text=color_ko(c), bg=self.CREAM, font=f9).grid(row=i + 1, column=0)
            for j in range(len(classes)):
                v = report["confusion"][i][j]
                tk.Label(cmf, text=str(v), width=6, font=f9, relief="groove",
                         bg="#c8e8d0" if (i == j and v) else ("#f8c8c8" if v else "#ffffff")).grid(row=i + 1, column=j + 1)
            tk.Label(cmf, text=f"{report['per_class'][c]['recall']:.0%}", bg=self.CREAM, font=f9).grid(row=i + 1, column=len(classes) + 1)
            tk.Label(cmf, text=f"{report['thresholds'].get(c, 0):.2f}", bg=self.CREAM, font=f9).grid(row=i + 1, column=len(classes) + 2)
        tk.Label(win, text=f"오분류 {len(report['misclassified'])}장 (더블클릭하면 이미지를 열어요)", bg=self.CREAM, fg="#5b3a1e",
                 font=("Malgun Gothic", 10, "bold")).pack(anchor="w", padx=14, pady=(8, 2))
        tv = ttk.Treeview(win, columns=("true", "pred", "conf"), show="tree headings", height=6)
        tv.heading("#0", text="파일")
        tv.column("#0", width=300)
        for c, t in (("true", "정답"), ("pred", "예측"), ("conf", "신뢰도")):
            tv.heading(c, text=t)
            tv.column(c, width=90, anchor="center")
        for mrow in report["misclassified"]:
            tv.insert("", "end", text=Path(mrow["file"]).name, values=(color_ko(mrow["true"]), color_ko(mrow["pred"]), f"{mrow['conf']:.2f}"),
                      tags=(mrow["file"],))
        tv.pack(fill="x", padx=14)

        def open_img(_e=None):
            sel = tv.selection()
            if not sel:
                return
            path = tv.item(sel[0], "tags")[0]
            w2 = tk.Toplevel(win)
            w2.title(Path(path).name)
            im = safe_rgb_image(Path(path))
            im.thumbnail((520, 520))
            ph = ImageTk.PhotoImage(im)
            lb = tk.Label(w2, image=ph)
            lb.image = ph
            lb.pack()
        tv.bind("<Double-1>", open_img)
        try:
            with open(MODEL_DIR / "오분류_목록.csv", "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "true", "pred", "confidence"])
                for mrow in report["misclassified"]:
                    w.writerow([mrow["file"], color_ko(mrow["true"]), color_ko(mrow["pred"]), mrow["conf"]])
        except Exception:
            pass
        tk.Label(win, text="이 결과가 만족스러우면 2번(이미지 다운로드)으로 진행하세요. 오분류가 많으면 Seed를 더 확인·추가한 뒤 다시 학습하세요.",
                 bg=self.CREAM, fg="#7a5a3a", font=f9).pack(anchor="w", padx=14, pady=(6, 2))
        tk.Button(win, text="닫기", command=win.destroy, relief="flat", bg="#f4c8e5", fg=self.DARK, padx=18, pady=3, font=f9).pack(pady=10)
        win.geometry(f"+{self.winfo_rootx() + 40}+{self.winfo_rooty() + 30}")

    # ---- 4단계: 후보 검토 (사람이 확인한 것만 학습 데이터로 승격)
    def _open_review_tool(self):
        cand = self._candidate_dir()
        if cand is None:
            d = filedialog.askdirectory(title="자동 분류 결과 폴더(자동분류_결과.csv가 있는 폴더)를 선택하세요")
            if not d or not (Path(d) / "자동분류_결과.csv").exists():
                messagebox.showinfo("후보 검토", "검토할 자동 분류 결과를 찾지 못했습니다. 2번으로 이미지를 받아 자동 분류해 주세요.")
                return
            cand = Path(d)
            self.settings["candidate_dir"] = str(cand)
            save_settings(self.settings)
        try:
            with open(cand / "자동분류_결과.csv", encoding="utf-8-sig") as fh:
                rows = [r for r in csv.DictReader(fh) if r.get("decision") in ("color", "review", "reject")]
        except Exception as exc:
            messagebox.showerror("후보 검토", str(exc))
            return
        log = cand / "검토기록.csv"
        done = set()
        if log.exists():
            with open(log, encoding="utf-8-sig") as fh:
                done = {r["file"] for r in csv.DictReader(fh)}
        order = {"review": 0, "reject": 1, "color": 2}
        queue = [r for r in rows if r["file"] not in done]
        queue.sort(key=lambda r: (order.get(r["decision"], 3), float(r.get("color_score") or r.get("color_confidence") or 0)))
        if not queue:
            messagebox.showinfo("후보 검토", "검토할 후보가 없습니다.")
            return
        ko2key = {color_ko(k): k for k in ALL_CLASSES}
        win = tk.Toplevel(self)
        win.title("후보 검토 - 사람이 확인한 이미지만 학습에 추가됩니다")
        win.configure(bg=self.CREAM)
        win.transient(self)
        f10, f9 = ("Malgun Gothic", 10), ("Malgun Gothic", 9)
        state = {"i": 0, "history": [], "verified": 0, "agree": 0, "skipped": 0}
        img_lbl = tk.Label(win, bg="#ffffff", relief="groove")
        img_lbl.grid(row=0, column=0, rowspan=3, padx=12, pady=12)
        info_var = tk.StringVar()
        tk.Label(win, textvariable=info_var, bg=self.CREAM, fg="#3c2410", font=f10, justify="left", anchor="nw", wraplength=380,
                 width=44, height=9).grid(row=0, column=1, sticky="nw", padx=6, pady=(12, 4))
        prog_var = tk.StringVar()
        tk.Label(win, textvariable=prog_var, bg=self.CREAM, fg="#8a3a4a", font=("Malgun Gothic", 10, "bold")).grid(row=1, column=1, sticky="nw", padx=6)
        bf = tk.Frame(win, bg=self.CREAM)
        bf.grid(row=2, column=1, sticky="nw", padx=6, pady=6)

        def current():
            return queue[state["i"]] if state["i"] < len(queue) else None

        def write_log(row, final, status):
            _append_csv(log, ["file", "decision", "predicted", "final", "status", "time"],
                        [row["file"], row["decision"], row.get("_pred", ""), final, status, time.strftime("%Y-%m-%d %H:%M:%S")])

        def predicted_key(row):
            return NONSTOOL_KEY if row["decision"] == "reject" else ko2key.get(row.get("color"), NONSTOOL_KEY)

        def show():
            row = current()
            if row is None:
                prog_var.set(f"검토 끝! 승격 {state['verified']}장 · 건너뜀 {state['skipped']}장")
                info_var.set("모든 후보를 확인했어요. 4번으로 다시 학습하면 검토한 이미지가 반영됩니다.")
                img_lbl.configure(image="")
                return
            path = cand / row["file"]
            try:
                im = safe_rgb_image(path)
                im.thumbnail((560, 440))
                ph = ImageTk.PhotoImage(im)
                img_lbl.configure(image=ph)
                img_lbl.image = ph
            except Exception:
                img_lbl.configure(image="")
            pk = predicted_key(row)
            row["_pred"] = pk
            cs = float(row.get("color_score") or row.get("color_confidence") or 0)
            ss = float(row.get("stool_score") or row.get("stool_probability") or 0)
            hint = row.get("source_hint") or ""
            info_var.set(f"자동 분류: {color_ko(pk)}   (판정: {row['decision']})\n색상 점수 {cs:.0%} · 대변 점수 {ss:.0%}  "
                         f"[{row.get('score_basis') or '보정 안 됨'}]\n"
                         + (f"출처 힌트: {hint} (참고용 - 자동 분류에 사용되지 않음)\n" if hint else "")
                         + f"\n근거: {row.get('reasons') or '-'}\n\n"
                         "아래에서 정답 category를 눌러 주세요. (키보드 1~7, Space = 자동 분류가 맞음, S = 건너뛰기)")
            prog_var.set(f"{state['i'] + 1} / {len(queue)}   ·   승격 {state['verified']}장   ·   자동 분류와 일치 "
                         f"{state['agree']}/{max(state['verified'], 1)}")

        def label(key):
            row = current()
            if row is None:
                return
            ok = self.dataset.add_verified(cand / row["file"], key, "reviewed", self.use_extraction)
            write_log(row, key, "verified")
            state["history"].append((row, key))
            state["verified"] += 1
            state["agree"] += int(key == row["_pred"])
            state["i"] += 1
            show()

        def accept(_e=None):
            row = current()
            if row is not None:
                label(predicted_key(row))

        def skip(_e=None):
            row = current()
            if row is not None:
                write_log(row, "", "skipped")
                state["history"].append((row, None))
                state["skipped"] += 1
                state["i"] += 1
                show()

        def undo(_e=None):
            if not state["history"]:
                return
            row, key = state["history"].pop()
            if key is not None:
                digest = hashlib.sha1((cand / row["file"]).read_bytes()).hexdigest()[:16]
                for f in color_dir(DATA_DIR, key).glob(f"{digest}_*.jpg"):
                    f.unlink()
                state["verified"] -= 1
                state["agree"] -= int(key == row["_pred"])
            else:
                state["skipped"] -= 1
            write_log(row, "", "undone")
            state["i"] -= 1
            show()

        keys = list(ALL_CLASSES)
        for n, k in enumerate(keys, start=1):
            tk.Button(bf, text=f"{n}  {color_ko(k)}", command=lambda kk=k: label(kk), relief="flat", font=f9, width=8,
                      bg=("#e0e0e0" if k == NONSTOOL_KEY else "#%02x%02x%02x" % COLOR_INFO[k]["rgb"]),
                      fg=("#000000" if k in ("yellow", "pale") else "#ffffff" if k != NONSTOOL_KEY else "#333333")
                      ).grid(row=n // 5, column=(n - 1) % 4, padx=3, pady=3)
            win.bind(str(n), lambda _e, kk=k: label(kk))
        tk.Button(bf, text="자동 분류가 맞음 (Space)", command=accept, relief="flat", bg="#c8e8d0", font=f9).grid(row=2, column=0, columnspan=2, pady=4)
        tk.Button(bf, text="건너뛰기 (S)", command=skip, relief="flat", bg="#e4dcf5", font=f9).grid(row=2, column=2, pady=4)
        tk.Button(bf, text="되돌리기 (Backspace)", command=undo, relief="flat", bg="#f8e0c8", font=f9).grid(row=2, column=3, pady=4)
        win.bind("<space>", accept)
        win.bind("s", skip)
        win.bind("<BackSpace>", undo)
        win.focus_set()
        win.geometry(f"+{self.winfo_rootx() + 30}+{self.winfo_rooty() + 30}")
        show()

    # ------------------------------------------------------------------ 이미지 수집
    def download_images(self):
        if self.downloading:
            if messagebox.askyesno("다운로드", "진행 중인 다운로드를 중지할까요?"):
                self._cancel.set()
                self._set_status("다운로드 중지 요청...")
            return
        if not SeedPredictor.available():
            if not messagebox.askyesno("초기 모델 없음",
                                       "아직 Seed로 학습·검증한 초기 모델이 없습니다.\n\n권장 순서: 1번(사람이 확인한 Seed 가져오기) → 4번(초기 모델 학습·검증) → 2번(다운로드).\n"
                                       "모델 없이 진행하면 규칙 기반으로만 분류돼 정확도가 낮습니다.\n\n그래도 계속할까요?"):
                self._open_hub()
                return
        else:
            pr = SeedPredictor()
            f1 = float(pr.report.get("macro_f1", 0.0))
            if f1 < 0.8 and not messagebox.askyesno("초기 모델 정확도 낮음",
                                                    f"초기 모델의 holdout macro-F1이 {f1:.2f}로 낮습니다. 이 상태에서 받은 이미지는 오분류가 많아 "
                                                    "검토 부담이 큽니다.\nSeed를 더 모은 뒤 재학습하는 것을 권장합니다. 계속할까요?"):
                self._open_hub()
                return
        self._open_source_dialog()

    def _run_job(self, label: str, func):
        """func(progress, cancel) -> dict(lines=[...], folder=Path|None, total=int) 를 스레드에서 실행."""
        self.downloading = True
        self._cancel = threading.Event()
        self._say(f"{label} 중이에요~", "끝나면 꼭 직접 확인해 주세요!", "worried")
        self._set_status(f"{label} 시작...")

        def task():
            try:
                res = func(lambda m: self._post(lambda mm=m: self._set_status(mm)), self._cancel)

                def done():
                    self.downloading = False
                    self._cheer()
                    self._say(f"{label} 끝났어요!", f"{res.get('total', 0)}개를 처리했어요. 결과를 확인해 주세요~", "happy")
                    self._set_status(f"{label} 완료 | {res.get('total', 0)}개 | {res.get('folder', '')}")
                    messagebox.showinfo(f"{label} 완료", "\n".join(res.get("lines", [])))
                    if res.get("after"):
                        res["after"]()
                self._post(done)
            except DownloadCancelled:
                def stopped():
                    self.downloading = False
                    self._say("다운로드를 멈췄어요.", "받은 파일은 그대로 남아 있어요~", "worried")
                    self._set_status("다운로드 중지됨")
                self._post(stopped)
            except Exception as exc:
                def fail(e=str(exc)):
                    self.downloading = False
                    self._say("앗, 다운로드가 잘 안 됐어요.", "오류 내용을 확인하고 다시 해봐요!", "worried")
                    self._set_status("다운로드 실패")
                    messagebox.showerror(f"{label} 오류", e)
                self._post(fail)
        threading.Thread(target=task, daemon=True).start()

    def _open_source_dialog(self):
        win = tk.Toplevel(self)
        win.title("이미지 수집 방법 선택")
        win.configure(bg=self.CREAM)
        win.transient(self)
        f10 = ("Malgun Gothic", 10)
        f9 = ("Malgun Gothic", 9)

        def lab(parent, text, **kw):
            return tk.Label(parent, text=text, bg=self.CREAM, fg=kw.pop("fg", "#5b3a1e"), font=kw.pop("font", f10),
                            justify="left", anchor="w", **kw)

        nb = ttk.Notebook(win)
        nb.pack(fill="both", expand=True, padx=12, pady=(12, 4))
        tabs = {k: tk.Frame(nb, bg=self.CREAM, padx=12, pady=10) for k in ("pmc", "ddg", "ds", "bing")}
        nb.add(tabs["pmc"], text=" PubMed / PMC 논문 그림 ")
        nb.add(tabs["ddg"], text=" DuckDuckGo ")
        nb.add(tabs["ds"], text=" 공개 데이터셋 ")
        nb.add(tabs["bing"], text=" Bing (차단될 수 있음) ")

        # ---- 공통: 자동 분류 옵션
        auto_var = tk.BooleanVar(value=True)
        clip_var = tk.BooleanVar(value=True)
        ab = tk.Frame(win, bg=self.CREAM)
        ab.pack(fill="x", padx=14, pady=(2, 0))
        tk.Checkbutton(ab, text="받은 뒤 seed 모델로 대변 후보만 골라 색상 폴더 + '검토필요'로 배치 (후보 풀 - 검토 후에만 학습에 사용)", variable=auto_var,
                       bg=self.CREAM, activebackground=self.CREAM, selectcolor="#ffffff", font=f9).pack(anchor="w")
        tk.Checkbutton(ab, text="CLIP(AI)도 사용 - transformers가 설치돼 있을 때만 (처음 한 번 모델 약 600MB 다운로드)", variable=clip_var,
                       bg=self.CREAM, activebackground=self.CREAM, selectcolor="#ffffff", font=f9).pack(anchor="w")

        def sort_existing():
            win.destroy()
            self._open_local_sort_dialog()
        tk.Button(ab, text="이미 받아 둔 폴더 자동 분류...", command=sort_existing, relief="flat", bg="#c8e8d0", fg=self.DARK,
                  font=f9).pack(anchor="w", pady=(2, 4))

        # ---- 공통: 저장 폴더
        folder_var = tk.StringVar(value=self.settings.get("download_dir") or str(DOWNLOAD_DIR))
        bar = tk.Frame(win, bg=self.CREAM)
        bar.pack(fill="x", padx=14, pady=(2, 4))
        lab(bar, "저장 폴더:").pack(side="left")
        tk.Entry(bar, textvariable=folder_var, width=58, font=f9).pack(side="left", padx=6)

        def pick():
            d = filedialog.askdirectory(title="저장할 폴더를 선택하세요", initialdir=folder_var.get() or str(DOWNLOAD_DIR), mustexist=False)
            if d:
                folder_var.set(d)
        tk.Button(bar, text="폴더 선택", command=pick, relief="flat", bg="#e4dcf5", fg=self.DARK, font=f9).pack(side="left")

        # ---- 탭 1: PubMed/PMC
        t = tabs["pmc"]
        lab(t, "논문 속 그림(Figure)과 캡션을 모읍니다. 라벨(흑색변/혈변 등)이 비교적 정확하지만 대변 사진이 아닌 도표·만화·\n"
               "동물·현미경 사진이 섞여 있어 캡션/이미지 필터를 거치고, 저장 후에도 직접 검토가 필요합니다.\n"
               "※ 2026-08 이후 PMC 논문 파일은 AWS 공개 버킷(pmc-oa-opendata)에서 받습니다 (FTP/OA 웹서비스 종료).",
            fg="#7a5a3a", font=f9).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        email_var = tk.StringVar(value=self.settings.get("ncbi_email", ""))
        key_var = tk.StringVar()
        n_var = tk.IntVar(value=15)
        delay_var = tk.DoubleVar(value=1.5)
        comm_var = tk.BooleanVar(value=False)
        lab(t, "이메일 (선택 - 비워도 됩니다):").grid(row=1, column=0, sticky="w")
        tk.Entry(t, textvariable=email_var, width=34, font=f9).grid(row=1, column=1, sticky="w", padx=6, pady=2)
        lab(t, "NCBI API 키 (선택 - 필요 없음):").grid(row=2, column=0, sticky="w")
        tk.Entry(t, textvariable=key_var, width=34, font=f9, show="*").grid(row=2, column=1, sticky="w", padx=6, pady=2)
        lab(t, "색상별 목표 그림 수:").grid(row=3, column=0, sticky="w")
        tk.Spinbox(t, from_=1, to=200, textvariable=n_var, width=6, font=f9).grid(row=3, column=1, sticky="w", padx=6, pady=2)
        lab(t, "요청 간격(초, 0.5 이상 권장 1.5):").grid(row=4, column=0, sticky="w")
        tk.Spinbox(t, from_=0.5, to=10, increment=0.5, textvariable=delay_var, width=6, font=f9).grid(row=4, column=1, sticky="w", padx=6, pady=2)
        tk.Checkbutton(t, text="상업적 재사용이 가능한 라이선스(CC0/CC BY/BY-SA/BY-ND)만 (끄면 더 많이 받지만 라이선스를 index.csv에서 확인)",
                       variable=comm_var, bg=self.CREAM, activebackground=self.CREAM, selectcolor="#ffffff",
                       font=f9).grid(row=5, column=0, columnspan=3, sticky="w", pady=2)
        lab(t, "로그인·API 키 없이 동작합니다. 429(요청 과다)를 받으면 Retry-After만큼 기다리고 간격을 자동으로 늘려 재시도합니다.\n"
               "논문 그림은 목표 장수를 채울 때까지 검색 결과를 넘겨 가며(색상당 최대 80편) 확인합니다.\n"
               "결과: <저장폴더>/PMC_논문그림/미분류/ + index.csv (PMCID·라이선스·캡션) → 자동 분류를 켜면 <저장폴더>/자동분류/ 로 나뉩니다.",
            fg="#7a5a3a", font=f9).grid(row=6, column=0, columnspan=4, sticky="w", pady=(8, 0))

        # ---- 탭 2: DuckDuckGo
        t = tabs["ddg"]
        ddg_n = tk.IntVar(value=30)
        lab(t, "DuckDuckGo 이미지 검색으로 색상 폴더(갈색/황색/...)에 후보 이미지를 받습니다.\n"
               "Google/Bing보다 덜 막히지만 요청이 많으면 제한(rate limit)이 걸릴 수 있어 자동으로 쉬었다가 재시도합니다.\n"
               "필요: pip install -U ddgs        ※ 웹 이미지는 저작권이 있고 라벨이 틀린 경우가 많습니다.",
            fg="#7a5a3a", font=f9).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        lab(t, "색상별 장수:").grid(row=1, column=0, sticky="w")
        tk.Spinbox(t, from_=1, to=200, textvariable=ddg_n, width=6, font=f9).grid(row=1, column=1, sticky="w", padx=6)

        # ---- 탭 4: Bing
        t = tabs["bing"]
        bing_n = tk.IntVar(value=30)
        lab(t, "기존 Bing 크롤러(icrawler). Bing이 막으면 0장이 받아질 수 있습니다.  필요: pip install -U icrawler",
            fg="#7a5a3a", font=f9).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        lab(t, "색상별 장수:").grid(row=1, column=0, sticky="w")
        tk.Spinbox(t, from_=1, to=200, textvariable=bing_n, width=6, font=f9).grid(row=1, column=1, sticky="w", padx=6)

        # ---- 탭 3: 공개 데이터셋
        t = tabs["ds"]
        lab(t, "Zenodo / Kaggle에서 데이터셋을 검색해 받거나, URL·로컬 ZIP/폴더를 가져옵니다.  받은 뒤에는 폴더별로 색상 category를\n"
               "지정하는 창이 열립니다. 대부분의 공개 변 데이터셋은 Bristol 형태(경직도) 라벨이라 색상 category와 다르므로 '건너뛰기'가 기본입니다.",
            fg="#7a5a3a", font=f9).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 6))
        q_var = tk.StringVar(value="stool image")
        tk.Entry(t, textvariable=q_var, width=30, font=f9).grid(row=1, column=0, sticky="w")
        res_list = tk.Listbox(t, width=92, height=7, font=f9, exportselection=False)
        res_list.grid(row=2, column=0, columnspan=4, sticky="we", pady=6)
        results: List[dict] = []

        def show_results(items, err=None):
            if not win.winfo_exists():
                return
            results.clear()
            res_list.delete(0, "end")
            if err:
                res_list.insert("end", err)
                return
            for r in items:
                results.append(r)
                sz = f"{r['size'] / 1e6:.0f}MB" if r["size"] else "크기 미상"
                res_list.insert("end", f"[{r['source']}] {r['title'][:60]}  | {r['license'] or '라이선스 미상'} | {sz} | {r['id']}")
            if not items:
                res_list.insert("end", "검색 결과가 없습니다.")

        def search(kind):
            res_list.delete(0, "end")
            res_list.insert("end", "검색 중...")

            def task():
                try:
                    items = zenodo_search(q_var.get()) if kind == "zenodo" else kaggle_search(q_var.get())
                    self._post(lambda: show_results(items))
                except Exception as exc:
                    self._post(lambda e=str(exc): show_results([], e))
            threading.Thread(target=task, daemon=True).start()
        tk.Button(t, text="Zenodo 검색", command=lambda: search("zenodo"), relief="flat", bg="#f4c8e5", fg=self.DARK, font=f9).grid(row=1, column=1, padx=4)
        tk.Button(t, text="Kaggle 검색", command=lambda: search("kaggle"), relief="flat", bg="#f4c8e5", fg=self.DARK, font=f9).grid(row=1, column=2, padx=4)

        def get_selected():
            sel = res_list.curselection()
            if not sel or sel[0] >= len(results):
                messagebox.showinfo("선택", "목록에서 데이터셋을 먼저 선택해 주세요.", parent=win)
                return
            rec = results[sel[0]]
            if rec["size"] > 500_000_000 and not messagebox.askyesno("큰 파일", f"약 {rec['size'] / 1e6:.0f}MB 입니다. 계속할까요?", parent=win):
                return
            tgt = folder_var.get()
            self._remember_download_dir(tgt)
            win.destroy()
            self._run_job("공개 데이터셋 다운로드",
                          lambda prog, cancel: self._job_dataset(rec, tgt, prog, cancel))
        tk.Button(t, text="선택한 데이터셋 받기", command=get_selected, relief="flat", bg="#c8e8d0", fg=self.DARK, font=f9).grid(row=3, column=0, sticky="w")
        url_var = tk.StringVar()
        tk.Entry(t, textvariable=url_var, width=52, font=f9).grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 0))

        def get_url():
            u = url_var.get().strip()
            if not u.lower().startswith(("http://", "https://")):
                messagebox.showinfo("URL", "http(s):// 로 시작하는 파일 주소를 입력해 주세요.", parent=win)
                return
            tgt = folder_var.get()
            self._remember_download_dir(tgt)
            win.destroy()
            self._run_job("URL 다운로드", lambda prog, cancel: self._job_url(u, tgt, prog, cancel))
        tk.Button(t, text="URL로 받기", command=get_url, relief="flat", bg="#c8e8d0", fg=self.DARK, font=f9).grid(row=4, column=2, sticky="w", padx=4, pady=(10, 0))

        def get_local():
            path = filedialog.askopenfilename(title="ZIP 파일 선택 (폴더를 가져오려면 취소 후 '로컬 폴더')", filetypes=[("ZIP", "*.zip")], parent=win)
            if not path:
                return
            tgt = folder_var.get()
            win.destroy()
            try:
                folder = _safe_extract_zip(Path(path), Path(tgt) / f"ZIP_{Path(path).stem}")
            except Exception as exc:
                messagebox.showerror("ZIP 오류", str(exc))
                return
            self._open_label_mapping(folder, tgt)

        def get_local_dir():
            d = filedialog.askdirectory(title="이미지 폴더 선택", parent=win)
            if d:
                tgt = folder_var.get()
                win.destroy()
                self._open_label_mapping(Path(d), tgt)
        tk.Button(t, text="로컬 ZIP 가져오기", command=get_local, relief="flat", bg="#e4dcf5", fg=self.DARK, font=f9).grid(row=5, column=0, sticky="w", pady=(10, 0))
        tk.Button(t, text="로컬 폴더 가져오기", command=get_local_dir, relief="flat", bg="#e4dcf5", fg=self.DARK, font=f9).grid(row=5, column=1, sticky="w", pady=(10, 0))

        # ---- 시작 / 닫기
        def start():
            which = ("pmc", "ddg", "ds", "bing")[nb.index(nb.select())]
            tgt = folder_var.get().strip()
            if not tgt:
                messagebox.showwarning("저장 폴더", "저장할 폴더를 지정해 주세요.", parent=win)
                return
            if which == "ds":
                messagebox.showinfo("공개 데이터셋", "이 탭에서는 '검색 → 선택한 데이터셋 받기' 또는 URL/로컬 가져오기 버튼을 사용해 주세요.", parent=win)
                return
            self._auto_opts = {"auto": bool(auto_var.get()), "clip": bool(clip_var.get())}
            if which == "pmc":
                email = email_var.get().strip()
                self.settings["ncbi_email"] = email
                params = dict(email=email, api_key=key_var.get().strip(), delay=float(delay_var.get()),
                              commercial=bool(comm_var.get()), per_color=int(n_var.get()))
                ok = messagebox.askyesno("PubMed/PMC 그림 수집",
                                         f"색상별로 대변 그림 {params['per_color']}장을 목표로 검색합니다 (로그인/API 키 불필요).\n요청 간격 {params['delay']}초, "
                                         f"{'상업 재사용 가능 라이선스만' if params['commercial'] else '모든 Open Access'}.\n"
                                         f"저장: {Path(tgt) / 'PMC_논문그림'}\n\n계속할까요?", parent=win)
                if not ok:
                    return
                self._remember_download_dir(tgt)
                win.destroy()
                self._run_job("PubMed/PMC 그림 수집", lambda prog, cancel: self._job_pmc(params, tgt, prog, cancel))
            else:
                n = int(ddg_n.get() if which == "ddg" else bing_n.get())
                name = "DuckDuckGo 이미지 다운로드" if which == "ddg" else "Bing 이미지 다운로드"
                if not messagebox.askyesno(name, f"색상별로 최대 {n}장씩 아래 폴더에 저장합니다:\n{tgt}\n\n"
                                                 "검토되지 않은 웹 이미지라서 도표·그림이 섞이거나 색상이 틀릴 수 있습니다. 직접 확인한 뒤 "
                                                 "'1. 데이터셋 만들기'로 가져오세요.\n\n계속할까요?", parent=win):
                    return
                self._remember_download_dir(tgt)
                win.destroy()
                fn = self._job_ddg if which == "ddg" else self._job_bing
                self._run_job(name, lambda prog, cancel: fn(n, tgt, prog, cancel))
        btns = tk.Frame(win, bg=self.CREAM)
        btns.pack(pady=(4, 12))
        tk.Button(btns, text="시작", command=start, relief="flat", bg="#f4c8e5", fg=self.DARK, padx=22, pady=4,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        tk.Button(btns, text="닫기", command=win.destroy, relief="flat", bg="#e4dcf5", fg=self.DARK, padx=22, pady=4,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        win.geometry(f"+{self.winfo_rootx() + 60}+{self.winfo_rooty() + 60}")

    # ------------------------------------------------------------------ 미리 받은 Feces 이미지 분류 (크롤링 없이)
    def _open_local_sort_dialog(self):
        """이미 내려받아 둔 이미지(폴더/ZIP/파일)를 seed 모델로 대변 후보 선별 + 색상 분류 -> 후보 풀. 학습에는 검토 후에만 사용."""
        if self.downloading:
            messagebox.showinfo("분류", "다른 작업이 진행 중입니다. 끝난 뒤에 다시 시도해 주세요.")
            return
        if getattr(self, "local_win", None) is not None and self.local_win.winfo_exists():
            self.local_win.lift()
            return
        win = tk.Toplevel(self)
        self.local_win = win
        win.title("미리 받은 Feces 이미지 분류")
        win.configure(bg=self.CREAM)
        win.transient(self)
        f10, f9 = ("Malgun Gothic", 10), ("Malgun Gothic", 9)
        win._sources: List[Path] = []
        tk.Label(win, text="이미 내려받아 둔 이미지를 자동으로 대변 판별 + 색상 분류합니다.", bg=self.CREAM, fg="#5b3a1e",
                 font=("Malgun Gothic", 11, "bold")).pack(anchor="w", padx=14, pady=(12, 2))
        pr = SeedPredictor()
        model_line = (f"seed 모델 사용: {pr.backend} (holdout F1 {pr.report.get('macro_f1', 0):.2f})" if pr.ok else
                      "seed 모델이 아직 없어요 → 규칙 기반으로 분류합니다 (1번 Seed 가져오기 → 4번 학습 후 정확도가 올라가요)")
        tk.Label(win, text=model_line, bg=self.CREAM, fg="#8a3a4a", font=f9).pack(anchor="w", padx=14)
        tk.Label(win, text="· 결과는 '후보 풀'(자동분류 폴더)에 복사되며 원본은 그대로 둡니다.\n"
                           "· 학습 데이터에는 들어가지 않고, 검토(도구 → 후보 검토)에서 확인한 것만 추가됩니다.\n"
                           "· 사람이 이미 확인한 색상 폴더라면 이 기능 대신 1번(Seed 가져오기)을 쓰세요.",
                 bg=self.CREAM, fg="#7a5a3a", font=f9, justify="left").pack(anchor="w", padx=14, pady=(4, 6))
        lb = tk.Listbox(win, width=90, height=7, font=f9, exportselection=False)
        lb.pack(padx=14, pady=2)

        def add(path: Path):
            if path not in win._sources:
                win._sources.append(path)
                lb.insert("end", str(path))

        def add_folder():
            d = filedialog.askdirectory(title="이미지가 들어 있는 폴더 선택 (하위 폴더 포함 가능)", parent=win)
            if d:
                add(Path(d))

        def add_zip():
            for f in filedialog.askopenfilenames(title="ZIP 파일 선택", filetypes=[("ZIP", "*.zip")], parent=win):
                add(Path(f))

        def add_files():
            for f in filedialog.askopenfilenames(title="이미지 파일 선택",
                                                 filetypes=[("이미지 파일", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")], parent=win):
                add(Path(f))

        def remove():
            for i in reversed(lb.curselection()):
                lb.delete(i)
                del win._sources[i]
        row = tk.Frame(win, bg=self.CREAM)
        row.pack(pady=4)
        for text, cmd in (("폴더 추가", add_folder), ("ZIP 추가", add_zip), ("파일 추가", add_files), ("선택 삭제", remove)):
            tk.Button(row, text=text, command=cmd, relief="flat", bg="#e4dcf5", fg=self.DARK, font=f9, padx=10).pack(side="left", padx=3)
        recurse = tk.BooleanVar(value=True)
        hint_v = tk.BooleanVar(value=True)
        clip_v = tk.BooleanVar(value=True)
        for var, text in ((recurse, "하위 폴더까지 포함"),
                          (hint_v, "폴더 이름(갈색 등)을 '출처 힌트'로 기록 - 분류 판정에는 사용하지 않음"),
                          (clip_v, "CLIP(AI)도 사용 - transformers가 설치돼 있고 seed 모델이 없을 때만")):
            tk.Checkbutton(win, text=text, variable=var, bg=self.CREAM, activebackground=self.CREAM, selectcolor="#ffffff",
                           font=f9).pack(anchor="w", padx=14)
        out_var = tk.StringVar(value=self.settings.get("download_dir") or str(DOWNLOAD_DIR))
        orow = tk.Frame(win, bg=self.CREAM)
        orow.pack(fill="x", padx=14, pady=(6, 2))
        tk.Label(orow, text="결과 저장 위치(안에 '자동분류' 폴더가 만들어져요):", bg=self.CREAM, font=f9).pack(side="left")
        tk.Entry(orow, textvariable=out_var, width=44, font=f9).pack(side="left", padx=6)

        def pick_out():
            d = filedialog.askdirectory(title="결과를 저장할 폴더", initialdir=out_var.get(), parent=win)
            if d:
                out_var.set(d)
        tk.Button(orow, text="변경", command=pick_out, relief="flat", bg="#e4dcf5", fg=self.DARK, font=f9).pack(side="left")

        def start():
            if not win._sources:
                messagebox.showinfo("분류", "분류할 폴더, ZIP 또는 파일을 먼저 추가해 주세요.", parent=win)
                return
            tgt = out_var.get().strip() or str(DOWNLOAD_DIR)
            opts = {"recurse": bool(recurse.get()), "hint": bool(hint_v.get())}
            self._auto_opts = {"auto": True, "clip": bool(clip_v.get())}
            sources = list(win._sources)
            self._remember_download_dir(tgt)
            win.destroy()
            self._run_job("미리 받은 이미지 분류", lambda prog, cancel: self._job_sort_sources(sources, opts, tgt, prog, cancel))
        win._start = start
        brow = tk.Frame(win, bg=self.CREAM)
        brow.pack(pady=(8, 12))
        tk.Button(brow, text="분류 시작", command=start, relief="flat", bg="#f4c8e5", fg=self.DARK, padx=22, pady=4,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        tk.Button(brow, text="닫기", command=win.destroy, relief="flat", bg="#e4dcf5", fg=self.DARK, padx=22, pady=4,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        win.geometry(f"+{self.winfo_rootx() + 60}+{self.winfo_rooty() + 60}")

    def _job_sort_sources(self, sources: List[Path], opts: dict, target, progress, cancel) -> dict:
        out = Path(target) / "자동분류"
        files: List[Path] = []
        hints: Dict[str, str] = {}
        seen = set()

        def add_tree(root: Path):
            it = (list_image_files(root) if opts.get("recurse", True)
                  else [q for q in root.iterdir() if q.is_file() and q.suffix.lower() in IMG_EXTS])
            for f in it:
                if out in f.parents or f.resolve() in seen:
                    continue
                seen.add(f.resolve())
                files.append(f)
                if opts.get("hint", True):                         # 가장 가까운 '색상 이름' 상위 폴더 = 출처 힌트 (기록용)
                    cur = f.parent
                    while True:
                        k = normalize_color_key(cur.name)
                        if k:
                            hints[str(f)] = k
                            break
                        if cur == root or cur == cur.parent:
                            break
                        cur = cur.parent
        for src in sources:
            if src.is_dir():
                add_tree(src)
            elif src.suffix.lower() == ".zip":
                if progress:
                    progress(f"ZIP 풀어서 확인 중: {src.name}")
                add_tree(_safe_extract_zip(src, Path(target) / "_압축해제" / src.stem))
            elif src.suffix.lower() in IMG_EXTS and src.resolve() not in seen:
                seen.add(src.resolve())
                files.append(src)
        if not files:
            raise DownloadError("분류할 이미지를 찾지 못했습니다.")
        if progress:
            progress(f"이미지 {len(files)}장 분류 시작...")
        st = auto_sort_files(target, files, hints, bool(self._auto_opts.get("clip", True)), progress, cancel)
        self.settings["candidate_dir"] = st["folder"]
        save_settings(self.settings)

        def ask():
            if (sum(st["color"].values()) + st["review"] + st["reject"]) and messagebox.askyesno(
                    "후보 검토", "분류 결과는 후보 풀에 있고 아직 학습 데이터가 아닙니다.\n지금 후보를 검토할까요? (확인한 이미지만 학습에 추가됩니다)"):
                self._open_review_tool()
        lines = [f"입력: 이미지 {len(files)}장 (원본은 그대로 두고 복사해 분류)"] + sorter_summary_lines(st) + [
            "", "※ 후보 풀입니다. 도구 → 후보 검토에서 확인한 이미지만 학습에 추가됩니다."]
        if hints:
            lines.append(f"※ 폴더 이름 힌트 {len(hints)}장은 CSV의 source_hint 열에 기록만 했고 분류에는 쓰지 않았어요.")
        return {"total": len(files), "lines": lines, "folder": st["folder"], "after": ask}

    def _remember_download_dir(self, folder: str):
        self.settings["download_dir"] = str(folder)
        save_settings(self.settings)

    # ---- 작업 스레드에서 실행되는 함수들 (Tk를 직접 건드리지 않음)
    def _auto_lines(self, target, groups, progress, cancel, extra_hints=None):
        """다운로드 직후 seed 모델로 자동 분류(후보 풀) → 결과 요약. 학습 데이터에는 들어가지 않는다."""
        if not self._auto_opts.get("auto", True):
            return [], None
        st = auto_sort_downloads(target, groups, bool(self._auto_opts.get("clip", True)), progress, cancel, extra_hints)
        out = Path(st["folder"])
        self.settings["candidate_dir"] = str(out)
        save_settings(self.settings)
        lines = [""] + sorter_summary_lines(st) + [
            "", "※ 자동 분류 결과는 '후보'입니다. 학습 데이터에는 아직 들어가지 않았어요.",
            "다음 단계: 3번(현황판) → '후보 검토 시작'에서 확인한 이미지만 학습에 추가되고, 4번으로 추가 학습합니다."]
        return lines, st

    def _job_pmc(self, p: dict, target, progress, cancel) -> dict:
        h = PMCFigureHarvester(p["email"], p["api_key"] or None, p["delay"], p["commercial"], progress, cancel)
        st = h.harvest(COLOR_CLASSES, p["per_color"], target)
        lines = [f"저장한 그림: {st['saved']}개 (논문 {st['articles']}편 확인)",
                 "  " + ", ".join(f"{color_ko(k)} {v}" for k, v in st["per_color"].items()),
                 f"캡션이 대변과 무관/동물/도표/의자라 제외: {st['no_stool_caption']}개",
                 f"사진이 아닌 그림으로 판단해 제외: {st['not_photo']}개",
                 f"오류로 건너뜀: {st['errors']}건", "",
                 f"저장 위치: {st['pool']}", f"출처·라이선스·캡션: {st['index']}"]
        if st["saved"] == 0:
            lines += ["", "그림이 0개입니다. 논문 속 대변 '사진'은 드물어서 목표 장수를 줄이거나, 라이선스 제한을 끄거나,",
                      "DuckDuckGo/공개 데이터셋을 함께 써 보세요."]
        hints = {}
        try:
            with open(st["index"], encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    if row.get("caption_color_hint") in COLOR_INFO:
                        hints[row["file"]] = row["caption_color_hint"]        # 기록용(source_hint 열) - 판정에 사용되지 않음
        except Exception:
            pass
        extra, _st = self._auto_lines(target, [(Path(st["pool"]), None)], progress, cancel, hints) if st["saved"] else ([], None)
        return {"total": st["saved"], "lines": lines + extra, "folder": st["folder"]}

    def _job_ddg(self, n: int, target, progress, cancel) -> dict:
        st = download_ddg_images(target, n, None, progress, cancel)
        total = sum(st["saved"].values())
        lines = [f"{color_ko(k)}: +{v}장" for k, v in st["saved"].items()]
        lines += [f"\n의자/3D/그래픽 출처이거나 사진이 아니라 제외: {st['rejected']}개 / 다운로드 실패: {st['failed']}개",
                  f"출처 목록: {Path(target) / 'DuckDuckGo_출처.csv'}"]
        if total == 0:
            lines.append("\n받은 이미지가 없습니다. 잠시 후 다시 시도하거나 'pip install -U ddgs' 로 업데이트해 보세요.")
        extra, _st = self._auto_lines(target, [(color_dir(Path(target), k), k) for k in COLOR_CLASSES], progress, cancel) if total else ([], None)
        return {"total": total, "lines": lines + extra, "folder": target}

    def _job_bing(self, n: int, target, progress, cancel) -> dict:
        folder, result = self.dataset.download_bing_images(target, n, progress=progress)
        total = sum(result.values())
        lines = [f"{color_ko(k)}: +{v}장" for k, v in result.items()]
        if total == 0:
            lines.append("\n받은 이미지가 없습니다 (Bing이 막았을 수 있습니다). PubMed/PMC 또는 DuckDuckGo를 사용해 보세요.")
        extra, _st = self._auto_lines(target, [(color_dir(Path(target), k), k) for k in COLOR_CLASSES], progress, cancel) if total else ([], None)
        return {"total": total, "lines": lines + extra, "folder": folder}

    def _job_sort_folder(self, folder: Path, target, progress, cancel) -> dict:
        """이미 받아 둔 임의의 폴더(라벨 없음)를 자동 분류해 후보 풀로 보낸다."""
        files = list_image_files(folder)
        if not files:
            raise DownloadError("이 폴더에서 이미지를 찾지 못했습니다.")
        st = auto_sort_downloads(target, [(folder, None)], bool(self._auto_opts.get("clip", True)), progress, cancel)
        out = Path(st["folder"])
        self.settings["candidate_dir"] = str(out)
        save_settings(self.settings)

        def ask():
            if messagebox.askyesno("후보 검토", "자동 분류 결과는 후보 풀에 있고 아직 학습 데이터가 아닙니다.\n지금 후보를 검토할까요? "
                                              "(확인한 이미지만 학습에 추가됩니다)"):
                self._open_review_tool()
        lines = sorter_summary_lines(st) + ["", "※ 후보 풀입니다. 검토(3번 현황판 → 후보 검토 시작)를 거친 이미지만 학습에 추가됩니다."]
        return {"total": len(files), "lines": lines, "folder": out, "after": ask}

    def _job_dataset(self, rec: dict, target, progress, cancel) -> dict:
        folder = download_dataset_record(rec, target, progress, cancel)
        n = sum(c for _p, c in scan_image_folders(folder))

        return {"total": n, "lines": [f"받은 위치: {folder}", f"이미지 {n}장 발견", "", "이어서 폴더별 색상 지정 창이 열립니다."],
                "folder": folder, "after": lambda: self._open_label_mapping(folder, target)}

    def _job_url(self, url: str, target, progress, cancel) -> dict:
        folder = download_url_file(url, target, progress, cancel)
        n = sum(c for _p, c in scan_image_folders(folder))
        return {"total": n, "lines": [f"받은 위치: {folder}", f"이미지 {n}장 발견", "", "이어서 폴더별 색상 지정 창이 열립니다."],
                "folder": folder, "after": lambda: self._open_label_mapping(folder, target)}

    # ---- 폴더 라벨 -> 색상 category 지정
    def _open_label_mapping(self, folder: Path, target):
        found = scan_image_folders(folder)
        if not found:
            messagebox.showinfo("가져오기", "이 위치에서 이미지를 찾지 못했습니다.")
            return
        win = tk.Toplevel(self)
        win.title("폴더별 색상 category 지정")
        win.configure(bg=self.CREAM)
        win.transient(self)
        tk.Label(win, text="폴더(라벨)마다 대변 색상 category를 지정해 주세요. 색상과 무관한 라벨(예: Bristol type, normal/abnormal)은 "
                           "'건너뛰기'로 두세요.", bg=self.CREAM, fg="#5b3a1e", font=("Malgun Gothic", 10),
                 wraplength=760, justify="left").pack(anchor="w", padx=14, pady=(12, 6))
        outer = tk.Frame(win, bg=self.CREAM)
        outer.pack(fill="both", expand=True, padx=10)
        cv = tk.Canvas(outer, bg=self.CREAM, highlightthickness=0, height=min(420, 34 * len(found) + 10), width=780)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        inner = tk.Frame(cv, bg=self.CREAM)
        inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=inner, anchor="nw")
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        choices = ["건너뛰기"] + [color_ko(k) for k in COLOR_CLASSES]
        vars_: List[Tuple[Path, tk.StringVar]] = []
        for i, (p, cnt) in enumerate(found):
            try:
                rel = str(p.relative_to(folder)) or p.name
            except ValueError:
                rel = p.name
            g = guess_label(p.name)
            tk.Label(inner, text=f"{rel or p.name}  ({cnt}장)", bg=self.CREAM, fg="#3c2410", font=("Malgun Gothic", 9),
                     anchor="w", width=70).grid(row=i, column=0, sticky="w", padx=4, pady=2)
            v = tk.StringVar(value=color_ko(g) if g else "건너뛰기")
            ttk.Combobox(inner, textvariable=v, values=choices, state="readonly", width=10).grid(row=i, column=1, padx=6)
            vars_.append((p, v))

        def go():
            ko2key = {color_ko(k): k for k in COLOR_CLASSES}
            mapping = {p: ko2key.get(v.get()) for p, v in vars_}
            if not any(mapping.values()):
                messagebox.showinfo("지정", "색상을 지정한 폴더가 없습니다. 색상과 무관한 라벨이면 이 데이터셋은 색상 학습에 쓸 수 없습니다.", parent=win)
                return
            win.destroy()
            staging = Path(target) / f"가져오기_{Path(folder).name}"
            counts = stage_labeled_images(mapping, staging)
            msg = ", ".join(f"{color_ko(k)} {v}장" for k, v in counts.items()) or "복사된 이미지가 없습니다"
            self._set_status(f"색상 지정 완료 | {msg}")
            if counts:
                trust = messagebox.askyesno(
                    "공개 데이터셋 라벨", f"{msg}\n\n이 라벨을 신뢰하고 Seed(학습 데이터)에 바로 추가할까요?\n\n"
                                         "· 예: 데이터셋 제작자가 붙인 라벨을 사람이 확인한 것으로 보고 학습에 사용합니다.\n"
                                         "· 아니오(권장): '후보 풀'로 두고, 후보 검토를 거친 이미지만 학습에 추가합니다.")
                if trust:
                    imported, skipped = self.dataset.import_images(str(staging), extract=self.use_extraction, label_source="external_trusted")
                    self._cheer()
                    self._say("Seed에 담았어요!", f"새 이미지 {imported}장이에요. 4번으로 학습·검증해 봐요~", "happy")
                    messagebox.showinfo("Seed 가져오기", f"추가: {imported}장 / 건너뜀: {skipped}장")
                else:
                    self._auto_opts = {"auto": True, "clip": True}
                    tgt2 = self.settings.get("download_dir") or str(DOWNLOAD_DIR)
                    self._run_job("이미지 자동 분류", lambda prog, cancel: self._job_sort_folder(Path(staging), tgt2, prog, cancel))
        row = tk.Frame(win, bg=self.CREAM)
        row.pack(pady=10)
        tk.Button(row, text="적용", command=go, relief="flat", bg="#f4c8e5", fg=self.DARK, padx=22, pady=4,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        tk.Button(row, text="취소", command=win.destroy, relief="flat", bg="#e4dcf5", fg=self.DARK, padx=22, pady=4,
                  font=("Malgun Gothic", 10, "bold")).pack(side="left", padx=6)
        win.geometry(f"+{self.winfo_rootx() + 80}+{self.winfo_rooty() + 80}")

    def _prepare_current(self):
        """원본 사진에서 대변 영역만 추출해 분석용 이미지/마스크/3D 밝기 지도를 만든다."""
        img, mask, info, cues = analyze_for_pipeline(self.original_image, self.use_extraction)
        self.current_image, self.stool_mask, self.extract_info, self.cues = img, mask, info, cues
        self.gray = image_to_gray_surface(img, mask=mask)          # 개인정보 보호: 흐린 밝기 지도만 사용
        return info

    def _extraction_state(self) -> Optional[str]:
        """분석 결과 해석에 영향을 주는 추출 상태: None(정상) | 'uncertain' | 'fail'"""
        if not self.use_extraction or not self.extract_info:
            return None
        if not self.extract_info.get("ok", False):
            return "fail"
        return "uncertain" if self.extract_info.get("uncertain") else None

    def select_image(self):
        path = filedialog.askopenfilename(
            title="대변 이미지를 선택하세요",
            filetypes=[("이미지 파일", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")])
        if not path:
            return
        try:
            self.selected_path = Path(path)
            self.original_image = safe_rgb_image(self.selected_path)
            info = self._prepare_current()
        except Exception as exc:
            messagebox.showerror("이미지 오류", str(exc))
            return
        self.predictions, self.region_results, self.analyzed = [], [], False
        self._set_status(f"{self.selected_path.name} | {info.get('note', '')}")
        state = self._extraction_state()
        if not self.use_extraction:
            self._say("사진을 잘 받았어요!", "6번 '이미지 분석'을 눌러 주세요~", "happy")
        elif state == "fail":
            self._say("대변 영역을 못 찾았어요.", "가운데에 오도록 다시 찍으면 더 잘 찾아요! (원본 전체로 볼게요)", "worried")
        elif state == "uncertain":
            self._say("대변 영역이 조금 불확실해요.", "'대변 영역 확인'에서 한번 봐 주세요~", "worried")
        elif info.get("full"):
            self._say("대변이 화면을 가득 채웠네요!", "배경 제거 없이 전체를 볼게요~ 6번을 눌러 주세요!", "happy")
        else:
            self._say("사진을 잘 받았어요!", "변기 배경은 지우고 대변만 골라냈어요~ 6번을 눌러 주세요!", "happy")
        self._render_surface(fast=False)
        self._refresh("tri")
        self._refresh("chart")

    def _open_extract_view(self):
        """추출 결과 확인 창: 원본(제거된 배경은 어둡게 + 윤곽선) / 추출된 대변 / 자동 추출 on-off."""
        if self.original_image is None:
            messagebox.showinfo("대변 영역 확인", "먼저 '5. 이미지 선택'으로 사진을 골라 주세요.")
            return
        if self.extract_win is not None and self.extract_win.winfo_exists():
            self.extract_win.destroy()
        win = tk.Toplevel(self)
        self.extract_win = win
        win.title("대변 영역 확인")
        win.configure(bg=self.CREAM)
        win.transient(self)
        info = self.extract_info
        orig = self.original_image.copy()
        orig.thumbnail((380, 380))
        left = np.asarray(orig, np.float32)
        mfull = info.get("mask_full")
        if mfull is not None:
            mm = np.asarray(Image.fromarray(mfull.astype(np.uint8) * 255).resize(orig.size, Image.Resampling.NEAREST)) > 127
            edge = mm & ~_mask_filter(mm, "erode", 3)
            left = np.where(mm[..., None], left, left * 0.35)
            left[edge] = (240, 60, 200)
        photos = [ImageTk.PhotoImage(Image.fromarray(np.clip(left, 0, 255).astype(np.uint8))),
                  ImageTk.PhotoImage(self.current_image.resize((300, 300), Image.Resampling.LANCZOS))]
        win._photos = photos                                     # GC 방지
        row = tk.Frame(win, bg=self.CREAM)
        row.pack(padx=16, pady=(14, 6))
        for ph, cap in zip(photos, ("원본 (어둡게 = 제거된 배경, 분홍선 = 대변 경계)", "분석에 쓰는 이미지 (대변만)")):
            col = tk.Frame(row, bg=self.CREAM)
            col.pack(side="left", padx=8)
            tk.Label(col, image=ph, bg=self.CREAM, bd=2, relief="groove").pack()
            tk.Label(col, text=cap, bg=self.CREAM, fg="#5b3a1e", font=("Malgun Gothic", 9)).pack(pady=(4, 0))
        tk.Label(win, text=info.get("note", ""), bg=self.CREAM, fg="#8a3a4a",
                 font=("Malgun Gothic", 10, "bold")).pack(padx=16, pady=(6, 2))
        if _cv2 is None:
            tk.Label(win, text="※ OpenCV가 없어 배경이 복잡한 사진(아스팔트·흙·타일 등)은 정확도가 낮을 수 있어요.  pip install opencv-python-headless",
                     bg=self.CREAM, fg="#a05a30", font=("Malgun Gothic", 9)).pack(padx=16)
        tk.Label(win, text="흰 도기·흰색이 아닌 변기 커버/시트·흰 노이즈는 지우고, 대변 안의 흰 반사는 주변 색으로 보정합니다.\n"
                           "경계가 틀리면 아래를 끄고 원본 전체로 분석하거나, 대변이 가운데 오도록 다시 찍어 주세요.",
                 bg=self.CREAM, fg="#7a5a3a", font=("Malgun Gothic", 9), justify="left").pack(padx=16)
        var = tk.BooleanVar(value=self.use_extraction)

        def toggle():
            self.use_extraction = bool(var.get())
            self.settings["use_extraction"] = self.use_extraction
            save_settings(self.settings)
            self._prepare_current()
            self._render_surface(fast=False)
            was = self.analyzed
            if was:
                win.destroy()
                self.analyze_image()                       # 같은 사진을 새 설정으로 다시 분석
            else:
                self._set_status(f"{self.selected_path.name if self.selected_path else ''} | {self.extract_info.get('note', '')}")
                self._open_extract_view()
        tk.Checkbutton(win, text="자동 대변 추출 사용 (끄면 사진 가운데를 그대로 사용)", variable=var, command=toggle,
                       bg=self.CREAM, fg="#3c2410", activebackground=self.CREAM, selectcolor="#ffffff",
                       font=("Malgun Gothic", 10, "bold")).pack(pady=(10, 2))
        tk.Button(win, text="닫기", command=win.destroy, bg="#f4c8e5", fg=self.DARK, relief="flat",
                  padx=18, pady=4, font=("Malgun Gothic", 10, "bold")).pack(pady=12)
        win.geometry(f"+{self.winfo_rootx() + 80}+{self.winfo_rooty() + 60}")

    def analyze_image(self):
        if self.current_image is None:
            messagebox.showwarning("이미지 선택", "먼저 이미지를 선택해 주세요.")
            return
        if not SeedPredictor.available():
            messagebox.showwarning("모델 없음", "먼저 Seed를 가져오고(1번) 초기 모델을 학습·검증(4번)해 주세요.")
            return
        try:
            self._set_status("분석 중...")
            self._say("살펴보는 중이에요...", "잠깐만요!", "worried")
            self.update_idletasks()
            if self.model is None:
                self.model = SeedPredictor()
                if not self.model.ok:
                    raise RuntimeError("활성 모델을 불러오지 못했습니다. 4번으로 다시 학습해 주세요.")
            col, pn = self.model.split(self.model.probs(self.current_image, self.cues))
            self.nonstool_p = pn
            self.gray = image_to_gray_surface(self.current_image, mask=self.stool_mask)
            self._render_surface(fast=False)
            if NONSTOOL_KEY in self.model.classes and pn >= 0.5:          # 대변이 아닌 것 같은 사진
                self.predictions, self.region_results, self.analyzed = [], [], False
                self._refresh("tri")
                self._refresh("chart")
                self._set_status(f"분석 중단 | 대변이 아닌 것으로 판단 ({pn:.0%})")
                self._say(f"대변 사진이 아닌 것 같아요 ({pn:.0%}).", "대변이 잘 보이게 다시 찍거나 '대변 영역 확인'을 봐 주세요!", "worried")
                return
            self.predictions = sorted(col.items(), key=lambda kv: -kv[1])
            self.region_results = self._regional_analysis(self.current_image)
            self.analyzed = True
            self._refresh("tri")
            self._refresh("chart")
            top_class, confidence = self.predictions[0]
            self._set_status(f"분석 완료 | {color_ko(top_class)} ({confidence:.1%})")
            self._say_result()                         # 아바타가 결과를 2줄로 설명
            if self.settings.get("gacha_auto", True):  # 분석 직후 재미용 캐릭터·몬스터 카드
                self._show_gacha(animate=True)
        except Exception as exc:
            self._say("앗, 분석이 잘 안 됐어요.", "오류 내용을 확인해 주세요!", "alert")
            self._set_status("분석 실패")
            messagebox.showerror("분석 오류", str(exc))

    def _regional_analysis(self, image: Image.Image) -> List[dict]:
        """
        탐색용 3x3 격자 분석 (대변 bbox 안). 해부학적 분할이 아니며,
        검증된 부위별 색상 분류로 해석해서는 안 됩니다.
        대변 마스크가 있으면 대변이 25% 미만인 칸은 분석하지 않는다(배경만 있는 칸에 가짜 결과가 나오는 것을 방지).
        """
        arr = np.asarray(image.convert("RGB"))
        h, w = arr.shape[:2]
        mk = None
        if self.stool_mask is not None:
            mk = np.asarray(self.stool_mask.resize((w, h), Image.Resampling.NEAREST)) > 127
        patches, coverage = [], []
        for r in range(3):
            for c in range(3):
                sl = (slice(r * h // 3, (r + 1) * h // 3), slice(c * w // 3, (c + 1) * w // 3))
                patches.append(Image.fromarray(arr[sl]).resize((IMAGE_SIZE, IMAGE_SIZE)))
                coverage.append(float(mk[sl].mean()) if mk is not None else 1.0)
        valid = [i for i, cv in enumerate(coverage) if cv >= 0.25]
        probs = self.model.predict_many([patches[i] for i in valid], self.cues) if valid else np.zeros((0, 1))
        pmap = {i: probs[k] for k, i in enumerate(valid)}
        results = []
        for idx, pil in enumerate(patches):
            if idx not in pmap:
                results.append({"region": idx + 1, "score": 0.0, "features": {}, "class_name": None, "coverage": coverage[idx]})
                continue
            feats = image_to_features(pil)
            # 단순 정규화 시각 특징 지표 (질환 점수가 아님)
            score = float(np.clip(0.45 * feats["mean_saturation"] / 255.0 + 0.35 * feats["brightness_sd"]
                                  + 0.20 * feats["mean_value"] / 255.0, 0, 1))
            results.append({"region": idx + 1, "score": score, "features": feats,
                            "class_name": COLOR_CLASSES[int(np.argmax(pmap[idx]))], "coverage": coverage[idx]})
        return results


def main():
    try:  # Windows 고해상도 디스플레이에서 선명하게
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    set_seed()
    app = StoolDashboard()
    app.mainloop()


if __name__ == "__main__":
    main()
