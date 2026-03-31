"""
DICOM Lung ROI — GUI Application
Tkinter-based desktop app with folder pickers.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import queue
import os
import sys
import datetime
from pathlib import Path

# ── Core processing imports ────────────────────────────────────────────────
import numpy as np
import pydicom
import cv2
from PIL import Image, ImageDraw
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment
from scipy import ndimage
from skimage import measure


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESSING LOGIC  (same as CLI script)
# ══════════════════════════════════════════════════════════════════════════════

def load_dicom(filepath):
    ds = pydicom.dcmread(filepath)
    pixels = ds.pixel_array.astype(np.float32)
    if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
        pixels = pixels * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    p_min, p_max = pixels.min(), pixels.max()
    if p_max > p_min:
        pixels = (pixels - p_min) / (p_max - p_min) * 255.0
    pixels = pixels.astype(np.uint8)
    if pixels.ndim == 3:
        if pixels.shape[0] < pixels.shape[2]:
            pixels = pixels[0]
        else:
            pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    return pixels, ds


def segment_lungs(image):
    h, w = image.shape
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image)
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_DILATE, kernel, iterations=1)
    flooded = cleaned.copy()
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flooded, mask_ff, (0, 0), 0)
    labeled = measure.label(flooded)
    regions = measure.regionprops(labeled)
    if not regions:
        return np.zeros_like(image, dtype=np.uint8), False
    total_area = h * w
    candidates = []
    for r in regions:
        area_ratio = r.area / total_area
        cy, cx = r.centroid
        if 0.01 < area_ratio < 0.40 and 0.1 * h < cy < 0.85 * h:
            candidates.append(r)
    if not candidates:
        return np.zeros_like(image, dtype=np.uint8), False
    candidates.sort(key=lambda r: r.area, reverse=True)
    top2 = candidates[:2]
    lung_mask = np.zeros_like(image, dtype=np.uint8)
    for r in top2:
        lung_mask[labeled == r.label] = 255
    lung_mask = ndimage.binary_fill_holes(lung_mask).astype(np.uint8) * 255
    is_lungs = _verify_lungs(top2, h, w)
    return lung_mask, is_lungs


def _verify_lungs(regions, img_h, img_w):
    if not regions:
        return False
    total_img = img_h * img_w
    combined_area = sum(r.area for r in regions)
    area_ratio = combined_area / total_img
    if not (0.15 < area_ratio < 0.70):
        return False
    for r in regions:
        cy, _ = r.centroid
        if cy > 0.80 * img_h:
            return False
    if len(regions) == 2:
        cx0 = regions[0].centroid[1]
        cx1 = regions[1].centroid[1]
        mid = img_w / 2
        if not ((cx0 < mid and cx1 > mid) or (cx1 < mid and cx0 > mid)):
            return False
    return True


def compute_roi(lung_mask, padding_frac=0.02):
    ys, xs = np.where(lung_mask > 0)
    if len(ys) == 0:
        h, w = lung_mask.shape
        return 0, 0, w, h
    h_img, w_img = lung_mask.shape
    pad_x = int(w_img * padding_frac)
    pad_y = int(h_img * padding_frac)
    x1 = max(0, int(xs.min()) - pad_x)
    y1 = max(0, int(ys.min()) - pad_y)
    x2 = min(w_img, int(xs.max()) + pad_x)
    y2 = min(h_img, int(ys.max()) + pad_y)
    return x1, y1, x2 - x1, y2 - y1


def pixel_spacing(ds):
    for tag in ("PixelSpacing", "ImagerPixelSpacing", "NominalScannedPixelSpacing"):
        val = getattr(ds, tag, None)
        if val is not None:
            return float(val[0]), float(val[1])
    return 1.0, 1.0


def compute_physical(ds, rows, cols, roi_w_px, roi_h_px):
    ps_row, ps_col = pixel_spacing(ds)
    img_h_cm  = rows * ps_row / 10
    img_w_cm  = cols * ps_col / 10
    img_area  = img_h_cm * img_w_cm
    roi_h_cm  = roi_h_px * ps_row / 10
    roi_w_cm  = roi_w_px * ps_col / 10
    roi_area  = roi_h_cm * roi_w_cm
    return {
        "rows": rows, "cols": cols,
        "img_height_cm": round(img_h_cm, 2),
        "img_width_cm":  round(img_w_cm, 2),
        "img_area_cm2":  round(img_area, 0),
        "roi_height_cm": round(roi_h_cm, 2),
        "roi_width_cm":  round(roi_w_cm, 2),
        "roi_area_cm2":  round(roi_area, 1),
    }


def save_tiff_with_roi(image, x, y, w, h, output_path):
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    box = [x, y, x + w, y + h]
    for i in range(3):
        draw.rectangle([box[0]-i, box[1]-i, box[2]+i, box[3]+i], outline=(255, 255, 0))
    sq = 6
    for hx, hy in [(x, y), (x+w, y), (x, y+h), (x+w, y+h), (x, y+h//2), (x+w, y+h//2)]:
        draw.rectangle([hx-sq//2, hy-sq//2, hx+sq//2, hy+sq//2], outline=(255, 255, 0))
    pil_img.save(output_path, format="TIFF")


def extract_metadata(ds):
    def safe(tag, default=""):
        try:
            val = getattr(ds, tag, default)
            return str(val).strip() if val else default
        except Exception:
            return default

    age_raw = safe("PatientAge")
    try:
        age = int("".join(filter(str.isdigit, age_raw)))
    except ValueError:
        try:
            birth = ds.PatientBirthDate
            study = ds.StudyDate
            age = int(study[:4]) - int(birth[:4])
            if study[4:8] < birth[4:8]:
                age -= 1
        except Exception:
            age = ""

    sex = safe("PatientSex")
    sex = {"M": "Male", "F": "Female", "O": "Other"}.get(sex, sex)
    raw_date = safe("StudyDate")
    try:
        study_date = datetime.datetime.strptime(raw_date, "%Y%m%d").strftime("%Y-%m-%d")
    except Exception:
        study_date = raw_date

    return {
        "patient_name": safe("PatientName"),
        "patient_id":   safe("PatientID"),
        "institution":  safe("InstitutionName"),
        "study_date":   study_date,
        "age":          age,
        "sex":          sex,
    }


HEADERS = [
    "AA", "Name", "ID", "Institution", "Study Date",
    "Rows", "Columns",
    "Rows HEIGHT (cm)", "Columns WIDTH (cm)", "AREA (cm²)",
    "Age (years)", "Sex",
    "Optimal Area", "Difference %",
    "Optimal Height", "Optimal Width",
    "Lungs Detected", "TIFF File",
]

# ── In-memory row buffer (filled during processing, flushed at the end) ──────
_excel_lock   = threading.Lock()
_excel_buffer = []          # list of record dicts
_FLUSH_EVERY  = 50          # write to disk every N records


def _make_header_sheet(ws):
    BOLD   = Font(bold=True)
    CENTER = Alignment(horizontal="center", vertical="center")
    ORANGE_COLS  = {7, 8}
    YELLOW2_COLS = {12, 13, 14, 15}
    for col_idx, header in enumerate(HEADERS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = BOLD
        cell.alignment = CENTER
        if col_idx - 1 in ORANGE_COLS:
            cell.fill = PatternFill("solid", fgColor="FFA500")
        elif col_idx - 1 in YELLOW2_COLS:
            cell.fill = PatternFill("solid", fgColor="FFFF00")
        else:
            cell.fill = PatternFill("solid", fgColor="D9D9D9")
    widths = [6,22,15,28,12,7,9,16,16,8,10,8,12,12,13,12,14,30]
    for i, wd in enumerate(widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = wd


def flush_excel(excel_path, final=False):
    """Write buffered rows to the Excel file. Thread-safe."""
    global _excel_buffer
    with _excel_lock:
        if not _excel_buffer:
            return
        records = list(_excel_buffer)
        _excel_buffer = []

    # Load or create workbook
    if os.path.exists(excel_path):
        wb = openpyxl.load_workbook(excel_path)
        ws = wb.active
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Lung ROI Results"
        _make_header_sheet(ws)

    CENTER = Alignment(horizontal="center", vertical="center")
    for record in records:
        next_row = ws.max_row + 1
        aa_val   = next_row - 1
        img_area = record["img_area_cm2"]
        roi_area = record["roi_area_cm2"]
        diff_pct = round((img_area - roi_area) / roi_area * 100, 1) if roi_area else 0
        row_data = [
            aa_val, record.get("patient_name",""), record.get("patient_id",""),
            record.get("institution",""), record.get("study_date",""),
            record["rows"], record["cols"],
            record["img_height_cm"], record["img_width_cm"], record["img_area_cm2"],
            record.get("age",""), record.get("sex",""),
            record["roi_area_cm2"], diff_pct,
            record["roi_height_cm"], record["roi_width_cm"],
            "Yes" if record["lungs_detected"] else "No",
            record.get("tiff_filename",""),
        ]
        for col_idx, value in enumerate(row_data, start=1):
            cell = ws.cell(row=next_row, column=col_idx, value=value)
            cell.alignment = CENTER
            if not record["lungs_detected"]:
                cell.fill = PatternFill("solid", fgColor="FFCCCC")

    wb.save(excel_path)
    wb.close()


def append_result_to_excel(excel_path, record):
    """Buffer a record; flush to disk every _FLUSH_EVERY rows."""
    global _excel_buffer
    with _excel_lock:
        _excel_buffer.append(record)
        should_flush = len(_excel_buffer) >= _FLUSH_EVERY
    if should_flush:
        flush_excel(excel_path)


DICOM_EXTENSIONS = {".dcm", ".dicom", ""}

def find_dicom_files(root_dir):
    results = []
    for root, _, files in os.walk(root_dir):
        for f in files:
            ext = Path(f).suffix.lower()
            if ext in DICOM_EXTENSIONS:
                results.append(os.path.join(root, f))
    return sorted(results)



# ══════════════════════════════════════════════════════════════════════════════
#  CHEST / THORAX CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

# Keywords that confirm thorax
_CHEST_KEYWORDS = {
    "CHEST", "THORAX", "THORACIC", "LUNG", "LUNGS",
    "RIB", "RIBS", "STERNUM", "MEDIASTINUM", "PLEURA",
    "PA CHEST", "AP CHEST", "THORAX PA", "THORAX AP",
}

# Keywords that explicitly rule out thorax
_NON_CHEST_KEYWORDS = {
    "HEAD", "BRAIN", "SKULL", "CRANIUM", "NEURO",
    "ABDOMEN", "PELVIS", "SPINE", "LUMBAR", "CERVICAL",
    "KNEE", "FOOT", "ANKLE", "SHOULDER", "WRIST", "HAND",
    "ELBOW", "HIP", "FEMUR", "TIBIA", "FIBULA",
    "EXTREMITY", "LIMB", "ORBIT", "SINUS", "DENTAL",
    "NECK", "MANDIBLE", "FACIAL",
}

def is_chest_scan(ds: pydicom.Dataset, image: np.ndarray) -> tuple[bool, str]:
    """
    Decide if this DICOM is a chest/thorax scan.
    Returns (is_chest: bool, reason: str).

    Checks in order of reliability:
      1. BodyPartExamined DICOM tag
      2. StudyDescription / SeriesDescription / ProtocolName
      3. Modality filter (MR brain → skip; CT/CR/DX → continue)
      4. Image shape heuristics (chest X-rays are roughly square or landscape)
      5. Pixel intensity heuristics (bimodal distribution = lung air + tissue)
    """

    def norm(s):
        return str(s).upper().strip() if s else ""

    # ── 1. BodyPartExamined ────────────────────────────────────────────────
    bpe = norm(getattr(ds, "BodyPartExamined", ""))
    if bpe:
        for kw in _CHEST_KEYWORDS:
            if kw in bpe:
                return True, f"BodyPartExamined='{bpe}'"
        for kw in _NON_CHEST_KEYWORDS:
            if kw in bpe:
                return False, f"BodyPartExamined='{bpe}' (non-chest)"

    # ── 2. Text descriptions ───────────────────────────────────────────────
    desc_tags = ["StudyDescription", "SeriesDescription", "ProtocolName",
                 "RequestedProcedureDescription", "PerformedProcedureStepDescription"]
    combined_desc = " ".join(norm(getattr(ds, t, "")) for t in desc_tags)

    for kw in _CHEST_KEYWORDS:
        if kw in combined_desc:
            return True, f"Description contains '{kw}'"
    for kw in _NON_CHEST_KEYWORDS:
        if kw in combined_desc:
            return False, f"Description contains '{kw}'"

    # ── 3. Modality ────────────────────────────────────────────────────────
    modality = norm(getattr(ds, "Modality", ""))
    # MRI of non-chest parts often tagged; reject obvious non-chest MR
    if modality == "MR":
        # For MR we rely entirely on description / body part (already checked above)
        # If no description matched, be conservative and skip
        return False, f"MR modality with no chest description"

    # NM (nuclear medicine), PT (PET) — skip unless description matched
    if modality in {"NM", "PT", "US", "MG"}:
        return False, f"Modality '{modality}' — not a chest X-ray/CT"

    # CR, DX, DR, RF = plain radiograph → likely chest if landscape/square
    # CT → could be anything, rely on heuristics below
    # ── 4. Shape heuristic ────────────────────────────────────────────────
    h, w = image.shape
    aspect = w / h if h > 0 else 1.0

    # Chest X-rays are typically 0.75 – 1.35 aspect ratio
    # Head CT slices are often square but small (512×512)
    # Limb X-rays are often tall and narrow (aspect < 0.6) or very wide
    if modality in {"CR", "DX", "DR", "RF"}:
        if aspect < 0.60:
            return False, f"Radiograph aspect ratio {aspect:.2f} (too narrow — likely limb/spine)"
        if aspect > 1.6:
            return False, f"Radiograph aspect ratio {aspect:.2f} (too wide — likely panoramic/dental)"

    # ── 5. Pixel intensity heuristics ─────────────────────────────────────
    # Chest X-rays (PA/AP) have a characteristic bimodal histogram:
    #   - Large dark region (lung air, ~0-80)
    #   - Bright region (ribs, mediastinum, ~150-255)
    # Brain CT / knee X-ray have different distributions.

    flat = image.flatten().astype(np.float32)

    # Fraction of very dark pixels (air in lungs)
    dark_frac  = float(np.mean(flat < 60))
    # Fraction of mid-gray pixels
    mid_frac   = float(np.mean((flat >= 60) & (flat < 180)))
    # Fraction of bright pixels (bone)
    bright_frac = float(np.mean(flat >= 180))

    # Chest X-ray signature: significant dark AND bright, moderate mid
    # Typical: dark ~25-55%, bright ~10-30%
    looks_like_chest = (0.15 < dark_frac < 0.65) and (0.08 < bright_frac < 0.45)

    # Head CT (brain window): dominated by mid-gray, low dark, low bright
    looks_like_head = dark_frac < 0.10 and bright_frac < 0.15

    if looks_like_head:
        return False, (f"Pixel histogram suggests head/soft-tissue scan "
                       f"(dark={dark_frac:.2f}, bright={bright_frac:.2f})")

    if looks_like_chest:
        return True, (f"Pixel histogram consistent with chest "
                      f"(dark={dark_frac:.2f}, bright={bright_frac:.2f})")

    # Default: if modality is CT with no match, skip conservatively
    if modality == "CT":
        return False, (f"CT with ambiguous histogram "
                       f"(dark={dark_frac:.2f}, bright={bright_frac:.2f})")

    # Plain film we couldn't classify — accept with warning
    return True, f"Unclassified plain film (modality='{modality}') — processing anyway"


def process_one(filepath, tiff_dir, excel_path, log_queue):
    try:
        _process_one_inner(filepath, tiff_dir, excel_path, log_queue)
    except Exception as e:
        log_queue.put(("error", f"✗ Σφάλμα [{Path(filepath).name}]: {e}"))


def _process_one_inner(filepath, tiff_dir, excel_path, log_queue):
    try:
        image, ds = load_dicom(filepath)
    except Exception as e:
        log_queue.put(("error", f"Αδύνατη ανάγνωση: {Path(filepath).name} — {e}"))
        return

    rows, cols = image.shape

    # ── Chest classifier: skip non-thorax scans ───────────────────────────
    chest_ok, chest_reason = is_chest_scan(ds, image)
    if not chest_ok:
        name = Path(filepath).name
        log_queue.put(("info", f"⏭  Παράλειψη {name}  [{chest_reason}]"))
        return

    meta = extract_metadata(ds)
    lung_mask, lungs_ok = segment_lungs(image)

    if lungs_ok:
        x, y, roi_w, roi_h = compute_roi(lung_mask)
    else:
        x, y, roi_w, roi_h = 0, 0, cols, rows

    phys = compute_physical(ds, rows, cols, roi_w, roi_h)

    # Unique TIFF name: use relative path hash to avoid collisions
    rel   = os.path.relpath(filepath, start=os.path.dirname(tiff_dir))
    safe  = rel.replace(os.sep, "_").replace(" ", "_")
    stem  = Path(safe).stem
    tiff_name = f"{stem}.tif"
    tiff_path = os.path.join(tiff_dir, tiff_name)
    save_tiff_with_roi(image, x, y, roi_w, roi_h, tiff_path)

    record = {**meta, **phys, "lungs_detected": lungs_ok, "tiff_filename": tiff_name}
    append_result_to_excel(excel_path, record)

    status = "ok" if lungs_ok else "warn"
    msg = (f"{'✓' if lungs_ok else '⚠'} {meta['patient_name'] or Path(filepath).name}  |  "
           f"ROI {phys['roi_height_cm']}×{phys['roi_width_cm']} cm  |  "
           f"Area {phys['roi_area_cm2']} cm²")
    log_queue.put((status, msg))


# ══════════════════════════════════════════════════════════════════════════════
#  GUI
# ══════════════════════════════════════════════════════════════════════════════

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DICOM Lung ROI Detector")
        self.resizable(False, False)
        self.configure(bg="#1a1f2e")

        self._patients_dir = tk.StringVar()
        self._tiff_dir     = tk.StringVar()
        self._excel_dir    = tk.StringVar()
        self._excel_name   = tk.StringVar(value="")
        self._status       = tk.StringVar(value="Επιλέξτε φακέλους για να ξεκινήσετε")
        self._progress     = tk.DoubleVar(value=0)

        self._log_queue  = queue.Queue()
        self._running    = False
        self._total      = 0
        self._done       = 0

        self._build_ui()
        self._poll()

    # ── UI Construction ────────────────────────────────────────────────────

    def _build_ui(self):
        BG      = "#1a1f2e"
        CARD    = "#242938"
        ACCENT  = "#4f9cf9"
        TEXT    = "#e8eaf0"
        SUBTLE  = "#8b92a5"
        SUCCESS = "#4ade80"
        WARN    = "#fbbf24"
        ERROR   = "#f87171"

        self._colors = dict(BG=BG, CARD=CARD, ACCENT=ACCENT, TEXT=TEXT,
                            SUBTLE=SUBTLE, SUCCESS=SUCCESS, WARN=WARN, ERROR=ERROR)

        # ── Header ──────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=30, pady=(28, 0))

        tk.Label(hdr, text="🫁", font=("Segoe UI Emoji", 32), bg=BG).pack(side="left")
        title_f = tk.Frame(hdr, bg=BG)
        title_f.pack(side="left", padx=14)
        tk.Label(title_f, text="DICOM Lung ROI Detector",
                 font=("Georgia", 20, "bold"), fg=TEXT, bg=BG).pack(anchor="w")
        tk.Label(title_f, text="Ανίχνευση πνευμόνων · Εξαγωγή ROI · TIFF & Excel",
                 font=("Segoe UI", 10), fg=SUBTLE, bg=BG).pack(anchor="w")

        # ── Divider ─────────────────────────────────────────────────────────
        tk.Frame(self, bg=ACCENT, height=2).pack(fill="x", padx=30, pady=20)

        # ── Folder cards ────────────────────────────────────────────────────
        cards = tk.Frame(self, bg=BG)
        cards.pack(fill="x", padx=30)

        self._make_folder_row(cards, "📂  Φάκελος Ασθενών",
                              "Φάκελος που περιέχει υποφακέλους DICOM ανά ασθενή",
                              self._patients_dir, self._pick_patients)

        self._make_folder_row(cards, "🖼  Φάκελος TIFF",
                              "Που θα αποθηκευτούν οι annotated TIFF εικόνες",
                              self._tiff_dir, self._pick_tiff)

        # Excel row (folder + filename)
        self._make_excel_row(cards)

        # ── Progress ────────────────────────────────────────────────────────
        prog_frame = tk.Frame(self, bg=BG)
        prog_frame.pack(fill="x", padx=30, pady=(20, 0))

        tk.Label(prog_frame, textvariable=self._status,
                 font=("Segoe UI", 10), fg=SUBTLE, bg=BG).pack(anchor="w")

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Blue.Horizontal.TProgressbar",
                        troughcolor=CARD, background=ACCENT,
                        bordercolor=CARD, lightcolor=ACCENT, darkcolor=ACCENT)

        self._pbar = ttk.Progressbar(prog_frame, variable=self._progress,
                                     maximum=100, length=540,
                                     style="Blue.Horizontal.TProgressbar")
        self._pbar.pack(fill="x", pady=(6, 0))

        # ── Buttons ─────────────────────────────────────────────────────────
        btn_f = tk.Frame(self, bg=BG)
        btn_f.pack(pady=(16, 10))

        self._btn_run = tk.Button(
            btn_f, text="▶  Εκκίνηση Επεξεργασίας",
            font=("Segoe UI", 12, "bold"),
            bg=ACCENT, fg="white", activebackground="#3b82f6",
            relief="flat", bd=0, padx=32, pady=12, cursor="hand2",
            command=self._start
        )
        self._btn_run.pack(side="left", padx=8)

        tk.Button(
            btn_f, text="🗑  Καθαρισμός Log",
            font=("Segoe UI", 10),
            bg=CARD, fg=SUBTLE, activebackground="#2d3347",
            relief="flat", bd=0, padx=20, pady=12, cursor="hand2",
            command=self._clear_log
        ).pack(side="left", padx=8)

        # ── Log box ─────────────────────────────────────────────────────────
        log_outer = tk.Frame(self, bg=CARD, bd=0, relief="flat")
        log_outer.pack(fill="both", expand=True, padx=30, pady=(0, 20))

        self._log = tk.Text(log_outer, height=10, bg=CARD, fg=TEXT,
                            font=("Consolas", 9), relief="flat",
                            bd=0, padx=10, pady=8, state="disabled",
                            wrap="word", selectbackground=ACCENT)
        scroll = ttk.Scrollbar(log_outer, command=self._log.yview)
        self._log.configure(yscrollcommand=scroll.set)
        self._log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self._log.tag_configure("ok",    foreground=SUCCESS)
        self._log.tag_configure("warn",  foreground=WARN)
        self._log.tag_configure("error", foreground=ERROR)
        self._log.tag_configure("info",  foreground=SUBTLE)

        self.geometry("640x780")
        self.minsize(640, 780)

    def _make_folder_row(self, parent, label, hint, var, cmd):
        BG, CARD, ACCENT, TEXT, SUBTLE = (
            self._colors["BG"], self._colors["CARD"],
            self._colors["ACCENT"], self._colors["TEXT"], self._colors["SUBTLE"]
        )
        card = tk.Frame(parent, bg=CARD, bd=0, relief="flat")
        card.pack(fill="x", pady=6)

        tk.Label(card, text=label, font=("Segoe UI", 10, "bold"),
                 fg=TEXT, bg=CARD).pack(anchor="w", padx=14, pady=(10, 0))
        tk.Label(card, text=hint, font=("Segoe UI", 8),
                 fg=SUBTLE, bg=CARD).pack(anchor="w", padx=14)

        row = tk.Frame(card, bg=CARD)
        row.pack(fill="x", padx=14, pady=(6, 12))

        entry = tk.Entry(row, textvariable=var, font=("Consolas", 9),
                         bg="#1a1f2e", fg=TEXT, insertbackground=TEXT,
                         relief="flat", bd=0)
        entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))

        tk.Button(row, text="Αναζήτηση…", font=("Segoe UI", 9),
                  bg=ACCENT, fg="white", activebackground="#3b82f6",
                  relief="flat", bd=0, padx=12, pady=4,
                  cursor="hand2", command=cmd).pack(side="right")

    def _make_excel_row(self, parent):
        BG, CARD, ACCENT, TEXT, SUBTLE = (
            self._colors["BG"], self._colors["CARD"],
            self._colors["ACCENT"], self._colors["TEXT"], self._colors["SUBTLE"]
        )
        card = tk.Frame(parent, bg=CARD, bd=0, relief="flat")
        card.pack(fill="x", pady=6)

        tk.Label(card, text="📊  Αρχείο Excel αποτελεσμάτων",
                 font=("Segoe UI", 10, "bold"), fg=TEXT, bg=CARD).pack(
            anchor="w", padx=14, pady=(10, 0))
        tk.Label(card, text="Φάκελος αποθήκευσης και όνομα αρχείου .xlsx",
                 font=("Segoe UI", 8), fg=SUBTLE, bg=CARD).pack(anchor="w", padx=14)

        row = tk.Frame(card, bg=CARD)
        row.pack(fill="x", padx=14, pady=(6, 12))

        dir_entry = tk.Entry(row, textvariable=self._excel_dir,
                             font=("Consolas", 9), bg="#1a1f2e", fg=TEXT,
                             insertbackground=TEXT, relief="flat", bd=0)
        dir_entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))

        tk.Button(row, text="Αναζήτηση…", font=("Segoe UI", 9),
                  bg=ACCENT, fg="white", activebackground="#3b82f6",
                  relief="flat", bd=0, padx=12, pady=4,
                  cursor="hand2", command=self._pick_excel_dir).pack(side="right")



    # ── Folder pickers ─────────────────────────────────────────────────────

    def _parent_of(self, var):
        """Return the parent directory of the currently selected folder, or None."""
        current = var.get().strip()
        if current and os.path.isdir(current):
            parent = str(Path(current).parent)
            return parent if parent != current else None
        return None

    def _pick_patients(self):
        init = self._parent_of(self._patients_dir)
        d = filedialog.askdirectory(title="Επιλογή φακέλου ασθενών",
                                    initialdir=init)
        if d:
            self._patients_dir.set(d)

    def _pick_tiff(self):
        init = self._parent_of(self._tiff_dir)
        d = filedialog.askdirectory(title="Επιλογή φακέλου αποθήκευσης TIFF",
                                    initialdir=init)
        if d:
            self._tiff_dir.set(d)

    def _pick_excel_dir(self):
        init = self._parent_of(self._excel_dir)
        d = filedialog.askdirectory(title="Επιλογή φακέλου αποθήκευσης Excel",
                                    initialdir=init)
        if d:
            self._excel_dir.set(d)

    # ── Log helpers ────────────────────────────────────────────────────────

    def _log_write(self, tag, msg):
        self._log.configure(state="normal")
        self._log.insert("end", msg + "\n", tag)
        self._log.see("end")
        self._log.configure(state="disabled")

    def _clear_log(self):
        self._log.configure(state="normal")
        self._log.delete("1.0", "end")
        self._log.configure(state="disabled")

    # ── Poll queue ─────────────────────────────────────────────────────────

    def _poll(self):
        try:
            while True:
                tag, msg = self._log_queue.get_nowait()
                self._log_write(tag, msg)
                if tag in ("ok", "warn", "error"):
                    self._done += 1
                    pct = (self._done / self._total * 100) if self._total else 0
                    self._progress.set(pct)
                    self._status.set(f"Επεξεργασία {self._done}/{self._total} αρχείων…")
                if tag == "__done__":
                    self._finish()
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ── Run ────────────────────────────────────────────────────────────────

    def _start(self):
        if self._running:
            return

        patients = self._patients_dir.get().strip()
        tiff_d   = self._tiff_dir.get().strip()
        excel_d  = self._excel_dir.get().strip()
        ts    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"lung_roi_{ts}.xlsx"

        errors = []
        if not patients: errors.append("• Φάκελος ασθενών")
        if not tiff_d:   errors.append("• Φάκελος TIFF")
        if not excel_d:  errors.append("• Φάκελος Excel")

        if errors:
            messagebox.showwarning("Λείπουν πεδία",
                                   "Παρακαλώ επιλέξτε:\n" + "\n".join(errors))
            return

        os.makedirs(tiff_d, exist_ok=True)
        os.makedirs(excel_d, exist_ok=True)
        excel_path = os.path.join(excel_d, fname)

        files = find_dicom_files(patients)
        if not files:
            messagebox.showerror("Δεν βρέθηκαν αρχεία",
                                 f"Δεν βρέθηκαν DICOM αρχεία στον φάκελο:\n{patients}")
            return

        self._total = len(files)
        self._done  = 0
        self._running = True
        self._progress.set(0)
        self._btn_run.configure(state="disabled", text="⏳  Σε εξέλιξη…")
        self._log_write("info", f"─── Έναρξη επεξεργασίας {self._total} αρχείων ───")
        self._log_write("info", f"    Ασθενείς : {patients}")
        self._log_write("info", f"    TIFF     : {tiff_d}")
        self._log_write("info", f"    Excel    : {excel_path}\n")

        def worker():
            for fp in files:
                process_one(fp, tiff_d, excel_path, self._log_queue)
            # Final flush of any remaining buffered rows
            try:
                flush_excel(excel_path, final=True)
            except Exception as e:
                self._log_queue.put(("error", f"Σφάλμα τελικής εγγραφής Excel: {e}"))
            self._log_queue.put(("__done__", ""))

        threading.Thread(target=worker, daemon=True).start()

    def _finish(self):
        self._running = False
        self._progress.set(100)
        self._status.set(f"✅  Ολοκληρώθηκε — {self._done} αρχεία επεξεργάστηκαν")
        self._btn_run.configure(state="normal", text="▶  Εκκίνηση Επεξεργασίας")
        self._log_write("ok", f"\n─── Ολοκλήρωση: {self._done} αρχεία ───")
        messagebox.showinfo("Ολοκλήρωση",
                            f"Η επεξεργασία ολοκληρώθηκε!\n{self._done} αρχεία επεξεργάστηκαν.")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.mainloop()