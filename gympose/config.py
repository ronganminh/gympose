"""Cau hinh dung chung cho toan bo pipeline gym-pose."""
import os
from pathlib import Path

# --- Duong dan ---
ROOT = Path(__file__).resolve().parent.parent          # .../VIDEO
# Thu muc chua data train (NGHI/POSE/TAP + ver2). Override tren Colab/Kaggle bang bien moi truong:
#   os.environ["GYMPOSE_DATA"] = "/content/drive/MyDrive/gym_data"
DATA_ROOT = Path(os.environ.get("GYMPOSE_DATA", ROOT))
DATA_DIRS = {                                            # nhan -> danh sach thu muc data
    "NGHI": [DATA_ROOT / "NGHI", DATA_ROOT / "ver2" / "nghi2", DATA_ROOT / "ver3" / "NGHI"],
    "POSE": [DATA_ROOT / "POSE", DATA_ROOT / "ver2" / "pose2", DATA_ROOT / "ver3" / "POSE"],
    "TAP":  [DATA_ROOT / "TAP",  DATA_ROOT / "ver2" / "tap2",  DATA_ROOT / "ver3" / "TAP"],
}
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

YOLO_WEIGHTS = MODELS_DIR / "yolov8n-pose.pt"
FEATURES_CSV = OUTPUTS_DIR / "features.csv"
RF_MODEL = MODELS_DIR / "gympose_rf.joblib"
CONFUSION_PNG = OUTPUTS_DIR / "confusion_matrix.png"

CLASSES = ["NGHI", "POSE", "TAP"]

# --- Cua so keypoint KHONG TIN CAY -> nhan KHONG_RO thay vi doan bua ---
# Video quay can nua nguoi (mat dau/hong) cho keypoint nhieu: thang do nhay 10-20% giua 2 frame
# (clip train: <1%), model thay "chuyen dong" -> gan TAP sai. Nguong chon tren data train:
# chi ~3.5% cua so POSE, ~5% TAP, ~14% NGHI bi gan KHONG_RO; video can canh hong: ~84%.
LABEL_UNKNOWN = "KHONG_RO"
OUTPUT_LABELS = CLASSES + [LABEL_UNKNOWN]      # nhan co the xuat hien trong timeline
UNKNOWN_ENABLED = True                         # False = luon doan 1 trong 3 lop nhu cu
UNRELIABLE_JITTER = 0.08      # median |d scale| / scale giua 2 frame lien tiep trong cua so
UNRELIABLE_SHO_CONF = 0.30    # conf vai trung binh trong cua so
UNRELIABLE_DETECT = 0.20      # ti le frame chuan hoa duoc trong cua so

# File loai khoi tap train (theo ten file, khong ke thu muc). Vd clip nghi mislabel.
EXCLUDE_FILES = {
    "drive-clips-15__1uhdAuveMPRUpORyzHNo3hvAbHctqxWqn__clip_354.mp4",       # POSE -> NGHI 0.90
    "clips-11-06__TK_tuanan90_2026.06.11_03-53-27__clip_094.mp4",           # POSE -> NGHI 0.89
    "clips-18-05__TK_hi.tp.gim.cn_2026.05.17_22-50-42__clip_009.mp4",       # POSE -> NGHI 0.89
    "clips-03-06__TK_aiden_wiesner__2026.06.03_02-13-15__clip_918.mp4",     # NGHI -> POSE 0.85
    "clips-09-06__TK_q_hung__2026.06.09_00-39-29__clip_067.mp4",            # NGHI -> TAP 0.94
}

# --- Tham so trich keypoint ---
KP_CONF_MIN = 0.30          # keypoint duoi nguong nay coi nhu khong tin cay
PERSON_CONF_MIN = 0.25      # nguong conf cua box nguoi
YOLO_IMGSZ = 384            # khop voi do phan giai clip (384x384)

# --- Nguong dac trung tu the (tunable) ---
# Chon tu phan bo toc do moi frame: NGHI median~0.020 (thap nhat), POSE/TAP ~0.030-0.035.
# 0.02 la diem uon tach NGHI (it dong) khoi POSE/TAP.
SPEED_STILL = 0.020     # toc do (chuan hoa theo torso) duoi nguong nay coi la "dung yen"
ELBOW_FLEX_DEG = 120    # khuyu tay < nguong nay coi la "gong/co" (POSE mean~127, NGHI~159)

# --- Sliding window cho inference ---
WINDOW_FRAMES = 60          # ~2.5s @24fps
STRIDE_FRAMES = 24          # ~1s
MIN_SEGMENT_SEC = 1.0       # bo doan ngan hon nguong nay khi gop timeline
SMOOTH_K = 3                # so cua so lien tiep de lam muot (median)

# --- COCO-17 keypoint index ---
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHO, R_SHO = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12
L_KNE, R_KNE = 13, 14
L_ANK, R_ANK = 15, 16

# Cap canh de ve bo xuong (COCO skeleton)
SKELETON = [
    (L_SHO, R_SHO), (L_SHO, L_ELB), (L_ELB, L_WRI),
    (R_SHO, R_ELB), (R_ELB, R_WRI), (L_SHO, L_HIP),
    (R_SHO, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNE),
    (L_KNE, L_ANK), (R_HIP, R_KNE), (R_KNE, R_ANK),
    (NOSE, L_SHO), (NOSE, R_SHO),
]
