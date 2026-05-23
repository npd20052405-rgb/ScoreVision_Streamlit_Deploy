import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image
import pandas as pd
import numpy as np
import json
import fitz
from pathlib import Path
import matplotlib.cm as cm
import cv2

st.set_page_config(page_title="ScoreVision", page_icon="🎓", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] {font-family: Arial, sans-serif;}
.hero{background:linear-gradient(135deg,#1a1a2e,#0f3460);border-radius:16px;padding:34px 38px;margin-bottom:24px;color:white}
.hero h1{font-size:2rem;margin:0 0 12px 0}.hero p{opacity:.75;margin:0}.badge{display:inline-block;background:rgba(229,57,53,.2);border:1px solid rgba(229,57,53,.4);color:#ffcdd2;font-size:.75rem;font-weight:700;padding:4px 10px;border-radius:20px;margin-bottom:12px}
.metric-card{background:#f8f9fc;border:1px solid #e8ecf4;border-radius:12px;padding:18px 20px;text-align:center}.metric-card .label{font-size:.78rem;color:#8892a4;font-weight:700;text-transform:uppercase}.metric-card .value{font-size:1.8rem;font-weight:800;color:#1a1a2e}.metric-card .sub{font-size:.8rem;color:#adb5bd}
.info-box{background:#e8f4fd;border-left:4px solid #2196f3;border-radius:0 10px 10px 0;padding:14px 18px;margin:14px 0;color:#1565c0}.warn-box{background:#fff8e1;border-left:4px solid #f9a825;border-radius:0 10px 10px 0;padding:14px 18px;margin:14px 0;color:#8a6d00}
.section-title{font-size:1.05rem;font-weight:800;color:#1a1a2e;margin:24px 0 12px 0;padding-bottom:8px;border-bottom:2px solid #f0f2f8}.footer{text-align:center;padding:24px;color:#adb5bd;font-size:.8rem;margin-top:40px;border-top:1px solid #f0f2f8}
.pred-box{background:linear-gradient(135deg,#1a1a2e,#0f3460);border-radius:14px;padding:24px;text-align:center;color:white}.pred-box .score{font-size:3.2rem;font-weight:800;margin-bottom:8px}.bar-row{display:flex;align-items:center;margin-bottom:10px;gap:10px}.bar-label{font-weight:700;width:42px}.bar-track{flex:1;background:#f0f2f8;border-radius:6px;height:22px;overflow:hidden}.bar-fill{height:100%;border-radius:6px;background:#1a1a2e}.bar-pct{font-size:.8rem;color:#8892a4;width:46px;text-align:right}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REVIEW_THRESHOLD = 0.50

SCORES = sorted(
    [f"{i}.{d}" for i in range(0, 10) for d in [0, 3, 5, 8]] + ["10"],
    key=lambda x: float(x)
)
idx2label = {i: s for i, s in enumerate(SCORES)}

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def is_xyxy_box(d):
    return isinstance(d, dict) and all(k in d for k in ["x1", "y1", "x2", "y2"])

def normalize_boxes(raw_boxes):
    if not isinstance(raw_boxes, dict):
        return {"page_01": {}}
    if len(raw_boxes) > 0 and all(is_xyxy_box(v) for v in raw_boxes.values()):
        return {"page_01": raw_boxes}
    return {k: v for k, v in raw_boxes.items() if isinstance(v, dict)}

@st.cache_resource
def load_model():
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(SCORES))
    ckpt = BASE / "models" / "EfficientNet_B0.pth"
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model

@st.cache_data
def load_template():
    box_path = BASE / "Test_Phieu_01" / "phase3b_boxes_manual_full.json"
    page_path = BASE / "Test_Phieu_01" / "page_01.png"
    with open(box_path, "r", encoding="utf-8") as f:
        boxes = normalize_boxes(json.load(f))
    ref_img = Image.open(page_path)
    return boxes, ref_img.size

model = load_model()
boxes_tmpl, ref_size = load_template()

def predict(img: Image.Image):
    x = transform(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0]
    top = prob.topk(3)
    ids = top.indices.tolist()
    vals = top.values.tolist()
    return idx2label[ids[0]], float(vals[0]), [(idx2label[i], float(p)) for i, p in zip(ids, vals)]

def pdf_to_images(pdf_bytes, dpi=200):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi)
        pages.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()
    return pages

def crop_cell(page_img, box, sx, sy):
    return page_img.crop((
        int(box["x1"] * sx),
        int(box["y1"] * sy),
        int(box["x2"] * sx),
        int(box["y2"] * sy)
    ))


def resolve_path(p):
    p = str(p).replace("\\", "/")
    path = Path(p)
    if path.is_absolute():
        return path
    return BASE / path

def page_key_to_index(page_key):
    if str(page_key).startswith("page_"):
        try:
            return int(str(page_key).split("_")[1]) - 1
        except Exception:
            return 0
    return 0

def analyze_cell_for_absent(img: Image.Image):
    gray = np.array(img.convert("L"))
    h, w = gray.shape

    if h < 8 or w < 8:
        return {
            "is_absent": True,
            "reason": "too_small",
            "ink_ratio": 0.0,
            "max_row_ratio": 0.0,
            "bbox_w_ratio": 0.0,
            "bbox_h_ratio": 0.0
        }

    y1 = int(h * 0.16)
    y2 = int(h * 0.84)
    x1 = int(w * 0.10)
    x2 = int(w * 0.90)
    inner = gray[y1:y2, x1:x2]

    if inner.size == 0:
        return {
            "is_absent": True,
            "reason": "empty_inner",
            "ink_ratio": 0.0,
            "max_row_ratio": 0.0,
            "bbox_w_ratio": 0.0,
            "bbox_h_ratio": 0.0
        }

    dark = inner < 210
    ink_ratio = float(dark.mean())

    row_ratio = dark.mean(axis=1)
    col_ratio = dark.mean(axis=0)
    max_row_ratio = float(row_ratio.max()) if len(row_ratio) else 0.0

    ys, xs = np.where(dark)

    if len(xs) == 0:
        return {
            "is_absent": True,
            "reason": "no_dark_pixels",
            "ink_ratio": ink_ratio,
            "max_row_ratio": max_row_ratio,
            "bbox_w_ratio": 0.0,
            "bbox_h_ratio": 0.0
        }

    bbox_w = xs.max() - xs.min() + 1
    bbox_h = ys.max() - ys.min() + 1
    bbox_w_ratio = float(bbox_w / max(inner.shape[1], 1))
    bbox_h_ratio = float(bbox_h / max(inner.shape[0], 1))

    active_rows = float((row_ratio > 0.08).mean())
    active_cols = float((col_ratio > 0.08).mean())

    if ink_ratio < 0.045:
        return {
            "is_absent": True,
            "reason": "blank_low_ink",
            "ink_ratio": ink_ratio,
            "max_row_ratio": max_row_ratio,
            "bbox_w_ratio": bbox_w_ratio,
            "bbox_h_ratio": bbox_h_ratio
        }

    is_horizontal_dash = (
        bbox_w_ratio >= 0.45
        and bbox_h_ratio <= 0.42
        and active_rows <= 0.38
        and active_cols >= 0.35
        and max_row_ratio >= 0.28
        and ink_ratio <= 0.22
    )

    if is_horizontal_dash:
        return {
            "is_absent": True,
            "reason": "horizontal_dash",
            "ink_ratio": ink_ratio,
            "max_row_ratio": max_row_ratio,
            "bbox_w_ratio": bbox_w_ratio,
            "bbox_h_ratio": bbox_h_ratio
        }

    bin_img = (dark.astype(np.uint8) * 255)
    kernel_w = max(12, int(inner.shape[1] * 0.45))
    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    hor = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, hor_kernel)
    hor_ratio = float((hor > 0).mean())

    if hor_ratio >= 0.025 and bbox_h_ratio <= 0.50 and ink_ratio <= 0.25:
        return {
            "is_absent": True,
            "reason": "morph_horizontal_dash",
            "ink_ratio": ink_ratio,
            "max_row_ratio": max_row_ratio,
            "bbox_w_ratio": bbox_w_ratio,
            "bbox_h_ratio": bbox_h_ratio
        }

    return {
        "is_absent": False,
        "reason": "has_score_ink",
        "ink_ratio": ink_ratio,
        "max_row_ratio": max_row_ratio,
        "bbox_w_ratio": bbox_w_ratio,
        "bbox_h_ratio": bbox_h_ratio
    }

def predict_or_nan(img: Image.Image):
    info = analyze_cell_for_absent(img)
    if info["is_absent"]:
        return {"pred": "NaN", "conf": np.nan, "status": "NaN", "top3": [], **info}

    pred, conf, top3 = predict(img)
    status = "Review" if conf < REVIEW_THRESHOLD else "OK"
    return {"pred": pred, "conf": conf, "status": status, "top3": top3, **info}

def compute_gradcam(img: Image.Image):
    model.zero_grad()
    x = transform(img.convert("RGB")).unsqueeze(0).to(DEVICE)

    activations, gradients = [], []
    h1 = model.features[-1].register_forward_hook(lambda m, i, o: activations.append(o.detach()))
    h2 = model.features[-1].register_full_backward_hook(lambda m, gi, go: gradients.append(go[0].detach()))

    out = model(x)
    pred_idx = out.argmax(1).item()
    out[0, pred_idx].backward()

    h1.remove()
    h2.remove()

    weights = gradients[0].mean(dim=[2, 3], keepdim=True)
    cam = torch.relu((weights * activations[0]).sum(dim=1)).squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = np.array(Image.fromarray(cam).resize(img.size, Image.BILINEAR))

    heatmap = cm.jet(cam)[:, :, :3]
    arr = np.array(img.convert("RGB")) / 255.0
    overlay = np.clip(0.5 * arr + 0.5 * heatmap, 0, 1)

    return (overlay * 255).astype(np.uint8), idx2label[pred_idx]

def conf_color(v):
    try:
        if pd.isna(v):
            return "color:#1565c0;font-weight:700"
        if v >= 0.9:
            return "color:#2e7d32;font-weight:700"
        if v >= 0.7:
            return "color:#f57c00;font-weight:700"
        return "color:#c62828;font-weight:700"
    except Exception:
        return ""

def status_color(v):
    if v == "OK":
        return "color:#2e7d32;font-weight:700"
    if v == "Review":
        return "color:#f57c00;font-weight:700"
    if v == "NaN":
        return "color:#1565c0;font-weight:700"
    return ""

def is_absent_row_from_metadata(row):
    fields = ["Ground Truth", "ma_sv", "ho_ten", "ng_sinh", "ten_lop"]
    for f in fields:
        if f in row.index:
            val = str(row[f]).strip().lower()
            if val in ["nan", "none", "null", ""]:
                return True
    return False

def ok_symbol(row):
    gt = str(row["Ground Truth"]).strip().lower()
    pred = str(row["Đ.số dự đoán"]).strip()

    if gt in ["nan", "none", "null", ""]:
        return "✅" if pred == "NaN" else "⚠️"

    return "✅" if pred == str(row["Ground Truth"]) else "❌"

st.markdown("""
<div class="hero">
    <div class="badge">🎓 Đồ án chuyên ngành</div>
    <h1>ScoreVision – Nhận diện điểm số viết tay</h1>
    <p>EfficientNet-B0 · 41 class · Template-based crop · NaN rule cho ô vắng/gạch</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📊 Demo hoàn chỉnh – Phiếu 01",
    "🔍 Dự đoán thực tế – Upload PDF",
    "🖼️ Dự đoán đơn lẻ"
])

with tab1:
    st.markdown(
        '<div class="section-title">Phiếu điểm mẫu – Kết quả nhận diện đầy đủ</div>',
        unsafe_allow_html=True
    )

    df_print = pd.read_csv(BASE / "Test_Phieu_01" / "grade_sheet_printed_text_final.csv")
    df_print.columns = ["stt", "ma_sv", "ho_ten", "ng_sinh", "ten_lop"]

    df_labels = pd.read_csv(BASE / "Test_Phieu_01" / "external_test_labels.csv")

    preds, confs, statuses = [], [], []
    for _, r in df_labels.iterrows():
        out = predict_or_nan(Image.open(resolve_path(r["image_path"])).convert("RGB"))
        preds.append(out["pred"])
        confs.append(out["conf"])
        statuses.append(out["status"])

    df_labels["d_so_pred"] = preds
    df_labels["confidence"] = confs
    df_labels["status"] = statuses
    df_labels["label_str"] = df_labels["label"].apply(
        lambda x: "10" if str(x) == "10.0" else str(x)
    )

    df_result = df_print.copy()
    df_result["Đ.số dự đoán"] = df_labels["d_so_pred"].values
    df_result["Confidence"] = df_labels["confidence"].values
    df_result["Status"] = df_labels["status"].values
    df_result["Ground Truth"] = df_labels["label_str"].values

    absent_mask = df_result.apply(is_absent_row_from_metadata, axis=1)
    df_result.loc[absent_mask, "Đ.số dự đoán"] = "NaN"
    df_result.loc[absent_mask, "Confidence"] = np.nan
    df_result.loc[absent_mask, "Status"] = "NaN"

    df_result["Đúng/Sai"] = df_result.apply(ok_symbol, axis=1)

    valid_mask = ~absent_mask
    n_total = int(valid_mask.sum())
    n_correct = int((df_result.loc[valid_mask, "Đúng/Sai"] == "✅").sum())
    n_wrong = n_total - n_correct
    acc = n_correct / max(n_total, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f'<div class="metric-card"><div class="label">Số ô có GT</div><div class="value">{n_total}</div><div class="sub">không tính ô vắng</div></div>',
        unsafe_allow_html=True
    )
    c2.markdown(
        f'<div class="metric-card"><div class="label">Dự đoán đúng</div><div class="value" style="color:#2e7d32">{n_correct}</div><div class="sub">ô điểm</div></div>',
        unsafe_allow_html=True
    )
    c3.markdown(
        f'<div class="metric-card"><div class="label">Dự đoán sai</div><div class="value" style="color:#c62828">{n_wrong}</div><div class="sub">ô điểm</div></div>',
        unsafe_allow_html=True
    )
    c4.markdown(
        f'<div class="metric-card"><div class="label">Accuracy</div><div class="value">{acc:.1%}</div><div class="sub">external test</div></div>',
        unsafe_allow_html=True
    )

    col_table, col_img = st.columns([3, 2])

    with col_table:
        st.markdown('<div class="section-title">Bảng kết quả</div>', unsafe_allow_html=True)

        df_show = df_result.drop(columns=["Ground Truth"]).copy()
        df_show["Confidence"] = df_show["Confidence"].round(3)

        st.dataframe(df_show, height=480, use_container_width=True)

        st.download_button(
            "⬇️ Xuất kết quả CSV",
            df_show.to_csv(index=False).encode("utf-8-sig"),
            "phieu_01_result.csv",
            "text/csv",
            use_container_width=True
        )

    with col_img:
        st.markdown('<div class="section-title">Ảnh phiếu điểm</div>', unsafe_allow_html=True)

        for name in ["page_01.png", "page_02.png"]:
            p = BASE / "Test_Phieu_01" / name
            if p.exists():
                st.image(str(p), caption=name, use_container_width=True)

with tab2:
    st.markdown(
        '<div class="section-title">Upload phiếu điểm PDF → Tự động nhận diện Đ.số</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="info-box">📌 App dùng template-based cropping. Có rule NaN cho ô vắng/gạch. Nếu crop lệch, hãy đổi mapping page_01/page_02 sang đúng trang PDF.</div>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Chọn file PDF phiếu điểm",
        type=["pdf"],
        label_visibility="collapsed"
    )

    if uploaded:
        pages = pdf_to_images(uploaded.read(), dpi=200)
        st.success(f"✅ Đã load {len(pages)} trang")

        ref_w, ref_h = ref_size
        page_w, page_h = pages[0].size
        sx, sy = page_w / ref_w, page_h / ref_h

        st.markdown('<div class="section-title">Preview PDF đã upload</div>', unsafe_allow_html=True)

        page_tabs = st.tabs([f"Trang {i + 1}" for i in range(len(pages))])
        for i, t in enumerate(page_tabs):
            with t:
                st.image(
                    pages[i],
                    caption=f"Trang {i + 1} – size={pages[i].size}",
                    use_container_width=True
                )

        st.markdown('<div class="section-title">Ghép template crop với trang PDF</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="warn-box">Nếu STT 34 trở đi crop nhầm chữ in máy/vùng trắng, đổi page_02 sang đúng trang PDF chứa phần điểm còn lại. Nếu không dùng thì chọn Bỏ qua.</div>',
            unsafe_allow_html=True
        )

        page_options = ["Bỏ qua"] + [f"Trang {i + 1}" for i in range(len(pages))]
        page_mapping = {}
        map_cols = st.columns(min(max(len(boxes_tmpl), 1), 4))

        for j, page_key in enumerate(sorted(boxes_tmpl.keys())):
            default_i = page_key_to_index(page_key)
            default_select = default_i + 1 if default_i < len(pages) else 0

            with map_cols[j % len(map_cols)]:
                choice = st.selectbox(
                    f"{page_key} →",
                    page_options,
                    index=default_select,
                    key=f"map_{page_key}"
                )

            page_mapping[page_key] = None if choice == "Bỏ qua" else int(choice.replace("Trang ", "")) - 1

        rows, previews = [], []

        with st.spinner("Đang crop, kiểm tra NaN và nhận diện..."):
            for page_key, page_boxes in sorted(boxes_tmpl.items()):
                mapped_idx = page_mapping.get(page_key)

                if mapped_idx is None or mapped_idx >= len(pages):
                    continue

                page_img = pages[mapped_idx]

                for stt, box in page_boxes.items():
                    if not is_xyxy_box(box):
                        continue

                    crop = crop_cell(page_img, box, sx, sy)
                    out = predict_or_nan(crop)
                    top3 = out["top3"]

                    if len(top3) == 3:
                        top_text = [f"{top3[i][0]} ({top3[i][1]:.3f})" for i in range(3)]
                    else:
                        top_text = ["NaN", "NaN", "NaN"]

                    rows.append({
                        "STT": int(stt),
                        "Template page": page_key,
                        "PDF page": mapped_idx + 1,
                        "Đ.số dự đoán": out["pred"],
                        "Confidence": np.nan if pd.isna(out["conf"]) else round(out["conf"], 3),
                        "Status": out["status"],
                        "Reason": out["reason"],
                        "Ink ratio": round(out["ink_ratio"], 4),
                        "Top-1": top_text[0],
                        "Top-2": top_text[1],
                        "Top-3": top_text[2]
                    })

                    previews.append({
                        "stt": int(stt),
                        "pdf_page": mapped_idx + 1,
                        "img": crop,
                        "pred": out["pred"],
                        "conf": out["conf"],
                        "status": out["status"],
                        "reason": out["reason"]
                    })

        if not rows:
            st.error("Không crop được ô điểm nào. Hãy kiểm tra JSON box hoặc mapping trang PDF.")
        else:
            df_pred = pd.DataFrame(rows).sort_values("STT").reset_index(drop=True)

            n_ok = int((df_pred["Status"] == "OK").sum())
            n_review = int((df_pred["Status"] == "Review").sum())
            n_nan = int((df_pred["Status"] == "NaN").sum())

            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(
                f'<div class="metric-card"><div class="label">Tổng ô crop</div><div class="value">{len(df_pred)}</div><div class="sub">theo template</div></div>',
                unsafe_allow_html=True
            )
            c2.markdown(
                f'<div class="metric-card"><div class="label">OK</div><div class="value" style="color:#2e7d32">{n_ok}</div><div class="sub">conf ≥ {REVIEW_THRESHOLD}</div></div>',
                unsafe_allow_html=True
            )
            c3.markdown(
                f'<div class="metric-card"><div class="label">Review</div><div class="value" style="color:#f57c00">{n_review}</div><div class="sub">confidence thấp</div></div>',
                unsafe_allow_html=True
            )
            c4.markdown(
                f'<div class="metric-card"><div class="label">NaN</div><div class="value" style="color:#1565c0">{n_nan}</div><div class="sub">ô vắng/gạch</div></div>',
                unsafe_allow_html=True
            )

            try:
                styled = df_pred.style.map(conf_color, subset=["Confidence"]).map(status_color, subset=["Status"])
            except Exception:
                styled = df_pred.style.applymap(conf_color, subset=["Confidence"]).applymap(status_color, subset=["Status"])

            st.dataframe(styled, height=430, use_container_width=True)

            st.download_button(
                "⬇️ Xuất CSV",
                df_pred.to_csv(index=False).encode("utf-8-sig"),
                "phieu_pred.csv",
                "text/csv",
                use_container_width=True
            )

            st.markdown('<div class="section-title">Các ô điểm đã crop</div>', unsafe_allow_html=True)

            cols = st.columns(10)
            for i, item in enumerate(sorted(previews, key=lambda x: x["stt"])):
                conf_text = "NaN" if item["status"] == "NaN" or pd.isna(item["conf"]) else f"{item['conf']:.0%}"

                cols[i % 10].image(
                    item["img"],
                    caption=f"{item['stt']} | T{item['pdf_page']}: {item['pred']} ({conf_text})\n{item['status']} | {item['reason']}",
                    use_container_width=True
                )

            review_df = df_pred[df_pred["Status"].isin(["Review", "NaN"])]

            if len(review_df) > 0:
                st.markdown('<div class="section-title">Các ô cần review</div>', unsafe_allow_html=True)
                st.dataframe(review_df, use_container_width=True)

    else:
        st.markdown(
            '<div style="text-align:center;padding:60px;color:#adb5bd;border:2px dashed #e0e4ef;border-radius:16px;margin-top:20px"><div style="font-size:3rem">📄</div><b>Kéo thả hoặc chọn file PDF phiếu điểm</b><br>Hỗ trợ phiếu điểm cùng template với phiếu 01</div>',
            unsafe_allow_html=True
        )

with tab3:
    st.markdown(
        '<div class="section-title">Upload ảnh ô điểm bất kỳ để dự đoán</div>',
        unsafe_allow_html=True
    )

    img_file = st.file_uploader(
        "Chọn ảnh ô điểm (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed"
    )

    if img_file:
        img = Image.open(img_file).convert("RGB")
        out = predict_or_nan(img)

        col1, col2, col3 = st.columns([1, 1, 1.2])

        with col1:
            st.markdown('<div class="section-title">Ảnh gốc</div>', unsafe_allow_html=True)
            st.image(img, use_container_width=True)

        with col2:
            st.markdown('<div class="section-title">Grad-CAM / Rule NaN</div>', unsafe_allow_html=True)

            if out["status"] == "NaN":
                st.image(img, caption=f"NaN rule: {out['reason']}", use_container_width=True)
                st.caption("Ô vắng/gạch không chạy Grad-CAM vì không đưa vào model classifier.")
            else:
                overlay, _ = compute_gradcam(img)
                st.image(Image.fromarray(overlay), use_container_width=True)
                st.caption("Màu đỏ = vùng ảnh hưởng nhiều nhất đến dự đoán")

        with col3:
            st.markdown('<div class="section-title">Kết quả dự đoán</div>', unsafe_allow_html=True)

            conf_html = "Rule-based" if out["status"] == "NaN" else f"{out['conf']:.1%}"

            st.markdown(
                f'<div class="pred-box"><div class="score">{out["pred"]}</div><div>Status: <b>{out["status"]}</b> · Confidence: <b>{conf_html}</b></div></div>',
                unsafe_allow_html=True
            )

            st.write("**Thông tin rule:**")
            st.write({
                "reason": out["reason"],
                "ink_ratio": round(out["ink_ratio"], 4),
                "max_row_ratio": round(out["max_row_ratio"], 4),
                "bbox_w_ratio": round(out["bbox_w_ratio"], 4),
                "bbox_h_ratio": round(out["bbox_h_ratio"], 4)
            })

            if out["status"] != "NaN":
                st.markdown("**Top-3 predictions:**")

                for label, prob in out["top3"]:
                    st.markdown(
                        f'<div class="bar-row"><div class="bar-label">{label}</div><div class="bar-track"><div class="bar-fill" style="width:{int(prob * 100)}%"></div></div><div class="bar-pct">{prob:.1%}</div></div>',
                        unsafe_allow_html=True
                    )

    else:
        st.markdown(
            '<div style="text-align:center;padding:80px;color:#adb5bd;border:2px dashed #e0e4ef;border-radius:16px;margin-top:20px"><div style="font-size:3rem">🖼️</div><b>Upload ảnh ô điểm viết tay</b><br>PNG, JPG · Kích thước bất kỳ</div>',
            unsafe_allow_html=True
        )

st.markdown(
    '<div class="footer">ScoreVision · EfficientNet-B0 · 41 class · 205,000 synthetic samples · Template crop + NaN rule</div>',
    unsafe_allow_html=True
)

# Run:
# python -m streamlit run streamlit_app.py
