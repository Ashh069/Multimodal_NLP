# Phase 8 demo engine: C1 concatenation fusion (seed 42) over frozen DistilBERT + ResNet-50.
import os, re, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from html import escape
from PIL import Image
from matplotlib import cm
from transformers import AutoTokenizer, AutoModel
from torchvision import models, transforms

BASE = os.environ.get("FAKEDDIT_BASE", "/content/drive/MyDrive/nlp project!/fakeddit_work")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN, D, MAX_SIDE, MIN_SIDE, TRAIN_MIN_SIDE, TARGET = 48, 256, 320, 32, 120, 0.90
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EVAL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
VIEW_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
DISCLAIMER = ("Research demo (CSET 346). The model was trained on Fakeddit, where REAL/FAKE labels come from the Reddit community a post "
              "was collected from, not from fact-checking. It does NOT verify whether a claim is true, does NOT detect AI-generated or "
              "deepfake media, and a heatmap is NOT evidence that an image was manipulated. UNCERTAIN means the model's confidence is below "
              "a threshold set on validation data; it is a system decision, not a dataset label. Confident outputs can still be wrong "
              "(198 of 2,986 test posts were confident errors). Do not use it to judge real people or to moderate content.")
sig = lambda z: 1.0 / (1.0 + np.exp(-z))

def mlp_head(inp): return nn.Sequential(nn.Dropout(0.3), nn.Linear(inp, D), nn.GELU(), nn.Dropout(0.3), nn.Linear(D, 2))
class C1Concat(nn.Module):                      # identical to Phase 5
    def __init__(s):
        super().__init__()
        s.tproj = nn.Sequential(nn.Linear(768, D), nn.LayerNorm(D)); s.iproj = nn.Sequential(nn.Linear(2048, D), nn.LayerNorm(D))
        s.null_t, s.null_i = nn.Parameter(torch.zeros(D)), nn.Parameter(torch.zeros(D)); s.head = mlp_head(2 * D)
    def forward(s, b, dt=None, di=None):
        t, i = s.tproj(b["tp"]), s.iproj(b["ip"])
        if dt is not None: t = torch.where(dt[:, None], s.null_t.expand_as(t), t)
        if di is not None: i = torch.where(di[:, None], s.null_i.expand_as(i), i)
        return s.head(torch.cat([t, i], 1))

def clean_text(s):
    s = "" if s is None else str(s)
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()

def prep_image(x):
    if x is None or (isinstance(x, str) and not x.strip()): return None, None
    try:
        im = x if isinstance(x, Image.Image) else Image.open(x)
        im.load(); im = im.convert("RGB")
    except Exception as e:
        return None, f"The uploaded file could not be read as an image ({type(e).__name__}), so it was ignored."
    if min(im.size) < MIN_SIDE:
        return None, f"The image is too small ({im.width}x{im.height} px; minimum {MIN_SIDE} px), so it was ignored."
    s = MAX_SIDE / max(im.size)
    if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return im, None

def region(cam):
    c = cam.cpu().numpy(); w = c / (c.sum() + 1e-8); ys, xs = np.mgrid[0:7, 0:7]
    cy, cx = (w * ys).sum(), (w * xs).sum()
    v = "upper" if cy < 2.33 else "lower" if cy > 4.67 else "middle"; h = "left" if cx < 2.33 else "right" if cx > 4.67 else "centre"
    return f"{v}-{h}", float(np.sort(w.ravel())[::-1][:10].sum())

def overlay(im, cam):
    base = np.asarray(VIEW_TF(im)).astype(np.float32) / 255
    hm = F.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return (np.clip(0.55 * base + 0.45 * cm.jet(hm)[..., :3], 0, 1) * 255).astype(np.uint8)

class Engine:
    def __init__(s, use_clip=True):
        s.tok = AutoTokenizer.from_pretrained(f"{BASE}/checkpoints/phase4/text_distilbert/tokenizer")
        assert s.tok.get_vocab() == AutoTokenizer.from_pretrained("distilbert-base-uncased").get_vocab(), "tokenizer mismatch"
        s.bert = AutoModel.from_pretrained("distilbert-base-uncased").to(DEV).eval()
        rn = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        s.cnn = nn.Sequential(*list(rn.children())[:-2]).to(DEV).eval()
        s.c1 = C1Concat().to(DEV); s.c1.load_state_dict(torch.load(f"{BASE}/checkpoints/phase5/C1_concat_s42.pt", map_location=DEV)); s.c1.eval()
        for p in list(s.bert.parameters()) + list(s.cnn.parameters()) + list(s.c1.parameters()): p.requires_grad_(False)
        s.W = s.bert.embeddings.word_embeddings
        s.special = {s.tok.cls_token_id, s.tok.sep_token_id, s.tok.pad_token_id}
        s.cal = s._calibrate()
        s.clip = None
        if use_clip:
            from transformers import CLIPModel, CLIPProcessor
            s.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
            s.cproc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            s.clip_low = json.load(open(f"{BASE}/results/phase6/mismatch_signals.json"))["clip_low_threshold_valREAL_p10"]

    def fuse_z(s, tp, ip, dt, di):
        B = tp.shape[0]
        lo = s.c1({"tp": tp, "ip": ip}, torch.full((B,), dt, device=DEV), torch.full((B,), di, device=DEV))
        return lo[:, 1] - lo[:, 0]

    def _calibrate(s):
        F5 = f"{BASE}/features/phase5"
        tp = torch.from_numpy(np.load(f"{F5}/val_text_pool.npy")).float().to(DEV)
        ip = torch.from_numpy(np.load(f"{F5}/val_img_pool.npy")).float().to(DEV)
        y = pd.read_csv(f"{BASE}/processed/val.csv", usecols=["label"]).label.values
        out = {}
        for mode, dt, di in [("text+image", False, False), ("text only", False, True), ("image only", True, False)]:
            with torch.no_grad(): z = s.fuse_z(tp, ip, dt, di).cpu().numpy()
            Ts = np.round(np.arange(0.5, 3.0001, 0.01), 2)
            nll = [-np.mean(y * np.log(np.clip(sig(z / t), 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - sig(z / t), 1e-7, 1))) for t in Ts]
            T = float(Ts[int(np.argmin(nll))]); p = sig(z / T); c = np.maximum(p, 1 - p); ok = (p >= .5) == y; tau = None
            for t in np.round(np.arange(0.50, 0.995, 0.005), 3):
                m = c >= t
                if m.sum() >= 50 and ok[m].mean() >= TARGET: tau = float(t); break
            m = (c >= tau) if tau is not None else np.zeros(len(y), bool)
            out[mode] = {"T": T, "tau": tau, "val_accuracy_all": float(ok.mean()), "val_coverage": float(m.mean()),
                         "val_selective_accuracy": float(ok[m].mean()) if m.any() else None}
        pol = json.load(open(f"{BASE}/results/phase6/uncertainty_policy.json"))
        out["phase6_check"] = {"T": pol["calibration"]["T"], "tau": pol["selective"]["tau"],
                               "matches": out["text+image"]["T"] == pol["calibration"]["T"] and out["text+image"]["tau"] == pol["selective"]["tau"]}
        return out

    def tpool(s, am, ids=None, emb=None):
        h = (s.bert(input_ids=ids, attention_mask=am) if emb is None else s.bert(inputs_embeds=emb, attention_mask=am)).last_hidden_state
        m = am[..., None].float(); return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def ig_text(s, ids, am, ip, di, steps=32):
        special = (ids == s.tok.cls_token_id) | (ids == s.tok.sep_token_id) | (am == 0)
        x = s.W(ids).detach(); b = s.W(torch.where(special, ids, torch.full_like(ids, s.tok.pad_token_id))).detach(); tot = torch.zeros_like(x)
        for k in range(steps):
            xi = (b + (k + 0.5) / steps * (x - b)).requires_grad_(True)
            g, = torch.autograd.grad(s.fuse_z(s.tpool(am, emb=xi), ip, False, di).sum(), xi); tot += g
        return (((x - b) * tot / steps).sum(-1) * (~special)).detach()

    def gradcam(s, x, tp, sign, dt):
        g = s.cnn(x).detach().requires_grad_(True)
        f = s.fuse_z(tp, g.mean((2, 3)), dt, False) * sign
        grad, = torch.autograd.grad(f.sum(), g)
        cam = F.relu((grad.mean((2, 3), keepdim=True) * g).sum(1))
        return (cam / (cam.flatten(1).amax(1)[:, None, None] + 1e-8)).detach()[0]

    def merge_words(s, ids, attr, am):
        words = []
        for t, i, a, mk in zip(s.tok.convert_ids_to_tokens(ids.tolist()), ids.tolist(), attr.tolist(), am.tolist()):
            if not mk or i in s.special: continue
            if t.startswith("##") and words: words[-1][0] += t[2:]; words[-1][1] += a
            else: words.append([t, a])
        return [(w, float(a)) for w, a in words]

    def analyze(s, text, image):
        notes = []
        try:
            raw = "" if text is None else str(text); clean = clean_text(raw)
            if raw.strip() and not clean:
                notes.append("The text contained no usable English letters or digits after cleaning (the model was trained on lower-case, "
                             "punctuation-free titles), so it was treated as missing.")
            im, err = prep_image(image)
            if err: notes.append(err)
            has_t, has_i = bool(clean), im is not None
            if not has_t and not has_i:
                return {"status": "error", "notes": notes,
                        "message": "Please provide a headline/caption, a valid image, or both. " + " ".join(notes)}
            mode = "text+image" if has_t and has_i else ("text only" if has_t else "image only")
            dt, di = not has_t, not has_i
            if mode != "text+image":
                notes.append(f"Only one modality was available. The model used its learned 'missing {'image' if has_t else 'text'}' embedding "
                             "(trained with modality dropout), with a confidence threshold for this mode set on validation data.")
            ids = am = x = None
            if has_t:
                e = s.tok([clean], truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt").to(DEV)
                ids, am = e["input_ids"], e["attention_mask"]
                if len(s.tok(clean)["input_ids"]) > MAX_LEN: notes.append(f"The text is longer than {MAX_LEN} tokens; only the first {MAX_LEN} were used.")
            if has_i:
                if min(im.size) < TRAIN_MIN_SIDE: notes.append(f"The image is smaller than the {TRAIN_MIN_SIDE}-px minimum used in training; the result may be less reliable.")
                x = EVAL_TF(im)[None].to(DEV)
            with torch.no_grad():
                tp = s.tpool(am, ids=ids) if has_t else torch.zeros(1, 768, device=DEV)
                ip = s.cnn(x).mean((2, 3)) if has_i else torch.zeros(1, 2048, device=DEV)
                z = float(s.fuse_z(tp, ip, dt, di)[0])
                if mode == "text+image":
                    z_tv, z_iv = float(s.fuse_z(tp, ip, False, True)[0]), float(s.fuse_z(tp, ip, True, False)[0])
            c = s.cal[mode]; p = float(sig(z / c["T"])); conf = max(p, 1 - p)
            dec = "UNCERTAIN" if (c["tau"] is None or conf < c["tau"]) else ("FAKE" if p >= .5 else "REAL")
            sign = 1.0 if z >= 0 else -1.0
            r = {"status": "ok", "mode": mode, "modalities_used": mode, "text_used": clean if has_t else None, "decision": dec,
                 "p_fake": p, "confidence": conf, "tau": c["tau"], "T": c["T"], "notes": notes,
                 "text_toward_FAKE": [], "text_toward_REAL": [], "words_html": "", "heatmap": None, "image_region": None,
                 "p_fake_text_only_view": None, "p_fake_image_only_view": None, "views_disagree": None, "clip_similarity": None, "clip_low_similarity": None}
            if has_t:
                words = s.merge_words(ids[0], s.ig_text(ids, am, ip, di)[0], am[0])
                r["text_toward_FAKE"] = [w for w, a in sorted(words, key=lambda q: -q[1]) if a > 0][:3]
                r["text_toward_REAL"] = [w for w, a in sorted(words, key=lambda q: q[1]) if a < 0][:3]
                mx = max([abs(a) for _, a in words] + [1e-6])
                r["words_html"] = ("<div style='line-height:2'>" + " ".join(
                    f"<span style='background:rgba({'220,40,40' if a > 0 else '40,90,220'},{abs(a) / mx:.2f});padding:2px 4px;border-radius:3px'>{escape(w)}</span>"
                    for w, a in words) + "</div><small>red = pushes toward FAKE, blue = toward REAL (Integrated Gradients)</small>")
            if has_i:
                cam = s.gradcam(x, tp, sign, dt); r["heatmap"] = overlay(im, cam); reg, conc = region(cam)
                r["image_region"] = f"{reg} (top-10 of 49 cells hold {conc:.0%} of the map)"
            if mode == "text+image":
                r["p_fake_text_only_view"] = float(sig(z_tv / s.cal["text only"]["T"])); r["p_fake_image_only_view"] = float(sig(z_iv / s.cal["image only"]["T"]))
                r["views_disagree"] = (r["p_fake_text_only_view"] >= .5) != (r["p_fake_image_only_view"] >= .5)
                if s.clip is not None:
                    with torch.no_grad():
                        o = s.clip(**s.cproc(text=[clean], images=[im], return_tensors="pt", padding=True, truncation=True).to(DEV))
                        cs = float((F.normalize(o.image_embeds, dim=-1) * F.normalize(o.text_embeds, dim=-1)).sum())
                    r["clip_similarity"], r["clip_low_similarity"] = cs, cs < s.clip_low
            parts = [f"Decision: {dec} (calibrated P(FAKE) = {p:.2f}, confidence {conf:.2f}; threshold for '{mode}' = {c['tau']})."]
            if dec == "UNCERTAIN": parts.append("The confidence is below the threshold, so the system declines to give a label; in validation, predictions this unconfident were much less reliable.")
            if has_t: parts.append(f"Title words pushing toward FAKE: {', '.join(r['text_toward_FAKE']) or 'none'}; toward REAL: {', '.join(r['text_toward_REAL']) or 'none'}.")
            if has_i: parts.append(f"The image heatmap (Grad-CAM, for the leaning class) concentrates in the {reg}.")
            if mode == "text+image":
                parts.append(f"Text-only view P(FAKE) = {r['p_fake_text_only_view']:.2f}, image-only view = {r['p_fake_image_only_view']:.2f}; the two views "
                             f"{'DISAGREE, which in testing came with lower accuracy' if r['views_disagree'] else 'agree'}.")
                if r["clip_similarity"] is not None:
                    parts.append(f"CLIP image-title similarity {r['clip_similarity']:.2f} ({'below' if r['clip_low_similarity'] else 'within'} the typical range of REAL posts); "
                                 "this is a weak semantic-match flag only and did not identify Fakeddit 'false connection' posts in our tests.")
            parts.append("These are signals about the model's behaviour on Fakeddit-style posts, not verification of the claim or evidence of image manipulation.")
            r["explanation"] = " ".join(parts)
            return r
        except Exception as e:
            return {"status": "error", "notes": notes, "message": f"Unexpected error during analysis ({type(e).__name__}: {e}). No prediction was made."}
