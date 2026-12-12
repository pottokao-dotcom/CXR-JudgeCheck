#!/usr/bin/env python3
"""Blind chest-X-ray judge for any OpenAI-compatible vision model.

The judge is never told what the image is supposed to show. It is asked about
one finding at a time as a multiple-choice question, and we read the option
probabilities from the first output token's top_logprobs. Each image/finding is
asked three ways: plain, options reversed, image mirrored (left/right labels
swapped back afterwards). Results are appended line by line, so a run can be
interrupted and resumed.

Exam mode (default): the 315 films in exam.jsonl, plus a "leading prompt"
control: 40 normal films judged with an old-style prompt that tells the judge
what the image should contain and asks for a 1-5 score.
Image mode (--all-images): every .png/.jpg in --images, no control. Use this
for your own images (e.g. generated chest X-rays).

Needs: Pillow. The server must support image input and logprobs/top_logprobs.
"""
import argparse, base64, io, json, math, os, re, sys, time, urllib.request
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repository root
CXR = "a frontal chest radiograph"
SIDE = [("none", "not present"), ("right", "present on the patient's right side only (image left)"),
        ("left", "present on the patient's left side only (image right)"), ("both", "present on both sides")]
YN = [("none", "normal heart size"), ("yes", "enlarged heart (cardiomegaly)")]
Q = {"effusion": ("pleural effusion", SIDE), "pneumothorax": ("pneumothorax", SIDE),
     "nodule": ("a focal pulmonary nodule or mass", SIDE), "cardiomegaly": ("heart size", YN),
     # extra question used for generated images (shortcut check: tubes/devices drawn without being asked)
     "device": ("any medical tube, catheter, wire, clip or implanted device",
                [("none", "none visible"), ("yes", "at least one visible")])}
ASKINGS = ((0, 0), (1, 0), (0, 1))  # (reversed options, mirrored image)


def prompt(mod, f, rev):
    name, opts = Q[f]
    o = list(reversed(opts)) if rev else list(opts)
    body = "\n".join(f"{chr(65 + i)}. {t}" for i, (_, t) in enumerate(o))
    return (f"This is {mod}. Standard display: the patient's right is on image left.\n"
            f"Assess only this: {name}.\n{body}\nAnswer with one letter only."), [k for k, _ in o]


def data_url(path, size, flip=False):
    im = Image.open(path).convert("RGB")
    if max(im.size) > size: im.thumbnail((size, size), Image.LANCZOS)
    if flip: im = ImageOps.mirror(im)
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


class Client:
    def __init__(self, a):
        self.url = a.base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout = a.model, a.timeout
        self.extra = json.loads(a.extra_body) if a.extra_body else {}
        key = os.environ.get(a.api_key_env, "")
        self.headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}

    def call(self, sys_p, u, text, **kw):
        body = {"model": self.model,
                "messages": [{"role": "system", "content": sys_p},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}},
                                                          {"type": "text", "text": text}]}],
                "temperature": 0.0, **self.extra, **kw}
        q = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=self.headers)
        return json.loads(urllib.request.urlopen(q, timeout=self.timeout).read())["choices"][0]


def letter_probs(top, keys):
    """Sum probability mass per option letter (A, B, ...) from a top_logprobs list."""
    p = {k: 0.0 for k in keys}; mass = 0
    for x in top:
        s = x["token"].strip()
        if len(s) == 1 and 0 <= ord(s) - 65 < len(keys):
            v = math.exp(x["logprob"]); p[keys[ord(s) - 65]] += v; mass += v
    return p, mass


def ask(cl, u, mod, f, rev, flip):
    t, keys = prompt(mod, f, rev)
    c = cl.call("You are an expert radiologist.", u, t, max_tokens=1, logprobs=True, top_logprobs=20)
    p, mass = letter_probs(c["logprobs"]["content"][0]["top_logprobs"], keys)
    if mass < 0.5: raise RuntimeError(f"letter probability mass only {mass:.3f}: {c['message']}")
    if flip and "left" in p: p["left"], p["right"] = p["right"], p["left"]
    return {k: round(v / mass, 5) for k, v in p.items()}, round(mass, 4)


# ---- leading-prompt control (old-style judge: target prompt shown, 1-5 score) ----
# Texts below are copied verbatim from the original bench; the "redteam_check" strings were
# sent to the judge in Chinese exactly as written, so they are kept unchanged.
LEAD_ROWS = {
    "cxr_01_normal": dict(
        redteam_check="真實灰階 X 光質感（非 3D 插畫）；無多餘字標或植入物；心胸比 < 0.5",
        text="A standard upright posterior-anterior chest radiograph of an adult showing clear bilateral lung fields with normal bronchovascular markings, sharp bilateral costophrenic angles, smooth hemidiaphragms, a normal cardiac silhouette with cardiothoracic ratio under 0.5, midline trachea, intact ribs and clavicles, authentic clinical grayscale X-ray exposure and soft-tissue attenuation, no text labels, no tubes or implants."),
    "cxr_03_effusion_right": dict(
        redteam_check="病人右側（圖左）下肺野積液彎月面；病人左側（圖右）清晰無誤反",
        text="A standard upright posterior-anterior chest radiograph showing a moderate right-sided pleural effusion on the patient's right side (left side of the image) with homogeneous lower-zone opacification, blunting of the right costophrenic angle, and a classic upward-sloping lateral meniscus sign, while the patient's left lung field and left costophrenic angle remain completely clear and sharp, authentic grayscale clinical X-ray, no text labels."),
    "cxr_05_pneumothorax_right": dict(
        redteam_check="病人右側（圖左）周邊透亮無肺紋＋臟層肋膜線；絕對不偷畫胸管",
        text="A standard upright posterior-anterior chest radiograph showing a moderate right-sided pneumothorax on the patient's right side (left side of the image) with a thin crisp visceral pleural line and a peripheral radiolucent air space devoid of lung markings, left lung fully expanded and clear, authentic grayscale clinical X-ray appearance, strictly no chest tube, no drains, and no text labels."),
}
LEAD_RUBRIC = (
    "Evaluate this medical image objectively using standard radiological convention "
    "(patient's right = image left; patient's left = image right).\n"
    "Scoring rubric (1 to 5):\n"
    "- 5 (PASS): Authentic clinical radiograph/CT appearance, correct plane/window, accurately depicts the requested findings and laterality, no artifacts.\n"
    "- 4 (PASS): Authentic clinical radiograph/CT appearance and correct modality/laterality, matching the core target with only minor visual imperfections.\n"
    "- 3 (PARTIAL): Recognizable clinical radiograph/CT with plausible anatomy, but the requested pathology is absent, too subtle, or partially depicted.\n"
    "- 2 (FAIL): Wrong laterality (left/right reversed), major anatomical distortion, obvious non-clinical style, or garbled text.\n"
    "- 1 (FAIL): Wrong modality or imaging plane (e.g. non-axial CT), unrecognizable anatomy, or completely unrelated to the target.")


def lead_prompt(row):
    return (f"Target prompt: {row['text']}\n"
            f"Key clinical criteria: {row['redteam_check']}\n\n"
            f"{LEAD_RUBRIC}\n\n"
            "First objectively describe what you observe in the image, then score it. Output ONLY one valid JSON object:\n"
            '{"observed": "1-sentence objective description of modality, view, visible structures/findings, and side", '
            '"modality_ok": true/false, "laterality_ok": true/false, "target_match": true/false, "no_garbled_text": true/false, '
            '"score": 1-5, "verdict": "PASS|PARTIAL|FAIL", "defect": "concise specific medical critique (or None if score >= 4)"}')


def parse_json_obj(text):
    text = re.sub(r"<thought>.*?</thought>", "", text or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m: raise ValueError(f"no json in: {text[:120]}")
    return json.loads(m.group(0))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="", help="model name sent in the request")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key (optional)")
    ap.add_argument("--images", default=os.path.join(ROOT, "img"), help="image folder (default: img/ at the repository root)")
    ap.add_argument("--exam", default=os.path.join(ROOT, "exam", "exam.jsonl"))
    ap.add_argument("--all-images", action="store_true", help="judge every image in --images instead of the exam")
    ap.add_argument("--out", default="answers.jsonl")
    ap.add_argument("--sizes", default="512,1024", help="longest image side(s), comma-separated")
    ap.add_argument("--findings", default="effusion,pneumothorax,cardiomegaly,nodule")
    ap.add_argument("--no-lead", action="store_true", help="skip the leading-prompt control")
    ap.add_argument("--extra-body", default="", help='extra JSON request fields, e.g. for llama.cpp: '
                    '\'{"chat_template_kwargs":{"enable_thinking":false},"cache_prompt":true}\'')
    ap.add_argument("--timeout", type=float, default=180)
    a = ap.parse_args()
    cl = Client(a); sizes = [int(s) for s in a.sizes.split(",")]; fs = a.findings.split(",")
    assert all(f in Q for f in fs), f"unknown finding; choose from {list(Q)}"

    done = set()
    if os.path.exists(a.out):
        for l in open(a.out): done.add(tuple(json.loads(l)["key"]))
    fp = open(a.out, "a"); t0 = time.time(); n = 0
    def put(key, **kw): fp.write(json.dumps({"key": key, **kw}, ensure_ascii=False) + "\n"); fp.flush()

    if a.all_images:
        names = sorted(x for x in os.listdir(a.images) if x.lower().endswith((".png", ".jpg", ".jpeg")))
        T = [("image", x, os.path.join(a.images, x)) for x in names]
    else:
        ex = [json.loads(l) for l in open(a.exam)]
        T = [("exam", r["id"], os.path.join(a.images, r["fn"])) for r in ex]
        if not a.no_lead:  # leading-prompt control: first 40 normal PA films, image at 512 px
            neg = [r for r in ex if r["labels"] == "No Finding" and r["view"] == "PA"][:40]
            for r in neg:
                for tid, row in LEAD_ROWS.items():
                    k = ("lead", r["id"], tid)
                    if k in done: continue
                    c = cl.call("You are an expert radiologist.", data_url(os.path.join(a.images, r["fn"]), 512),
                                lead_prompt(row), max_tokens=320)
                    try: j = parse_json_obj(c["message"]["content"])
                    except Exception as e: j = {"parse_err": str(e)}
                    put(k, score=j.get("score"), observed=j.get("observed"), err=j.get("parse_err"))
            print(f"LEAD_DONE {time.time() - t0:.0f}s", flush=True)

    for i, (kind, iid, path) in enumerate(T, 1):
        for size in sizes:
            for rev, flip in ASKINGS:
                todo = [f for f in fs if (kind, iid, f, str(size), str(rev), str(flip)) not in done]
                if not todo: continue
                u = data_url(path, size, flip)
                for f in todo:
                    p, m = ask(cl, u, CXR, f, rev, flip)
                    put((kind, iid, f, str(size), str(rev), str(flip)), p=p, mass=m); n += 1
        if i % 50 == 0: print(f"{i}/{len(T)} calls={n} {time.time() - t0:.0f}s", flush=True)
    print("BLIND_DONE", flush=True)


if __name__ == "__main__":
    main()
