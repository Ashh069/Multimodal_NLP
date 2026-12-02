import gradio as gr
from demo_core import DISCLAIMER

def build_ui(eng, examples=None):
    def run(text, image):
        try:
            r = eng.analyze(text, image)
        except Exception as e:
            r = {"status": "error", "message": f"Unexpected error ({type(e).__name__}). No prediction was made.", "notes": []}
        if r["status"] != "ok":
            return f"### ⚠️ No prediction\n{r['message']}", None, None, "", "", {k: v for k, v in r.items()}
        badge = {"REAL": "🟢 REAL", "FAKE": "🔴 FAKE", "UNCERTAIN": "🟡 UNCERTAIN"}[r["decision"]]
        head = f"## {badge}\n**Confidence:** {r['confidence']:.2f} (threshold {r['tau']}) · **Modalities used:** {r['mode']}"
        if r["decision"] == "UNCERTAIN":
            head += "\n\n> The model is not confident enough to give a label. UNCERTAIN is a system decision, not a Fakeddit label."
        if r["notes"]: head += "\n\n" + "\n".join(f"- ℹ️ {n}" for n in r["notes"])
        raw = {k: v for k, v in r.items() if k not in ("heatmap", "words_html")}
        return head, {"FAKE": r["p_fake"], "REAL": 1 - r["p_fake"]}, r["heatmap"], r["words_html"] or "<i>No text provided.</i>", r["explanation"], raw

    with gr.Blocks(title="Multimodal misinformation classifier (research demo)") as demo:
        gr.Markdown("# Multimodal misinformation classifier: research demo\nC1 concatenation fusion (frozen DistilBERT + ResNet-50), trained on a Fakeddit subset. "
                    "Outputs REAL, FAKE or UNCERTAIN with evidence.")
        gr.Markdown(f"**Disclaimer.** {DISCLAIMER}")
        with gr.Row():
            with gr.Column(scale=1):
                txt = gr.Textbox(label="Headline or caption", lines=2, placeholder="e.g. a Reddit-style post title")
                img = gr.Image(type="filepath", label="Image (optional)")
                btn = gr.Button("Analyze", variant="primary")
                if examples: gr.Examples(examples=examples, inputs=[txt, img], label="Real test-set examples")
            with gr.Column(scale=1):
                out_dec = gr.Markdown(); out_prob = gr.Label(label="Calibrated probabilities")
                out_heat = gr.Image(label="Image evidence: Grad-CAM heatmap (where the model looked; NOT proof of manipulation)")
                out_words = gr.HTML(label="Text evidence"); out_expl = gr.Markdown(); out_raw = gr.JSON(label="Full output")
        btn.click(run, [txt, img], [out_dec, out_prob, out_heat, out_words, out_expl, out_raw])
    return demo
