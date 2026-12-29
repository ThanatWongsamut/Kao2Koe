"""Loopback-only Gradio preview and named inference endpoints."""
import os
import tempfile
from pathlib import Path

from .studio import DIRECTIONS


def build(studio):
    import gradio as gr
    import soundfile as sf

    def clip(path):
        samples, rate = sf.read(path, dtype="int16")
        return rate, samples

    def saved():
        return [(f"{name} · {key[:8]}", key) for key, name in studio.identities().items()]

    def refresh():
        return gr.Dropdown(choices=saved(), value=None)

    def cast(portrait, sheet, language):
        try:
            voices = studio.cast(portrait, sheet)
            labels = [(f"{i} · {DIRECTIONS[v][0]} ({v})", v) for i, v in enumerate(voices, 1)]
            return (gr.Radio(choices=labels, value=voices[0]), studio.config["lines"][language],
                    *[clip(studio.audition(v, language)) for v in voices])
        except (ValueError, KeyError) as exc:
            raise gr.Error(str(exc)) from exc

    def save(voice, name):
        try:
            key = studio.save(voice, name)
            return gr.Dropdown(choices=saved(), value=key), key
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def speak(key, lang, line, seed):
        try:
            return clip(studio.speak(key, lang, line, seed))
        except (ValueError, FileNotFoundError) as exc:
            raise gr.Error("Check the saved voice, dialogue and seed. " + str(exc)) from exc

    languages = [("English", "en"), ("ไทย", "th"), ("日本語", "ja")]
    with gr.Blocks(title="Kao2Koe · Casting studio", analytics_enabled=False) as app:
        gr.Markdown("# 顔から声へ　Kao2Koe\n"
                    "**Local casting preview**　·　CLIP suggests three of 12 synthetic voices using written "
                    "directions. You make the casting decision. No identity is inferred from a face.")
        with gr.Row():
            with gr.Column():
                gr.Markdown("## 01　Character\nAdd a portrait, a character sheet, or both.")
                with gr.Row():
                    art = gr.Image(type="pil", label="Portrait", height=215, sources=["upload"])
                    sheet = gr.Image(type="pil", label="設定資料", height=215, sources=["upload"])
                language = gr.Radio(languages, value="en", label="Audition language")
                audition = gr.Button("Find three voices", variant="primary")
            with gr.Column():
                gr.Markdown("## 02　Auditions\nListen to the same line before saving a voice.")
                script = gr.Textbox(label="Audition script", interactive=False)
                audios = [gr.Audio(label=f"Take {i}", interactive=False) for i in range(1, 4)]
                voice = gr.Radio([], label="Choose a take", interactive=True)
                with gr.Row():
                    name = gr.Textbox(label="Character name", max_lines=1)
                    keep = gr.Button("Save voice")
        gr.Markdown("## 03　New dialogue\nYour saved voices stay on this machine. Write the line in the "
                    "chosen language. The language label does not translate text.")
        with gr.Row():
            with gr.Column():
                identity = gr.Dropdown(choices=saved(), value=None, label="Saved voice", interactive=True)
                key = gr.Textbox(label="New voice ID", interactive=False)
                with gr.Row():
                    lang = gr.Dropdown(languages, value="en", label="Dialogue language")
                    seed = gr.Number(value=42, minimum=0, maximum=4294967295, precision=0, label="Seed")
            with gr.Column():
                line = gr.Textbox(label="Dialogue · up to 120 characters", lines=2,
                                  placeholder="The lights are on across the river.")
                render = gr.Button("Generate speech", variant="primary")
                result = gr.Audio(label="VoxCPM2 · one take", interactive=False)
        gr.Markdown("First use loads local weights. Check pronunciation before using a take. "
                    "Uploads and previews use a temporary cache. Saved audio and scripts persist locally.")
        app.load(refresh, outputs=identity, api_name="list_voices")
        audition.click(cast, [art, sheet, language], [voice, script, *audios], api_name="cast")
        keep.click(save, [voice, name], [identity, key], api_name="save_voice")
        render.click(speak, [identity, lang, line, seed], result, api_name="speak")
    return app


def launch(studio, port):
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    with tempfile.TemporaryDirectory(prefix="kao2koe-") as temp:
        os.environ["GRADIO_TEMP_DIR"] = temp
        import gradio as gr
        theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                               font=["system-ui", "sans-serif"], font_mono=["monospace"])
        build(studio).launch(server_name="127.0.0.1", server_port=port, share=False,
                             blocked_paths=[str(Path(p).resolve()) for p in (studio.bank, studio.store)],
                             max_file_size="12mb", footer_links=["api"], enable_monitoring=False,
                             theme=theme, run_history=False)
