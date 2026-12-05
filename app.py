"""
DistillStudio - local fine-tuning app.

Run:  Start-DistillStudio.bat   (or .venv\\Scripts\\python.exe app.py)
Opens a local browser window on http://127.0.0.1:7860
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import gradio as gr
import pandas as pd

from distillstudio import config
from distillstudio import library as L
from distillstudio import model as M
from distillstudio.gpu import GpuMonitor

JOB = M.TrainJob()
GPU = GpuMonitor()

CUSTOM_LABEL = "Custom Hugging Face model"


# --- Library tab -----------------------------------------------------------
def books_table() -> list[list]:
    rows = []
    for b in L.list_books():
        rows.append([b.title, b.source, b.chunks, f"{b.chars:,}", b.added.replace("T", " ")])
    return rows


def stats_markdown() -> str:
    books, chunks, chars = L.library_stats()
    if books == 0:
        return "**Library is empty.** Drop a file above, or grab a book from Project Gutenberg."
    return (
        f"**{books}** book{'s' if books != 1 else ''} &nbsp;·&nbsp; "
        f"**{chunks:,}** training chunks &nbsp;·&nbsp; "
        f"**{chars:,}** characters"
    )


def refresh_library():
    return (
        books_table(),
        stats_markdown(),
        gr.update(choices=_book_choices()),
    )


def _book_choices() -> list[str]:
    return [f"{b.title}  ({b.chunks} chunks)" for b in L.list_books()]


def _book_id_from_choice(choice: str) -> str | None:
    if not choice:
        return None
    title = choice.rsplit("  (", 1)[0]
    for b in L.list_books():
        if b.title == title:
            return b.book_id
    return None


def upload_files(files):
    """
    Add every dropped file, reporting each outcome plainly.

    Returns gr.update() for the file input so the selection is cleared and the
    user can immediately drop a different batch without fighting stale state.
    """
    if not files:
        return gr.update(), gr.update(), gr.update(), ""

    added, failed = [], []
    for f in files:
        path = Path(f)
        try:
            book = L.add_file(f)
            added.append(f"**{book.title}** — {book.chunks} chunks")
        except Exception as exc:  # noqa: BLE001
            failed.append(f"**{path.name}** — {exc}")

    table, stats, choices = refresh_library()

    lines = []
    if added:
        lines.append(f"### Added {len(added)} file(s)")
        lines.extend(f"- {a}" for a in added)
    if failed:
        lines.append(f"### Could not add {len(failed)} file(s)")
        lines.extend(f"- {f}" for f in failed)
    if not added and not failed:
        lines.append("Nothing was added.")

    return table, stats, choices, "\n\n".join(lines)


def search_books(query: str):
    results = L.search_gutenberg(query)
    labels = [f"#{r['id']} — {r['title']}" + (f" ({r['author']})" if r["author"] else "") for r in results]
    return gr.update(choices=labels, value=labels[:1] if labels else [])


def download_books(selected: list[str]):
    if not selected:
        return gr.update(), gr.update(), gr.update(), "Pick at least one book first."
    messages = []
    for label in selected:
        try:
            book_id = int(label.split("—")[0].strip().lstrip("#"))
            title = label.split("—", 1)[1].split("(")[0].strip()
            book = L.download_gutenberg(book_id, title)
            messages.append(f"Downloaded **{book.title}** — {book.chunks} chunks.")
        except Exception as exc:  # noqa: BLE001
            messages.append(f"Failed on {label}: {exc}")
    table, stats, choices = refresh_library()
    return table, stats, choices, "\n\n".join(messages)


def remove_book(choice: str):
    book_id = _book_id_from_choice(choice)
    if book_id:
        L.remove_book(book_id)
    table, stats, choices = refresh_library()
    return table, stats, gr.update(choices=choices, value=None), "Removed."


# --- Train tab -------------------------------------------------------------
def _progress_html(frac: float, label: str) -> str:
    pct = max(0.0, min(1.0, frac)) * 100
    return (
        '<div style="width:100%;background:#1f2430;border-radius:8px;overflow:hidden;height:22px">'
        f'<div style="width:{pct:.1f}%;height:100%;background:linear-gradient(90deg,#3b82f6,#22d3ee);'
        'transition:width .4s ease"></div></div>'
        f'<div style="font:13px/1.6 ui-monospace,Menlo,monospace;color:#94a3b8;margin-top:6px">{label}</div>'
    )


def _hud_html() -> str:
    s = GPU.sample()
    if not s.available:
        return '<div style="color:#f87171;font:13px ui-monospace,monospace">GPU telemetry unavailable</div>'
    st = JOB.state
    vram_pct = (s.vram_used_gb / s.vram_total_gb * 100) if s.vram_total_gb else 0
    tok = f"{st.tokens_per_sec:,.0f}" if st.tokens_per_sec else "—"
    color = "#22c55e" if s.util_pct > 30 else "#eab308" if s.util_pct > 5 else "#64748b"
    return f"""
<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;font:13px ui-monospace,Menlo,monospace">
  <div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:10px 12px">
    <div style="color:#64748b;font-size:11px;letter-spacing:.06em">GPU LOAD</div>
    <div style="color:{color};font-size:20px;font-weight:600">{s.util_pct:.0f}%</div>
  </div>
  <div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:10px 12px">
    <div style="color:#64748b;font-size:11px;letter-spacing:.06em">VRAM</div>
    <div style="color:#e2e8f0;font-size:20px;font-weight:600">{s.vram_used_gb:.1f}<span style="font-size:12px;color:#64748b">/{s.vram_total_gb:.0f} GB</span></div>
    <div style="height:4px;background:#1f2937;border-radius:2px;margin-top:6px">
      <div style="width:{vram_pct:.0f}%;height:100%;background:#3b82f6;border-radius:2px"></div>
    </div>
  </div>
  <div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:10px 12px">
    <div style="color:#64748b;font-size:11px;letter-spacing:.06em">TOKENS / SEC</div>
    <div style="color:#e2e8f0;font-size:20px;font-weight:600">{tok}</div>
  </div>
  <div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:10px 12px">
    <div style="color:#64748b;font-size:11px;letter-spacing:.06em">TEMP / POWER</div>
    <div style="color:#e2e8f0;font-size:20px;font-weight:600">{s.temp_c:.0f}°C<span style="font-size:12px;color:#64748b"> {s.power_w:.0f} W</span></div>
  </div>
</div>"""


def start_training(model_label, custom_repo, custom_params, epochs, lr, use_compile, sample_secs, raw_mode):
    if JOB.running:
        return "Already training.", gr.update(), gr.update(), gr.update(), gr.update()

    chunks = L.library_chunks()
    if not chunks:
        return "**Library is empty.** Add a book in the Library tab first.", gr.update(), gr.update(), gr.update(), gr.update()

    try:
        spec = M.resolve_spec(
            model_label,
            custom_repo=custom_repo or "",
            custom_params_b=float(custom_params) if custom_params else None,
        )
        JOB.start(
            spec,
            chunks,
            epochs=float(epochs),
            lr=float(lr),
            use_compile=bool(use_compile),
            sample_every_s=float(sample_secs),
            raw_text_mode=bool(raw_mode),
            general_fraction=0.30,
        )
    except Exception as exc:  # noqa: BLE001
        return f"**Could not start:** {exc}", gr.update(), gr.update(), gr.update(), gr.update()

    mode = "raw book prose" if raw_mode else "Q&A pairs"
    warning = (
        "\n\n⚠️ **Raw text mode** teaches style, not answers — the model may forget "
        "how to answer questions."
        if raw_mode
        else ""
    )
    return (
        f"Training **{spec.label}** on {len(chunks):,} chunks using {mode}. "
        + ("4-bit QLoRA (fits 16 GB)." if spec.use_qlora else "bf16 LoRA.")
        + "\n\n*Loading the model — this takes 20–40 seconds before the first step.*"
        + warning,
        gr.update(interactive=False),
        gr.update(interactive=True),
        gr.update(),
        gr.update(),
    )


def stop_training():
    JOB.stop()
    return "Stopping after the current step..."


def _loss_df() -> pd.DataFrame:
    hist = JOB.state.loss_history
    if not hist:
        return pd.DataFrame({"step": [], "loss": []})
    if len(hist) > 500:  # keep the plot responsive on long runs
        step = max(1, len(hist) // 500)
        hist = hist[::step] + [hist[-1]]
    return pd.DataFrame(hist)


def poll():
    st = JOB.state
    frac = (st.step / st.total_steps) if st.total_steps else 0.0
    label = f"{st.step}/{st.total_steps} steps"
    if st.batch_size:
        label += f" · batch {st.batch_size}"
    if st.grad_checkpointing:
        label += " · grad-ckpt"
    if st.qlora:
        label += " · 4-bit QLoRA"
    if st.elapsed:
        label += f" · {st.elapsed:.0f}s"

    # Before the first step there are no numbers to show, so surface the stage
    # with a moving indicator. Otherwise the screen looks frozen for ~30s.
    if st.running and st.step == 0:
        spinner = "◐◓◑◒"[int(time.time()) % 4]
        label = f"{spinner}  {st.message}"

    status = st.message
    if st.changes:
        status += "\n\n" + "\n".join(f"- {c}" for c in st.changes)

    return (
        _progress_html(frac, label),
        _loss_df(),
        st.sample or ("(waiting for the first sample...)" if not st.running else "(will appear shortly)"),
        status,
        _hud_html(),
        gr.update(interactive=not st.running),
        gr.update(interactive=st.running),
    )


# --- Chat tab --------------------------------------------------------------
def adapter_choices():
    items = ["(base model — no adapter)"]
    for a in M.list_adapters():
        items.append(f"{a['name']}  ·  {a.get('final_loss', 0):.3f} loss")
    return items


def load_for_chat(model_label, custom_repo, adapter_choice):
    try:
        spec = M.resolve_spec(model_label, custom_repo=custom_repo or "")
        adapter = ""
        if adapter_choice and not adapter_choice.startswith("(base"):
            name = adapter_choice.split("  ·  ")[0]
            for a in M.list_adapters():
                if a["name"] == name:
                    adapter = a["path"]
                    break
        desc = M.CHAT.load(spec, adapter)
        return f"Loaded: **{desc}**"
    except Exception as exc:  # noqa: BLE001
        return f"**Could not load:** {exc}"


def unload_chat():
    M.CHAT.unload()
    return "Model unloaded. VRAM freed."


def chat_reply(message, history):
    if not message.strip():
        return "", history
    history = history + [{"role": "user", "content": message}]
    try:
        answer = M.CHAT.reply(message, history[:-1])
    except Exception as exc:  # noqa: BLE001
        answer = f"**Error:** {exc}"
    return "", history + [{"role": "assistant", "content": answer}]


# --- Build UI --------------------------------------------------------------
def build() -> gr.Blocks:
    settings = config.load_settings()
    try:
        info = M.require_cuda()
        banner = (
            f'<div style="background:#0b1f12;border:1px solid #14532d;border-radius:10px;'
            f'padding:12px 16px;font:13px ui-monospace,Menlo,monospace;color:#86efac">'
            f"● GPU READY — {info['name']} · {info['arch']} · {info['total_gb']:.0f} GB · "
            f"bf16 {'on' if info['bf16'] else 'OFF'}</div>"
        )
    except Exception as exc:  # noqa: BLE001
        banner = (
            f'<div style="background:#2a1010;border:1px solid #7f1d1d;border-radius:10px;'
            f'padding:12px 16px;font:13px ui-monospace,Menlo,monospace;color:#fca5a5">'
            f"● GPU NOT AVAILABLE — {exc}</div>"
        )

    with gr.Blocks(title="DistillStudio", theme=gr.themes.Soft(primary_hue="blue")) as demo:
        gr.Markdown(
            "# DistillStudio\n"
            "*Overnight topic distillation. Pick a topic, wake up to a before/after score.*"
        )
        gr.HTML(banner)

        with gr.Tabs():
            # ---------------- Library ----------------
            with gr.Tab("Library"):
                with gr.Row():
                    with gr.Column(scale=3):
                        gr.Markdown("### Add your own files")
                        files_in = gr.File(
                            label="Drag PDFs, .txt or .epub here",
                            file_count="multiple",
                            file_types=[".pdf", ".txt", ".epub"],
                            type="filepath",
                        )
                    with gr.Column(scale=2):
                        gr.Markdown("### Project Gutenberg")
                        search_box = gr.Textbox(
                            label="Search by title or author",
                            placeholder="e.g. Dickens, Dracula, Moby Dick",
                        )
                        with gr.Row():
                            search_btn = gr.Button("Search")
                            dl_btn = gr.Button("Download selected", variant="primary")
                        gb_picker = gr.Dropdown(
                            label="Books",
                            choices=[
                                f"#{b['id']} — {b['title']} ({b['author']})" for b in L.GUTENBERG_PICKS
                            ],
                            value=None,
                            multiselect=True,
                        )

                gr.Markdown("---")
                gr.Markdown("### Your library")
                stats = gr.Markdown(stats_markdown())
                table = gr.Dataframe(
                    headers=["Title", "Source", "Chunks", "Characters", "Added"],
                    value=books_table(),
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    remove_picker = gr.Dropdown(label="Remove a book", choices=_book_choices())
                    remove_btn = gr.Button("Remove")

                msg = gr.Markdown("")
                files_in.change(
                    upload_files, [files_in], [table, stats, remove_picker, msg]
                )
                search_btn.click(search_books, [search_box], [gb_picker])
                search_box.submit(search_books, [search_box], [gb_picker])
                dl_btn.click(download_books, [gb_picker], [table, stats, remove_picker, msg])
                remove_btn.click(remove_book, [remove_picker], [table, stats, remove_picker, msg])

            # ---------------- Train ----------------
            with gr.Tab("Train"):
                with gr.Row():
                    with gr.Column(scale=2):
                        model_pick = gr.Dropdown(
                            label="Model",
                            choices=list(config.MODELS.keys()),
                            value=settings.get("last_model", config.DEFAULT_MODEL),
                        )
                        model_note = gr.Markdown(
                            f"*{config.MODELS[config.DEFAULT_MODEL]['note']}*"
                        )
                        with gr.Group(visible=False) as custom_group:
                            custom_repo = gr.Textbox(
                                label="Hugging Face repo id",
                                placeholder="meta-llama/Llama-3.2-1B-Instruct",
                            )
                            custom_params = gr.Textbox(
                                label="Approx. size in billions of parameters (optional)",
                                placeholder="1.0  —  used to decide if 4-bit is needed",
                            )
                        with gr.Row():
                            epochs = gr.Slider(0.5, 3, value=1, step=0.5, label="Epochs")
                            lr = gr.Dropdown(
                                ["5e-5", "7.5e-5", "1e-4", "2e-4", "3e-4"],
                                value="1e-4",
                                label="Learning rate",
                            )
                        raw_mode = gr.Checkbox(
                            value=False,
                            label="Raw text mode (chaotic/fun) — train on prose instead of Q&A",
                            info="Off = learn to answer questions (recommended). "
                                 "On = imitate the books, may forget how to answer.",
                        )
                        with gr.Row():
                            compile_cb = gr.Checkbox(
                                value=False, label="torch.compile (faster, slower start)"
                            )
                            sample_secs = gr.Slider(
                                30, 300, value=120, step=30, label="Sample every (seconds)"
                            )
                        with gr.Row():
                            train_btn = gr.Button("Train", variant="primary", size="lg")
                            stop_btn = gr.Button("Stop", interactive=False)

                    with gr.Column(scale=3):
                        hud = gr.HTML(_hud_html())
                        progress = gr.HTML(_progress_html(0, "idle"))
                        status = gr.Markdown("Ready.")
                        plot = gr.LinePlot(
                            value=pd.DataFrame({"step": [], "loss": []}),
                            x="step",
                            y="loss",
                            title="Training loss",
                            height=260,
                        )
                        sample_box = gr.Textbox(
                            label="What the model writes right now",
                            lines=5,
                            show_copy_button=True,
                        )

            # ---------------- Chat ----------------
            with gr.Tab("Chat"):
                with gr.Row():
                    chat_model = gr.Dropdown(
                        label="Model",
                        choices=list(config.MODELS.keys()),
                        value=settings.get("last_model", config.DEFAULT_MODEL),
                    )
                    chat_custom = gr.Textbox(
                        label="Custom repo (only if selected above)", placeholder="owner/name"
                    )
                    chat_adapter = gr.Dropdown(
                        label="Saved adapter", choices=adapter_choices(), value=adapter_choices()[0]
                    )
                with gr.Row():
                    load_btn = gr.Button("Load model", variant="primary")
                    unload_btn = gr.Button("Unload")
                    refresh_btn = gr.Button("Refresh saved models")
                chat_status = gr.Markdown("No model loaded.")
                chatbot = gr.Chatbot(
                    height=420, type="messages", label="DistillStudio", show_copy_button=True
                )
                with gr.Row():
                    chat_in = gr.Textbox(
                        placeholder="Ask something about your library...",
                        scale=8,
                        show_label=False,
                    )
                    send_btn = gr.Button("Send", scale=1, variant="primary")

            # ---------------- Distill ----------------
            with gr.Tab("Distill"):
                gr.Markdown(
                    "### Distill: make a topic genuinely better, round by round\n"
                    "Type a topic. A strong **teacher** writes questions with step-by-step "
                    "reasoning. Books are optional. DistillStudio trains on the questions, then a "
                    "**fixed test set** decides whether the result is actually better. "
                    "Worse checkpoints are thrown away automatically."
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        dist_topic = gr.Textbox(
                            label="Topic",
                            placeholder="e.g. medieval history, Python coding, algebra",
                        )
                        dist_reference = gr.Checkbox(
                            label="Also use books in my library as reference (optional)",
                            value=False,
                        )
                        dist_prefs = gr.Checkbox(
                            label="Preference rounds (optional, slower)",
                            value=False,
                        )
                        dist_base = gr.Dropdown(
                            label="Student model",
                            choices=["Qwen2.5-3B-Instruct", "Qwen2.5-1.5B-Instruct"],
                            value="Qwen2.5-3B-Instruct",
                        )
                        with gr.Row():
                            dist_rounds = gr.Slider(1, 12, value=3, step=1, label="Rounds")
                            dist_pairs = gr.Slider(
                                50, 3000, value=400, step=50, label="Target Q&A pairs per round"
                            )
                        with gr.Row():
                            dist_lr = gr.Dropdown(
                                ["5e-5", "7.5e-5", "1e-4"], value="1e-4", label="Learning rate"
                            )
                            dist_epochs = gr.Slider(0.5, 3, value=1, step=0.5, label="Epochs")
                    with gr.Column(scale=3):
                        teacher_url = gr.Textbox(
                            label="Teacher base URL",
                            value=settings.get("coach_base_url", "http://localhost:1234/v1"),
                        )
                        teacher_model = gr.Textbox(
                            label="Teacher model name",
                            value=settings.get("coach_model", ""),
                            placeholder="qwen/qwen3.5-9b or gpt-4o-mini",
                        )
                        teacher_key = gr.Textbox(
                            label="Teacher API key (saved locally, never in code)",
                            value=settings.get("coach_api_key", ""),
                            type="password",
                        )
                        with gr.Row():
                            spend_cap = gr.Number(value=2.0, label="Spending cap (USD)")
                            cost_est = gr.Number(value=0.0, label="Estimated cost (USD)", interactive=False)

                with gr.Row():
                    dist_test_btn = gr.Button("Test teacher")
                    dist_start = gr.Button("Start distillation", variant="primary", size="lg")
                    dist_stop = gr.Button("Stop", interactive=False)

                dist_msg = gr.Markdown("Idle.")
                with gr.Row():
                    dist_score = gr.Markdown("**Best score:** —")
                    dist_progress = gr.Markdown("**Round:** —")
                dist_plot = gr.LinePlot(
                    value=pd.DataFrame({"round": [], "score": []}),
                    x="round",
                    y="score",
                    title="Score by round",
                    height=240,
                )
                dist_compare = gr.Dataframe(
                    headers=["when", "question", "answer", "expected"],
                    interactive=False,
                    wrap=True,
                )

            # ---------------- Coach ----------------
            with gr.Tab("Coach"):
                gr.Markdown(
                    "### Coach (preferences via DPO)\n"
                    "A larger model writes questions about your books, DistillStudio answers twice, "
                    "the coach picks the better answer, and DistillStudio learns from that choice."
                )
                with gr.Row():
                    base_url = gr.Textbox(
                        label="OpenAI-compatible base URL",
                        value=settings.get("coach_base_url", "http://localhost:1234/v1"),
                    )
                    coach_model = gr.Textbox(
                        label="Coach model name",
                        value=settings.get("coach_model", ""),
                        placeholder="gpt-4o-mini  or  the model name LM Studio shows",
                    )
                api_key = gr.Textbox(
                    label="API key (stored locally, never in code)",
                    value=settings.get("coach_api_key", ""),
                    type="password",
                )
                with gr.Row():
                    save_btn = gr.Button("Save settings")
                    test_btn = gr.Button("Test connection")
                coach_msg = gr.Markdown("")
                gr.Markdown(
                    "*This tab is the last phase — it will be wired up after Library, "
                    "Train and Chat are confirmed working.*"
                )

        # ---------------- wiring ----------------
        def _note(label):
            info = config.MODELS.get(label, {})
            return gr.update(visible=label == CUSTOM_LABEL), f"*{info.get('note', '')}*"

        model_pick.change(_note, [model_pick], [custom_group, model_note])

        train_btn.click(
            start_training,
            [model_pick, custom_repo, custom_params, epochs, lr, compile_cb, sample_secs, raw_mode],
            [status, train_btn, stop_btn, plot, sample_box],
        )
        stop_btn.click(stop_training, None, [status])

        timer = gr.Timer(1.0)
        timer.tick(
            poll,
            None,
            [progress, plot, sample_box, status, hud, train_btn, stop_btn],
            show_progress="hidden",
        )

        load_btn.click(load_for_chat, [chat_model, chat_custom, chat_adapter], [chat_status])
        unload_btn.click(unload_chat, None, [chat_status])
        refresh_btn.click(
            lambda: gr.update(choices=adapter_choices()), None, [chat_adapter]
        )
        send_btn.click(chat_reply, [chat_in, chatbot], [chat_in, chatbot])
        chat_in.submit(chat_reply, [chat_in, chatbot], [chat_in, chatbot])

        def _save_coach(url, model, key):
            config.save_settings(
                {"coach_base_url": url, "coach_model": model, "coach_api_key": key}
            )
            return "Saved to your local settings file."

        save_btn.click(_save_coach, [base_url, coach_model, api_key], [coach_msg])

        def _test_coach(url, model, key):
            try:
                from openai import OpenAI

                client = OpenAI(base_url=url, api_key=key or "not-needed")
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with the single word: ready"}],
                    max_tokens=5,
                )
                return f"Connected. Model said: `{resp.choices[0].message.content.strip()}`"
            except Exception as exc:  # noqa: BLE001
                return f"**Connection failed:** {exc}"

        test_btn.click(_test_coach, [base_url, coach_model, api_key], [coach_msg])

        # ---------------- Distill wiring ----------------
        from distillstudio import distill as _distill
        from distillstudio import data_gen as _data_gen

        DJOB = _distill.DistillJob()

        def _teacher(url, name, key):
            model_name = name.strip()
            if not model_name:
                probe = _data_gen.Teacher(url, "", key)
                found = probe.list_models()
                if not found:
                    raise ValueError("The teacher returned no models.")
                model_name = found[0]
            return _data_gen.Teacher(url, model_name, key)

        def _dist_test(url, name, key):
            try:
                t = _teacher(url, name, key)
                models = t.list_models()
                content, finish = t.ask("Reply with the single word: ready", max_tokens=40)
                return (
                    f"Connected. Models: `{models}` · replied `{content[:60]}` "
                    f"(finish={finish})"
                )
            except Exception as exc:  # noqa: BLE001
                return f"**Teacher failed:** {exc}"

        def _dist_estimate(pairs, name):
            from distillstudio.budget import SpendLedger

            calls = 1 + max(1, int(pairs) // 6)
            ledger = SpendLedger(cap_usd=10_000, model_name=name or "local")
            return round(ledger.preflight(calls), 4)

        def _dist_start(topic, use_reference, use_preferences, base, rounds, pairs, lr, epochs, url, name, key, cap):
            if DJOB.running:
                return "A distillation run is already going.", gr.update(), gr.update()
            topic = (topic or "").strip()
            if not topic:
                return "Type a topic first. Books are optional and are not required.", gr.update(), gr.update()
            try:
                teacher = _teacher(url, name, key)
                chunks = L.library_chunks() if use_reference else []
                if use_reference and not chunks:
                    return (
                        "You turned on library reference, but the library is empty. "
                        "Uncheck it to distill from the topic alone, or add a document first.",
                        gr.update(),
                        gr.update(),
                    )
                cfg = _distill.RoundConfig(
                    topic=topic,
                    rounds=int(rounds),
                    pairs_target=int(pairs),
                    base_model=base,
                    learning_rate=float(lr),
                    epochs=float(epochs),
                    spend_cap_usd=float(cap or 0),
                    use_reference=bool(use_reference),
                    use_preferences=bool(use_preferences),
                )
                # Save the teacher settings so a restart reconnects.
                settings_update = {
                    "coach_base_url": url,
                    "coach_model": teacher.model,
                    "coach_api_key": key,
                }
                config.save_settings(settings_update)
                DJOB.start(cfg, teacher, chunks, teacher.model)
            except Exception as exc:  # noqa: BLE001
                return f"**Could not start:** {exc}", gr.update(), gr.update()
            ref_note = " Library books will be used as optional notes." if use_reference else " No books required."
            return (
                f"Started {rounds} round(s) on **{base}** for topic *{topic}*.{ref_note}",
                gr.update(interactive=False),
                gr.update(interactive=True),
            )

        def _dist_poll():
            st = DJOB.state
            msg = st.message
            if st.stopped_reason:
                msg += f"\n\n```\n{st.stopped_reason[-600:]}\n```"
            hist = st.history or evaluate_history()
            df = pd.DataFrame(
                [{"round": h["round"], "score": h.get("score", 0)} for h in hist]
            ) if hist else pd.DataFrame({"round": [], "score": []})
            rows = [[r["when"], r["q"], r["a"], r.get("expected", "")] for r in st.before_vs_after]
            return (
                msg,
                f"**Best score:** {st.best_score:.1f}",
                f"**Round:** {st.round}/{st.total_rounds} · spent ${st.spent_usd:.2f} · "
                f"{st.pairs_made} pairs",
                df,
                rows,
                gr.update(interactive=not st.running),
                gr.update(interactive=st.running),
            )

        def evaluate_history():
            try:
                from distillstudio import evaluate as _ev

                return _ev.load_history()
            except Exception:
                return []

        dist_test_btn.click(_dist_test, [teacher_url, teacher_model, teacher_key], [dist_msg])
        dist_pairs.change(_dist_estimate, [dist_pairs, teacher_model], [cost_est])
        teacher_model.change(_dist_estimate, [dist_pairs, teacher_model], [cost_est])
        dist_start.click(
            _dist_start,
            [dist_topic, dist_reference, dist_prefs, dist_base, dist_rounds, dist_pairs, dist_lr, dist_epochs,
             teacher_url, teacher_model, teacher_key, spend_cap],
            [dist_msg, dist_start, dist_stop],
        )
        dist_stop.click(lambda: (DJOB.stop(), "Stopping..."), None, [dist_msg])

        dist_timer = gr.Timer(2.0)
        dist_timer.tick(
            _dist_poll,
            None,
            [dist_msg, dist_score, dist_progress, dist_plot, dist_compare, dist_start, dist_stop],
            show_progress="hidden",
        )

    return demo


if __name__ == "__main__":
    print(f"GPU: {GPU.name} · {GPU.total_gb:.0f} GB")
    app = build()
    app.queue()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
        quiet=True,
    )
