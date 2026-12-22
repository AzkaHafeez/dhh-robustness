"""The demo page: layout, look and wording. What it shows is computed by app.process().

Every control runs the model at once. The controls listen to .input, which fires for a person's change only, so a
preset can set five controls and still run the model a single time.
"""
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = ["Clean", "20 dB", "10 dB", "5 dB", "0 dB", "−5 dB"]
ECHO = {"None": "none", "Short": "short", "Medium": "medium", "Long": "long"}
CLIP = {"None": "none", "50%": "0.5", "30%": "0.3", "15%": "0.15", "8%": "0.08"}
EXAMPLES = {"Dog": "dog_01.wav", "Door knock": "door_wood_knock_01.wav", "Car horn": "car_horn_01.wav",
            "Keyboard": "keyboard_typing_01.wav", "Siren": "siren_01.wav"}
NOTES = {"Siren": "A hard one: every model here misreads this siren, even without noise."}
SMALL, SMALL_AUG = "Small CNN, trained on clean clips", "Small CNN, trained with noise"
PRESETS = [("1  Clean bark", SMALL, "Clean"), ("2  Add traffic", SMALL, "0 dB"), ("3  Noise-trained", SMALL_AUG, "0 dB")]
BUSY, READY = "() => document.body.classList.add('busy')", "() => document.body.classList.remove('busy')"
LISTEN = """() => {   // announce the result to screen readers when it changes
  const card = document.getElementById('alert');
  card.setAttribute('role', 'status');
  card.setAttribute('aria-live', 'polite');
}"""


def look():
    """Theme, stylesheets and head for the Gradio page. Local fonts and colours only: the demo must work offline."""
    import gradio as gr
    page, panel, raised, text, muted, line = "#0B0C0C", "#171818", "#212221", "#F2F2EF", "#9A9C9F", "rgba(255,255,255,.16)"
    values = {
        "body_background_fill": page, "body_text_color": text, "body_text_color_subdued": muted,
        "background_fill_primary": panel, "background_fill_secondary": panel, "border_color_primary": line,
        "border_color_accent": text, "color_accent_soft": raised, "link_text_color": text, "link_text_color_hover": text,
        "block_background_fill": "transparent", "block_border_color": line, "block_label_background_fill": panel,
        "block_label_text_color": muted, "block_title_text_color": muted, "block_info_text_color": muted,
        "input_background_fill": raised, "input_background_fill_focus": raised, "input_border_color": line,
        "input_border_color_focus": text, "panel_background_fill": panel, "accordion_text_color": text,
        "checkbox_background_color": raised, "checkbox_background_color_selected": text, "checkbox_border_color": muted,
        "checkbox_border_color_selected": text, "checkbox_label_background_fill": "transparent",
        "checkbox_label_background_fill_hover": raised, "checkbox_label_background_fill_selected": text,
        "checkbox_label_border_color": line, "checkbox_label_border_color_hover": muted,
        "checkbox_label_border_color_selected": text, "checkbox_label_text_color": muted,
        "checkbox_label_text_color_selected": "#111111", "button_primary_background_fill": text,
        "button_primary_background_fill_hover": "#FFFFFF", "button_primary_text_color": "#111111",
        "button_primary_border_color": text, "button_secondary_background_fill": "transparent",
        "button_secondary_background_fill_hover": raised, "button_secondary_text_color": text,
        "button_secondary_border_color": line, "button_secondary_border_color_hover": muted, "loader_color": text,
        "slider_color": text, "error_background_fill": raised, "error_text_color": text, "error_border_color": muted,
    }
    theme = gr.themes.Base(primary_hue="neutral", neutral_hue="neutral", radius_size="none",
                           font=["Space Grotesk", "system-ui", "sans-serif"], font_mono=["JetBrains Mono", "Consolas", "monospace"])
    theme.set(**values, **{f"{k}_dark": v for k, v in values.items()}, color_accent=text,
              block_shadow="none", block_border_width="0px", block_padding="0px", button_large_radius="0px",
              checkbox_label_shadow="none", input_shadow="none", input_shadow_focus="none", button_primary_shadow="none",
              button_secondary_shadow="none", layout_gap="20px", form_gap_width="0px")
    return {"theme": theme, "css_paths": [HERE / "static" / "css" / "tokens.css", HERE / "static" / "css" / "demo.css"],
            "head": '<meta name="color-scheme" content="dark"><link rel="icon" href="/static/favicon.svg" type="image/svg+xml">'}


# ---------------------------------------------------------------- the results as HTML
def percent(p):
    return "under 1%" if p < .01 else "over 99%" if p > .995 else f"{p:.0%}"


def plain(name):
    return escape(name.replace("_wood", "").replace("_", " "))


BELL = ('<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M24 6a12 12 0 0 0-12 12v9l-4 7h32l-4-7v-9A12 12 0 0 0 24 6z"/>'
        '<path d="M20 39a4 4 0 0 0 8 0"/>{}</svg>')
RINGING, SILENT = BELL.format('<path d="M5 17a20 20 0 0 1 6-11M43 17a20 20 0 0 0-6-11"/>'), BELL.format('<path d="M7 5l34 38"/>')


def alert_card(r):
    a, damaged = r["alert"], r["what"] != "unchanged"
    name, sure = plain(a["sound"]), percent(a["p"])
    if a["fires"]:
        title, why = f"Alert: {name}", f"A critical sound, {sure} confident."
    elif a["critical"]:
        title, why = "No alert", f"It may be a {name}, but {sure} is below the {a['tau']:.0%} needed for an alert."
    else:
        title, why = "No alert", f"Heard as {name}, {sure} confident. Not a critical sound."
    trust = ("Confidence was tuned on clean audio, so do not rely on it in noise." if damaged
             else "Confidence is temperature-scaled on clean audio.")
    if a["sound"] == "clock_alarm":
        trust += " Clock alarm stands in for fire and smoke alarms, which our data does not contain."
    return (f'<div class="alert {"fires" if a["fires"] else ""}">{RINGING if a["fires"] else SILENT}'
            f'<div><p class="title">{title}</p><p class="why">{why}</p><p class="trust">{trust}</p></div></div>')


def problem(error):
    return f'<div class="alert">{SILENT}<div><p class="title">No result</p><p class="why">{escape(str(error))}</p></div></div>'


def top_five(r):
    """The five likeliest sounds after the damage. The likeliest sound of the clean clip is always among them."""
    names, damaged = [n for n, _ in r["top"]], r["what"] != "unchanged"
    best = max(r["before"], key=r["before"].get)
    if best not in names:
        names[-1] = best
    rows = []
    for n in names:
        bars = [("now", r["after"][n])] + ([("was", r["before"][n])] if damaged else [])
        rows.append(f'<li><span class="name">{plain(n)}</span><span class="pair">' + "".join(
            f'<span class="{c}"><i style="width:{100 * p:.1f}%"></i><b>{percent(p)}</b></span>' for c, p in bars) + "</span></li>")
    key = ('<p class="key"><span class="now"><i></i>With the damage</span><span class="was"><i></i>Clean clip</span></p>'
           if damaged else "")
    return f'<section class="top"><header><h2>What the model hears</h2>{key}</header><ul>{"".join(rows)}</ul></section>'


def spectrograms(r, sr, cfg):
    from spectrogram import picture, pitch_marks
    marks = "".join(f'<span style="bottom:{100 * h:.1f}%">{t}</span>' for t, h in pitch_marks(sr, cfg))
    seconds = "".join(f"<span>{s}</span>" for s in ("0 s", 1, 2, 3, 4, 5))

    def one(title, x, note):
        return (f'<figure><figcaption><h2>{title}</h2><span>{escape(note)}</span></figcaption><div class="plot">'
                f'<div class="pitch">{marks}</div><img src="{picture(x, sr, cfg)}" alt="Spectrogram: {title.lower()}, {escape(note)}">'
                f'<div class="time">{seconds}</div></div></figure>')
    same = r["what"] == "unchanged"
    return (f'<section class="spectra">{one("Clean clip", r["clean"], "as recorded")}'
            f'{one("With the damage", r["heard"], "no damage added" if same else r["what"])}</section>')


# ---------------------------------------------------------------- the page
HEADER = """<nav class="nav frame ticks" aria-label="Main">
  <a class="brand" href="/" aria-label="Hearing the Alarm in the Noise, home"><svg viewBox="0 0 32 32" aria-hidden="true"><path fill="currentColor" d="M3 14h2v4h-2zM7 11h2v10h-2zM11 7h2v18h-2zM15 3h2v26h-2zM19 9h2v14h-2zM23 6h2v20h-2zM27 13h2v6h-2z"/></svg><span>Hearing the Alarm in the Noise</span></a>
  <a class="btn home" href="/">Home</a>
  <a class="btn" href="/presentation#/15/1">Back to the presentation</a>
</nav>"""
FOOTER = """<p class="foot"><b>Research prototype, not a safety device.</b> Do not rely on it to detect alarms.
Everything runs on this computer. Example clips: Freesound, CC0. Noise: DEMAND, CC BY-SA 3.0. Room echo: OpenSLR SLR28.</p>"""


def build(core, site=False):
    import gradio as gr
    models = core.available_models()
    folder = core.ASSETS / "examples"
    examples = {k: str(folder / f) for k, f in EXAMPLES.items() if (folder / f).exists()}
    ready = bool(models) and bool(examples)
    first = next(iter(examples), None)

    def results(audio, model, level, place, echo, clip, denoise):
        try:
            r = core.process(audio, place, 0 if level == "Clean" else float(level.replace("−", "-").split()[0]),
                             level != "Clean", reverb=ECHO[echo], clipping=CLIP[clip], denoise=denoise, model_name=model)
        except (ValueError, FileNotFoundError) as e:
            return problem(e), *[gr.update(visible=False)] * 3
        shown = [top_five(r), spectrograms(r, core.SR, core.CFG["logmel"]), (core.SR, r["heard"])]
        return alert_card(r), *[gr.update(value=v, visible=True) for v in shown]

    def pick(example, *settings):
        """An example was chosen: put it in the player and run."""
        note = NOTES.get(example, "")
        return (examples[example], gr.update(value=f'<p class="note">{note}</p>', visible=bool(note)), *results(examples[example], *settings))

    def preset(i):
        """Sets the controls to one step of the talk's script, then runs the model like any other change."""
        def run():
            settings = [PRESETS[i][1], PRESETS[i][2], "street traffic", "None", "None", False]
            return ("Dog", *settings, *pick("Dog", *settings))
        return run

    with gr.Blocks(title="Demo: Hearing the Alarm in the Noise", analytics_enabled=False) as page:
        gr.HTML(HEADER if site else '<h1 class="solo">Hearing the alarm in the noise</h1>')
        if not ready:
            gr.HTML(f'<div class="setup frame ticks"><h1>Set up the demo</h1><p>{escape(core.SETUP)}</p><p>Then start the site again.</p></div>')
            gr.HTML(FOOTER)
            return page
        with gr.Row(elem_id="columns"):
            with gr.Column(scale=5, min_width=300, elem_classes="frame ticks controls"):
                gr.HTML('<h2>Try this first</h2>')
                with gr.Row(elem_classes="presets"):
                    steps = [gr.Button(name, elem_id=f"preset-{i + 1}") for i, (name, *_) in enumerate(PRESETS)]
                example = gr.Radio(list(examples), value=first, label="Sound", elem_classes="chips-row", elem_id="example")
                note = gr.HTML(visible=False)
                model = gr.Radio(models, value=SMALL if SMALL in models else models[0], label="Model", elem_classes="stacked", elem_id="model")
                level = gr.Radio(LEVELS, value="Clean", label="Noise level (0 dB is as loud as the sound)", elem_classes="segments", elem_id="level")
                place = gr.Dropdown(list(core.ENVIRONMENTS), value="street traffic", label="Background noise", elem_id="place")
                audio = gr.Audio(examples[first], sources=["upload", "microphone"], type="numpy", elem_id="own",
                                 label="Play the clean sound, or use your own (the loudest 5 seconds count)", editable=False, buttons=[])
                with gr.Accordion("More damage", open=False):
                    echo = gr.Radio(list(ECHO), value="None", label="Room echo", elem_classes="segments")
                    clip = gr.Radio(list(CLIP), value="None", label="Clipping: peaks cut at this share", elem_classes="segments")
                    denoise = gr.Checkbox(False, label="Run a denoiser first")
            with gr.Column(scale=9, min_width=300, elem_id="results"):
                alert = gr.HTML(elem_id="alert", elem_classes="frame ticks")
                top = gr.HTML(elem_classes="frame ticks")
                spectra = gr.HTML(elem_classes="frame ticks")
                heard = gr.Audio(type="numpy", interactive=False, label="Listen: what the model gets", elem_id="heard", buttons=[],
                                 elem_classes="frame ticks")
        gr.HTML(FOOTER)

        settings = [model, level, place, echo, clip, denoise]
        shown = [alert, top, spectra, heard]
        quiet = {"show_progress": "hidden", "concurrency_limit": 2}

        def on(listeners, fn, inputs, outputs, **kw):
            """Dims the old results while the new ones are computed."""
            gr.on(listeners, None, js=BUSY, queue=False)
            gr.on(listeners, fn, inputs, outputs, **quiet, **kw).then(None, js=READY)

        on([c.input for c in settings], results, [audio, *settings], shown, trigger_mode="always_last", api_name="classify")
        on([audio.upload, audio.stop_recording], lambda *a: (None, gr.update(visible=False), *results(*a)),
           [audio, *settings], [example, note, *shown], api_name=False)
        on([example.input], pick, [example, *settings], [audio, note, *shown], api_name="example")
        for i, button in enumerate(steps):
            on([button.click], preset(i), None, [example, *settings, audio, note, *shown], api_name=False)
        page.load(None, js=LISTEN)
        page.load(results, [audio, *settings], shown, **quiet, api_name=False).then(None, js=READY)
    return page
