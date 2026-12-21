// report/slides/final.pptx from report/build/slide_data.json (python report/slides/slide_data.py) and the generated
// report tables. Usage: node report/slides/build_deck.js   (needs the npm package "pptxgenjs")
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
// applyTheme writes THEME's colours into the saved deck (pptxgenjs cannot). It is the helper scripts/apply_theme.js of the pptx
// skill; set PPTX_SKILL_SCRIPTS to its path, or copy it next to this file. Without it the deck still opens but uses Office's stock colours.
const { applyTheme } = require(process.env.PPTX_SKILL_SCRIPTS || "./apply_theme.js");

const ROOT = path.resolve(__dirname, "..", "..");
const D = JSON.parse(fs.readFileSync(path.join(ROOT, "report", "build", "slide_data.json"), "utf8"));
const OUT = path.join(ROOT, "report", "slides", "final.pptx");

// ---- numbers that come from tables rather than the JSON
function mdRows(name) {
  return fs.readFileSync(path.join(ROOT, "report", "tables", `${name}.md`), "utf8").trim().split("\n")
    .filter((l, i) => i !== 1).map((l) => l.split("|").slice(1, -1).map((c) => c.trim()));
}
const ctlRuns = mdRows("m2_control").slice(1);                       // run, epochs, val, clean, 0 dB, -5 dB, crit
const ctlStats = mdRows("stats_control").slice(1);                   // A, B, input, accA, accB, B-A, ...
const augVsCtl = Object.fromEntries(ctlStats.filter((r) => r[1].includes("augmentation")).map((r) => [r[2], r]));
const cleanVsCtl = Object.fromEntries(ctlStats.filter((r) => r[1].includes("(a) clean")).map((r) => [r[2], r]));

const THEME = {
  name: "Alarm in the Noise", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B1B24", lt1: "FFFFFF", dk2: "4A4E69", lt2: "F3F4F8", accent1: "257DE0", accent2: "F47230",
            accent3: "00B894", accent4: "F2A600", accent5: "6A4CE2", accent6: "EE7FAC", hlink: "257DE0", folHlink: "6A4CE2" },
};
const MODEL = ["257DE0", "F47230", "00B894", "F2A600"];             // M1..M4, the colours of the report figures
const COND = { clean: "6A4CE2", aug: "008A17", denoise: "EE7FAC" };
const NAMES = ["M1 MFCC + SVM", "M2 log-mel CNN", "M3 YAMNet + LR", "M4 CNN14 fine-tuned"];
const SHORT = ["M1", "M2", "M3", "M4"];
const INK = "1B1B24", MUTED = "4A4E69", CARD = "F3F4F8";
const f1 = (x) => x.toFixed(1);
const flip = (t) => (t.startsWith("−") ? "+" + t.slice(1) : t.startsWith("+") ? "−" + t.slice(1) : t);   // table gives (a) minus control

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                                         // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Hearing the Alarm in the Noise: final presentation";
pres.author = "Azka Hafeez, Khadija Iftikhar";
const C = pres.SchemeColor;

const titleBox = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.95,
  fontSize: 28, bold: true, color, align: "left", valign: "top", margin: 0 }, text: "" } });
pres.defineSlideMaster({ title: "TITLE", background: { color: INK }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.2, w: 8.6, h: 1.5, fontSize: 40, bold: true,
    color: "FFFFFF", align: "left", valign: "bottom", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 2.85, w: 8.6, h: 0.9, fontSize: 18,
    color: "D9DBE6", align: "left", valign: "top", margin: 0 }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" }, objects: [titleBox(INK)],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: MUTED, align: "right" } });
pres.defineSlideMaster({ title: "DARK", background: { color: INK }, objects: [titleBox("FFFFFF")],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: "B8BBCC", align: "right" } });

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt", catAxisLabelColor: MUTED, valAxisLabelColor: MUTED,
  legendColor: INK, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, legendFontSize: 12, dataLabelFontSize: 11,
  dataLabelColor: INK, valGridLine: { color: "E1E3EB", size: 0.75 }, catGridLine: { style: "none" } };

function slide(title, notes, section, master = "CONTENT") {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}
function card(s, name, x, y, w, h) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" },
    shadow: { type: "outer", color: "000000", opacity: 0.08, blur: 6, offset: 1.5, angle: 90 }, objectName: name });
}
function stat(s, name, x, y, w, big, small, color = C.text1) {
  s.addText(big, { x, y, w, h: 0.85, fontSize: 40, bold: true, color, margin: 0, isTextBox: true, objectName: name + " number",
    fontFace: "Cambria" });
  s.addText(small, { x, y: y + 0.85, w, h: 0.75, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true,
    objectName: name + " label" });
}
function bullets(s, name, items, x, y, w, h, color = C.text1, size = 15) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    { x, y, w, h, fontSize: size, color, margin: 0, valign: "top", isTextBox: true, objectName: name });
}
const bar = (s, name, type, data, colors, opts) => s.addChart(type, data, { ...chartText, chartColors: colors, objectName: name, ...opts });

// 1 ---------------------------------------------------------------- title
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Opening" });
  s.addText("Hearing the Alarm in the Noise", { placeholder: "title" });
  s.addText("How well do environmental sound classifiers hold up as alerts for deaf and hard-of-hearing people?", { placeholder: "body" });
  s.addText([{ text: "Azka Hafeez · Khadija Iftikhar", options: { bold: true, breakLine: true } },
             { text: "CS-245 Machine Learning · SEECS-NUST · Dr. Muhammad Imran Malik" }],
    { x: 0.7, y: 4.4, w: 8.6, h: 0.7, fontSize: 14, color: "B8BBCC", margin: 0, isTextBox: true, objectName: "authors" });
  s.addNotes("About 30 s. Introduce the project: a robustness benchmark for sound-alert classifiers, not a new classifier. " +
    "Two of us, Azka and Khadija; the whole pipeline, results, demo and report are in the public repository.");
}

// 2 ---------------------------------------------------------------- problem
pres.addSection({ title: "Question" });
{
  const s = slide("Alert apps are built on classifiers tested on clean clips",
    "About 1 minute. Phone and watch apps tell deaf and hard-of-hearing people about sirens, knocks and alarms. The models behind them " +
    "score 85 to 98 percent on clean benchmarks [5-7]. But one controlled study saw a CNN fall from 85.2 to 49.5 percent when real tram noise " +
    "was added at 0 dB [5], and DHH users judged mobile sound recognition 'not there yet' [8]. What nobody had reported is how often " +
    "safety-critical sounds are missed or falsely triggered under controlled noise, reverberation, clipping and overlap.", "Question");
  const cards = [["85–98%", "accuracy on clean benchmarks [5–7]"], ["49.5%", "the same kind of CNN at 0 dB tram noise, down from 85.2% [5]"],
                 ["“not there yet”", "DHH users on mobile sound recognition [8]"]];
  cards.forEach(([big, small], i) => {
    const x = 0.5 + i * 3.1;
    card(s, `card ${i + 1}`, x, 1.5, 2.8, 2.0);
    s.addText(big, { x: x + 0.2, y: 1.65, w: 2.4, h: 0.8, fontSize: i === 2 ? 22 : 38, bold: true, color: C.text1, margin: 0,
      valign: "middle", isTextBox: true, fontFace: "Cambria", objectName: `stat ${i + 1}` });
    s.addText(small, { x: x + 0.2, y: 2.5, w: 2.4, h: 0.9, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true,
      objectName: `stat label ${i + 1}` });
  });
  s.addText("No study reports how often critical sounds are missed or falsely triggered under controlled noise, reverberation, clipping and overlap.",
    { x: 0.5, y: 3.9, w: 9, h: 0.9, fontSize: 18, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "gap" });
}

// 3 ---------------------------------------------------------------- approach
{
  const s = slide("A benchmark, not a new classifier",
    "About 1 minute 15 s. We corrupt clean ESC-50 clips in controlled, repeatable ways: noise from a different corpus than training, " +
    "measured rooms, clipping and overlapping sounds. Four classifiers go through it, each under three training conditions. We score what matters for " +
    "alerts: recall on seven critical classes, false alarms, and whether the confidence can be trusted. Three research questions.", "Question");
  const steps = [["Clean ESC-50 clips", "2,000 clips, 50 classes, official 5 folds"], ["Corruption engine", "noise, reverb, clipping, overlap"],
                 ["Optional denoiser", "spectral gating"], ["Classifier", "four models, three conditions"],
                 ["Alert metrics", "critical recall, false alarms, ECE"]];
  steps.forEach(([h, t], i) => {
    const x = 0.5 + i * 1.8;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 1.6, h: 1.35, rectRadius: 0.08, fill: { color: i === 1 ? C.accent4 : C.background2 },
      line: { type: "none" }, objectName: `step ${i + 1}` });
    s.addText([{ text: h, options: { bold: true, breakLine: true, fontSize: 14 } }, { text: t, options: { fontSize: 12 } }],
      { x: x + 0.1, y: 1.55, w: 1.4, h: 1.25, color: C.text1, margin: 0, valign: "middle", align: "center", isTextBox: true, objectName: `step text ${i + 1}` });
    if (i < 4) s.addText("›", { x: x + 1.6, y: 1.85, w: 0.2, h: 0.5, fontSize: 24, bold: true, color: C.text2, margin: 0, align: "center",
      isTextBox: true, objectName: `arrow ${i + 1}` });
  });
  const rq = ["How fast does accuracy and critical-sound recall fall as SNR drops from 20 to −5 dB, and under reverberation, clipping, overlap?",
              "Does noise augmentation or a denoising front-end recover more on unseen noise?",
              "Can the confidence be trusted to trigger an alert, and does temperature scaling fix it?"];
  rq.forEach((t, i) => {
    const y = 3.15 + i * 0.62;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.04, w: 0.45, h: 0.45, fill: { color: C.text1 }, line: { type: "none" }, objectName: `rq badge ${i + 1}` });
    s.addText(`${i + 1}`, { x: 0.5, y: y + 0.04, w: 0.45, h: 0.45, fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0,
      isTextBox: true, objectName: `rq number ${i + 1}` });
    s.addText(t, { x: 1.1, y, w: 8.4, h: 0.55, fontSize: 15, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `rq ${i + 1}` });
  });
}

// 4 design grid
pres.addSection({ title: "Method" });
{
  const s = slide("4 models × 3 conditions, tested on 16 test conditions",
    "About 1 minute 15 s. Rows are models ordered by cost: MFCC plus SVM, a four-block log-mel CNN trained from scratch, YAMNet embeddings with logistic regression, " +
    "and PANNs CNN14 fine-tuned. Columns are training conditions: clean, trained with MUSAN noise and simulated rooms, or the clean model behind a spectral-gating denoiser. " +
    "The numbers are accuracy on clean input, over five folds. Noise comes from DEMAND and rooms are measured, neither seen in training. 16 conditions times 12 pairs times 5 folds is 960 prediction files, saved so nothing is retrained for calibration or statistics. " +
    "Source: results/tables/condition_summary.csv.", "Method");
  const head = ["Clean-input accuracy (%)", "(a) clean", "(b) augmented", "(c) denoiser"];
  const rows = [head.map((t, j) => ({ text: t, options: { bold: true, fill: { color: INK }, color: "FFFFFF", align: j ? "center" : "left" } }))];
  NAMES.forEach((n, i) => rows.push([{ text: n, options: { bold: true, color: INK } },
    ...["clean", "aug", "denoise"].map((c) => ({ text: f1(D.cleaninput[c][i]), options: { align: "center", color: INK,
      fill: { color: c === "denoise" ? "FBE6EF" : i % 2 ? "FFFFFF" : CARD } } }))]));
  s.addTable(rows, { x: 0.5, y: 1.5, w: 5.8, colW: [2.2, 1.0, 1.4, 1.2], rowH: 0.5, fontSize: 14, border: { type: "solid", pt: 0.75, color: "D9DBE6" },
    valign: "middle", objectName: "grid" });
  const facts = [["16", "test conditions: clean, 5 SNRs, 3 reverbs, 4 clip levels, 3 overlaps"], ["960", "prediction files: 12 pairs × 16 conditions × 5 folds"]];
  facts.forEach(([big, small], i) => {
    const y = 1.5 + i * 1.3;
    card(s, `fact ${i + 1}`, 6.5, y, 3.0, 1.15);
    s.addText(big, { x: 6.65, y: y + 0.1, w: 0.95, h: 0.95, fontSize: 32, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true,
      fontFace: "Cambria", objectName: `fact number ${i + 1}` });
    s.addText(small, { x: 7.65, y: y + 0.1, w: 1.75, h: 0.95, fontSize: 12, color: C.text2, margin: 0, valign: "middle", isTextBox: true,
      objectName: `fact label ${i + 1}` });
  });
  s.addText("Test noise (DEMAND) and test rooms (measured) are never seen in training. Seven critical classes: crying baby, door knock, siren, car horn, glass breaking, clock alarm, dog.",
    { x: 0.5, y: 4.4, w: 9, h: 0.7, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "note" });
}

// 5 ---------------------------------------------------------------- RQ1 noise
pres.addSection({ title: "RQ1" });
{
  const s = slide("RQ1: clean-trained models lose most of their accuracy in noise",
    "About 1 minute 30 s. Accuracy against SNR for the four clean-trained models, unseen DEMAND noise. Everyone falls, and the gaps widen rather than close. " +
    `At 0 dB the CNN and YAMNet models miss more than half of the critical sounds; fine-tuned CNN14 still finds ${f1(D.crit0.clean[3])} percent. ` +
    `Area under the curve: M4 ${f1(D.auc.m4)}, M3 ${f1(D.auc.m3)}, M2 ${f1(D.auc.m2)}, M1 ${f1(D.auc.m1)} percent. All cross-model differences are significant after Holm correction. ` +
    "Source: results/tables/condition_summary.csv, auc_snr.csv, stats.csv.", "RQ1");
  bar(s, "accuracy vs SNR", pres.charts.LINE,
    ["m1", "m2", "m3", "m4"].map((m, i) => ({ name: SHORT[i], labels: D.snr_labels, values: D.snr_clean[m] })), MODEL,
    { x: 0.4, y: 1.35, w: 5.9, h: 3.75, lineSize: 3, lineDataSymbolSize: 8, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
      showLegend: true, legendPos: "b", showValAxisTitle: true, valAxisTitle: "accuracy (%)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED,
      showCatAxisTitle: true, catAxisTitle: "SNR (dB), unseen DEMAND noise", catAxisTitleFontSize: 12, catAxisTitleColor: MUTED });
  s.addText("Critical-sound recall at 0 dB", { x: 6.6, y: 1.4, w: 2.9, h: 0.35, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "recall heading" });
  D.crit0.clean.forEach((v, i) => {
    const y = 1.85 + (3 - i) * 0.72;
    s.addShape(pres.shapes.RECTANGLE, { x: 6.6, y: y + 0.08, w: 0.14, h: 0.42, fill: { color: MODEL[i] }, line: { type: "none" }, objectName: `key ${SHORT[i]}` });
    s.addText(`${f1(v)}%`, { x: 6.85, y, w: 1.4, h: 0.58, fontSize: 28, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true,
      fontFace: "Cambria", objectName: `recall ${SHORT[i]}` });
    s.addText(SHORT[i], { x: 8.3, y, w: 0.9, h: 0.58, fontSize: 14, color: C.text2, margin: 0, valign: "middle", isTextBox: true, objectName: `recall name ${SHORT[i]}` });
  });
}

// 6 ---------------------------------------------------------------- RQ1 other
{
  const s = slide("Overlap hurts most; clipping matters only when severe",
    "About 1 minute. Clean-trained models. Long reverberation costs the three stronger models 19 to 32 points; clipping is mild down to 0.3 of the peak and costs 14 to 22 points at 0.08; " +
    `a second sound at equal level is the hardest case: even M4 labels the target correctly for only ${f1(D.other.m4[3])} percent of clips, though the target is often still in its top three. ` +
    "Source: results/tables/condition_summary.csv.", "RQ1");
  bar(s, "other corruptions", pres.charts.BAR,
    ["m1", "m2", "m3", "m4"].map((m, i) => ({ name: SHORT[i], labels: ["clean", "long reverb (RT60 > 0.7 s)", "clipping at 0.08 of peak", "overlap at 0 dB"], values: D.other[m] })), MODEL,
    { x: 0.4, y: 1.35, w: 9.2, h: 3.75, barDir: "col", barGapWidthPct: 60, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: true, legendPos: "b",
      showValAxisTitle: true, valAxisTitle: "accuracy (%)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED });
}

// 7 ---------------------------------------------------------------- RQ2 augmentation
pres.addSection({ title: "RQ2" });
const gain = D.noise0.aug.map((v, i) => v - D.noise0.clean[i]);
{
  const s = slide("RQ2: augmentation helps on unseen noise, the denoiser hurts",
    "About 1 minute 30 s. Accuracy at 0 dB under three training conditions. Training with MUSAN noise and simulated rooms improves accuracy on a different noise corpus and measured rooms for every model: " +
    `${gain.map((g, i) => `${SHORT[i]} ${g >= 0 ? "+" : ""}${f1(g)}`).join(", ")} points. The eight planned tests at 0 and minus 5 dB are all significant after Holm correction. ` +
    "The spectral-gating denoiser in front of the clean model is the worst arm for every model and every one of the 16 conditions. Source: stats.csv, condition_summary.csv.", "RQ2");
  bar(s, "0 dB by condition", pres.charts.BAR,
    [["clean", "(a) clean"], ["aug", "(b) augmentation"], ["denoise", "(c) denoiser first"]].map(([k, n]) => ({ name: n, labels: SHORT, values: D.noise0[k] })),
    [COND.clean, COND.aug, COND.denoise],
    { x: 0.4, y: 1.35, w: 6.0, h: 3.75, barDir: "col", barGapWidthPct: 50, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: true, legendPos: "b",
      showValAxisTitle: true, valAxisTitle: "accuracy at 0 dB SNR (%)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED });
  s.addText("Augmentation, 0 dB", { x: 6.7, y: 1.4, w: 2.8, h: 0.35, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "gain heading" });
  s.addText(gain.map((g, i) => ({ text: `${SHORT[i]}  +${f1(g)} points`, options: { breakLine: i < 3, paraSpaceAfter: 4 } })),
    { x: 6.7, y: 1.8, w: 2.8, h: 1.4, fontSize: 16, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "gains" });
  s.addText("All 8 planned tests (0 and −5 dB) significant after Holm correction. Denoiser: worst on every condition.",
    { x: 6.7, y: 3.35, w: 2.8, h: 1.5, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "gain note" });
}

// 8 ---------------------------------------------------------------- denoiser detail
{
  const drops = D.cleaninput.denoise.map((v, i) => D.cleaninput.clean[i] - v);
  const lo = Math.round(Math.min(...drops)), hi = Math.round(Math.max(...drops));
  const s = slide("The denoiser erases sounds it mistakes for background",
    "About 1 minute 15 s. Even on clean input the denoiser costs every model " + `${lo} to ${hi} points. The reason is visible per class for M4: non-stationary spectral gating treats steady textures as background, ` +
    "so train, rain, sea waves and footsteps drop to zero recall, while short transients such as the door knock survive. Among the critical classes the steady clock alarm falls from 98 to 70 percent. " +
    "The classifier was never trained on denoised audio; that was the proposal's design, so a retrained classifier or a jointly trained denoiser might do better. " +
    "Source: per-class recall from results/preds (report/slides/slide_data.py).", "RQ2");
  stat(s, "drop", 0.5, 1.5, 3.2, `−${lo} to −${hi}`, "points of clean-input accuracy when the denoiser is put in front of the clean-trained model", C.text1);
  s.addText("The same models, trained on clean audio, were never shown denoised audio.", { x: 0.5, y: 3.5, w: 3.2, h: 1.0, fontSize: 14, italic: true, color: C.text2, margin: 0,
    valign: "top", isTextBox: true, objectName: "caveat" });
  const keep = ["train", "rain", "sea waves", "footsteps", "crow", "door wood knock", "clock alarm", "siren"];
  const pc = D.perclass.filter((r) => keep.includes(r[0]));
  const rows = [["M4 recall, clean input (%)", "clean", "denoised"].map((t, j) => ({ text: t, options: { bold: true, fill: { color: INK }, color: "FFFFFF", align: j ? "center" : "left" } }))];
  pc.forEach(([n, a, b]) => {
    const erased = b <= 5;
    rows.push([{ text: n + (["clock alarm", "siren", "door wood knock"].includes(n) ? " (critical)" : ""), options: { color: INK, fill: { color: erased ? "FBE6EF" : "FFFFFF" } } },
               { text: `${a}`, options: { align: "center", color: INK, fill: { color: erased ? "FBE6EF" : "FFFFFF" } } },
               { text: `${b}`, options: { align: "center", bold: true, color: INK, fill: { color: erased ? "FBE6EF" : "FFFFFF" } } }]);
  });
  s.addTable(rows, { x: 4.2, y: 1.4, w: 5.3, colW: [3.1, 1.1, 1.1], rowH: 0.4, fontSize: 14, border: { type: "solid", pt: 0.75, color: "D9DBE6" }, valign: "middle", objectName: "per-class" });
}

// 9 ---------------------------------------------------------------- control
{
  const s = slide("Fair check: equal training budget keeps most of the 0 dB gain",
    "About 45 s; a slide for questions. The augmented M2 was trained for 120 epochs and the clean M2 for 60, so part of its gain could be the longer schedule. " +
    "We trained M2 on clean audio for 120 epochs as a control; these six comparisons are a separate Holm family fixed before the run. " +
    `At 0 dB augmentation still adds ${augVsCtl["noise 0 dB"][5]} points (all five folds). At minus 5 dB the gain shrinks to ${augVsCtl["noise −5 dB"][5]} (three of five folds), so about half of the 4.7-point gap in the main table is the longer schedule. ` +
    "On clean input the difference is not significant. Source: results/tables/stats.csv (family m2_control).", "RQ2");
  const head = ["M2 run", "epochs", "clean", "0 dB", "−5 dB"];
  const rows = [head.map((t, j) => ({ text: t, options: { bold: true, fill: { color: INK }, color: "FFFFFF", align: j ? "center" : "left" } }))];
  ctlRuns.forEach((r, i) => rows.push([r[0], r[1], r[3], r[4], r[5]].map((t, j) => ({ text: t.replace(/ ±.*/, ""), options: { align: j ? "center" : "left", color: INK,
    bold: r[0].includes("control"), fill: { color: r[0].includes("control") ? "FFF3D1" : i % 2 ? CARD : "FFFFFF" } } }))));
  s.addTable(rows, { x: 0.5, y: 1.5, w: 9, colW: [3.8, 1.1, 1.4, 1.35, 1.35], rowH: 0.5, fontSize: 15, border: { type: "solid", pt: 0.75, color: "D9DBE6" }, valign: "middle", objectName: "control table" });
  bullets(s, "control takeaways", [
    `Augmentation vs the 120-epoch clean control: ${augVsCtl["noise 0 dB"][5]} points at 0 dB, ${augVsCtl["noise −5 dB"][5]} at −5 dB, ${augVsCtl["clean input"][5]} on clean input (not significant)`,
    `The longer schedule alone (clean, 120 vs 60 epochs): ${flip(cleanVsCtl["clean input"][5])} clean, ${flip(cleanVsCtl["noise 0 dB"][5])} at 0 dB, ${flip(cleanVsCtl["noise −5 dB"][5])} at −5 dB`,
    "M1, M3 and M4 had identical budgets in both conditions"], 0.5, 3.75, 9, 1.3, C.text1, 15);
}

// 10 --------------------------------------------------------------- RQ3
pres.addSection({ title: "RQ3" });
{
  const s = slide("RQ3: calibration fitted on clean audio breaks in noise",
    "About 1 minute 15 s. Expected calibration error at 0 dB, before and after temperature scaling, for the clean-trained models; lower is better. On clean audio scaling helps where calibration was poor. " +
    "Under noise the temperature fitted on clean validation audio makes ECE worse for all four clean-trained models, because noise lowers accuracy more than it lowers confidence. " +
    `The exception is augmentation: scaled ECE for the augmented M4 falls from ${D.ece0.aug_before[3].toFixed(3)} to ${D.ece0.aug_after[3].toFixed(3)}. A displayed 94 percent on a noisy recording is not a 94 percent chance of being right. Source: results/metrics/calibration.csv.`, "RQ3");
  bar(s, "ECE at 0 dB", pres.charts.BAR,
    [{ name: "before scaling", labels: SHORT, values: D.ece0.clean_before }, { name: "after temperature scaling", labels: SHORT, values: D.ece0.clean_after }],
    ["9AA0B8", COND.clean],
    { x: 0.4, y: 1.35, w: 5.8, h: 3.75, barDir: "col", barGapWidthPct: 60, valAxisMinVal: 0, valAxisMaxVal: 0.2, valAxisMajorUnit: 0.05,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", showLegend: true, legendPos: "b",
      showValAxisTitle: true, valAxisTitle: "ECE at 0 dB, clean-trained (lower is better)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED, valAxisLabelFormatCode: "0.00" });
  card(s, "calibration card", 6.5, 1.5, 3.0, 2.9);
  s.addText([{ text: "Scaling helps on clean audio and hurts in noise", options: { bold: true, breakLine: true, fontSize: 16, paraSpaceAfter: 8 } },
             { text: "At 0 dB the clean-trained models get worse calibration after scaling, all four.", options: { breakLine: true, fontSize: 14, paraSpaceAfter: 8 } },
             { text: `Augmented M4 is the exception: ${D.ece0.aug_before[3].toFixed(3)} → ${D.ece0.aug_after[3].toFixed(3)}.`, options: { fontSize: 14 } }],
    { x: 6.7, y: 1.65, w: 2.6, h: 2.6, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "calibration text" });
}

// 11 --------------------------------------------------------------- alerts
{
  const worstFa = Math.max(...D.fa0.clean.slice(1), ...D.fa0.aug.slice(1));
  const s = slide("The costly error is the missed alert, not the false alarm",
    "About 1 minute. At the alert threshold tau 0.5, false alarms stay at or below " + `${worstFa.toFixed(1)} percent for M2 to M4 on non-critical clips. But at 0 dB the correct alert fires for only ` +
    `${f1(D.alert0.clean[1])} and ${f1(D.alert0.clean[2])} percent of critical clips for clean-trained M2 and M3, and ${f1(D.alert0.clean[3])} for M4; augmentation raises these to ${f1(D.alert0.aug[1])}, ${f1(D.alert0.aug[2])} and ${f1(D.alert0.aug[3])}. ` +
    "Lowering tau trades alert recall for a small false-alarm cost: for clean-trained M4 at 0 dB, from 76 to 80 percent at tau 0.3 while false alarms stay under 1 percent. " +
    "Alert recall is an added measure, not in the proposal. Source: results/tables/false_alarm.csv.", "RQ3");
  bar(s, "alert recall at 0 dB", pres.charts.BAR,
    [{ name: "clean-trained", labels: SHORT, values: D.alert0.clean }, { name: "with augmentation", labels: SHORT, values: D.alert0.aug }],
    [COND.clean, COND.aug],
    { x: 0.4, y: 1.35, w: 5.8, h: 3.75, barDir: "col", barGapWidthPct: 60, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: true, legendPos: "b",
      showValAxisTitle: true, valAxisTitle: "critical clips with the correct alert (%)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED });
  stat(s, "false alarms", 6.6, 1.5, 2.9, `≤ ${worstFa.toFixed(1)}%`, "false alarms on non-critical clips at τ = 0.5, M2–M4, at 0 dB", C.text1);
  s.addText("Alert recall at 0 dB: 33 to 83% for M2–M4.", { x: 6.6, y: 3.5, w: 2.9, h: 0.9, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "recall note" });
}

// 12 --------------------------------------------------------------- real world + latency
pres.addSection({ title: "Check" });
{
  const s = slide("Real clips agree; accuracy costs latency",
    "About 1 minute. Left: 38 openly licensed third-party recordings from Freesound; none is an ESC-50 source recording. One clip is worth 3 points, so this is a sanity check, not a statistical result: " +
    "the ranking M4, M3, M2, M1 holds and the denoiser is the worst arm. Right: median CPU time per 5-second clip on one thread of an Intel Core Ultra 7 155H laptop, feature extraction included, " +
    "not a phone measurement. Fine-tuned CNN14 is 9 times slower than YAMNet and 19 times slower than the CNN. Source: results/tables/real_world.csv, latency.csv.", "Check");
  s.addText("38 real clips: accuracy, clean-trained (%)", { x: 0.5, y: 1.35, w: 4.4, h: 0.35, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "left heading" });
  bar(s, "real-world accuracy", pres.charts.BAR, [{ name: "accuracy", labels: SHORT, values: D.rw.clean }], MODEL,
    { x: 0.4, y: 1.75, w: 4.5, h: 3.3, barDir: "col", barGapWidthPct: 50, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0", showLegend: false, invertedColors: MODEL });
  s.addText("CPU time per 5 s clip (ms, one thread)", { x: 5.2, y: 1.35, w: 4.3, h: 0.35, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "right heading" });
  bar(s, "latency", pres.charts.BAR, [{ name: "median ms", labels: [...SHORT, "denoiser"], values: [D.lat.m1, D.lat.m2, D.lat.m3, D.lat.m4, D.lat.denoise] }], [...MODEL, "9AA0B8"],
    { x: 5.1, y: 1.75, w: 4.5, h: 3.3, barDir: "col", barGapWidthPct: 50, valAxisMinVal: 0, valAxisMaxVal: 400, valAxisMajorUnit: 100, showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0", showLegend: false, invertedColors: [...MODEL, "9AA0B8"] });
}

// 13 --------------------------------------------------------------- demo
pres.addSection({ title: "Demo" });
{
  const s = slide("Live demo: hear the problem yourself",
    "About 2 minutes. Run python demo/app.py (http://127.0.0.1:7860), or the temporary public link from --share. Rehearsed script: " +
    "1) load dog_01.wav, model 'M2 CNN, clean-trained (a)', untick 'add noise', Classify: dog 95 percent, alert fires. " +
    "2) tick 'add noise', street traffic, 0 dB, Classify: it now hears a train (45 percent) and no alert. Point at the two spectrograms. " +
    "3) switch to 'trained with noise + reverb (b)': dog 95 percent again. 4) optionally add reverb or the denoiser. " +
    "Avoid siren_01.wav in the live demo: M2 mislabels that clip (chirping birds) even without noise. Fallback if audio or the browser fails: this screenshot. " +
    "It is a research prototype, not a safety device.", "Demo");
  s.addImage({ path: path.join(ROOT, "report", "figures", "demo.png"), x: 0.5, y: 1.4, w: 3.9, h: 3.9 * 1270 / 1384, altText: "Screenshot of the Gradio demo: dog clip with street-traffic noise at 0 dB, predicted as train, no alert", objectName: "demo screenshot" });
  const steps = [["Dog clip, clean-trained M2, no noise", "hears a dog, alert fires"], ["Add street traffic at 0 dB", "hears a train, no alert"], ["Switch to the augmented M2", "hears a dog again"]];
  steps.forEach(([h, t], i) => {
    const y = 1.45 + i * 1.05;
    s.addShape(pres.shapes.OVAL, { x: 4.9, y: y + 0.05, w: 0.5, h: 0.5, fill: { color: C.accent4 }, line: { type: "none" }, objectName: `demo badge ${i + 1}` });
    s.addText(`${i + 1}`, { x: 4.9, y: y + 0.05, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `demo number ${i + 1}` });
    s.addText([{ text: h, options: { bold: true, breakLine: true, fontSize: 16 } }, { text: t, options: { fontSize: 14, color: C.text2 } }],
      { x: 5.6, y, w: 3.9, h: 0.85, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `demo step ${i + 1}` });
  });
  s.addText("python demo/app.py", { x: 4.9, y: 4.65, w: 4.6, h: 0.35, fontSize: 14, color: C.text2, margin: 0, isTextBox: true, objectName: "command", fontFace: "Consolas" });
}

// 14 --------------------------------------------------------------- close
pres.addSection({ title: "Close" });
{
  const s = slide("What we recommend, and what we did not show",
    "About 1 minute 15 s. Recommendation: fine-tuned CNN14 trained with noise and reverberation augmentation; pick tau for alert recall; do not put a generic denoiser in front of a classifier that was not trained on its output; " +
    "do not reuse a temperature fitted on clean audio under noise. Limits: synthetic corruption on 5-second ESC-50 clips; 38 third-party clips instead of self-recorded ones; one denoiser, not retrained; five folds so Wilcoxon cannot go below 0.0625 and significance rests on McNemar on 2,000 clips; " +
    "the demo runs locally, not on a permanent public Space; and it was never tested with deaf or hard-of-hearing users. This is a research prototype, not a safety device. " +
    "Code, results and report: github.com/AzkaHafeez/dhh-robustness, tag v1.0. Invite questions.", "Close", "DARK");
  s.addText("Recommendation", { x: 0.5, y: 1.4, w: 4.3, h: 0.4, fontSize: 20, bold: true, color: C.accent4, margin: 0, isTextBox: true, fontFace: "Cambria", objectName: "rec heading" });
  bullets(s, "recommendation", ["Fine-tuned CNN14 trained with noise and reverb augmentation", "Choose τ for alert recall",
    "No bolt-on denoiser unless the classifier is trained on its output", "Don’t reuse a clean-fitted temperature under noise"], 0.5, 1.9, 4.3, 3.0, "FFFFFF", 15);
  s.addText("Limits", { x: 5.3, y: 1.4, w: 4.2, h: 0.4, fontSize: 20, bold: true, color: C.accent4, margin: 0, isTextBox: true, fontFace: "Cambria", objectName: "limits heading" });
  bullets(s, "limits", ["Synthetic corruption, 5-second clips", "38 third-party clips, not self-recorded", "One denoiser, not retrained",
    "Not tested with DHH users", "A research prototype, not a safety device"], 5.3, 1.9, 4.2, 3.0, "FFFFFF", 15);
  s.addText("github.com/AzkaHafeez/dhh-robustness · tag v1.0", { x: 0.5, y: 4.85, w: 6, h: 0.3, fontSize: 12, color: "B8BBCC", margin: 0, isTextBox: true, objectName: "repo" });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
