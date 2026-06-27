const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";              // 13.33 x 7.5 inches
pres.author = "appjr";
pres.title = "Satellite Image Classification — Concepts & Code";

const W = 13.33, H = 7.5;

// ---- Palette (earth-observation / satellite theme) ----
const DARK = "0C1B2A";      // deep space navy (dark slide bg)
const DARK2 = "13293E";     // panel navy
const INK = "16242E";       // dark text on light
const BODY = "394A57";      // body gray
const MUTED = "748793";     // muted captions
const TINT = "EAF2F5";      // cool light card tint
const TEAL = "0FA8A0";      // primary accent
const BLUE = "1C7293";      // secondary
const AMBER = "E0982F";     // sharp accent (numbers/highlights)
const WHITE = "FFFFFF";
const CODEBG = "0E1A26";    // code card bg
const CODETX = "DCE6EE";    // code text
const CODECM = "7FB59A";    // code comment (green)

const HEAD = "Cambria";     // serif headers
const SANS = "Calibri";     // sans body
const MONO = "Courier New"; // code

const makeShadow = () => ({ type: "outer", color: "000000", blur: 7, offset: 3, angle: 90, opacity: 0.16 });

function pageNum(slide, n, dark) {
  slide.addText(String(n).padStart(2, "0"), {
    x: W - 1.0, y: H - 0.5, w: 0.6, h: 0.3, align: "right",
    fontFace: SANS, fontSize: 10, color: dark ? "5C7385" : MUTED, margin: 0,
  });
}

// small kicker chip (e.g. CONCEPT / CODE)
function kicker(slide, text, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x: 0.7, y: 0.55, w: 0.18 + text.length * 0.105, h: 0.34,
    fill: { color }, rectRadius: 0.06, line: { type: "none" },
  });
  slide.addText(text, {
    x: 0.7, y: 0.55, w: 0.18 + text.length * 0.105, h: 0.34,
    align: "center", valign: "middle", fontFace: SANS, fontSize: 11.5,
    bold: true, color: WHITE, charSpacing: 1.5, margin: 0,
  });
}

function title(slide, text) {
  slide.addText(text, {
    x: 0.7, y: 0.98, w: W - 1.4, h: 0.8, fontFace: HEAD, fontSize: 30,
    bold: true, color: INK, margin: 0, align: "left",
  });
}

// Build rich-text runs for a code block (per-line comment colouring)
function codeRuns(src) {
  const lines = src.replace(/^\n/, "").replace(/\n$/, "").split("\n");
  const runs = [];
  lines.forEach((ln, i) => {
    const last = i === lines.length - 1;
    if (ln.trim() === "") { runs.push({ text: " ", options: { fontSize: 7, breakLine: true } }); return; }
    const t = ln.trimStart();
    if (t.startsWith("#")) {
      runs.push({ text: ln, options: { color: CODECM, italic: true, breakLine: true } });
    } else if (ln.includes("#")) {
      const k = ln.indexOf("#");
      runs.push({ text: ln.slice(0, k), options: { color: CODETX, breakLine: false } });
      runs.push({ text: ln.slice(k), options: { color: CODECM, italic: true, breakLine: true } });
    } else {
      runs.push({ text: ln, options: { color: CODETX, breakLine: !last } });
      if (last) runs[runs.length - 1].options.breakLine = false;
    }
  });
  return runs;
}

function codeCard(slide, src, x, y, w, h, fontSize = 12) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, fill: { color: CODEBG }, rectRadius: 0.08,
    line: { color: "21384B", width: 1 }, shadow: makeShadow(),
  });
  slide.addText(codeRuns(src), {
    x: x + 0.18, y: y + 0.14, w: w - 0.36, h: h - 0.28, valign: "top", align: "left",
    fontFace: MONO, fontSize, lineSpacingMultiple: 1.06, margin: 0,
  });
}

// rounded info card with title + body bullets
function infoCard(slide, x, y, w, h, headTxt, bodyRuns, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, fill: { color: opts.fill || TINT }, rectRadius: 0.08,
    line: { type: "none" }, shadow: makeShadow(),
  });
  if (headTxt) slide.addText(headTxt, {
    x: x + 0.25, y: y + 0.16, w: w - 0.5, h: 0.4, fontFace: HEAD, fontSize: 16,
    bold: true, color: opts.headColor || BLUE, margin: 0,
  });
  if (bodyRuns) slide.addText(bodyRuns, {
    x: x + 0.25, y: y + (headTxt ? 0.62 : 0.2), w: w - 0.5, h: h - (headTxt ? 0.8 : 0.4),
    fontFace: SANS, fontSize: opts.fontSize || 13.5, color: opts.bodyColor || BODY,
    valign: "top", margin: 0, lineSpacingMultiple: 1.05,
  });
}

function numCircle(slide, n, x, y, d, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { type: "none" } });
  slide.addText(String(n), { x, y, w: d, h: d, align: "center", valign: "middle",
    fontFace: HEAD, fontSize: 15, bold: true, color: WHITE, margin: 0 });
}

function bullets(items, color = BODY, size = 13.5) {
  return items.map((it, i) => ({
    text: it, options: { bullet: { code: "2022", indent: 14 }, color, fontSize: size,
      breakLine: true, paraSpaceAfter: 7, breakLineLast: i === items.length - 1 },
  }));
}

// ============================================================ 1. TITLE
let s = pres.addSlide();
s.background = { color: DARK };
// faint orbital motif
s.addShape(pres.shapes.OVAL, { x: 9.4, y: -2.2, w: 6.5, h: 6.5, fill: { color: DARK, transparency: 100 }, line: { color: "1E3A52", width: 1.5 } });
s.addShape(pres.shapes.OVAL, { x: 10.6, y: -1.0, w: 4.1, h: 4.1, fill: { color: DARK, transparency: 100 }, line: { color: "274C68", width: 1.5 } });
s.addShape(pres.shapes.OVAL, { x: 12.0, y: 0.55, w: 1.2, h: 1.2, fill: { color: TEAL }, line: { type: "none" } });
s.addText("MACHINE LEARNING · TEACHING MATERIAL", {
  x: 0.9, y: 1.7, w: 9, h: 0.4, fontFace: SANS, fontSize: 14, bold: true,
  color: TEAL, charSpacing: 3, margin: 0 });
s.addText("Satellite Image Classification", {
  x: 0.9, y: 2.15, w: 11.4, h: 1.0, fontFace: HEAD, fontSize: 46, bold: true, color: WHITE, margin: 0 });
s.addText("Teaching a computer to recognize land cover from black-and-white satellite images", {
  x: 0.9, y: 3.25, w: 10.8, h: 0.7, fontFace: SANS, fontSize: 19, color: "AFC4D1", margin: 0 });
s.addText([
  { text: "Concepts ", options: { color: WHITE, bold: true } }, { text: "+  ", options: { color: MUTED } },
  { text: "Code walkthrough", options: { color: WHITE, bold: true } },
], { x: 0.9, y: 4.15, w: 8, h: 0.4, fontFace: SANS, fontSize: 16, margin: 0 });
s.addText([
  { text: "PyTorch", options: { color: TEAL, bold: true } }, { text: "   ·   ", options: { color: MUTED } },
  { text: "EuroSAT (Sentinel-2)", options: { color: TEAL, bold: true } }, { text: "   ·   ", options: { color: MUTED } },
  { text: "Convolutional Neural Network", options: { color: TEAL, bold: true } },
], { x: 0.9, y: 5.5, w: 11, h: 0.4, fontFace: SANS, fontSize: 14, margin: 0 });
s.addText("github.com/appjr/ASFTraining", {
  x: 0.9, y: 6.0, w: 8, h: 0.35, fontFace: MONO, fontSize: 13, color: "8FB0C2", margin: 0 });

s.addNotes("Welcome. This deck teaches image classification end to end, using satellite imagery converted to black and white. We go back and forth between a concept and the code that implements it, so by the end you understand both the ideas and a working PyTorch project. Everything shown is in the linked GitHub repo.");

// ============================================================ 2. AGENDA
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "OVERVIEW", BLUE); title(s, "What this deck covers");
s.addText("We alternate between the IDEA (a concept) and the IMPLEMENTATION (the actual code).", {
  x: 0.7, y: 1.78, w: 11.8, h: 0.4, fontFace: SANS, fontSize: 14.5, italic: true, color: MUTED, margin: 0 });
const agenda = [
  ["1", "The problem", "Image classification & the land-cover task"],
  ["2", "The data", "EuroSAT satellite images, in black & white"],
  ["3", "Seeing in numbers", "Pixels, tensors, channels, normalization"],
  ["4", "The CNN", "Convolutions, pooling, the classifier head"],
  ["5", "Training", "Loss, gradients, epochs, validation"],
  ["6", "Evaluate & predict", "Accuracy, confusion matrix, new images"],
];
const ax = [0.7, 4.83, 8.96], ayv = [2.45, 4.55];
agenda.forEach((it, i) => {
  const x = ax[i % 3], y = ayv[Math.floor(i / 3)];
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.67, h: 1.75, fill: { color: TINT },
    rectRadius: 0.08, line: { type: "none" }, shadow: makeShadow() });
  numCircle(s, it[0], x + 0.25, y + 0.25, 0.55, i % 2 ? BLUE : TEAL);
  s.addText(it[1], { x: x + 0.95, y: y + 0.28, w: 2.5, h: 0.5, fontFace: HEAD, fontSize: 17, bold: true, color: INK, margin: 0 });
  s.addText(it[2], { x: x + 0.28, y: y + 0.95, w: 3.1, h: 0.65, fontFace: SANS, fontSize: 12.5, color: BODY, margin: 0, valign: "top" });
});
pageNum(s, 2);
s.addNotes("Here is the path: six concepts, each paired with code - the problem, the data, how images become numbers, the CNN, training, and finally evaluation and prediction. Stop me at any step.");

// ============================================================ 3. CONCEPT: image classification
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "What is image classification?");
s.addText("Given an image, output the single label that best describes it. The model learns this mapping from thousands of labelled examples.", {
  x: 0.7, y: 1.75, w: 12, h: 0.7, fontFace: SANS, fontSize: 15, color: BODY, margin: 0 });
// flow: image -> model -> label
const fy = 3.2;
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.9, y: fy, w: 3.0, h: 2.2, fill: { color: TINT }, rectRadius: 0.08, line: { type: "none" }, shadow: makeShadow() });
s.addText("INPUT", { x: 0.9, y: fy + 0.18, w: 3.0, h: 0.3, align: "center", fontFace: SANS, fontSize: 11, bold: true, color: MUTED, charSpacing: 2, margin: 0 });
s.addText("A 64×64 grayscale\nsatellite image", { x: 0.9, y: fy + 0.55, w: 3.0, h: 1.0, align: "center", fontFace: SANS, fontSize: 14, color: INK, margin: 0 });
s.addText("(just a grid of numbers)", { x: 0.9, y: fy + 1.55, w: 3.0, h: 0.4, align: "center", fontFace: SANS, fontSize: 11.5, italic: true, color: MUTED, margin: 0 });

s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.15, y: fy, w: 3.0, h: 2.2, fill: { color: DARK2 }, rectRadius: 0.08, line: { type: "none" }, shadow: makeShadow() });
s.addText("MODEL", { x: 5.15, y: fy + 0.18, w: 3.0, h: 0.3, align: "center", fontFace: SANS, fontSize: 11, bold: true, color: TEAL, charSpacing: 2, margin: 0 });
s.addText("Convolutional\nNeural Network", { x: 5.15, y: fy + 0.55, w: 3.0, h: 1.0, align: "center", fontFace: SANS, fontSize: 15, bold: true, color: WHITE, margin: 0 });
s.addText("learns patterns", { x: 5.15, y: fy + 1.55, w: 3.0, h: 0.4, align: "center", fontFace: SANS, fontSize: 11.5, italic: true, color: "9FB8C6", margin: 0 });

s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.4, y: fy, w: 3.0, h: 2.2, fill: { color: TINT }, rectRadius: 0.08, line: { type: "none" }, shadow: makeShadow() });
s.addText("OUTPUT", { x: 9.4, y: fy + 0.18, w: 3.0, h: 0.3, align: "center", fontFace: SANS, fontSize: 11, bold: true, color: MUTED, charSpacing: 2, margin: 0 });
s.addText("\"Forest\"", { x: 9.4, y: fy + 0.5, w: 3.0, h: 0.6, align: "center", fontFace: HEAD, fontSize: 24, bold: true, color: BLUE, margin: 0 });
s.addText("+ a confidence\nfor every class", { x: 9.4, y: fy + 1.25, w: 3.0, h: 0.7, align: "center", fontFace: SANS, fontSize: 12.5, color: BODY, margin: 0 });
// arrows
[[4.0, "▶"], [8.25, "▶"]].forEach(([x]) => s.addText("▶", { x: x - 0.15, y: fy + 0.85, w: 1.0, h: 0.5, align: "center", fontFace: SANS, fontSize: 22, color: AMBER, margin: 0 }));
pageNum(s, 3);
s.addNotes("Classification means: given one image, output one label. The model is not programmed with rules; it learns the mapping from thousands of labelled examples. The output is not just a label, it is a probability for every class, which tells us how confident the model is.");

// ============================================================ 4. DATA: EuroSAT
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "DATA", BLUE); title(s, "The dataset: EuroSAT");
infoCard(s, 0.7, 1.8, 5.7, 4.9, "Real satellite imagery", bullets([
  "Patches cut from ESA's Sentinel-2 satellites",
  "10 land-cover classes (a labelled benchmark)",
  "Free & public — no account needed to download",
  "We use it to learn the whole ML pipeline end-to-end",
]), { fontSize: 14 });
s.addText("The 10 classes", { x: 6.7, y: 1.95, w: 6, h: 0.4, fontFace: HEAD, fontSize: 16, bold: true, color: BLUE, margin: 0 });
const classes = ["AnnualCrop","Forest","HerbaceousVeg.","Highway","Industrial","Pasture","PermanentCrop","Residential","River","SeaLake"];
classes.forEach((c, i) => {
  const cx = 6.7 + (i % 2) * 3.05, cy = 2.5 + Math.floor(i / 2) * 0.62;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx, y: cy, w: 2.85, h: 0.5, fill: { color: TINT }, rectRadius: 0.06, line: { type: "none" } });
  s.addShape(pres.shapes.OVAL, { x: cx + 0.16, y: cy + 0.17, w: 0.16, h: 0.16, fill: { color: i % 2 ? BLUE : TEAL }, line: { type: "none" } });
  s.addText(c, { x: cx + 0.45, y: cy, w: 2.3, h: 0.5, valign: "middle", fontFace: SANS, fontSize: 13, color: INK, margin: 0 });
});
// stat strip
const stats = [["~27,000", "images"], ["10", "classes"], ["64×64", "pixels"]];
stats.forEach((st, i) => {
  const x = 0.7 + i * 1.95;
  s.addText(st[0], { x, y: 5.55, w: 1.85, h: 0.55, fontFace: HEAD, fontSize: 26, bold: true, color: AMBER, align: "center", margin: 0 });
  s.addText(st[1], { x, y: 6.12, w: 1.85, h: 0.35, fontFace: SANS, fontSize: 12, color: MUTED, align: "center", margin: 0 });
});
pageNum(s, 4);
s.addNotes("Our data is EuroSAT - real patches from the European Sentinel-2 satellites, already labelled into ten land-cover types. It is free and downloads automatically, so there is no account or manual setup. About 27,000 images, each 64 by 64 pixels.");

// ============================================================ 5. CONCEPT: why black & white
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "Why black & white? (one channel)");
infoCard(s, 0.7, 1.85, 5.6, 4.7, "Colour vs. grayscale", bullets([
  "A colour image has 3 channels: Red, Green, Blue",
  "A grayscale image has 1 channel: brightness only",
  "We convert to grayscale → the network input is 1 channel (in_channels = 1)",
  "Smaller & simpler — a great way to learn the fundamentals",
  "Trade-off: we drop colour clues, so accuracy is lower than full-colour models (we will see this!)",
]), { fontSize: 13.5 });
// RGB (3 stacked) vs Gray (1)
s.addText("RGB = 3 channels", { x: 7.0, y: 2.0, w: 5, h: 0.4, fontFace: SANS, fontSize: 13, bold: true, color: MUTED, margin: 0 });
[["C0392B", 0], ["27AE60", 0.28], ["2E86C1", 0.56]].forEach(([c, off]) => {
  s.addShape(pres.shapes.RECTANGLE, { x: 7.0 + off, y: 2.5 + off, w: 1.7, h: 1.7, fill: { color: c }, line: { color: WHITE, width: 2 } });
});
s.addText("→", { x: 9.55, y: 2.95, w: 0.9, h: 0.8, align: "center", fontFace: SANS, fontSize: 30, bold: true, color: AMBER, margin: 0 });
s.addText("Grayscale = 1", { x: 10.4, y: 2.0, w: 2.6, h: 0.4, fontFace: SANS, fontSize: 13, bold: true, color: MUTED, margin: 0 });
s.addShape(pres.shapes.RECTANGLE, { x: 10.6, y: 2.78, w: 1.7, h: 1.7, fill: { color: "808080" }, line: { color: WHITE, width: 2 } });
s.addText("one number per pixel:\n0 = black … 255 = white", { x: 9.7, y: 4.7, w: 3.4, h: 0.8, align: "center", fontFace: SANS, fontSize: 12.5, italic: true, color: MUTED, margin: 0 });
pageNum(s, 5);
s.addNotes("A colour image has three channels; grayscale has one. We convert to grayscale to keep the network small and the maths clear, with a single input channel. The honest trade-off: we drop colour, so accuracy is lower than full-colour models - we quantify that at the end.");

// ============================================================ 6. PIPELINE (dark)
s = pres.addSlide(); s.background = { color: DARK };
s.addText("THE PIPELINE", { x: 0.7, y: 0.6, w: 8, h: 0.4, fontFace: SANS, fontSize: 13, bold: true, color: TEAL, charSpacing: 3, margin: 0 });
s.addText("From raw images to predictions — five steps", { x: 0.7, y: 1.0, w: 12, h: 0.7, fontFace: HEAD, fontSize: 28, bold: true, color: WHITE, margin: 0 });
const steps = [
  ["1", "Get data", "Download EuroSAT, make grayscale, split train/val", "eurosat.py"],
  ["2", "Load", "Stream images in batches, normalize, augment", "dataset.py"],
  ["3", "Model", "A small CNN: in_channels=1 → 10 class scores", "model.py"],
  ["4", "Train", "Loss → gradients → update weights, many epochs", "train.py"],
  ["5", "Use", "Evaluate, then classify brand-new images", "predict.py"],
];
steps.forEach((st, i) => {
  const x = 0.7 + i * 2.45;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.4, w: 2.2, h: 3.4, fill: { color: DARK2 }, rectRadius: 0.1, line: { color: "23445E", width: 1 }, shadow: makeShadow() });
  numCircle(s, st[0], x + 0.8, y_(2.65), 0.6, i % 2 ? BLUE : TEAL);
  s.addText(st[1], { x: x + 0.1, y: 3.55, w: 2.0, h: 0.4, align: "center", fontFace: HEAD, fontSize: 16, bold: true, color: WHITE, margin: 0 });
  s.addText(st[2], { x: x + 0.18, y: 4.05, w: 1.85, h: 1.3, align: "center", valign: "top", fontFace: SANS, fontSize: 11.5, color: "B7CCD9", margin: 0 });
  s.addText(st[3], { x: x + 0.1, y: 5.35, w: 2.0, h: 0.35, align: "center", fontFace: MONO, fontSize: 11, color: AMBER, margin: 0 });
  if (i < 4) s.addText("▶", { x: x + 2.05, y: 3.9, w: 0.5, h: 0.4, align: "center", fontFace: SANS, fontSize: 16, color: AMBER, margin: 0 });
});
function y_(v){return v;}
pageNum(s, 6, true);
s.addNotes("Here is the whole project in five steps, each mapped to one file: get the data, load it in batches, define the CNN, train it, then use it. Keep this slide in mind; the next slides zoom into each box.");

// ============================================================ 7. PROJECT STRUCTURE
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "ORIENTATION", BLUE); title(s, "How the project is organised");
codeCard(s, `
src/
  eurosat.py     download + build grayscale train/val split
  dataset.py     PyTorch Dataset / DataLoader (1-channel)
  model.py       SatCNN — the small CNN
  train.py       the training loop + checkpointing
  predict.py     classify new, unseen images
  utils.py       seeding, device, metrics, plotting

notebooks/
  Satellite_Image_Classification.ipynb   uses src/
  Satellite_Classification_Colab.ipynb   self-contained
`, 0.7, 1.9, 7.4, 4.7, 13.5);
infoCard(s, 8.4, 1.9, 4.2, 4.7, "Two ways to run", bullets([
  "Modular notebook imports the src/ files — clean for local study",
  "Colab notebook inlines everything — runs in the browser, no setup",
  "Every file is heavily commented, line by line",
], BODY, 13.5), { fill: TINT });
pageNum(s, 7);
s.addNotes("The code is split into small, single-purpose files under src, plus two notebooks. The modular notebook imports src; the Colab notebook inlines everything to run in the browser. Every file is commented line by line for learners.");

// ============================================================ 8. CONCEPT: how a computer sees an image
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "How a computer 'sees' an image");
infoCard(s, 0.7, 1.85, 5.5, 4.7, "Three preparation steps", [
  ...bullets([
    "Pixels: each is an integer 0–255 (dark → bright)",
    "Scale to 0–1: divide by 255 (networks prefer small numbers)",
    "Standardize: subtract the mean, divide by the std",
  ], BODY, 14),
], { fill: TINT });
s.addText("Standardizing centres the data around 0 — this makes training faster and more stable.", {
  x: 0.95, y: 5.65, w: 5.0, h: 0.9, fontFace: SANS, fontSize: 12.5, italic: true, color: MUTED, margin: 0 });
// pixel grid illustration
s.addText("A tiny patch of pixels", { x: 7.4, y: 1.95, w: 5, h: 0.4, fontFace: SANS, fontSize: 13, bold: true, color: MUTED, margin: 0 });
const vals = [[40,55,70],[120,160,200],[210,230,250]];
for (let r=0;r<3;r++) for (let c=0;c<3;c++){
  const g = vals[r][c]; const hex = g.toString(16).padStart(2,"0"); const col = hex+hex+hex;
  const x = 7.6 + c*1.0, y = 2.5 + r*1.0;
  s.addShape(pres.shapes.RECTANGLE, { x, y, w: 1.0, h: 1.0, fill: { color: col }, line: { color: "D9E2E8", width: 1 } });
  s.addText(String(g), { x, y, w: 1.0, h: 1.0, align: "center", valign: "middle", fontFace: MONO, fontSize: 14, bold: true, color: g>140?"222222":"EEEEEE", margin: 0 });
}
s.addText("each cell = one number the model reads", { x: 7.4, y: 5.65, w: 3.5, h: 0.4, fontFace: SANS, fontSize: 11.5, italic: true, color: MUTED, margin: 0 });
pageNum(s, 8);
s.addNotes("To a computer an image is just a grid of numbers, 0 to 255 for brightness. Before training we do two things: scale to 0-1 by dividing by 255, then standardize by subtracting the mean and dividing by the standard deviation. Centring the data around zero makes training faster and more stable.");

// ============================================================ 9. CODE: eurosat.py
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CODE · eurosat.py", AMBER); title(s, "Step 1 — Get & prepare the data");
codeCard(s, `
# Download the dataset .zip once, then unzip it
def download_and_extract(raw_dir="raw"):
    zip_path = Path(raw_dir) / "EuroSAT_RGB.zip"
    if not zip_path.exists():                 # skip if cached
        with requests.get(EUROSAT_URL, stream=True) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)            # write 1 MB at a time
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)

# Convert ONE image to grayscale, resize, save as PNG
def _save_gray(src, dst, size):
    img = Image.open(src).convert("L")        # "L" = 1 channel
    img.resize((size, size)).save(dst)
`, 0.7, 1.85, 7.7, 4.85, 12);
infoCard(s, 8.6, 1.85, 4.0, 4.85, "What's happening", bullets([
  "Downloads ~90 MB once and caches it",
  "convert(\"L\") turns colour into a single grayscale channel",
  "Images are sorted into train/ and val/ folders by class",
  "A few images are held out as new_samples to test later",
], BODY, 13), { fill: TINT });
pageNum(s, 9);
s.addNotes("Step one in code. We download the zip once and cache it, unzip it, then convert each image to a single grayscale channel with convert('L') and save it. Images are sorted into train and val folders, and a few are held out as brand-new samples for the demo at the end.");

// ============================================================ 10. CONCEPT: split + augmentation
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "Train / validation split & augmentation");
infoCard(s, 0.7, 1.85, 5.8, 2.25, "Why split the data?", bullets([
  "Train set → the model learns from it",
  "Validation set → held back, used only to check honest performance",
  "Without a split you can't tell memorizing from learning",
], BODY, 13.5), { fill: TINT });
infoCard(s, 0.7, 4.35, 5.8, 2.3, "Data augmentation", bullets([
  "Randomly flip / rotate training images",
  "Satellite views look valid from any angle → label is unchanged",
  "Free extra variety → the model generalizes better",
], BODY, 13.5), { fill: TINT, headColor: TEAL });
// split bar visual
s.addText("80% train", { x: 7.0, y: 2.4, w: 4.4, h: 0.35, fontFace: SANS, fontSize: 13, bold: true, color: BLUE, margin: 0 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.0, y: 2.8, w: 4.45, h: 0.7, fill: { color: BLUE }, rectRadius: 0.05, line: { type: "none" } });
s.addText("20% val", { x: 11.5, y: 2.4, w: 1.6, h: 0.35, fontFace: SANS, fontSize: 13, bold: true, color: TEAL, margin: 0 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 11.55, y: 2.8, w: 1.1, h: 0.7, fill: { color: TEAL }, rectRadius: 0.05, line: { type: "none" } });
// The "F" glyph makes orientation obvious — the classic augmentation demo.
s.addText("Same label, new view:", { x: 7.0, y: 4.35, w: 5.5, h: 0.35, fontFace: SANS, fontSize: 12.5, bold: true, color: MUTED, margin: 0 });
const augs = [["original", 0], ["rotate 90°", 90], ["rotate 180°", 180]];
augs.forEach(([lbl, rot], i) => {
  const bx = 7.0 + i * 1.95;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y: 4.85, w: 1.55, h: 1.55, fill: { color: TINT }, rectRadius: 0.06, line: { color: "C9D7DE", width: 1 } });
  s.addText("F", { x: bx, y: 4.85, w: 1.55, h: 1.55, align: "center", valign: "middle", fontFace: HEAD, fontSize: 54, bold: true, color: i ? TEAL : BLUE, rotate: rot, margin: 0 });
  s.addText(lbl, { x: bx, y: 6.45, w: 1.55, h: 0.35, align: "center", fontFace: SANS, fontSize: 11, color: MUTED, margin: 0 });
});
pageNum(s, 10);
s.addNotes("Two ideas. First, we split data into train and validation: the model learns from train, and we judge it only on the held-out val set - otherwise we cannot tell learning from memorizing. Second, augmentation: we randomly flip and rotate training images. A satellite view is valid from any angle, so the label does not change, and the extra variety helps the model generalize. The rotated F shows the idea.");

// ============================================================ 11. CODE: dataset.py
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CODE · dataset.py", AMBER); title(s, "Step 2 — Feed images to the model");
codeCard(s, `
class GrayFolderDataset(Dataset):
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        # read PNG -> grayscale array scaled to 0..1
        arr = np.asarray(Image.open(path).convert("L"),
                         dtype=np.float32) / 255.0
        if self.augment:                      # random flip/rotate
            arr = np.rot90(arr, np.random.randint(4)).copy()
        arr = (arr - self.mean) / self.std    # standardise
        # add a channel dim -> tensor shape (1, H, W)
        return torch.from_numpy(arr).unsqueeze(0), label
`, 0.7, 1.85, 7.7, 4.55, 12);
infoCard(s, 8.6, 1.85, 4.0, 4.55, "Dataset & DataLoader", bullets([
  "Dataset = how to load ONE image + its label",
  "DataLoader = serves them in shuffled batches (e.g. 64 at a time)",
  "mean/std are measured from the data automatically",
  "Returns a tensor (1, H, W) — the 1 is the grayscale channel",
], BODY, 12.5), { fill: TINT });
pageNum(s, 11);
s.addNotes("This is the loader. For one image it reads the PNG, converts to grayscale, scales to 0-1, optionally augments, standardizes, and adds the channel dimension to make the tensor shape 1 by H by W. The DataLoader serves these in shuffled batches, and the mean and std are measured from the data automatically.");

// ============================================================ 12. CONCEPT: what is a CNN
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "What is a Convolutional Neural Network?");
const cnnItems = [
  ["Convolution", "Slides small filters over the image to detect edges, textures & shapes", TEAL],
  ["ReLU", "Keeps positive signals, zeros the rest — lets the net learn complex patterns", BLUE],
  ["Max pooling", "Shrinks the image by keeping the strongest value in each 2×2 block", TEAL],
  ["Linear head", "Turns the final features into one score per class", BLUE],
];
cnnItems.forEach((it, i) => {
  const x = 0.7 + (i % 2) * 6.15, y = 1.95 + Math.floor(i / 2) * 2.35;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.85, h: 2.05, fill: { color: TINT }, rectRadius: 0.08, line: { type: "none" }, shadow: makeShadow() });
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: y + 0.55, w: 0.95, h: 0.95, fill: { color: it[2] }, line: { type: "none" } });
  s.addText(["⌗","⚡","▣","≡"][i], { x: x + 0.3, y: y + 0.55, w: 0.95, h: 0.95, align: "center", valign: "middle", fontFace: SANS, fontSize: 26, color: WHITE, margin: 0 });
  s.addText(it[0], { x: x + 1.45, y: y + 0.35, w: 4.2, h: 0.5, fontFace: HEAD, fontSize: 18, bold: true, color: INK, margin: 0 });
  s.addText(it[1], { x: x + 1.45, y: y + 0.92, w: 4.25, h: 0.95, fontFace: SANS, fontSize: 12.5, color: BODY, margin: 0, valign: "top" });
});
pageNum(s, 12);
s.addNotes("A convolutional neural network has four key pieces. Convolutions slide small filters to detect edges and textures. ReLU keeps the useful signal. Max pooling shrinks the image while keeping the strongest features. And a final linear layer turns the learned features into one score per class.");

// ============================================================ 13. CODE: model.py + architecture
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CODE · model.py", AMBER); title(s, "Step 3 — The CNN architecture");
codeCard(s, `
class SatCNN(nn.Module):
    def __init__(self, num_classes, in_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 16),  # 64 -> 32
            conv_block(16, 32),           # 32 -> 16
            conv_block(32, 64))           # 16 ->  8
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64, num_classes))   # one score / class
`, 0.7, 1.85, 7.5, 4.5, 12);
// mini architecture flow on right
s.addText("Data shape through the network", { x: 8.5, y: 1.95, w: 4.3, h: 0.4, fontFace: SANS, fontSize: 12.5, bold: true, color: MUTED, margin: 0 });
const arch = [["1×64×64","input"],["16×32×32","block 1"],["32×16×16","block 2"],["64×8×8","block 3"],["10","classes"]];
arch.forEach((a, i) => {
  const y = 2.5 + i * 0.82;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.5, y, w: 4.1, h: 0.62, fill: { color: i === arch.length-1 ? BLUE : DARK2 }, rectRadius: 0.06, line: { type: "none" } });
  s.addText(a[0], { x: 8.7, y, w: 2.4, h: 0.62, valign: "middle", fontFace: MONO, fontSize: 13, bold: true, color: WHITE, margin: 0 });
  s.addText(a[1], { x: 10.9, y, w: 1.6, h: 0.62, valign: "middle", align: "right", fontFace: SANS, fontSize: 11.5, color: i === arch.length-1 ? "DCE9F0" : "9FB8C6", margin: 0 });
  if (i < arch.length-1) s.addText("▼", { x: 10.2, y: y + 0.58, w: 0.6, h: 0.28, align: "center", fontFace: SANS, fontSize: 11, color: AMBER, margin: 0 });
});
pageNum(s, 13);
s.addNotes("Here is the architecture. Three conv blocks take us from one channel to 64 feature maps while the image shrinks from 64 down to 8. Adaptive average pooling collapses each map to a single number, dropout reduces overfitting, and a linear layer outputs ten class scores. The shape column on the right traces the data through the network.");

// ============================================================ 14. CONCEPT: how training works
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "How training works");
s.addText("The model repeats one loop thousands of times, nudging its weights to make fewer mistakes.", {
  x: 0.7, y: 1.75, w: 12, h: 0.4, fontFace: SANS, fontSize: 14.5, color: BODY, margin: 0 });
const loop = [
  ["Forward", "Run images through the model to get predictions"],
  ["Loss", "Measure how wrong they are (cross-entropy)"],
  ["Backward", "Compute how each weight affected the error"],
  ["Step", "Optimizer nudges weights to reduce the error"],
];
loop.forEach((l, i) => {
  const x = 0.7 + i * 3.13;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.7, w: 2.85, h: 2.2, fill: { color: i%2?DARK2:TINT }, rectRadius: 0.1, line: { type: "none" }, shadow: makeShadow() });
  numCircle(s, i+1, x + 0.28, y_(2.95), 0.55, i%2?TEAL:BLUE);
  s.addText(l[0], { x: x + 0.95, y: 2.98, w: 1.8, h: 0.5, fontFace: HEAD, fontSize: 17, bold: true, color: i%2?WHITE:INK, margin: 0 });
  s.addText(l[1], { x: x + 0.28, y: 3.65, w: 2.35, h: 1.1, valign: "top", fontFace: SANS, fontSize: 12, color: i%2?"B7CCD9":BODY, margin: 0 });
  if (i<3) s.addText("▶", { x: x + 2.78, y: 3.55, w: 0.45, h: 0.4, align: "center", fontFace: SANS, fontSize: 16, color: AMBER, margin: 0 });
});
s.addText("One full pass over all training images = one \"epoch\". We run ~15 epochs.", {
  x: 0.7, y: 5.35, w: 12, h: 0.5, fontFace: SANS, fontSize: 14, italic: true, color: MUTED, margin: 0 });
pageNum(s, 14);
s.addNotes("Training repeats one loop many times. Forward: run images through the model. Loss: measure how wrong the predictions are. Backward: compute how each weight contributed to that error. Step: nudge the weights to reduce it. One full pass over the data is an epoch; we run about fifteen.");

// ============================================================ 15. CODE: train.py
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CODE · train.py", AMBER); title(s, "Step 4 — The training loop");
codeCard(s, `
for epoch in range(1, epochs + 1):
    model.train()
    for x, y in train_loader:          # one batch at a time
        optimizer.zero_grad()          # clear old gradients
        loss = criterion(model(x), y)  # forward + measure error
        loss.backward()                # backpropagate gradients
        optimizer.step()               # update the weights

    # ---- validation: check, but do NOT learn ----
    val_acc, _, _ = evaluate(model, val_loader, device)
    if val_acc >= best_acc:            # keep the best version
        torch.save({"state_dict": model.state_dict(),
                    "classes": classes, "norm": norm}, path)
`, 0.7, 1.85, 7.8, 4.85, 12);
infoCard(s, 8.7, 1.85, 3.9, 4.85, "Key ideas", bullets([
  "zero_grad → backward → step is the heart of learning",
  "Adam optimizer adapts the step size automatically",
  "Validation never trains — it's an honest score",
  "We checkpoint the best model + its classes & normalization",
], BODY, 12.5), { fill: TINT });
pageNum(s, 15);
s.addNotes("This is that loop in code. The four lines - zero_grad, the loss, backward, and step - are the heart of learning. After each epoch we check accuracy on the validation set without training on it, and we save the best model along with its class names and normalization so inference matches exactly.");

// ============================================================ 16. CONCEPT: evaluation (chart)
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "Evaluating the model");
infoCard(s, 0.7, 1.85, 4.5, 4.75, "What we look at", bullets([
  "Accuracy: % of validation images classified correctly",
  "Confusion matrix: which classes get mixed up",
  "Overfitting: train loss keeps falling but val loss rises",
], BODY, 13.5), { fill: TINT });
s.addChart(pres.charts.LINE, [
  { name: "train loss", labels: ["1","3","5","7","9","11","13","15"], values: [1.76,1.26,1.10,0.99,0.95,0.92,0.91,0.88] },
  { name: "val loss",   labels: ["1","3","5","7","9","11","13","15"], values: [1.45,1.05,0.99,0.99,0.79,0.84,0.78,0.78] },
], { x: 5.5, y: 2.0, w: 7.2, h: 4.4, showTitle: true, title: "Loss per epoch (typical run)",
  titleColor: INK, titleFontFace: HEAD, titleFontSize: 15,
  chartColors: [BLUE, TEAL], lineSize: 3, lineSmooth: true, showLegend: true, legendPos: "b", legendColor: BODY,
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisTitle: "epoch", showCatAxisTitle: true, catAxisTitleColor: MUTED,
  valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" }, chartArea: { fill: { color: "FFFFFF" } } });
pageNum(s, 16);
s.addNotes("We judge the model three ways. Accuracy: percentage correct on validation. A confusion matrix: which classes get mixed up. And we watch for overfitting, where training loss keeps dropping but validation loss starts rising. The chart shows both losses falling together, which is healthy.");

// ============================================================ 17. CODE: utils.py evaluate
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CODE · utils.py", AMBER); title(s, "Measuring accuracy");
codeCard(s, `
@torch.no_grad()                  # no gradients while evaluating
def evaluate(model, loader, device):
    model.eval()                  # turn off dropout, etc.
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(x.to(device))
        preds = logits.argmax(1)  # highest score = prediction
        y_pred += preds.cpu().tolist()
        y_true += y.tolist()
    acc = (np.array(y_true) == np.array(y_pred)).mean()
    return acc, y_true, y_pred
`, 0.7, 1.85, 7.8, 4.5, 12);
infoCard(s, 8.7, 1.85, 3.9, 4.5, "Why no_grad + eval()", bullets([
  "We're only measuring, not learning → gradients off saves time/memory",
  "eval() makes layers like Dropout behave deterministically",
  "argmax picks the class with the highest score",
  "Compare predictions to truth → accuracy",
], BODY, 12.5), { fill: TINT });
pageNum(s, 17);
s.addNotes("The evaluate function runs the model over the validation set. The no_grad decorator and eval mode turn off training-only behaviour, saving time and making results deterministic. Argmax picks the highest-scoring class, and we compare predictions to the truth to get accuracy.");

// ============================================================ 18. CONCEPT: inference
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CONCEPT", TEAL); title(s, "Classifying a new image");
const inf = [
  ["Preprocess", "Exactly like training: grayscale → 0–1 → standardize", BLUE],
  ["Forward", "Run the image through the trained model → raw scores", TEAL],
  ["Softmax", "Turn scores into probabilities that sum to 1", BLUE],
  ["Argmax", "Pick the highest → the predicted class + confidence", TEAL],
];
inf.forEach((it, i) => {
  const y = 1.95 + i * 1.18;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.7, y, w: 7.2, h: 1.0, fill: { color: TINT }, rectRadius: 0.08, line: { type: "none" }, shadow: makeShadow() });
  numCircle(s, i+1, 0.95, y + 0.22, 0.56, it[2]);
  s.addText(it[0], { x: 1.75, y: y + 0.12, w: 2.2, h: 0.4, fontFace: HEAD, fontSize: 16, bold: true, color: INK, margin: 0 });
  s.addText(it[1], { x: 1.75, y: y + 0.52, w: 6.0, h: 0.4, fontFace: SANS, fontSize: 12.5, color: BODY, margin: 0 });
});
// result chip
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.4, y: 2.4, w: 4.2, h: 3.3, fill: { color: DARK2 }, rectRadius: 0.1, line: { type: "none" }, shadow: makeShadow() });
s.addText("EXAMPLE OUTPUT", { x: 8.4, y: 2.65, w: 4.2, h: 0.35, align: "center", fontFace: SANS, fontSize: 11, bold: true, color: TEAL, charSpacing: 2, margin: 0 });
s.addText("\"Forest\"", { x: 8.4, y: 3.1, w: 4.2, h: 0.7, align: "center", fontFace: HEAD, fontSize: 34, bold: true, color: WHITE, margin: 0 });
s.addText("confidence 0.93", { x: 8.4, y: 3.95, w: 4.2, h: 0.4, align: "center", fontFace: SANS, fontSize: 15, color: "B7CCD9", margin: 0 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.0, y: 4.55, w: 3.0, h: 0.32, fill: { color: "24435C" }, rectRadius: 0.05, line: { type: "none" } });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.0, y: 4.55, w: 2.79, h: 0.32, fill: { color: TEAL }, rectRadius: 0.05, line: { type: "none" } });
s.addText("93% of the probability mass", { x: 8.4, y: 4.95, w: 4.2, h: 0.4, align: "center", fontFace: SANS, fontSize: 11, italic: true, color: "8AA6B6", margin: 0 });
pageNum(s, 18);
s.addNotes("Inference has four steps. Preprocess the new image exactly as in training. Run it forward to get raw scores. Apply softmax to turn scores into probabilities that sum to one. Then argmax picks the winner, and its probability is the confidence. The example shows Forest at 93 percent.");

// ============================================================ 19. CODE: predict.py
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "CODE · predict.py", AMBER); title(s, "Step 5 — Predict on new images");
codeCard(s, `
def predict_image(model, classes, device, path):
    arr = np.asarray(Image.open(path).convert("L"),
                     dtype=np.float32) / 255.0
    arr = (arr - model.img_mean) / model.img_std   # SAME as train!
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    probs = F.softmax(model(x.to(device)), dim=1)  # -> probabilities
    idx = int(probs.argmax())                      # best class
    return classes[idx], float(probs[0, idx])      # label, confidence
`, 0.7, 1.85, 7.9, 4.0, 12);
infoCard(s, 8.7, 1.85, 3.9, 4.0, "The golden rule", bullets([
  "Preprocess new images EXACTLY like training images",
  "The saved normalization (mean/std) travels with the model",
  "softmax → probabilities, argmax → the winning label",
], BODY, 13), { fill: TINT, headColor: AMBER });
pageNum(s, 19);
s.addNotes("The golden rule of inference: preprocess new images exactly like training images. The saved normalization travels with the model, so this is automatic. Softmax gives probabilities, argmax gives the label, and we return both the label and the confidence.");

// ============================================================ 20. RESULTS (chart)
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "RESULTS", BLUE); title(s, "How well does it do?");
s.addChart(pres.charts.BAR, [
  { name: "accuracy", labels: ["Grayscale (ours)", "Colour / multispectral"], values: [76, 95] },
], { x: 0.7, y: 1.95, w: 6.6, h: 4.4, barDir: "col", chartColors: [TEAL, BLUE],
  showValue: true, dataLabelPosition: "outEnd", dataLabelColor: INK, dataLabelFontBold: true, dataLabelFormatCode: '0"%"',
  showLegend: false, catAxisLabelColor: BODY, valAxisLabelColor: MUTED, valAxisMaxVal: 100, valAxisMinVal: 0,
  valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" }, chartArea: { fill: { color: "FFFFFF" } },
  showTitle: true, title: "Validation accuracy (10 classes)", titleColor: INK, titleFontFace: HEAD, titleFontSize: 14 });
infoCard(s, 7.6, 1.95, 5.0, 4.4, "Reading the result", bullets([
  "~76% across 10 classes from black & white alone — solid for a tiny CNN",
  "Common mix-ups: River ↔ Highway (both thin lines); the three vegetation classes",
  "The gap to ~95% is mostly the colour & spectral bands we discarded",
  "An honest lesson: more informative inputs beat a fancier model",
], BODY, 13), { fill: TINT });
pageNum(s, 20);
s.addNotes("About 76 percent across ten classes, from black and white alone, with a tiny CNN. The common mix-ups make sense: River and Highway are both thin lines, and the three vegetation classes look alike in grayscale. The gap to 95 percent is mostly the colour and spectral bands we discarded - the key lesson: better inputs often beat a fancier model.");

// ============================================================ 21. HOW TO RUN
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "HANDS-ON", BLUE); title(s, "Run it yourself");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.7, y: 1.95, w: 5.9, h: 4.4, fill: { color: TINT }, rectRadius: 0.1, line: { type: "none" }, shadow: makeShadow() });
s.addText("Locally", { x: 0.95, y: 2.15, w: 5, h: 0.4, fontFace: HEAD, fontSize: 18, bold: true, color: BLUE, margin: 0 });
codeCard(s, `
pip install -r requirements.txt

# downloads EuroSAT, trains, saves model
python -m src.train

# classify new, unseen images
python -m src.predict data/new_samples
`, 0.95, 2.7, 5.4, 3.4, 12.5);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.8, y: 1.95, w: 5.8, h: 4.4, fill: { color: DARK2 }, rectRadius: 0.1, line: { type: "none" }, shadow: makeShadow() });
s.addText("On Google Colab", { x: 7.05, y: 2.15, w: 5, h: 0.4, fontFace: HEAD, fontSize: 18, bold: true, color: TEAL, margin: 0 });
s.addText([
  ...bullets([
    "Open the self-contained Colab notebook",
    "Runtime ▸ Run all — nothing to install",
    "It downloads the data and trains in the browser",
    "Optional GPU: Runtime ▸ Change runtime type",
  ], "C7D8E2", 14),
], { x: 7.05, y: 2.75, w: 5.3, h: 3.4, valign: "top", margin: 0 });
pageNum(s, 21);
s.addNotes("Two ways to run. Locally: install requirements, then train and predict from the command line. Or open the self-contained Colab notebook and choose Run all; it downloads the data and trains in the browser with no setup, and you can switch on a free GPU.");

// ============================================================ 22. LIMITATIONS / NEXT STEPS
s = pres.addSlide(); s.background = { color: WHITE };
kicker(s, "GOING FURTHER", BLUE); title(s, "Limitations & next steps");
const nxt = [
  ["Use colour / more bands", "Feed RGB (in_channels=3) or all 13 Sentinel-2 bands — the biggest accuracy win"],
  ["More data & training", "Use all ~2,500 images/class, train longer"],
  ["Transfer learning", "Start from a pretrained network (e.g. ResNet)"],
  ["Different classes", "Swap in your own labelled categories"],
];
nxt.forEach((it, i) => {
  const x = 0.7 + (i % 2) * 6.15, y = 1.95 + Math.floor(i / 2) * 2.3;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.85, h: 2.0, fill: { color: TINT }, rectRadius: 0.08, line: { type: "none" }, shadow: makeShadow() });
  numCircle(s, i + 1, x + 0.28, y + 0.3, 0.55, i % 2 ? BLUE : TEAL);
  s.addText(it[0], { x: x + 1.0, y: y + 0.32, w: 4.6, h: 0.5, fontFace: HEAD, fontSize: 16.5, bold: true, color: INK, margin: 0 });
  s.addText(it[1], { x: x + 0.3, y: y + 0.95, w: 5.3, h: 0.9, valign: "top", fontFace: SANS, fontSize: 13, color: BODY, margin: 0 });
});
pageNum(s, 22);
s.addNotes("Where to go next. The biggest win is using colour or all thirteen Sentinel-2 bands. You can also use more data and train longer, try transfer learning from a pretrained network, or swap in your own classes.");

// ============================================================ 23. RECAP (dark)
s = pres.addSlide(); s.background = { color: DARK };
s.addText("RECAP", { x: 0.7, y: 0.7, w: 8, h: 0.4, fontFace: SANS, fontSize: 13, bold: true, color: TEAL, charSpacing: 3, margin: 0 });
s.addText("What you now understand", { x: 0.7, y: 1.1, w: 12, h: 0.7, fontFace: HEAD, fontSize: 28, bold: true, color: WHITE, margin: 0 });
const recap = [
  "Image classification = image → label, learned from examples",
  "We use real Sentinel-2 satellite images, in black & white (1 channel)",
  "Images are just numbers: pixels → 0–1 → standardized tensors",
  "A small CNN extracts features (conv + pool) and scores 10 classes",
  "Training = forward → loss → backward → step, repeated over epochs",
  "We evaluate honestly on a held-out set, then classify new images",
];
s.addText(bullets(recap, "D5E2EA", 16).map(r => ({ ...r, options: { ...r.options, paraSpaceAfter: 12 } })), {
  x: 0.9, y: 2.1, w: 11.6, h: 4.6, valign: "top", margin: 0 });
pageNum(s, 23, true);
s.addNotes("To recap: classification maps an image to a label, learned from examples. We used real satellite images in black and white, turned pixels into standardized tensors, built a small CNN, trained with the forward-loss-backward-step loop, and evaluated honestly before classifying new images.");

// ============================================================ 24. CLOSING (dark)
s = pres.addSlide(); s.background = { color: DARK };
s.addShape(pres.shapes.OVAL, { x: -2.0, y: 3.6, w: 6.5, h: 6.5, fill: { color: DARK, transparency: 100 }, line: { color: "1E3A52", width: 1.5 } });
s.addShape(pres.shapes.OVAL, { x: 11.0, y: -2.3, w: 5.2, h: 5.2, fill: { color: DARK, transparency: 100 }, line: { color: "1E3A52", width: 1.5 } });
s.addText("Thank you", { x: 0.9, y: 2.5, w: 11, h: 1.0, fontFace: HEAD, fontSize: 48, bold: true, color: WHITE, margin: 0 });
s.addText("Concepts and code for black-and-white satellite image classification.", {
  x: 0.9, y: 3.7, w: 11, h: 0.5, fontFace: SANS, fontSize: 18, color: "AFC4D1", margin: 0 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.9, y: 4.6, w: 6.4, h: 0.7, fill: { color: TEAL }, rectRadius: 0.1, line: { type: "none" } });
s.addText("github.com/appjr/ASFTraining", { x: 0.9, y: 4.6, w: 6.4, h: 0.7, align: "center", valign: "middle", fontFace: MONO, fontSize: 15, bold: true, color: WHITE, margin: 0 });
pageNum(s, 24, true);
s.addNotes("That is the full pipeline - concepts and code. Everything is in the repo, including the notebooks and this deck. Thanks, and happy to take questions.");

pres.writeFile({ fileName: "Satellite_Classification_Slides.pptx" }).then(f => console.log("WROTE", f));
