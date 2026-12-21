// blocks.json (from report/build_report.py) -> report.docx. Usage: node build_docx.js blocks.json report.docx
// Needs the npm package "docx" (npm install --prefix report).
const fs = require("fs");
const {
  AlignmentType, BorderStyle, Document, Footer, Header, HeadingLevel, ImageRun, LevelFormat, PageBreak,
  PageNumber, Packer, Paragraph, ShadingType, Table, TableCell, TableOfContents, TableRow, TextRun, WidthType,
} = require("docx");

const [, , specPath, outPath] = process.argv;
const { meta, blocks } = JSON.parse(fs.readFileSync(specPath, "utf8"));

const FONT = "Calibri", MONO = "Consolas", INK = "1A1A1A", HEAD = "1F3864", MUTED = "595959";
const PAGE = { width: 11906, height: 16838 }, MARGIN = 1134;            // A4, 2 cm margins
const CONTENT = PAGE.width - 2 * MARGIN;                                  // 9638 DXA
const CONTENT_PX = Math.floor(CONTENT / 15);                              // 96 px per inch, 1440 DXA per inch

function runs(list, base = {}) {
  return list.map((r) => new TextRun({
    text: r.text, bold: r.bold || base.bold, italics: r.italics || base.italics,
    font: r.code ? MONO : FONT, size: r.code ? Math.max((base.size || 22) - 2, 14) : base.size,
    color: base.color,
  }));
}

function plain(list) { return list.map((r) => r.text).join(""); }

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(rows) {
  const n = rows[0].length;
  const size = n >= 7 ? 16 : 18;                                          // 8 pt or 9 pt
  const together = rows.length <= 20;
  // column widths proportional to content length (header words wrap, so they count less)
  const weight = Array.from({ length: n }, (_, j) => {
    const body = Math.max(...rows.slice(1).map((r) => plain(r[j] || []).length), 1);
    const head = Math.max(...plain(rows[0][j] || []).split(/\s+/).map((w) => w.length));
    return Math.max(Math.min(Math.max(body, head), 48), 4);
  });
  const total = weight.reduce((a, b) => a + b, 0);
  const widths = weight.map((w) => Math.floor((w / total) * CONTENT));
  widths[n - 1] += CONTENT - widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: CONTENT, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((row, i) => new TableRow({
      tableHeader: i === 0,
      cantSplit: true,
      children: row.map((cell, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA },
        borders,
        shading: i === 0 ? { fill: "E8ECF2", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 40, bottom: 40, left: 70, right: 70 },
        children: [new Paragraph({
          spacing: { before: 0, after: 0, line: 240 },
          keepNext: together && i < rows.length - 1,                      // keeps a short table on one page
          children: runs(cell, { size, bold: i === 0 }),
        })],
      })),
    })),
  });
}

function image(b) {
  const maxH = 820;
  let w = Math.min(b.width, CONTENT_PX), h = Math.round((b.height * w) / b.width);
  if (h > maxH) { w = Math.round((w * maxH) / h); h = maxH; }
  return new Paragraph({
    alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
    children: [new ImageRun({
      type: "png", data: fs.readFileSync(b.path), transformation: { width: w, height: h },
      altText: { title: b.alt, description: b.alt, name: b.alt },
    })],
  });
}

function titlePage() {
  const p = (text, opts = {}) => new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: opts.before || 0, after: opts.after || 120 },
    children: [new TextRun({ text, font: FONT, size: opts.size || 24, bold: opts.bold, color: opts.color || INK })],
  });
  const out = [
    p(meta.dept, { before: 1800, size: 28, bold: true }),
    p(meta.course, { size: 24, after: 1200 }),
    p(meta.title, { size: 48, bold: true, color: HEAD, after: 160 }),
    p(meta.subtitle, { size: 30, color: HEAD, after: 1400 }),
  ];
  for (const [name, id, cls] of meta.authors) {
    out.push(p(name, { size: 26, bold: true, after: 20 }));
    out.push(p(`Qalam ${id} · ${cls}`, { size: 22, color: MUTED, after: 240 }));
  }
  out.push(p(`Instructor: ${meta.instructor}`, { before: 600, size: 24 }));
  out.push(new Paragraph({ children: [new PageBreak()] }));
  out.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Contents")] }));
  out.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
  out.push(new Paragraph({ children: [new PageBreak()] }));
  return out;
}

const children = titlePage();
let listInstance = 0, prevWasOrdered = false;
for (const b of blocks) {
  if (b.type === "h") {
    const level = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][b.level - 1];
    children.push(new Paragraph({ heading: level, children: [new TextRun(b.text)] }));
  } else if (b.type === "p") {
    children.push(new Paragraph({ spacing: { after: 120 }, children: runs(b.runs) }));
  } else if (b.type === "li") {
    if (b.ordered && !prevWasOrdered) listInstance += 1;
    children.push(new Paragraph({
      numbering: b.ordered ? { reference: "numbers", level: 0, instance: listInstance } : { reference: "bullets", level: 0 },
      spacing: { after: 60 }, children: runs(b.runs),
    }));
  } else if (b.type === "table") {
    children.push(table(b.rows));
    children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  } else if (b.type === "image") {
    children.push(image(b));
  } else if (b.type === "caption") {
    children.push(new Paragraph({
      keepNext: b.kind === "Table", spacing: { before: b.kind === "Table" ? 160 : 0, after: 160 },
      alignment: b.kind === "Figure" ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: runs(b.runs, { italics: true, size: 19, color: MUTED }),
    }));
  }
  prevWasOrdered = b.type === "li" && b.ordered;
}

const heading = (size, before, after, color = HEAD) => ({
  run: { font: FONT, size, bold: true, color },
  paragraph: { spacing: { before, after }, keepNext: true, keepLines: true },
});

const doc = new Document({
  creator: meta.authors.map((a) => a[0]).join(", "),
  title: `${meta.title}: ${meta.subtitle}`,
  styles: {
    default: {
      document: { run: { font: FONT, size: 22, color: INK }, paragraph: { spacing: { line: 276 } } },
      title: heading(32, 0, 240),
      heading1: heading(32, 360, 160),
      heading2: heading(26, 240, 100),
      heading3: heading(23, 200, 80, "2F5496"),
    },
    paragraphStyles: [1, 2].map((k) => ({
      id: `TOC${k}`, name: `toc ${k}`, basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { size: k === 1 ? 21 : 20, bold: k === 1 },
      paragraph: { spacing: { before: k === 1 ? 80 : 0, after: 0, line: 252 }, indent: { left: (k - 1) * 300 } },
    })),
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: PAGE, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } }, titlePage: true },
    headers: {
      first: new Header({ children: [new Paragraph({ children: [] })] }),
      default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
        children: [new TextRun({ text: meta.short, size: 16, color: MUTED })] })] }),
    },
    footers: {
      first: new Footer({ children: [new Paragraph({ children: [] })] }),
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: MUTED })] })] }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outPath, buf); console.log(`wrote ${outPath}`); });
