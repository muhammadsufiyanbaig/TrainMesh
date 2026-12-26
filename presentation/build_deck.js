// TrainMesh presentation generator.
// Run (PowerShell): $env:NODE_PATH="C:\Users\I-TECH\.venvs\pptx-tools\node_modules"; node presentation\build_deck.js
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const SKILL = "C:/Users/I-TECH/.claude/skills/synced/02dbff3b-cf7f-45ef-b5fb-47da6f8ecd87_cc42264b-e262-4082-9af4-2bc6ffd9f729/pptx";
const { applyTheme } = require(SKILL + "/scripts/apply_theme.js");

const ROOT = "C:/Users/I-TECH/OneDrive/Desktop/Projects/Train Mesh";
const FIG = ROOT + "/report/figures";
const OUT = ROOT + "/presentation/TrainMesh_Presentation.pptx";

// ---- palette (mirrors THEME below) ----
const INK = "0F1D28", INK2 = "1B2F3F", TEAL = "14A89A", TEAL_D = "0B7A70", AMBER = "F5A524";
const LIGHT = "F2F6F7", WHITE = "FFFFFF", TEXT = "12202B", MUTED = "4A5B67", GRID = "D5DEE3", GRAY = "8A9AA5", RED = "E4572E", BLUE = "3B82A0";

const THEME = {
  name: "TrainMesh",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: TEXT, lt1: WHITE, dk2: INK, lt2: LIGHT,
    accent1: TEAL, accent2: AMBER, accent3: RED, accent4: BLUE, accent5: GRAY, accent6: INK2,
    hlink: TEAL_D, folHlink: GRAY,
  },
};

async function iconPng(name, color) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

async function meshPng(nodes, links, w, h, lineColor, nodeColor, spokeOpacity) {
  let s = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">`;
  for (const [a, b, ring] of links) {
    const A = nodes[a], B = nodes[b];
    s += `<line x1="${A[0]}" y1="${A[1]}" x2="${B[0]}" y2="${B[1]}" stroke="#${ring ? lineColor : nodeColor}" stroke-width="${ring ? 5 : 3}" stroke-opacity="${ring ? 1 : spokeOpacity}"/>`;
  }
  for (const [x, y, r, c] of nodes) s += `<circle cx="${x}" cy="${y}" r="${r}" fill="#${c || nodeColor}"/>`;
  s += "</svg>";
  const buf = await sharp(Buffer.from(s)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
  pres.title = "TrainMesh: Train one model on many ordinary computers";
  pres.author = "TrainMesh team, SMIU BSDS-6-A";
  pres.subject = "Parallel and Distributed Computing course project";

  const mini = await meshPng([[20, 60, 12, TEAL], [70, 20, 9, AMBER], [120, 62, 12, TEAL], [70, 100, 9, TEAL]],
    [[0, 1, true], [1, 2, true], [2, 3, true], [3, 0, true]], 140, 120, TEAL, TEAL, 1);
  const big = await meshPng([[300, 300, 64, AMBER], [90, 90, 40, TEAL], [510, 90, 40, TEAL], [510, 510, 40, TEAL], [90, 510, 40, TEAL]],
    [[1, 2, true], [2, 3, true], [3, 4, true], [4, 1, true], [0, 1, false], [0, 2, false], [0, 3, false], [0, 4, false]],
    600, 600, TEAL, "7FD6CC", 0.55);

  // ---- layouts ----
  pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: INK }, objects: [] });
  pres.defineSlideMaster({
    title: "CONTENT_LIGHT",
    background: { color: LIGHT },
    objects: [
      { image: { x: 12.0, y: 0.38, w: 0.82, h: 0.7, data: mini } },
      { text: { text: "TrainMesh  |  Parallel & Distributed Computing  |  SMIU", options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontSize: 11, color: MUTED, margin: 0 } } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 11.2, h: 0.85, fontFace: "Cambria", fontSize: 34, bold: true, color: TEXT, valign: "middle", align: "left", margin: 0 }, text: "Title" } },
    ],
    slideNumber: { x: 12.1, y: 7.05, w: 0.63, h: 0.3, fontSize: 11, color: MUTED, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CLOSE_DARK",
    background: { color: INK },
    slideNumber: { x: 12.1, y: 7.05, w: 0.63, h: 0.3, fontSize: 11, color: GRAY, align: "right" },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.4, w: 11.9, h: 0.85, fontFace: "Cambria", fontSize: 34, bold: true, color: WHITE, valign: "middle", align: "left", margin: 0 }, text: "Title" } },
    ],
  });

  // ---- helpers ----
  const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 8, offset: 2, angle: 90 });
  const T = (s, text, x, y, w, h, o = {}) =>
    s.addText(text, Object.assign({ x, y, w, h, margin: 0, isTextBox: true, valign: "top", color: TEXT, fontSize: 16 }, o));
  const card = (s, x, y, w, h, fill = WHITE, name = "card") =>
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.12, objectName: name, shadow: shadow() });
  const iconCache = {};
  const ic = async (name, color) => (iconCache[name + color] ||= await iconPng(name, color));
  const iconCircle = async (s, x, y, d, name, bg = TEAL, fg = WHITE) => {
    s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg, width: 0 }, objectName: "icon circle " + name });
    const p = d * 0.27;
    s.addImage({ data: await ic(name, fg), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: name.replace(/^Fa/, "") + " icon" });
  };
  const chartBase = () => ({
    catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 14, valAxisLabelFontSize: 14,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
    showTitle: true, titleColor: TEXT, titleFontSize: 16, titleFontFace: "+mn-lt",
    showCatAxisTitle: true, showValAxisTitle: true, catAxisTitleColor: MUTED, valAxisTitleColor: MUTED,
    catAxisTitleFontSize: 14, valAxisTitleFontSize: 14, catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt",
    legendColor: TEXT, legendFontSize: 14, legendFontFace: "+mn-lt",
  });
  const NOTE = (area) => `\n\nSpeaker: ${area}`;
  const COMMS = "Comms+coordinator (suggested: Sufiyan)", ALG = "Algorithms", TRAIN = "Training engine", EVAL = "Evaluation";
  const content = (section, title) => {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  };
  const dark = (s, x, y, w, h, name) =>
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: INK }, line: { color: INK, width: 0 }, rectRadius: 0.12, shadow: shadow(), objectName: name });

  // ---- diagram helpers ----
  const CAVEAT = "Emulated cluster on one 8-core machine, not a real LAN";
  const foot = (s, text, y = 6.66, x = 0.6, w = 8.25) => T(s, text, x, y, w, 0.3, { fontSize: 12, italic: true, color: MUTED });
  const box = (s, text, x, y, w, h, fill = WHITE, o = {}) =>
    s.addText(text, Object.assign({ shape: pres.ShapeType.roundRect, x, y, w, h, fill: { color: fill }, line: { color: o.border || fill, width: o.border ? 1.5 : 0 }, align: "center", valign: "middle", fontSize: 14, color: TEXT, margin: 4 }, o.shape ? {} : { rectRadius: 0.08 }, o));
  const arrow = (s, x1, y1, x2, y2, color = MUTED, both = false) =>
    s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1,
      line: { color, width: 2, endArrowType: "triangle", beginArrowType: both ? "triangle" : "none" } });
  const num = (s, n, x, y, d, bg = TEAL, fg = WHITE) =>
    box(s, String(n), x, y, d, d, bg, { shape: pres.ShapeType.ellipse, color: fg, bold: true, fontSize: d > 0.45 ? 18 : 14, fontFace: "Cambria", margin: 0 });
  const stepCards = (s, rows, x, y, w, h, gap, bg = TEAL) => rows.forEach((r, i) => {
    const yy = y + i * (h + gap);
    card(s, x, yy, w, h, WHITE, "step card " + (i + 1));
    num(s, i + 1, x + 0.18, yy + (h - 0.5) / 2, 0.5, bg);
    T(s, [{ text: r[0], options: { bold: true, fontSize: 17, breakLine: true } }, { text: r[1], options: { fontSize: 14, color: MUTED } }], x + 0.85, yy + 0.04, w - 1.0, h - 0.08, { valign: "middle" });
  });
  // The dark side card every process slide uses for the "why".
  const why = async (s, rows, x = 9.1, y = 1.45, w = 3.63, h = 5.25) => {
    dark(s, x, y, w, h, "why this design card");
    await iconCircle(s, x + 0.22, y + 0.2, 0.5, "FaLightbulb", AMBER, INK);
    T(s, "Why this design", x + 0.85, y + 0.2, w - 1.0, 0.5, { fontSize: 19, bold: true, color: WHITE, valign: "middle" });
    const runs = [];
    rows.forEach(([lead, text], i) => {
      runs.push({ text: lead, options: { bold: true, color: "7FD6CC", breakLine: true } });
      runs.push({ text, options: { color: "E6EEF2", breakLine: i < rows.length - 1, paraSpaceAfter: 10 } });
    });
    T(s, runs, x + 0.25, y + 0.88, w - 0.45, h - 1.0, { fontSize: 14 });
  };
  const table = (s, head, rows, x, y, colW, rowH, size = 14) => {
    const hd = head.map(t => ({ text: t, options: { bold: true, color: WHITE, fill: { color: INK } } }));
    const body = rows.map((r, i) => r.map((t, j) => ({ text: t, options: { bold: j === 0, color: j === 1 ? TEAL_D : TEXT, fill: { color: i % 2 ? "E8F0F2" : WHITE } } })));
    s.addTable([hd, ...body], { x, y, w: colW.reduce((a, b) => a + b, 0), colW, rowH, fontSize: size, color: TEXT, valign: "middle", border: { type: "solid", color: GRID, pt: 0.75 }, margin: 0.08 });
  };

  // ======== TITLE ========
  pres.addSection({ title: "Introduction" });
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
    s.addImage({ data: big, x: 8.6, y: 1.2, w: 4.4, h: 4.4, altText: "Mesh of worker nodes linked in a ring around a coordinator" });
    T(s, "TrainMesh", 0.7, 0.9, 7.6, 1.3, { fontFace: "Cambria", fontSize: 66, bold: true, color: WHITE, valign: "middle" });
    T(s, "Train one model on many ordinary computers", 0.7, 2.25, 7.4, 0.9, { fontSize: 26, color: "5FD9CC", italic: true });
    T(s, "Parallel & Distributed Computing  |  BSDS-6-A, SMIU\nInstructor: Amjad Ali", 0.7, 3.35, 7.4, 0.8, { fontSize: 18, color: "D6E2E8" });
    const team = [["Muhammad Sufiyan Baig", "BDA-24S-001"], ["Muhammad Ehsan", "BDA-24S-028"], ["Sumair Uddin Siddiqui", "BDA-24S-017"], ["Abdul Moez", "BDA-24S-031"]];
    team.forEach(([n, id], i) => {
      const x = 0.7 + (i % 2) * 3.9, y = 4.5 + Math.floor(i / 2) * 0.85;
      T(s, [{ text: n, options: { bold: true, color: WHITE, breakLine: true } }, { text: id, options: { color: "9FB4C0" } }], x, y, 3.7, 0.7, { fontSize: 16 });
    });
    T(s, "December 2026", 0.7, 6.4, 4, 0.4, { fontSize: 16, color: AMBER, bold: true });
    s.addNotes("Good morning. We are presenting TrainMesh, our Parallel and Distributed Computing project: a Python library that trains one PyTorch model across several ordinary computers on a local network. The team is Sufiyan, Ehsan, Sumair and Abdul Moez. We cover the problem, why we chose each technology, how every part works step by step, and measured results, with a live demo." + NOTE(COMMS));
  }

  // ======== PROBLEM ========
  {
    const s = content("Introduction", "One machine is slow while others sit idle");
    card(s, 0.6, 1.5, 6.3, 5.0, WHITE, "idle machines panel");
    T(s, "A typical lab or office", 0.95, 1.75, 5.6, 0.4, { fontSize: 20, bold: true });
    for (let i = 0; i < 4; i++) {
      const x = 0.95 + i * 1.45, busy = i === 0;
      await iconCircle(s, x, 2.6, 1.15, "FaDesktop", busy ? AMBER : "C9D4DA", busy ? INK : "5B6B77");
      T(s, busy ? "training" : "idle", x - 0.1, 3.9, 1.35, 0.4, { fontSize: 16, bold: busy, color: busy ? TEXT : MUTED, align: "center" });
    }
    T(s, "One computer carries the whole job. The rest of the network does nothing.", 0.95, 4.8, 5.6, 1.2, { fontSize: 18, color: MUTED });
    T(s, "And using them together is hard", 7.4, 1.6, 5.3, 0.5, { fontSize: 22, bold: true });
    const rows = [["FaCogs", "Launch config", "Ranks, environment variables, IP addresses"], ["FaDatabase", "Data sharding", "Every machine must read a different slice"], ["FaBolt", "Crashes", "One dead machine can lose the whole run"]];
    for (let i = 0; i < rows.length; i++) {
      const y = 2.4 + i * 1.4;
      card(s, 7.4, y, 5.33, 1.2, WHITE, "burden row " + (i + 1));
      await iconCircle(s, 7.65, y + 0.25, 0.7, rows[i][0], TEAL);
      T(s, [{ text: rows[i][1], options: { bold: true, fontSize: 20, breakLine: true } }, { text: rows[i][2], options: { fontSize: 16, color: MUTED } }], 8.6, y + 0.2, 4.0, 0.85, { valign: "middle" });
    }
    s.addNotes("The starting point is simple. In a lab or office you have many computers, but a training job uses one while the others sit idle. Using them together normally means choosing ranks, setting environment variables, sharding the data yourself, and accepting that one crash can lose the whole run. TrainMesh exists to remove that setup burden and to make the cluster tolerate slow or failing machines." + NOTE(COMMS));
  }

  // ======== SOLUTION ========
  {
    const s = content("Introduction", "Two commands to a cluster");
    const codeBox = (y, h, label, lines) => {
      s.addShape(pres.ShapeType.roundRect, { x: 0.6, y, w: 7.7, h, fill: { color: INK }, line: { color: INK, width: 0 }, rectRadius: 0.12, objectName: "code block " + label, shadow: shadow() });
      T(s, label, 0.9, y + 0.2, 7.1, 0.35, { fontSize: 14, color: "7FD6CC", bold: true });
      T(s, lines, 0.9, y + 0.65, 7.2, h - 0.8, { fontFace: "Courier New", fontSize: 16, color: "E6EEF2", valign: "top" });
    };
    codeBox(1.5, 1.95, "Main machine: your training script", [
      { text: "Trainer(model, dataset, loss_fn,", options: { breakLine: true } },
      { text: "        optimizer, strategy=\"ring\"", options: { breakLine: true } },
      { text: "       ).fit(min_workers=3, token=\"T\")" }]);
    codeBox(3.65, 1.4, "Every other machine", [{ text: "trainmesh join <ip>:29500 --token T" }]);
    codeBox(5.2, 1.4, "Install (published on PyPI)", [{ text: "pip install trainmesh" }]);
    const pts = [["FaKey", "No ranks or env vars", "Discovery and mutual authentication are automatic"], ["FaDatabase", "Data stays local", "Each worker reads its own copy; no samples are sent"], ["FaProjectDiagram", "Algorithms from scratch", "Ring and parameter server over asyncio TCP"]];
    for (let i = 0; i < 3; i++) {
      const y = 1.5 + i * 1.6;
      card(s, 8.7, y, 4.03, 1.4, WHITE, "benefit " + (i + 1));
      await iconCircle(s, 8.95, y + 0.4, 0.6, pts[i][0], TEAL);
      T(s, [{ text: pts[i][1], options: { bold: true, fontSize: 18, breakLine: true } }, { text: pts[i][2], options: { fontSize: 14, color: MUTED } }], 9.75, y + 0.15, 2.85, 1.1, { valign: "middle" });
    }
    s.addNotes("This is the whole user experience. On the main machine you write a normal training script and call Trainer dot fit. On every other machine you run one command, trainmesh join, with the coordinator address and a token. The library handles discovery, authentication, data sharding, gradient synchronisation, slow workers and failures. The package is published on PyPI, so installing it is one pip command. The ring and parameter-server algorithms are written by us over asyncio TCP, not borrowed from torch distributed, because demonstrating them is the point of the course." + NOTE(COMMS));
  }

  // ======== OBJECTIVES / SCOPE ========
  {
    const s = content("Introduction", "Objectives and final scope");
    card(s, 0.6, 1.5, 7.3, 5.2, WHITE, "done panel");
    await iconCircle(s, 0.95, 1.75, 0.55, "FaCheck", TEAL);
    T(s, "Built and measured", 1.7, 1.78, 5, 0.5, { fontSize: 22, bold: true, valign: "middle" });
    const done = ["Ring all-reduce", "Synchronous and asynchronous parameter server", "Load balancing for slow workers", "Auto-restart from a checkpoint", "Emulated cluster for one-machine benchmarks"];
    for (let i = 0; i < done.length; i++) {
      const y = 2.55 + i * 0.8;
      await iconCircle(s, 0.95, y, 0.45, "FaCheck", "D5F1EE", TEAL_D);
      T(s, done[i], 1.65, y, 6.0, 0.45, { fontSize: 18, valign: "middle" });
    }
    card(s, 8.2, 1.5, 4.53, 5.2, WHITE, "future panel");
    await iconCircle(s, 8.55, 1.75, 0.55, "FaHourglassHalf", AMBER, INK);
    T(s, "Future work", 9.3, 1.78, 3.2, 0.5, { fontSize: 22, bold: true, valign: "middle" });
    const fut = ["Full in-place recovery", "fp16 compression", "Live dashboard", "TLS"];
    for (let i = 0; i < fut.length; i++) {
      const y = 2.55 + i * 0.8;
      await iconCircle(s, 8.55, y, 0.45, "FaClock", "FCE8C2", "9A6200");
      T(s, fut[i], 9.25, y, 3.3, 0.45, { fontSize: 18, valign: "middle" });
    }
    s.addNotes("We froze the scope early. Built and measured: ring all-reduce, synchronous and asynchronous parameter server, load balancing for slow workers, automatic restart from a checkpoint, and an emulated cluster so we can benchmark on one machine. Deliberately left as future work: in-place recovery without restarting the job, fp16 compression, a live dashboard and TLS. Every future item is a conscious scope decision, not an oversight." + NOTE(COMMS));
  }

  // ======== TECHNOLOGY CHOICES (2 slides) ========
  {
    const head = ["Need", "Chosen", "Rejected", "Why"];
    const cw = [2.05, 2.75, 2.35, 4.98];
    let s = content("Introduction", "Technology choices: language to security");
    table(s, head, [
      ["Language and ML framework", "Python 3.10+ and PyTorch (CPU)", "TensorFlow, C++", "Autograd and models come free; the team knows Python; the course is about the distributed layer"],
      ["Distributed layer", "Built from scratch", "PyTorch DDP, Horovod", "They hide all-reduce, the parameter server and fault handling; building those is the point"],
      ["Transport", "Raw TCP sockets", "UDP, gRPC, MPI, HTTP", "TCP is reliable and ordered; gRPC has a 4 MB default limit; MPI needs a runtime on every PC"],
      ["Concurrency", "asyncio, plus a training thread on workers", "Thread per connection, multiprocessing", "One loop drives many sockets and timers; heartbeats keep flowing during compute"],
      ["Message format", "Binary frame: JSON header + raw bytes", "pickle all, protobuf, msgpack", "Header is easy to debug; gradients travel as raw fp32 with no code-execution risk"],
      ["Shipping user code", "cloudpickle, once, after authentication", "Copy script to every PC, pickle", "Workers only run trainmesh join; standard pickle stores functions by name"],
    ], 0.6, 1.45, cw, [0.45, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78]);
    s.addNotes("This table is the summary of our main decisions, and each one gets its own slide later. We use Python and PyTorch because autograd and layers come free, and our course is about the distributed layer, not the maths kernels. We built that layer ourselves instead of using DDP or Horovod, because those hide the all-reduce, the parameter server and the failure handling that we want to demonstrate. We use raw TCP because it is reliable and ordered, so a lost packet cannot corrupt a gradient sum. gRPC has a 4 megabyte default message limit, and MPI needs a runtime and host files on every PC and by default aborts the whole job when one rank fails. The coordinator uses one asyncio loop, and each worker adds a separate network thread so heartbeats continue during compute. Messages are a small JSON header followed by raw bytes. User code is shipped once with cloudpickle, only after authentication." + NOTE(COMMS));
    s = content("Introduction", "Technology choices: algorithms to benchmarks");
    table(s, head, [
      ["Authentication", "Mutual HMAC-SHA256 with a shared token", "TLS certificates, no auth", "Standard library only; a fake coordinator cannot run code on workers. No encryption: trusted LAN only"],
      ["Gradient aggregation", "Ring all-reduce and parameter server (sync, async)", "Tree all-reduce, PS only", "Ring has no central bottleneck; PS is the baseline and is needed for async"],
      ["Failure detection", "Heartbeats (1 s, dead after 5 s), EOF, COMM_FAILURE", "TCP keepalive", "By default keepalive waits about 2 hours; it misses a frozen process"],
      ["Recovery", "Checkpoint and restart with N−1 workers", "In-place re-plan, nothing", "Reuses the tested start-up path; fixed G keeps the maths identical"],
      ["Metrics", "JSONL, one JSON object per line", "CSV, database, TensorBoard", "Append-only; a crash loses at most the last line; loads into analysis scripts"],
      ["Benchmarks", "Emulated cluster on one 8-core machine", "Lab PCs, Docker + tc netem", "Real-cluster run not performed yet. tc netem needs Linux (a VM or container on this laptop)"],
    ], 0.6, 1.45, cw, [0.45, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78]);
    s.addNotes("The second half of the choices. Authentication is mutual HMAC with a shared token: it needs only the Python standard library and no certificates, and it is mutual because workers unpickle code sent by the coordinator. The price is that nothing is encrypted, so it is for a trusted LAN only. For gradients we implemented both ring all-reduce and a parameter server. Failures are detected by application heartbeats, because by default TCP keepalive takes hours. Recovery is a restart from a checkpoint with one worker fewer, which reuses the tested start-up path. Metrics are JSON lines because appending is safe. Benchmarks run on an emulated cluster on one machine. The real-cluster run has not been performed yet, and we say so openly; Linux's tc netem would have needed a virtual machine or container on our Windows laptop." + NOTE(COMMS));
  }

  // ======== ARCHITECTURE ========
  pres.addSection({ title: "Design" });
  {
    const s = content("Design", "Architecture: two planes");
    s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 1.4, w: 9.0, h: 5.1, fill: { color: WHITE }, line: { color: WHITE, width: 0 }, rectRadius: 0.12, shadow: shadow(), objectName: "diagram card" });
    s.addImage({ path: FIG + "/diagrams/architecture.png", x: 0.7, y: 1.48, w: 8.8, h: 8.8 / 1.763, altText: "Architecture diagram: coordinator with planner, parameter server, registry, checkpoints and metrics; three workers linked by a control plane and a ring data plane" });
    T(s, "Control plane coordinates. Data plane moves gradients worker to worker.", 0.6, 6.6, 9.0, 0.4, { fontSize: 16, italic: true, color: MUTED });
    const chips = [["FaBroadcastTower", "Control plane", "TCP 29500", "Handshake, plan, heartbeats, checkpoints", BLUE], ["FaExchangeAlt", "Data plane", "TCP 29501", "Ring traffic between neighbours; gradients skip the coordinator", AMBER]];
    for (let i = 0; i < 2; i++) {
      const y = 1.4 + i * 2.6, c = chips[i];
      card(s, 9.85, y, 2.88, 2.5, WHITE, c[1] + " card");
      await iconCircle(s, 10.05, y + 0.2, 0.55, c[0], c[4], i ? INK : WHITE);
      T(s, [{ text: c[1], options: { bold: true, fontSize: 18, breakLine: true } }, { text: c[2], options: { fontSize: 16, color: TEAL_D, bold: true } }], 10.7, y + 0.15, 1.95, 0.65, { valign: "middle" });
      T(s, c[3], 10.05, y + 0.95, 2.5, 1.45, { fontSize: 14, color: MUTED });
    }
    s.addNotes("The coordinator runs one asyncio event loop: Trainer.fit, the planner, the registry with heartbeats, the parameter server, checkpoints and metrics. Each worker holds a model replica and its own local data. There are two planes. The control plane is one TCP connection per worker to the coordinator for the handshake, the plan, heartbeats and checkpoints. The data plane is peer to peer in ring mode, so gradients never pass through the coordinator. All heavy work runs off the event loop so heartbeats are never starved." + NOTE(COMMS));
  }

  // ======== JOB LIFECYCLE ========
  {
    const s = content("Design", "One job runs in eight stages");
    const wx = 2.85, cx = 8.05;
    box(s, "Worker", wx - 0.65, 1.4, 1.3, 0.4, TEAL, { color: WHITE, bold: true });
    box(s, "Coordinator", cx - 0.75, 1.4, 1.5, 0.4, INK, { color: WHITE, bold: true });
    for (const x of [wx, cx]) s.addShape(pres.ShapeType.line, { x, y: 1.8, w: 0, h: 4.9, line: { color: GRAY, width: 1, dashType: "dash" } });
    const st = [["Join", "r", "TCP connect (trainmesh join)"], ["Authenticate", "b", "HELLO, CHALLENGE, AUTH, WELCOME"], ["Ship job", "l", "JOB_SPEC (model, data, loss, optimizer)"],
      ["Ready", "r", "READY (dataset length, speed)"], ["Plan", "l", "PLAN + PARAMS (initial weights)"], ["Train", "b", "Gradients, METRICS, HEARTBEAT"], ["Checkpoint", "r", "CKPT_STATE (rank 0 only)"], ["Finish", "l", "DONE; fit() returns the model"]];
    st.forEach(([name, dir, msg], i) => {
      const y = 1.93 + i * 0.6;
      num(s, i + 1, 0.6, y + 0.14, 0.38);
      T(s, name, 1.08, y + 0.14, 1.6, 0.38, { fontSize: 15, bold: true, valign: "middle" });
      T(s, msg, wx, y, cx - wx, 0.3, { fontSize: 14, align: "center" });
      const a = wx + 0.1, b = cx - 0.1;
      if (dir === "r") arrow(s, a, y + 0.38, b, y + 0.38, TEAL);
      else if (dir === "l") arrow(s, b, y + 0.38, a, y + 0.38, INK);
      else arrow(s, a, y + 0.38, b, y + 0.38, "9A6200", true);
    });
    await why(s, [["Auth comes first", "No pickled code is loaded before both sides have proved they know the token."],
      ["Dataset check before planning", "Each worker loads its own copy. A length mismatch aborts the job."],
      ["Same initial weights", "Every replica starts equal, so equal updates keep them equal."]]);
    s.addNotes("This is the whole job from start to finish. First, each worker runs trainmesh join and opens one TCP connection to the coordinator. Second, both sides authenticate with four messages: HELLO, CHALLENGE, AUTH and WELCOME. Third, the coordinator sends JOB_SPEC, which holds the model, the dataset factory, the loss and the optimizer factory. Fourth, each worker builds its dataset, measures its own speed and replies READY. Fifth, the coordinator checks that all dataset lengths match, then computes ranks, batch sizes, offsets and ring neighbours and sends PLAN and the initial weights. Sixth, training runs; workers report METRICS each step and a HEARTBEAT every second. Seventh, rank 0 sends checkpoints on a fixed schedule. Eighth, the coordinator broadcasts DONE and fit returns the trained model. The order matters: authentication must come before any code is unpickled, and the dataset check must come before planning." + NOTE(COMMS));
  }

  // ======== CONCURRENCY ========
  {
    const s = content("Design", "Heartbeats never wait for compute");
    card(s, 0.6, 1.45, 8.25, 2.45, WHITE, "coordinator process");
    T(s, "Coordinator process", 0.85, 1.6, 4, 0.35, { fontSize: 17, bold: true });
    box(s, [{ text: "asyncio event loop (one thread)", options: { bold: true, breakLine: true } }, { text: "all connections, heartbeats, timers" }], 0.85, 2.1, 3.4, 1.55, "D5F1EE");
    box(s, [{ text: "Executor threads", options: { bold: true, breakLine: true } }, { text: "build and step optimizer, torch.save, pickle the job" }], 5.2, 2.1, 3.4, 1.55, "FCE8C2");
    arrow(s, 4.33, 2.88, 5.12, 2.88, MUTED, true);
    card(s, 0.6, 4.1, 8.25, 2.6, WHITE, "worker process");
    T(s, "Worker process", 0.85, 4.25, 4, 0.35, { fontSize: 17, bold: true });
    box(s, [{ text: "Main thread", options: { bold: true, breakLine: true } }, { text: "PyTorch training loop: forward, backward, optimizer step" }], 0.85, 4.75, 3.2, 1.7, "FCE8C2");
    box(s, [{ text: "AsyncRunner thread", options: { bold: true, breakLine: true } }, { text: "asyncio loop: control link, heartbeats, ring traffic" }], 5.4, 4.75, 3.2, 1.7, "D5F1EE");
    arrow(s, 4.15, 5.6, 5.3, 5.6, MUTED, true);
    T(s, "hand-off", 4.05, 5.2, 1.35, 0.3, { fontSize: 12, color: MUTED, align: "center" });
    await why(s, [["One loop, not a thread per socket", "Shared state is handled by one thread, so it needs no thread locks."],
      ["Heavy work leaves the loop", "A blocked loop cannot read heartbeats, so healthy workers look dead. The first torch.optim call took 2–4 s."],
      ["Separate I/O thread on workers", "Forward and backward block for a long time; heartbeats must continue."]]);
    s.addNotes("Here is how each process does several things at once. The coordinator runs a single asyncio event loop that handles every socket, heartbeat and timer. Anything that needs a lot of CPU, such as building and stepping the optimizer, saving checkpoints or pickling the job, is sent to executor threads. We learned this the hard way: the first call into torch.optim lazily imports another module and took two to four seconds, which froze the loop and made healthy workers look dead. On a worker, the main thread runs the PyTorch training loop, and a background thread called AsyncRunner runs a second asyncio loop for the control connection, heartbeats and ring traffic. That way heartbeats keep flowing while the main thread is busy computing." + NOTE(COMMS));
  }

  // ======== WIRE PROTOCOL ========
  pres.addSection({ title: "Communication" });
  {
    const s = content("Communication", "Every message is one length-prefixed frame");
    const parts = [["\"TM\"", "2 B", 1.0, "D5F1EE"], ["version", "1 B", 1.1, "D5F1EE"], ["type", "1 B", 0.9, "D5F1EE"], ["header_len", "4 B", 1.6, "D5F1EE"], ["payload_len", "8 B", 2.1, "D5F1EE"], ["JSON header", "header_len bytes", 2.13, "FCE8C2"], ["raw payload", "payload_len bytes", 3.0, "F7CDBF"]];
    let x = 0.6;
    for (const [n, b, w, f] of parts) {
      box(s, [{ text: n, options: { bold: true, fontSize: 16, breakLine: true } }, { text: b, options: { color: MUTED } }], x, 1.4, w, 0.95, f, { border: WHITE });
      x += w + 0.05;
    }
    T(s, "Fixed 16-byte prefix (big-endian)", 0.6, 2.42, 6.9, 0.3, { fontSize: 12, color: MUTED, align: "center" });
    T(s, "How the receiver reads it", 0.6, 2.85, 6, 0.4, { fontSize: 18, bold: true });
    stepCards(s, [["Read exactly 16 bytes", "Check magic, version, type and the size limits"], ["Read header_len bytes", "Parse the JSON: step, rank, version and so on"], ["Read payload_len bytes", "In 1 MiB pieces; gradients are raw fp32 bytes"]], 0.6, 3.35, 8.25, 0.82, 0.12);
    T(s, "Types: HELLO, CHALLENGE, AUTH, WELCOME, JOB_SPEC, READY, PLAN, PARAMS, HEARTBEAT, METRICS, GRAD_PUSH, RING_CHUNK, PEER_HELLO, COMM_FAILURE, CKPT_STATE, ABORT, DONE, ERROR", 0.6, 6.25, 8.25, 0.55, { fontSize: 12, color: MUTED });
    await why(s, [["Length prefix", "TCP is a byte stream with no message borders."],
      ["TCP, not UDP", "No lost or reordered gradient data."],
      ["Not gRPC or MPI", "gRPC: 4 MB default limit. MPI: needs a runtime; by default a failed rank aborts the job."],
      ["Raw bytes", "No pickle cost or code risk."]], 9.1, 2.85, 3.63, 3.95);
    s.addNotes("All communication uses one frame format. It starts with a fixed 16-byte prefix: the magic letters TM, a version byte, a type byte, a 4-byte header length and an 8-byte payload length, all big-endian. Then comes a small JSON header and then the raw payload. TCP only gives a stream of bytes, so the lengths tell the receiver exactly where each message ends. Metadata is JSON, which is easy to read and debug. Gradients and parameters are raw float32 bytes, so there is no serialisation cost and no risk of running code from a message. We fixed one real bug here: the length of a memoryview counts elements, not bytes, which corrupted the stream, so we now always count bytes. We chose our own protocol over gRPC, which has a 4 megabyte default limit and hides the message passing, and over MPI, which needs a runtime on every PC and by default aborts the job when one rank fails." + NOTE(COMMS));
  }

  // ======== HMAC HANDSHAKE ========
  {
    const s = content("Communication", "Both sides prove they know the token");
    const wx = 1.55, cx = 7.9;
    box(s, "Worker", wx - 0.75, 1.4, 1.5, 0.45, TEAL, { color: WHITE, bold: true, fontSize: 16 });
    box(s, "Coordinator", cx - 0.85, 1.4, 1.7, 0.45, INK, { color: WHITE, bold: true, fontSize: 16 });
    for (const x of [wx, cx]) s.addShape(pres.ShapeType.line, { x, y: 1.85, w: 0, h: 3.65, line: { color: GRAY, width: 1, dashType: "dash" } });
    const msgs = [["HELLO", "versions, data port, client_nonce", 1], ["CHALLENGE", "random 32-byte nonce", -1], ["AUTH", "HMAC(token, \"auth:\" + nonce)", 1], ["WELCOME", "worker_id, HMAC(token, \"server:\" + client_nonce)", -1]];
    msgs.forEach(([m, d, dir], i) => {
      const y = 2.0 + i * 0.9;
      num(s, i + 1, wx + 0.15, y + 0.02, 0.36);
      T(s, [{ text: m + "  ", options: { bold: true, fontSize: 16 } }, { text: d, options: { color: MUTED } }], wx + 0.6, y, cx - wx - 0.65, 0.4, { fontSize: 14, valign: "middle" });
      if (dir > 0) arrow(s, wx + 0.1, y + 0.55, cx - 0.1, y + 0.55, TEAL);
      else arrow(s, cx - 0.1, y + 0.55, wx + 0.1, y + 0.55, INK);
    });
    card(s, 0.6, 5.65, 8.25, 1.1, WHITE, "hardening card");
    await iconCircle(s, 0.8, 5.9, 0.6, "FaShieldAlt", TEAL);
    T(s, [{ text: "Hardening", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "Before auth: 64 KiB payload cap, at most 64 handshakes. Constant-time compare. Token never sent or logged.", options: { color: MUTED } }], 1.6, 5.7, 7.1, 1.0, { fontSize: 14, valign: "middle" });
    await why(s, [["Mutual", "The worker runs the pickled job, so a fake coordinator must be rejected first."],
      ["Fresh nonces", "A recorded AUTH cannot be replayed."],
      ["Labels \"auth:\", \"server:\", \"peer:\"", "A MAC made for one purpose cannot be reused for another."],
      ["HMAC, not TLS", "Standard library, no certificates. Traffic is not encrypted: trusted LAN only."]]);
    s.addNotes("The handshake is four messages. The worker sends HELLO with its versions and a random client nonce. The coordinator replies with its own random 32-byte nonce. The worker answers with an HMAC-SHA256 of the word auth and that nonce, which proves it knows the token without sending it. The coordinator checks it, checks that Python, torch and trainmesh versions match, and replies WELCOME with its own HMAC over the client nonce. The worker checks that before it accepts any job. This direction matters most: the job is pickled code, so a fake coordinator would mean remote code execution. Ring neighbours use a lighter check, one PEER_HELLO message with no nonce, which can be replayed; we accept that only on a trusted LAN. There is no TLS, so ports 29500 and 29501 must never be exposed to the internet." + NOTE(COMMS));
  }

  // ======== SHIPPING THE JOB ========
  {
    const s = content("Communication", "The training code travels once, to every worker");
    stepCards(s, [["Collect the job", "Model, dataset factory, loss, optimizer factory, settings"],
      ["Pickle by value with cloudpickle", "Once, off the event loop; a lock protects cloudpickle's shared registry"],
      ["Send JOB_SPEC", "Only over a connection that passed mutual authentication"],
      ["Rebuild on the worker", "Load the job, build the dataset from its own disk, create its own optimizer"]], 0.6, 1.45, 8.25, 1.15, 0.22);
    await why(s, [["Workers have no script", "They only run trainmesh join."],
      ["cloudpickle, not pickle", "Pickle stores functions and classes by name; cloudpickle sends lambdas and __main__ classes by value."],
      ["Optimizer as a factory", "lambda params: SGD(...) binds to each worker's own parameters."],
      ["Dataset as a function", "Each worker loads the data locally; samples never cross the network."]]);
    s.addNotes("Workers do not have a copy of your script, so the code has to be sent to them. The coordinator collects the model, the dataset factory, the loss function, the optimizer factory and the settings, and serialises them once with cloudpickle. Standard pickle only stores the name of a function or class, so the worker would need the same file; cloudpickle sends the code itself. It is sent only after mutual authentication, because loading a pickle can run any code. The optimizer is passed as a factory, for example a lambda that takes parameters and returns SGD, because each worker must build it around its own parameters. The dataset is passed as a function, so each worker loads data from its own disk and no training samples travel over the network. Later state such as weights and checkpoints is loaded with weights_only set to true." + NOTE(TRAIN));
  }

  // ======== PDC CONCEPTS ========
  pres.addSection({ title: "Core ideas" });
  {
    const s = content("Core ideas", "PDC concepts: where and how we proved them");
    const cs = [
      ["FaLayerGroup", "Data parallelism", "training/sampler", "N workers = 1 worker"],
      ["FaServer", "Parameter server", "param_server.py", "PS step 250 to 411 ms at 100 Mbps"],
      ["FaSyncAlt", "Ring all-reduce", "worker/ring.py", "2.44x speedup at N = 4"],
      ["FaRandom", "Sync vs async", "max_staleness bound", "async 2.54x at N = 4"],
      ["FaBalanceScale", "Load balancing", "worker/profile.py", "712 to 264 ms per step"],
      ["FaHeartbeat", "Fault tolerance", "heartbeats + checkpoints", "killed at step 4, 60/60 done"],
      ["FaNetworkWired", "Message passing", "protocol/ (TCP frames)", "284 automated tests"],
      ["FaChartLine", "Scalability", "Karp-Flatt fraction", "serial part 0.33 to 0.21"],
    ];
    const cw = 2.83, ch = 2.45, gx = 0.27, gy = 0.3;
    for (let i = 0; i < cs.length; i++) {
      const x = 0.6 + (i % 4) * (cw + gx), y = 1.45 + Math.floor(i / 4) * (ch + gy);
      card(s, x, y, cw, ch, WHITE, "concept " + cs[i][1]);
      await iconCircle(s, x + 0.2, y + 0.2, 0.6, cs[i][0], i % 2 ? BLUE : TEAL);
      T(s, cs[i][1], x + 0.2, y + 0.95, cw - 0.4, 0.4, { fontSize: 18, bold: true });
      T(s, [{ text: "Where: " + cs[i][2], options: { color: MUTED, breakLine: true, paraSpaceAfter: 4 } }, { text: cs[i][3], options: { bold: true, color: TEAL_D } }], x + 0.2, y + 1.4, cw - 0.4, 1.0, { fontSize: 14 });
    }
    T(s, "Speedups: emulated cluster on one 8-core machine", 0.6, 6.72, 12.13, 0.3, { fontSize: 14, italic: true, color: MUTED });
    s.addNotes("This map links each course concept to the place it lives in our code and to the evidence. Data parallelism is proven by tests where N workers match one worker. The parameter server and ring all-reduce are separate implementations that we compare. Sync versus async is controlled by a staleness bound. Load balancing, fault tolerance and message passing each have a measured result or a test behind them, and Karp-Flatt shows the serial fraction falling as workers are added. We will see each evidence number again in the next slides." + NOTE(ALG));
  }

  // ======== DATA SHARDING ========
  {
    const s = content("Core ideas", "Each step splits one fixed global batch");
    card(s, 0.6, 1.45, 8.25, 2.55, WHITE, "permutation diagram");
    T(s, "Shuffled indices for one epoch (permutation P)", 0.85, 1.55, 7.6, 0.35, { fontSize: 15, bold: true });
    ["step t−1", "step t: G = 256 samples", "step t+1", "…"].forEach((t, i) =>
      box(s, t, [0.85, 2.35, 5.45, 7.3][i], 2.0, [1.45, 3.05, 1.8, 1.3][i], 0.5, i === 1 ? "FCE8C2" : "E3EBEE", { bold: i === 1 }));
    arrow(s, 2.4, 2.55, 0.95, 2.95, GRAY); arrow(s, 5.35, 2.55, 8.45, 2.95, GRAY);
    let x = 0.85;
    [["Worker 0: b₀ = 29", 29, "D5F1EE"], ["Worker 1: b₁ = 116", 116, "A9E0D9"], ["Worker 2: b₂ = 111", 111, "7FD0C6"]].forEach(([t, b, f], i) => {
      const w = i === 0 ? 1.75 : (7.75 - 1.75) * b / 227;
      box(s, t, x, 3.0, w, 0.55, f, { border: WHITE, bold: true });
      x += w;
    });
    T(s, "Example split from the straggler run (bar widths not exactly to scale)", 0.85, 3.63, 7.75, 0.28, { fontSize: 12, color: MUTED });
    stepCards(s, [["Everyone computes the same P", "Seed = seed × 1,000,003 + epoch; no index lists are sent"], ["Step t covers P[t·G : (t+1)·G]", "Worker i takes [offsetᵢ, offsetᵢ + bᵢ), with Σ bᵢ = G"], ["Read only your own samples", "From the local copy of the data; the data never travels"]], 0.6, 4.2, 8.25, 0.76, 0.1);
    await why(s, [["Same step count everywhere", "No worker runs out of data and blocks the all-reduce."],
      ["Learning rate unchanged", "G stays the same when workers are added."],
      ["Load balancing is just bᵢ", "Give slow machines a smaller slice."],
      ["Restart keeps the maths", "Fewer workers still cover the same G."]]);
    s.addNotes("Data parallelism needs every worker to see a different part of the data without sending samples around. We fix a global batch G, 256 by default. Every epoch has a shuffled order of the sample indices, made from a seed, so every worker can compute the same order on its own. Step t covers the next G indices, and worker i takes its own slice of size b i starting at its offset. The b i always add up to G. A leftover part smaller than G at the end of an epoch is not used. Because G is fixed, all workers do the same number of steps, the learning rate does not change when we add workers, load balancing is simply a choice of b i, and a restart with fewer workers trains on exactly the same batches." + NOTE(TRAIN));
  }

  // ======== DATA PARALLELISM ========
  {
    const s = content("Core ideas", "Data parallelism done right");
    const steps = [["Fixed global batch G", "Every step covers G samples; worker i takes b_i of them"], ["Scale by b_i / G", "Each worker weights its mean gradient by its share"], ["Sum = single-machine gradient", "Exact even when the b_i differ; tests agree within 1e-5"]];
    for (let i = 0; i < 3; i++) {
      const y = 1.5 + i * 1.7;
      card(s, 0.6, y, 7.4, 1.5, WHITE, "step " + (i + 1));
      s.addShape(pres.ShapeType.ellipse, { x: 0.9, y: y + 0.4, w: 0.7, h: 0.7, fill: { color: TEAL }, line: { color: TEAL, width: 0 }, objectName: "step number " + (i + 1) });
      T(s, String(i + 1), 0.9, y + 0.4, 0.7, 0.7, { fontSize: 24, bold: true, color: WHITE, align: "center", valign: "middle", fontFace: "Cambria" });
      T(s, [{ text: steps[i][0], options: { bold: true, fontSize: 22, breakLine: true } }, { text: steps[i][1], options: { fontSize: 16, color: MUTED } }], 1.9, y + 0.2, 5.9, 1.1, { valign: "middle" });
    }
    dark(s, 8.3, 1.5, 4.43, 4.9, "loss stat card");
    T(s, "loss", 8.65, 1.85, 3.7, 0.5, { fontSize: 22, color: "7FD6CC", bold: true });
    T(s, "2.279189", 8.65, 2.5, 3.8, 1.2, { fontSize: 54, bold: true, color: AMBER, fontFace: "Cambria", valign: "middle" });
    T(s, "for N = 1 to 4", 8.65, 3.8, 3.7, 0.5, { fontSize: 24, color: WHITE, bold: true });
    T(s, "Ring and PS, 60 steps. Every sync run ends at the same loss, to float32 rounding.", 8.65, 4.6, 3.7, 1.4, { fontSize: 16, color: "C5D3DB" });
    s.addNotes("The key correctness idea is a fixed global batch G per step. Worker i takes b_i samples, computes a mean gradient, and scales it by b_i over G before the sum. The sum then equals the gradient a single machine would compute over G samples, even when workers have different batch sizes; a plain average would be biased. We checked it: all synchronous runs with one to four workers, ring and parameter server, finish at loss 2.279189 for 60 steps, matching to float32 rounding." + NOTE(TRAIN));
  }

  // ======== RING ALL-REDUCE ========
  {
    const s = content("Core ideas", "Ring all-reduce: sum in pieces, then share");
    const colX = [2.0, 5.65, 9.3];
    ["Start: each has its own gradient", "After reduce-scatter (N−1 steps)", "After all-gather (N−1 steps)"].forEach((t, i) =>
      T(s, t, colX[i], 1.4, 3.43, 0.35, { fontSize: 15, bold: true, align: "center" }));
    for (let r = 0; r < 3; r++) {
      const y = 1.85 + r * 0.72;
      box(s, "Worker " + r, 0.6, y, 1.2, 0.55, INK, { color: WHITE, bold: true });
      for (let p = 0; p < 3; p++) {
        for (let c = 0; c < 3; c++) {
          const full = p === 2 || (p === 1 && c === (r + 1) % 3);
          const label = full ? "Σ" + c : (p === 1 ? "part" : "g" + r + "," + c);
          box(s, label, colX[p] + 0.1 + c * 1.09, y, 1.05, 0.55, full ? TEAL : WHITE, { color: full ? WHITE : MUTED, bold: full, border: full ? TEAL : GRID });
        }
      }
    }
    T(s, "N = 3: chunk c of the gradient; Σc = chunk c summed over all workers", 0.6, 4.05, 12.13, 0.3, { fontSize: 12, color: MUTED });
    const ph = [["1", "Reduce-scatter: send right, add from left", "Step s: rank r sends chunk (r−s) mod N, receives chunk (r−s−1) mod N and adds it. Each worker ends owning one full sum."],
      ["2", "All-gather: send right, copy from left", "Step s: rank r sends chunk (r+1−s) mod N, receives chunk (r−s) mod N and overwrites it. All copies are bit-identical."],
      ["3", "Same optimizer step everywhere", "Every worker applies the same summed gradient, so the model replicas stay identical."]];
    ph.forEach(([n, t, d], i) => {
      const x = 0.6 + i * 4.11;
      card(s, x, 4.5, 3.91, 2.15, WHITE, "ring phase " + n);
      num(s, n, x + 0.18, 4.65, 0.5);
      T(s, t, x + 0.8, 4.6, 2.95, 0.62, { fontSize: 15, bold: true, valign: "middle" });
      T(s, d, x + 0.2, 5.35, 3.55, 1.2, { fontSize: 14, color: MUTED });
    });
    foot(s, "Each chunk carries generation, step, phase and chunk index; a mismatch raises ProtocolError", 6.72, 0.6, 11);
    s.addNotes("Ring all-reduce gives every worker the sum of all gradients without a central server. The flat gradient is cut into N chunks, here three. In the first phase, reduce-scatter, each worker sends one chunk to its right neighbour and adds the chunk it gets from its left neighbour. After N minus one steps every worker holds one chunk that is the full sum. In the second phase, all-gather, the full chunks travel around the ring and are copied, not added, for another N minus one steps. Then every worker has the whole sum and applies the same optimizer step, so the replicas stay identical. The chunks are views into one buffer, so nothing extra is copied to split it, and each message is tagged so a wrong or late chunk is detected." + NOTE(ALG));
  }
  {
    const s = content("Core ideas", "No central bottleneck and no deadlock");
    card(s, 0.6, 1.45, 4.0, 3.2, WHITE, "deadlock panel");
    T(s, "Send first, then receive", 0.8, 1.6, 3.6, 0.4, { fontSize: 17, bold: true, color: RED });
    T(s, "Every rank blocks in send: all socket buffers fill and nobody is reading. Deadlock.", 0.8, 2.15, 3.6, 1.0, { fontSize: 14 });
    ["send…", "send…", "send…"].forEach((t, i) => box(s, [{ text: "Rank " + i, options: { bold: true, breakLine: true } }, { text: t }], 0.8 + i * 1.25, 3.45, 1.1, 0.85, "F7CDBF"));
    card(s, 4.85, 1.45, 4.0, 3.2, WHITE, "concurrent panel");
    T(s, "Send and receive together", 5.05, 1.6, 3.6, 0.4, { fontSize: 17, bold: true, color: TEAL_D });
    T(s, "asyncio.gather runs both at once, so buffers drain while data is written. Every receive has a timeout.", 5.05, 2.15, 3.6, 1.0, { fontSize: 14 });
    ["send + recv", "send + recv", "send + recv"].forEach((t, i) => box(s, [{ text: "Rank " + i, options: { bold: true, breakLine: true } }, { text: t, options: { fontSize: 12 } }], 5.05 + i * 1.25, 3.45, 1.1, 0.85, "D5F1EE"));
    card(s, 0.6, 4.85, 8.25, 1.85, WHITE, "traffic panel");
    T(s, "Data sent per step at N = 4 (L = gradient size)", 0.85, 4.97, 7.6, 0.35, { fontSize: 15, bold: true });
    [["Ring, per node", 1.5, TEAL, "1.5 L"], ["PS server", 4, RED, "4 L"]].forEach(([n, v, c, t], i) => {
      const y = 5.45 + i * 0.55;
      T(s, n, 0.85, y, 1.7, 0.42, { fontSize: 14, valign: "middle" });
      box(s, "", 2.65, y, 1.3 * v, 0.42, c);
      T(s, t, 2.75 + 1.3 * v, y, 0.8, 0.42, { fontSize: 14, bold: true, valign: "middle" });
    });
    await why(s, [["Traffic stays flat", "Each node sends 2(N−1)/N × L, under 2L for any N. A server sends N × L."],
      ["Cost: latency", "2(N−1) steps one after another."],
      ["Cost: fragile", "One dead worker breaks the ring; heartbeats, COMM_FAILURE and restart cover it."],
      ["Verified", "Exact for N = 1–5, odd lengths, and 4M elements over TCP."]]);
    s.addNotes("Two questions examiners ask. First, how do you avoid deadlock? In a ring everyone sends to the right and receives from the left. If every rank sent first and only then received, the socket buffers would fill up and every rank would be stuck in send. We start the send and the receive together with asyncio dot gather, so each side is reading while it writes, and every receive has a timeout. Second, why a ring? Each node sends two times N minus one over N of the gradient, which is always below two L, while a parameter server must send N times L. At four workers that is 1.5 L against 4 L. The price is two times N minus one sequential steps, and a single dead worker breaks the ring, which is why we have failure detection and restart. We tested that the result is exact for one to five workers, for lengths that do not divide evenly, and for four million elements over TCP." + NOTE(ALG));
  }

  // ======== SYNC PARAMETER SERVER ========
  {
    const s = content("Core ideas", "Sync parameter server: collect, step, reply");
    card(s, 0.6, 1.45, 8.25, 4.0, WHITE, "sync ps diagram");
    box(s, [{ text: "Coordinator = parameter server", options: { bold: true, fontSize: 16, breakLine: true } }, { text: "2  Wait for all N pushes (barrier), sum, one optimizer step" }], 1.9, 1.65, 5.65, 0.95, INK, { color: WHITE });
    for (let i = 0; i < 3; i++) {
      const x = 0.95 + i * 2.75;
      box(s, [{ text: "Worker " + i, options: { bold: true, breakLine: true } }, { text: "model replica" }], x, 4.3, 2.05, 0.85, "D5F1EE");
      const top = 2.35 + i * 2.35;
      arrow(s, x + 0.65, 4.25, top, 2.68, TEAL);
      arrow(s, top + 0.45, 2.68, x + 1.4, 4.25, AMBER);
    }
    T(s, "1  GRAD_PUSH up: gradient scaled by bᵢ/G", 0.8, 5.55, 4.1, 0.35, { fontSize: 14, bold: true, color: TEAL_D });
    T(s, "3  PARAMS down: new weights to all", 5.1, 5.55, 3.7, 0.35, { fontSize: 14, bold: true, color: "9A6200" });
    T(s, [{ text: "Step time, MNIST MLP at 100 Mbps, N = 1 / 2 / 4", options: { bold: true, breakLine: true } }, { text: "PS 250 / 289 / 411 ms   vs   ring 88 / 136 / 160 ms" }], 0.6, 6.0, 8.25, 0.6, { fontSize: 15 });
    foot(s, CAVEAT, 6.66);
    await why(s, [["Simplest design", "The optimizer lives in one place only."],
      ["Baseline", "It shows the server bottleneck that the ring removes."],
      ["Base for async", "Asynchronous mode is the same server without the barrier."],
      ["The cost", "The server link carries N × L in and N × L out each step, so it grows with N."]]);
    s.addNotes("In synchronous parameter server mode the coordinator owns the master model and the optimizer. Each step has three moves. One: every worker computes its gradient, scales it by b i over G, and pushes it with GRAD_PUSH. Two: the coordinator waits until all N pushes have arrived, which is a barrier, adds them and takes one optimizer step in an executor thread. Three: it sends the new parameters to every worker. We kept this strategy because it is the simplest, because it is the baseline that makes the bottleneck visible, and because the asynchronous mode is built on it. The cost is that all traffic goes through one node. On the MNIST model at an emulated 100 megabits, the step time grows from 250 to 289 to 411 milliseconds, while the ring stays at 88, 136 and 160." + NOTE(ALG));
  }

  // ======== ASYNC PARAMETER SERVER ========
  {
    const s = content("Core ideas", "Async parameter server: no barrier between steps");
    stepCards(s, [["Push", "Worker sends its local mean gradient and the version v it used"],
      ["Check staleness = server version − v", "Above 4: drop the push. Otherwise one optimizer step under a lock, version + 1"],
      ["Reply", "Fresh weights and the new version; the worker continues at once"]], 0.6, 1.45, 8.25, 0.95, 0.15);
    card(s, 0.6, 4.8, 8.25, 1.75, WHITE, "worked example");
    T(s, "Worked example: server is at version 10, max_staleness = 4", 0.85, 4.92, 7.8, 0.35, { fontSize: 15, bold: true });
    box(s, "Push computed on v = 5", 0.85, 5.4, 2.4, 0.45, "E3EBEE"); arrow(s, 3.3, 5.625, 3.75, 5.625);
    box(s, "staleness 5 > 4: dropped", 3.8, 5.4, 2.55, 0.45, "F7CDBF", { bold: true });
    box(s, "Push computed on v = 7", 0.85, 5.97, 2.4, 0.45, "E3EBEE"); arrow(s, 3.3, 6.195, 3.75, 6.195);
    box(s, "staleness 3: applied", 3.8, 5.97, 2.55, 0.45, "D5F1EE", { bold: true });
    T(s, [{ text: "2.54×", options: { bold: true, fontSize: 26, color: TEAL_D, fontFace: "Cambria", breakLine: true } }, { text: "speedup at N = 4 (CNN, 1 Gbps)", options: { color: MUTED } }], 6.55, 5.35, 2.15, 1.1, { fontSize: 13, align: "center", valign: "middle" });
    foot(s, CAVEAT, 6.66);
    await why(s, [["No barrier", "Fast workers do not wait at each step. All run the same step count, so the job ends with the slowest."],
      ["Staleness bound", "Very old gradients cannot pull the model back (stale-synchronous idea)."],
      ["Lock", "Two pushes must not update the weights at the same time (race condition)."],
      ["Trade-off", "Result depends on timing, so it does not match one machine step for step."]]);
    s.addNotes("Asynchronous mode removes the barrier. A worker computes its own mean gradient, without the b i over G scaling, because each push is its own optimizer step, and sends it together with the parameter version it started from. The coordinator computes the staleness, which is how many updates happened since then. If it is greater than max_staleness, which is four by default, the push is dropped and the worker just receives fresh weights. Otherwise the coordinator takes one optimizer step while holding a lock, raises the version by one and replies. For example, with the server at version 10, a gradient computed on version 5 has staleness 5 and is dropped, while one computed on version 7 has staleness 3 and is applied. The benefit is that fast workers never wait for slow ones between steps; the price is that results depend on timing. Every worker still runs the same number of steps, so the whole job finishes only when the slowest worker finishes. A fast worker that finishes early waits for DONE with the long job timeout, which was a bug we fixed." + NOTE(ALG));
  }

  // ======== PS vs RING vs ASYNC ========
  {
    const s = content("Core ideas", "Parameter server vs ring vs async");
    const N = [1, 2, 3, 4, 5, 6, 7, 8];
    s.addChart(pres.charts.LINE, [
      { name: "PS server: N x L", labels: N.map(String), values: N },
      { name: "Ring per node: 2(N-1)/N x L", labels: N.map(String), values: N.map(n => Math.round(2 * (n - 1) / n * 100) / 100) },
    ], Object.assign(chartBase(), {
      x: 0.6, y: 1.4, w: 8.2, h: 5.0, chartColors: [RED, TEAL], lineSize: 3, lineDataSymbolSize: 8,
      title: "Traffic at the busiest node (L = model size)", catAxisTitle: "Workers (N)", valAxisTitle: "Traffic (x L)",
      showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 8, valAxisMajorUnit: 2,
    }));
    card(s, 9.1, 1.4, 3.63, 2.5, WHITE, "ring card");
    await iconCircle(s, 9.35, 1.65, 0.6, "FaSyncAlt", TEAL);
    T(s, [{ text: "Ring all-reduce", options: { bold: true, fontSize: 20, breakLine: true } }, { text: "Reduce-scatter, then all-gather. Each node sends 2(N-1)/N x L, under 2L.", options: { fontSize: 16, color: MUTED } }], 9.35, 2.4, 3.2, 1.4, { valign: "top" });
    dark(s, 9.1, 4.15, 3.63, 2.25, "async card");
    await iconCircle(s, 9.35, 4.4, 0.6, "FaRandom", AMBER, INK);
    T(s, [{ text: "Async PS", options: { bold: true, fontSize: 20, color: WHITE, breakLine: true } }, { text: "No barrier. Pushes older than max_staleness (4) are dropped.", options: { fontSize: 16, color: "C5D3DB" } }], 9.35, 5.15, 3.2, 1.2, { valign: "top" });
    s.addNotes("This slide compares the three strategies. With a parameter server, the server link carries N times the model size per step, so it grows with the cluster. Ring all-reduce does reduce-scatter then all-gather, and each node sends only two times N minus one over N of the model, which stays below two L. Asynchronous parameter server removes the per-step barrier, so fast workers do not wait for slow ones at each step, although the job still ends when the slowest worker finishes, and a staleness bound, default four, drops pushes that are too old to stay safe." + NOTE(ALG));
  }

  // ======== WHICH STRATEGY WHEN ========
  {
    const s = content("Core ideas", "Which strategy to use when");
    table(s, ["Question", "Ring", "Sync PS", "Async PS"], [
      ["Traffic at the busiest node", "Under 2L, stays flat", "N × L, grows with N", "N × L, grows with N"],
      ["Barrier at every step", "Yes", "Yes", "No"],
      ["Same result as one machine", "Yes (exact)", "Yes (exact)", "No (depends on timing)"],
      ["Does a slow worker block others?", "Yes; load balancing helps", "Yes; load balancing helps", "Not per step; job still ends with it"],
      ["Best when", "Equal machines, large models", "Small clusters, simple setup", "Uneven machine speeds"],
      ["How to select it", "strategy=\"ring\"", "strategy=\"ps\"", "strategy=\"ps\", mode=\"async\""],
    ], 0.6, 1.5, [3.33, 2.9, 2.9, 3.0], [0.55, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68], 15);
    T(s, "Exact means equal to single-machine training up to float32 rounding. L = gradient size, N = workers.", 0.6, 6.4, 12.13, 0.35, { fontSize: 13, italic: true, color: MUTED });
    s.addNotes("This table is how we would advise a user. Ring is the default: its traffic per node stays below two L, and it gives the same result as one machine. Synchronous parameter server also gives the same result and is the simplest, but its server traffic grows with the number of workers, so it suits small clusters. Both synchronous modes wait for the slowest worker at every step, and load balancing reduces that waiting in both. Asynchronous parameter server has no per-step barrier, so it suits uneven machine speeds, although the job still ends when the slowest worker finishes and a failed worker still stops it, but its result depends on timing and is not the same as single-machine training. Note that async only works with the parameter server strategy." + NOTE(ALG));
  }

  // ======== LOAD BALANCING: HOW ========
  {
    const s = content("Core ideas", "Faster workers get a bigger share of the batch");
    stepCards(s, [["Profile at start-up", "Copy the model, 1 untimed warm-up, then 10 timed steps at batch 32"],
      ["Report speed", "Samples per second travel in the READY message"],
      ["Split G by speed", "bᵢ ∝ speed, rounded by largest remainder; every bᵢ ≥ 1"]], 0.6, 1.45, 8.25, 0.85, 0.12);
    card(s, 0.6, 4.4, 8.25, 2.15, WHITE, "split example");
    T(s, "Example: G = 256, 3 workers, one about 4× slower", 0.85, 4.5, 7.8, 0.35, { fontSize: 15, bold: true });
    [["Equal split", [86, 85, 85], "712 ms per step"], ["By speed", [29, 116, 111], "264 ms per step"]].forEach(([n, b, t], i) => {
      const y = 5.0 + i * 0.72;
      T(s, n, 0.85, y, 1.3, 0.55, { fontSize: 14, bold: true, valign: "middle" });
      let x = 2.2;
      b.forEach((v, j) => { const w = 4.7 * v / 256; box(s, String(v), x, y, w, 0.55, j === 0 ? "F7CDBF" : (j === 1 ? "A9E0D9" : "D5F1EE"), { border: WHITE, bold: true }); x += w; });
      T(s, t, 7.05, y, 1.7, 0.55, { fontSize: 14, bold: true, color: i ? TEAL_D : RED, valign: "middle" });
    });
    foot(s, CAVEAT + "; red segment = the slowed worker", 6.66);
    await why(s, [["Profile once", "Simple, gives a fixed plan, needs no re-planning protocol; lab PC speeds are stable."],
      ["Largest remainder", "Rounding each share alone can give 255 or 257; this always gives exactly G."],
      ["Maths stays exact", "The bᵢ/G scaling means only the speed changes."],
      ["Fallback", "If any profile is missing, the split is equal."]]);
    s.addNotes("A synchronous step is only as fast as the slowest worker, so we give slow machines fewer samples. At start-up each worker copies the model, runs one warm-up step that is not timed, then times ten forward and backward steps at batch size 32 and computes its samples per second. It sends that number in READY. The coordinator splits the global batch in proportion to speed, using largest remainder rounding so that the shares add up to exactly G and every worker gets at least one sample. In the test, one worker was about four times slower; the split became 29, 116 and 111 and the step time fell from 712 to 264 milliseconds. We profile only once, which is simple and deterministic; re-balancing during training is future work." + NOTE(TRAIN));
  }

  // ======== LOAD BALANCING ========
  {
    const s = content("Core ideas", "Load balancing for a slow worker");
    s.addChart(pres.charts.BAR, [{ name: "Step time (ms)", labels: ["Without load balancing", "With load balancing"], values: [712, 264] }],
      Object.assign(chartBase(), {
        x: 0.6, y: 1.4, w: 7.0, h: 5.0, barDir: "col", chartColors: [RED, TEAL], barGapWidthPct: 60,
        title: "Step time, 3 workers (one about 4x slower)", showCatAxisTitle: false, valAxisTitle: "ms per step", showLegend: false,
        showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 16, dataLabelColor: TEXT, dataLabelFontFace: "+mn-lt", dataLabelFontBold: true,
        valAxisMinVal: 0, valAxisMaxVal: 800, valAxisMajorUnit: 200,
      }));
    dark(s, 7.9, 1.4, 4.83, 2.6, "speedup callout");
    T(s, "2.7x", 8.2, 1.6, 4.2, 1.5, { fontSize: 80, bold: true, color: AMBER, fontFace: "Cambria", valign: "middle" });
    T(s, "faster per step: 264 ms vs 712 ms", 8.2, 3.1, 4.2, 0.6, { fontSize: 18, color: WHITE });
    card(s, 7.9, 4.25, 4.83, 2.15, WHITE, "how card");
    await iconCircle(s, 8.15, 4.5, 0.6, "FaTachometerAlt", TEAL);
    T(s, [{ text: "Profile at startup, then b_i proportional to speed", options: { bold: true, fontSize: 18, breakLine: true } }, { text: "Straggler: one worker with an extra 3x compute delay (about 4x slower). Split [29, 116, 111]. Math stays exact.", options: { fontSize: 14, color: MUTED } }], 8.95, 4.45, 3.65, 1.8, { valign: "top" });
    T(s, "Emulated cluster on one 8-core machine  |  straggler: one worker with an extra 3x compute delay (about 4x slower)", 0.6, 6.5, 7.2, 0.5, { fontSize: 14, italic: true, color: MUTED });
    s.addNotes("A synchronous step waits for the slowest worker, so one slow machine slows everyone. At startup each worker profiles its own throughput, and the planner gives each a per-step batch proportional to its speed. In our test one of three workers had an extra delay of three times its compute time, making it about four times slower. With load balancing a step takes 264 milliseconds, without it 712, which is 2.7 times faster. The gradient stays exact because of the b_i over G weighting." + NOTE(TRAIN));
  }

  // ======== FAILURE DETECTION ========
  pres.addSection({ title: "Fault tolerance" });
  {
    const s = content("Fault tolerance", "A silent worker is declared dead after 5 s");
    card(s, 0.6, 1.45, 8.25, 1.85, WHITE, "heartbeat timeline");
    T(s, "Heartbeat every 1 s from the worker's I/O thread", 0.85, 1.55, 7.8, 0.35, { fontSize: 15, bold: true });
    s.addShape(pres.ShapeType.line, { x: 0.95, y: 2.4, w: 7.5, h: 0, line: { color: GRAY, width: 2 } });
    for (let i = 0; i <= 7; i++) {
      const x = 0.95 + i * 1.05;
      const beat = i <= 2, dead = i === 7;
      box(s, dead ? "✕" : (beat ? "♥" : ""), x - 0.2, 2.2, 0.4, 0.4, dead ? RED : (beat ? TEAL : WHITE), { shape: pres.ShapeType.ellipse, color: WHITE, border: dead ? RED : (beat ? TEAL : GRAY), margin: 0 });
      T(s, i + " s", x - 0.35, 2.7, 0.7, 0.3, { fontSize: 12, color: MUTED, align: "center" });
    }
    T(s, "beats arrive", 0.95, 2.98, 2.5, 0.28, { fontSize: 12, color: TEAL_D });
    T(s, "silence…", 3.9, 2.98, 2.0, 0.28, { fontSize: 12, color: MUTED });
    T(s, "5 s silent: dead", 6.4, 2.98, 2.2, 0.28, { fontSize: 12, color: RED, bold: true, align: "right" });
    const sig = [["FaHeartbeat", "Heartbeat silence", "Nothing heard for 5 s"], ["FaUnlink", "Socket EOF", "The worker process died"], ["FaExchangeAlt", "COMM_FAILURE", "A ring neighbour closed or timed out"], ["FaClock", "Step timeout", "No data within 60 s"]];
    for (let i = 0; i < 4; i++) {
      const x = 0.6 + (i % 2) * 4.2, y = 3.5 + Math.floor(i / 2) * 1.08;
      card(s, x, y, 4.05, 0.93, WHITE, "signal " + (i + 1));
      await iconCircle(s, x + 0.15, y + 0.19, 0.55, sig[i][0], TEAL);
      T(s, [{ text: sig[i][1], options: { bold: true, fontSize: 16, breakLine: true } }, { text: sig[i][2], options: { color: MUTED } }], x + 0.85, y + 0.06, 3.1, 0.81, { fontSize: 14, valign: "middle" });
    }
    box(s, "Any signal: abort the job, keep the latest checkpoint, raise TrainingAborted", 0.6, 5.85, 8.25, 0.75, INK, { color: WHITE, bold: true, fontSize: 15 });
    await why(s, [["Not TCP keepalive", "By default it waits about 2 hours, and it does not catch a frozen process."],
      ["5 s window", "Tolerates short hiccups but still detects failure in seconds."],
      ["Several signals", "A crash shows as EOF at once; a hang needs silence or a timeout."]]);
    s.addNotes("We detect failures in four ways. Every worker sends a heartbeat once per second from its network thread, and if the coordinator hears nothing for five seconds it declares the worker dead. If the process crashes, the socket reaches end of file immediately. In ring mode a neighbour that sees a closed link or a timeout reports COMM_FAILURE. And waiting for data has a step timeout of 60 seconds. We did not rely on TCP keepalive, because by default it waits about two hours and it does not notice a frozen process. On any failure the coordinator aborts the job, keeps the latest checkpoint and raises TrainingAborted, which carries the checkpoint path." + NOTE(COMMS));
  }

  // ======== CHECKPOINTING ========
  {
    const s = content("Fault tolerance", "Checkpoints are never left half-written");
    stepCards(s, [["When", "Every 50 steps (default), at each epoch end and at the final step"],
      ["Who", "Rank 0 sends CKPT_STATE. Optimizer state: from rank 0 in ring, from the server in PS"],
      ["Keep", "The last 2 stay on disk. Resume loads the newest:  fit(resume=\"runs/<run dir>\")"]], 0.6, 1.45, 8.25, 0.9, 0.12);
    card(s, 0.6, 4.55, 8.25, 2.05, WHITE, "atomic save diagram");
    T(s, "Atomic save", 0.85, 4.68, 6, 0.35, { fontSize: 16, bold: true });
    box(s, "model + optimizer state", 0.85, 5.25, 2.0, 0.85, "E3EBEE");
    arrow(s, 2.92, 5.68, 3.45, 5.68);
    box(s, [{ text: "write .tmp file", options: { bold: true, breakLine: true } }, { text: "torch.save", options: { color: MUTED } }], 3.52, 5.25, 2.0, 0.85, "FCE8C2");
    arrow(s, 5.59, 5.68, 6.45, 5.68);
    T(s, "os.replace", 5.5, 5.3, 1.05, 0.3, { fontSize: 12, color: MUTED, align: "center" });
    box(s, [{ text: "ckpt-00000050.pt", options: { bold: true, breakLine: true } }, { text: "complete file", options: { color: MUTED } }], 6.52, 5.25, 2.1, 0.85, "D5F1EE");
    T(s, "Verified: a resumed run equals an uninterrupted run", 0.85, 6.18, 7.8, 0.3, { fontSize: 13, color: TEAL_D, bold: true });
    await why(s, [["One copy is enough", "Model replicas are identical, so only rank 0 sends."],
      ["Temp file, then rename", "A crash during saving never leaves a broken latest file."],
      ["Keep two", "Resume never falls back by itself; delete the newest file by hand to use the older one."],
      ["Same schedule rule", "Worker and coordinator share checkpoint_due(); a mismatch would deadlock PS mode."]]);
    s.addNotes("Checkpoints are what make restart possible. They are taken every 50 steps by default, at the end of each epoch and at the last step. Only rank 0 sends its state, because all replicas are identical. In ring mode it sends the model and the optimizer state. In parameter server mode the optimizer lives on the coordinator, so rank 0 sends the model state and the coordinator adds its own optimizer state. The file is first written under a temporary name and then renamed with os dot replace, which is atomic, so a crash during the save never leaves a half-written latest checkpoint. The last two are kept on disk. Resume loads only the newest one; there is no automatic fallback, but you can delete the newest file by hand to use the older one. Worker and coordinator compute the schedule with the very same function, because if they disagreed the coordinator would wait for a checkpoint that never comes. We verified that a resumed run equals an uninterrupted run." + NOTE(COMMS));
  }

  // ======== FAULT TOLERANCE ========
  {
    const s = content("Fault tolerance", "Fault tolerance: restart from a checkpoint");
    const fl = [["FaHeartbeat", "Heartbeats", "A missing heartbeat marks a worker dead"], ["FaTimes", "Abort", "Job stops, latest checkpoint is kept"], ["FaRedo", "Restart", "Resume from the checkpoint with N-1 workers"], ["FaFlagCheckered", "Finish", "Fixed G keeps the math the same"]];
    for (let i = 0; i < 4; i++) {
      const y = 1.5 + i * 1.3;
      card(s, 0.6, y, 5.3, 1.1, WHITE, "flow " + fl[i][1]);
      await iconCircle(s, 0.85, y + 0.2, 0.7, fl[i][0], i === 1 ? RED : TEAL);
      T(s, [{ text: fl[i][1], options: { bold: true, fontSize: 20, breakLine: true } }, { text: fl[i][2], options: { fontSize: 14, color: MUTED } }], 1.8, y + 0.1, 4.0, 0.9, { valign: "middle" });
    }
    s.addShape(pres.ShapeType.roundRect, { x: 6.2, y: 1.5, w: 6.53, h: 4.2, fill: { color: WHITE }, line: { color: WHITE, width: 0 }, rectRadius: 0.12, shadow: shadow(), objectName: "loss plot card" });
    s.addImage({ path: FIG + "/fault/loss_restart.png", x: 6.35, y: 1.6, w: 6.23, h: 6.23 / 1.556, altText: "Training loss over 60 steps with a restart at step 4 and training continuing to a loss near 0.75" });
    T(s, "Worker killed at step 4. Restart from the step-4 checkpoint with 2 workers; finished 60/60.", 6.2, 5.8, 6.53, 0.5, { fontSize: 14, color: MUTED, italic: true });
    T(s, [{ text: "Why restart, not in-place repair: ", options: { bold: true } }, { text: "it reuses the tested start-up path. It restarts only if at least one training step had completed." }], 6.2, 6.38, 6.53, 0.55, { fontSize: 14 });
    s.addNotes("Failure handling is detection plus restart. Heartbeats detect a dead worker, the coordinator aborts the job and keeps the latest checkpoint, and fit restarts from that checkpoint with one fewer worker. Because the global batch is fixed, a restart with fewer workers is mathematically equivalent. In our run a worker was killed at step 4, training restarted from the step-4 checkpoint with two workers and finished all 60 steps. We chose restart over repairing the running job because it reuses the tested start-up code; in-place recovery without a restart is future work. A restart happens only if at least one training step had completed, because start-up errors would simply repeat. In a real cluster the surviving workers must have been started with persist so that they rejoin." + NOTE(COMMS));
  }

  // ======== THREE WAYS TO RUN ========
  pres.addSection({ title: "Evaluation" });
  {
    const s = content("Evaluation", "One codebase runs in three ways");
    table(s, ["", "Simulation mode", "Emulated cluster", "Real cluster"], [
      ["How to start", "fit(local_workers=N): N processes on 127.0.0.1, free port, automatic token", "Simulation mode plus local_threads=K and TRAINMESH_NET_MBPS / _LATENCY_MS", "On each PC:\ntrainmesh join <ip>:29500\n--token T --persist"],
      ["Network", "Loopback, no limit", "Loopback, throttled in software", "Real LAN"],
      ["Used for", "Correctness, demo, tests", "Benchmarks in this project", "Real deployment"],
      ["Status", "Used", "Used", "Not yet run on separate machines"],
    ], 0.6, 1.5, [2.13, 3.33, 3.33, 3.34], [0.5, 1.15, 0.65, 0.65, 0.65], 15);
    card(s, 0.6, 5.35, 12.13, 1.3, WHITE, "guard note");
    await iconCircle(s, 0.85, 5.68, 0.65, "FaShieldAlt", TEAL);
    T(s, [{ text: "Windows safety in simulation mode", options: { bold: true, fontSize: 17, breakLine: true } }, { text: "Workers start with spawn (no fork), so the script needs if __name__ == \"__main__\":. fit() refuses to run in a child, and a watcher fails fast if a worker process dies.", options: { color: MUTED } }], 1.7, 5.45, 10.8, 1.1, { fontSize: 14, valign: "middle" });
    s.addNotes("The same code runs in three settings. Simulation mode starts N worker processes on this machine, connected over loopback, with a generated token; we use it for correctness tests and the demo. The emulated cluster is simulation mode plus a fixed thread count per worker and a software limit on bandwidth and latency; all benchmarks use it. The real cluster is one command on each PC; the design supports it but we have not yet run it on separate machines, and we say that clearly. On Windows new processes are started with spawn, which re-imports your script, so the main guard is required. Without the guard an early version hung forever, so fit now refuses to run inside a child process." + NOTE(TRAIN));
  }

  // ======== NETWORK EMULATION ========
  {
    const s = content("Evaluation", "Throttling gives each node one network card");
    card(s, 0.6, 1.45, 8.25, 2.3, WHITE, "throttle diagram");
    T(s, "Every outgoing frame of one process", 0.85, 1.55, 7, 0.35, { fontSize: 15, bold: true });
    box(s, "control link", 0.85, 2.15, 1.45, 0.45, "E3EBEE"); box(s, "ring link", 0.85, 2.85, 1.45, 0.45, "E3EBEE");
    arrow(s, 2.35, 2.375, 2.8, 2.7); arrow(s, 2.35, 3.075, 2.8, 2.75);
    box(s, [{ text: "one egress lock", options: { bold: true, breakLine: true } }, { text: "sleep bytes ÷ bandwidth" }], 2.85, 2.25, 2.45, 0.95, "FCE8C2");
    arrow(s, 5.35, 2.72, 5.8, 2.72);
    box(s, [{ text: "latency sleep", options: { bold: true, breakLine: true } }, { text: "outside the lock" }], 5.85, 2.25, 1.65, 0.95, "D5F1EE");
    arrow(s, 7.55, 2.72, 7.9, 2.72);
    box(s, "TCP", 7.95, 2.45, 0.7, 0.55, INK, { color: WHITE, bold: true });
    T(s, "Set with TRAINMESH_NET_MBPS and TRAINMESH_NET_LATENCY_MS", 0.85, 3.38, 7.8, 0.28, { fontSize: 12, color: MUTED });
    stepCards(s, [["Fixed threads: local_threads = 2", "Same CPU per worker for every N; 4 × 2 = 8 physical cores"],
      ["1 ms timer on Windows (timeBeginPeriod)", "The 15.6 ms default tick had reversed the ring and PS order"],
      ["Limit: only egress is modelled", "Ingress is not, so results are an emulation, not a LAN measurement"]], 0.6, 3.95, 8.25, 0.82, 0.11);
    await why(s, [["One lock per process", "All links share one card, so a server pushes N × L through one throttled link; a ring node sends about 2L."],
      ["Fair baseline", "Without fixed threads the 1-worker run would use all cores and speedups would look worse."],
      ["Not tc netem", "It needs Linux; on this Windows laptop that means a VM or container."]]);
    s.addNotes("We have not performed the real-cluster run yet, so for benchmarks the library emulates a network. Every process is treated as one node with one network card. Before a frame is sent, the process takes a single lock and sleeps for the number of bytes divided by the bandwidth, so all its connections share the card. The latency sleep happens after the lock, because latency is travel time and overlaps between messages. That is why the parameter server bottleneck appears on one machine. We also fix two threads per worker so that the single-worker baseline does not get all cores, and on Windows we raise the timer to one millisecond, because the default tick rounded short sleeps up and reversed the ring and server order. Only outgoing traffic is modelled, so these results are an emulation." + NOTE(EVAL));
  }

  // ======== TESTING ========
  {
    const s = content("Evaluation", "Tests compare distributed runs with one machine");
    dark(s, 0.6, 1.45, 3.0, 2.5, "test count");
    T(s, "284", 0.8, 1.6, 2.6, 1.2, { fontSize: 66, bold: true, color: AMBER, fontFace: "Cambria", align: "center", valign: "middle" });
    T(s, "tests in 26 modules:\nunit and multi-process", 0.8, 2.9, 2.6, 0.8, { fontSize: 15, color: WHITE, align: "center" });
    card(s, 3.8, 1.45, 5.05, 5.25, WHITE, "correctness list");
    T(s, "Correctness proofs", 4.05, 1.62, 4.5, 0.4, { fontSize: 18, bold: true });
    const ok = ["Weighted sum equals full-batch gradient (max error 1.7e-8)", "1 vs 4 workers, uneven batches: match within 1e-5", "Ring all-reduce exact for N = 1–5 and 4M elements", "Resume equals an uninterrupted run", "Restart with fewer workers equals a 1-worker run"];
    for (let i = 0; i < ok.length; i++) {
      const y = 2.2 + i * 0.88;
      await iconCircle(s, 4.05, y + 0.12, 0.45, "FaCheck", "D5F1EE", TEAL_D);
      T(s, ok[i], 4.65, y, 4.0, 0.7, { fontSize: 15, valign: "middle" });
    }
    card(s, 0.6, 4.15, 3.0, 2.55, WHITE, "robustness list");
    T(s, "Robustness", 0.8, 4.27, 2.6, 0.35, { fontSize: 17, bold: true });
    T(s, "Wrong token, version mismatch, fake coordinator, silent worker, disconnect, dataset mismatch, worker killed mid-run, async straggler", 0.8, 4.72, 2.65, 1.9, { fontSize: 14, color: MUTED });
    await why(s, [["Bugs here are silent", "A wrong gradient sum still lowers the loss, so we compare with a known answer."],
      ["Real processes", "Integration tests start workers on 127.0.0.1 and use the true protocol."],
      ["Failures on purpose", "Error paths only run when something breaks, so tests break things."],
      ["Not covered", "No test on a real multi-machine LAN yet."]]);
    s.addNotes("The suite has 284 tests in 26 modules, both unit tests and integration tests that start real processes on this machine. Distributed bugs are often silent: a slightly wrong gradient sum still makes the loss go down. So the main tests compare with a known answer. The weighted sum must equal the gradient of the full batch; one worker and four workers with uneven batches must give the same parameters; ring all-reduce must be exact; and resume and restart must equal normal runs. We also test failure cases on purpose, such as a wrong token, a fake coordinator, a silent worker and a worker killed during training. What is not tested yet is a real network with several machines." + NOTE(EVAL));
  }

  // ======== BENCHMARK METHOD ========
  {
    const s = content("Evaluation", "Same batch, median step time, four metrics");
    table(s, ["Run", "Setup", "Steps (warm-up)"], [
      ["CNN speedup", "CIFAR, 1 Gbps, N = 1–4; ring, PS, async", "60 (10)"],
      ["MLP bottleneck", "MNIST, 100 Mbps, N = 1, 2, 4; ring, PS", "40 (5)"],
      ["Straggler", "CNN, 3 workers, with and without balancing", "40 (5)"],
      ["Accuracy", "CNN, ring, 5 epochs, lr 0.05, momentum 0.9, N = 1 and 4", "975"],
    ], 0.6, 1.45, [1.85, 4.65, 1.75], [0.45, 0.55, 0.55, 0.55, 0.55], 14);
    const m = [["Speedup", "S(N) = T(1) / T(N)", "T = median step time"], ["Efficiency", "E = S / N", "share of ideal speedup"], ["Communication fraction", "comm / (compute + comm)", "from metrics.jsonl"], ["Karp–Flatt", "e = (1/S − 1/N) / (1 − 1/N)", "serial part, ring: 0.33, 0.25, 0.21"]];
    m.forEach(([t, f, d], i) => {
      const x = 0.6 + (i % 2) * 4.2, y = 4.3 + Math.floor(i / 2) * 1.15;
      card(s, x, y, 4.05, 1.03, WHITE, "metric " + (i + 1));
      T(s, [{ text: t, options: { bold: true, breakLine: true } }, { text: f, options: { bold: true, color: TEAL_D, fontSize: 16, breakLine: true } }, { text: d, options: { color: MUTED, fontSize: 12 } }], x + 0.2, y + 0.07, 3.7, 0.9, { fontSize: 14, valign: "middle" });
    });
    foot(s, CAVEAT + "; G = 256, 2 threads per worker, one repeat", 6.66);
    await why(s, [["Fixed G", "Every N does the same work per step, so times compare fairly."],
      ["Median, after warm-up", "Start-up costs and spikes do not distort the result."],
      ["Karp–Flatt", "Shows whether overhead grows. It falls here: extra time stays about 63–66 ms per step."],
      ["Honest limit", "One repeat only, so small differences mean little."]]);
    s.addNotes("This is how every number in the results was measured. All runs use a global batch of 256 and two threads per worker. We drop the warm-up steps and report the median step time, using one repeat for each configuration, so small differences between strategies should not be over-read. Speedup is the one-worker step time divided by the N-worker step time, efficiency is speedup divided by N, and the communication fraction is communication time over compute plus communication. The Karp–Flatt serial fraction tells us whether overhead is growing with N. For the ring it falls from 0.33 to 0.25 to 0.21, because the extra time per step stays at about 63 to 66 milliseconds. At four workers communication is the larger part of that overhead." + NOTE(EVAL));
  }

  // ======== LIVE DEMO ========
  pres.addSection({ title: "Demo" });
  {
    const s = content("Demo", "Live demo");
    const steps = [
      ["FaPlay", "Simulation mode", "4 worker processes on one machine, no network needed", "python examples/mnist_sim.py --workers 4"],
      ["FaBolt", "Kill a worker", "One worker dies mid-run; training restarts from a checkpoint", "python -m benchmarks.fault_demo"],
      ["FaChartLine", "Results", "Loss falls, one restart event, run finishes", null],
    ];
    for (let i = 0; i < 3; i++) {
      const y = 1.45 + i * 1.5;
      card(s, 0.6, y, 12.13, 1.3, WHITE, "demo step " + (i + 1));
      s.addShape(pres.ShapeType.ellipse, { x: 0.85, y: y + 0.3, w: 0.7, h: 0.7, fill: { color: AMBER }, line: { color: AMBER, width: 0 }, objectName: "demo number " + (i + 1) });
      T(s, String(i + 1), 0.85, y + 0.3, 0.7, 0.7, { fontSize: 26, bold: true, color: INK, align: "center", valign: "middle", fontFace: "Cambria" });
      T(s, [{ text: steps[i][1], options: { bold: true, fontSize: 22, breakLine: true } }, { text: steps[i][2], options: { fontSize: 16, color: MUTED } }], 1.85, y + 0.15, 5.0, 1.0, { valign: "middle" });
      if (steps[i][3]) {
        s.addShape(pres.ShapeType.roundRect, { x: 7.1, y: y + 0.3, w: 5.4, h: 0.7, fill: { color: INK }, line: { color: INK, width: 0 }, rectRadius: 0.08, objectName: "command box " + (i + 1) });
        T(s, steps[i][3], 7.3, y + 0.3, 5.0, 0.7, { fontFace: "Courier New", fontSize: 14, color: "E6EEF2", valign: "middle" });
      } else {
        await iconCircle(s, 7.1, y + 0.3, 0.7, steps[i][0], TEAL);
        T(s, "loss down  |  restart event  |  60/60 steps", 8.0, y + 0.3, 4.6, 0.7, { fontSize: 16, bold: true, color: TEAL_D, valign: "middle" });
      }
    }
    s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 5.95, w: 12.13, h: 0.75, fill: { color: INK }, line: { color: INK, width: 0 }, rectRadius: 0.12, objectName: "backup note" });
    await iconCircle(s, 0.85, 6.05, 0.55, "FaVideo", AMBER, INK);
    T(s, "Backup: recorded demo video", 1.65, 5.95, 10.8, 0.75, { fontSize: 18, color: WHITE, bold: true, valign: "middle" });
    s.addNotes("Three steps, about five minutes. First, simulation mode: one command starts four worker processes on this laptop and you can watch the loss fall in the console. Second, the fault demo: a worker process is killed mid-run, heartbeats notice, and training restarts from the last checkpoint with fewer workers. Third, we read the result: the loss curve continues, one restart event is logged, and all steps finish. If the machine or network misbehaves, we switch to the backup video. TODO (team): record the backup demo video before the presentation." + NOTE(TRAIN));
  }

  // ======== RESULTS: SCALABILITY ========
  pres.addSection({ title: "Results" });
  {
    const s = content("Results", "Results: scalability");
    const N = ["1", "2", "3", "4"];
    s.addChart(pres.charts.LINE, [
      { name: "Ring", labels: N, values: [1, 1.5, 2.01, 2.44] },
      { name: "PS", labels: N, values: [1, 1.63, 2.02, 2.38] },
      { name: "Async PS", labels: N, values: [1, 1.6, 2.15, 2.54] },
      { name: "Ideal (y = N)", labels: N, values: [1, 2, 3, 4] },
    ], Object.assign(chartBase(), {
      x: 0.6, y: 1.4, w: 8.1, h: 4.95, chartColors: [TEAL, BLUE, AMBER, GRAY], lineSize: 3, lineDataSymbolSize: 8,
      title: "Speedup vs workers, CIFAR CNN, 1 Gbps emulated", catAxisTitle: "Workers (N)", valAxisTitle: "Speedup (x)",
      showLegend: true, legendPos: "b", valAxisMinVal: 1, valAxisMaxVal: 4, valAxisMajorUnit: 1,
    }));
    dark(s, 9.0, 1.4, 3.73, 4.95, "speedup callout");
    T(s, "at 4 workers", 9.3, 1.65, 3.2, 0.4, { fontSize: 18, color: "7FD6CC", bold: true });
    T(s, "2.44x", 9.3, 2.2, 3.2, 1.1, { fontSize: 60, bold: true, color: AMBER, fontFace: "Cambria", valign: "middle" });
    T(s, "ring", 9.3, 3.3, 3.2, 0.4, { fontSize: 18, color: WHITE });
    T(s, "2.54x", 9.3, 3.9, 3.2, 1.1, { fontSize: 60, bold: true, color: AMBER, fontFace: "Cambria", valign: "middle" });
    T(s, "async PS", 9.3, 5.0, 3.2, 0.4, { fontSize: 18, color: WHITE });
    T(s, "Emulated cluster on one 8-core machine  |  1 Gbps emulated, 2 threads per worker, G = 256", 0.6, 6.5, 12.13, 0.4, { fontSize: 14, italic: true, color: MUTED });
    s.addNotes("Here is the scalability result on the CIFAR CNN with an emulated one gigabit network. Speedup at four workers is 2.44 times for ring, 2.38 for the parameter server and 2.54 for async. Ring step time falls from 395 to 263 to 197 to 162 milliseconds. The gray line is ideal linear speedup; we stay below it because communication and compute overhead remain. Important caveat: this is an emulated cluster on one eight-core machine, not a real LAN." + NOTE(EVAL));
  }

  // ======== RESULTS: ACCURACY ========
  {
    const s = content("Results", "Same accuracy, 2.2x less time");
    const panel = (x, fill, fg, sub, num, time, who, barW, barColor, timeColor) => {
      s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 5.55, h: 4.6, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.12, shadow: shadow(), objectName: who + " card" });
      T(s, who, x + 0.4, 1.75, 4.7, 0.5, { fontSize: 22, bold: true, color: sub });
      T(s, num, x + 0.4, 2.4, 4.8, 1.5, { fontSize: 80, bold: true, color: fg, fontFace: "Cambria", valign: "middle" });
      T(s, time, x + 0.4, 3.95, 4.8, 0.6, { fontSize: 28, bold: true, color: timeColor });
      s.addShape(pres.ShapeType.roundRect, { x: x + 0.4, y: 5.0, w: barW, h: 0.5, fill: { color: barColor }, line: { color: barColor, width: 0 }, rectRadius: 0.06, objectName: who + " time bar" });
    };
    panel(0.6, WHITE, TEXT, MUTED, "60.1%", "in 406 s", "1 worker", 4.7, GRAY, TEXT);
    panel(7.18, INK, AMBER, "7FD6CC", "60.3%", "in 185 s", "4 workers", 4.7 * 185 / 406, TEAL, WHITE);
    s.addShape(pres.ShapeType.ellipse, { x: 6.0, y: 3.4, w: 1.33, h: 1.33, fill: { color: AMBER }, line: { color: LIGHT, width: 4 }, objectName: "ratio badge" });
    T(s, "2.2x", 6.0, 3.4, 1.33, 1.33, { fontSize: 28, bold: true, color: INK, align: "center", valign: "middle", fontFace: "Cambria" });
    T(s, "CIFAR CNN, 5 epochs, SGD + momentum. Emulated cluster on one 8-core machine; bar length = training time.", 0.6, 6.35, 12.13, 0.5, { fontSize: 14, italic: true, color: MUTED });
    s.addNotes("Speed is only useful if accuracy survives. After five epochs on the CIFAR CNN with SGD and momentum, one worker reaches 60.1 percent in 406 seconds and four workers reach 60.3 percent in 185 seconds, which is 2.2 times less time. The tiny difference in the result comes from float32 summation order, not from the method. Again, this is the emulated cluster on one machine." + NOTE(EVAL));
  }

  // ======== WHEN DISTRIBUTION HURTS ========
  {
    const s = content("Results", "When distribution hurts: the PS bottleneck");
    s.addChart(pres.charts.BAR, [
      { name: "Ring", labels: ["N = 1", "N = 2", "N = 4"], values: [88, 136, 160] },
      { name: "Parameter server", labels: ["N = 1", "N = 2", "N = 4"], values: [250, 289, 411] },
    ], Object.assign(chartBase(), {
      x: 0.6, y: 1.4, w: 7.5, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [TEAL, RED], barGapWidthPct: 50,
      title: "Step time, MNIST MLP at 100 Mbps emulated", catAxisTitle: "Workers", valAxisTitle: "ms per step",
      showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 14, dataLabelColor: TEXT, dataLabelFontFace: "+mn-lt",
      valAxisMinVal: 0, valAxisMaxVal: 500, valAxisMajorUnit: 100,
    }));
    dark(s, 8.4, 1.4, 4.33, 5.0, "lesson card");
    await iconCircle(s, 8.7, 1.7, 0.7, "FaExclamationTriangle", AMBER, INK);
    T(s, "Small model + slow network: communication dominates", 8.7, 2.6, 3.75, 1.5, { fontSize: 22, bold: true, color: WHITE });
    T(s, [{ text: "Speedup below 1 at 100 Mbps", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } }, { text: "PS step grows 250 to 411 ms", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } }, { text: "Ring is 2.6x faster than PS at N = 4", options: { bullet: true } }], 8.7, 4.3, 3.75, 1.9, { fontSize: 16, color: "D6E2E8" });
    T(s, "Emulated cluster on one 8-core machine  |  100 Mbps emulated", 0.6, 6.5, 12.13, 0.4, { fontSize: 14, italic: true, color: MUTED });
    s.addNotes("Distribution is not always a win, and we report that honestly. For a small MNIST model on an emulated 100 megabit network, communication dominates and speedup is below one. The parameter server step time grows from 250 to 289 to 411 milliseconds as workers are added, while ring stays at 88, 136 and 160. At four workers ring is 2.6 times faster than the parameter server, which makes the server bottleneck visible. The lesson: small model plus slow network means communication dominates." + NOTE(EVAL));
  }

  // ======== CHALLENGES ========
  pres.addSection({ title: "Wrap-up" });
  {
    const s = content("Wrap-up", "Challenges, lessons and limits");
    const bugs = [
      ["FaClock", "Windows timer reversed ring and PS", "15.6 ms tick hid the real order; fixed at 1 ms"],
      ["FaHourglassHalf", "Lazy torch import stalled the loop", "2-4 s block made live workers look dead"],
      ["FaBug", "Spawn guard hang", "Unguarded script re-ran fit() in each child"],
      ["FaSyncAlt", "Async DONE-wait timeout", "A fast worker timed out waiting for a straggler"],
      ["FaLock", "Mutual auth was needed", "Workers unpickle the job; one-way auth was unsafe"],
    ];
    for (let i = 0; i < bugs.length; i++) {
      const y = 1.45 + i * 1.04;
      card(s, 0.6, y, 7.7, 0.92, WHITE, "bug " + (i + 1));
      await iconCircle(s, 0.8, y + 0.16, 0.6, bugs[i][0], TEAL);
      T(s, [{ text: bugs[i][1], options: { bold: true, fontSize: 18, breakLine: true } }, { text: bugs[i][2], options: { fontSize: 14, color: MUTED } }], 1.6, y + 0.06, 6.6, 0.8, { valign: "middle" });
    }
    dark(s, 8.6, 1.45, 4.13, 3.9, "limits card");
    T(s, "Limitations", 8.9, 1.7, 3.6, 0.5, { fontSize: 22, bold: true, color: AMBER });
    const lim = ["Emulated, not a real LAN", "Coordinator is a single point of failure", "Trusted LAN only, no TLS", "CPU only"];
    T(s, lim.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lim.length - 1, paraSpaceAfter: 12 } })), 8.9, 2.4, 3.6, 3.9, { fontSize: 18, color: WHITE });
    s.addNotes("These are real defects we found and fixed, not hypotheticals. On Windows the 15.6 millisecond timer tick reversed the ring versus parameter-server ordering until we raised the timer to 1 millisecond. A lazy torch import blocked the coordinator event loop for two to four seconds and made healthy workers look dead, so heavy work moved off the loop. An unguarded script hung under Windows spawn, an async worker timed out waiting for DONE, and workers unpickling the job demanded mutual authentication. Honest limits: emulated rather than real LAN, coordinator is a single point of failure, trusted LAN only, and CPU only." + NOTE(ALG));
  }

  // ======== CONCLUSION ========
  {
    const s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Wrap-up" });
    s.addText("Conclusion", { placeholder: "title" });
    const tiles = [["2.44x / 2.54x", "ring / async speedup at 4 workers"], ["60.3% in 185 s", "vs 60.1% in 406 s on 1 worker"], ["2.7x", "faster steps with load balancing"], ["60/60 steps", "finished after a worker was killed"]];
    tiles.forEach((t, i) => {
      const x = 0.7 + (i % 2) * 4.15, y = 1.55 + Math.floor(i / 2) * 2.15;
      s.addShape(pres.ShapeType.roundRect, { x, y, w: 3.95, h: 1.95, fill: { color: INK2 }, line: { color: INK2, width: 0 }, rectRadius: 0.12, objectName: "result tile " + (i + 1) });
      T(s, t[0], x + 0.25, y + 0.25, 3.5, 0.85, { fontSize: 32, bold: true, color: AMBER, fontFace: "Cambria", valign: "middle" });
      T(s, t[1], x + 0.25, y + 1.15, 3.5, 0.65, { fontSize: 16, color: "D6E2E8" });
    });
    T(s, "Questions?", 9.2, 1.7, 3.6, 0.9, { fontSize: 44, bold: true, color: WHITE, fontFace: "Cambria", valign: "middle" });
    s.addShape(pres.ShapeType.roundRect, { x: 9.0, y: 3.0, w: 3.73, h: 0.95, fill: { color: INK2 }, line: { color: TEAL, width: 2 }, rectRadius: 0.08, objectName: "pip command" });
    T(s, "pip install trainmesh", 9.15, 3.0, 3.45, 0.95, { fontFace: "Courier New", fontSize: 18, bold: true, color: WHITE, valign: "middle" });
    T(s, "https://pypi.org/project/trainmesh/", 9.0, 4.1, 3.73, 0.35, { fontSize: 14, color: "7FD6CC" });
    T(s, "284 automated tests", 9.0, 4.6, 3.73, 0.4, { fontSize: 16, color: "D6E2E8" });
    T(s, "Speedups: emulated cluster on one 8-core machine", 0.7, 6.1, 8.0, 0.4, { fontSize: 14, italic: true, color: GRAY });
    s.addNotes("To sum up: TrainMesh trains a PyTorch model across ordinary computers with two commands. Ring and async reach 2.44 and 2.54 times speedup at four workers on our emulated cluster, accuracy is unchanged at about 60 percent in 185 instead of 406 seconds, load balancing makes steps 2.7 times faster with a slow worker, and a killed worker is recovered from a checkpoint with all 60 steps finished. A suite of 284 tests backs the claims, and TrainMesh 0.1.0 is published on PyPI, installable with pip install trainmesh. Thank you; we are happy to take questions." + NOTE(EVAL));
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
