// Draws the README pictures. Needs roughjs. Usage: node draw.mjs FONT.woff2 OUT_DIR
import { readFileSync, writeFileSync } from "node:fs";
import rough from "roughjs";

const [font, out] = process.argv.slice(2);
const inks = {
  blue: ["#1971c2", "#d0ebff", "#f8fbff"], green: ["#2f9e44", "#d3f9d8", "#f8fdf9"], orange: ["#e8590c", "#fff3bf", "#fffdf7"],
  red: ["#e03131", "#ffe3e3", "#fffafa"], grey: ["#495057", "#f1f3f5", "#fbfcfc"], purple: ["#6741d9", "#e5dbff", "#fbf9ff"],
};
const gen = rough.generator({ options: { roughness: 1, bowing: 1, seed: 7 } });
const paths = (d) => gen.toPaths(d).map((p) => `<path d="${p.d}" stroke="${p.stroke}" stroke-width="${p.strokeWidth}" fill="${p.fill ?? "none"}" ${p.dash ?? ""}/>`).join("");
const round = (x, y, w, h, r) => `M${x + r} ${y}h${w - 2 * r}q${r} 0 ${r} ${r}v${h - 2 * r}q0 ${r} ${-r} ${r}h${2 * r - w}q${-r} 0 ${-r} ${-r}v${2 * r - h}q0 ${-r} ${r} ${-r}z`;
const text = (x, y, s, size = 17, fill = "#1e1e1e", anchor = "middle") => `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" text-anchor="${anchor}">${s.replace(/&/g, "&amp;")}</text>`;

function box([x, y, w, h], ink, title, ...lines) {
  const [stroke, fill] = inks[ink], top = y + h / 2 - (lines.length * 20) / 2 + 6;
  return paths(gen.path(round(x, y, w, h, 12), { stroke, fill, fillStyle: "solid", strokeWidth: 2 })) + text(x + w / 2, top, title, 21) +
    lines.map((l, i) => text(x + w / 2, top + 25 + i * 20, l, 16, "#495057")).join("");
}
function group([x, y, w, h], ink, title) {
  const [stroke, , fill] = inks[ink], d = round(x, y, w, h, 14);
  return `<path d="${d}" fill="${fill}"/>` + paths(gen.path(d, { stroke, strokeWidth: 2 })).replaceAll("<path", '<path stroke-dasharray="9 8"') + text(x + 20, y + 31, title, 20, stroke, "start");
}
/** Straight segments through the points, an arrowhead at the end, an optional label [x, y, words]. */
function arrow(points, label, color = "#1e1e1e") {
  const [[a, b], [c, d]] = points.slice(-2), t = Math.atan2(d - b, c - a), head = (s) => [c - 15 * Math.cos(t + s), d - 15 * Math.sin(t + s)];
  const o = { stroke: color, strokeWidth: 2, roughness: 0.7 };
  return paths(gen.linearPath(points, o)) + paths(gen.linearPath([head(0.45), [c, d], head(-0.45)], o)) + (label ? text(label[0], label[1], label[2], 15, color) : "");
}
function save(name, w, h, title, subtitle, ...parts) {
  const face = `<style>@font-face{font-family:Hand;src:url(data:font/woff2;base64,${readFileSync(font).toString("base64")})}text{font-family:Hand,"Comic Sans MS",cursive}</style>`;
  writeFileSync(`${out}/${name}.svg`, `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">${face}<rect width="${w}" height="${h}" fill="#fff"/>` +
    text(14, 46, title, 34, "#1e1e1e", "start") + text(14, 76, subtitle, 18, "#495057", "start") + parts.join("") + "</svg>");
}

save("architecture", 1500, 890, "One More Beat: architecture", "One pass over the audio gives two answers. The question adds a small correction, and no question adds exactly zero.",
  group([14, 98, 1472, 446], "blue", "Browser: everything runs on the visitor’s device"),
  box([44, 160, 220, 100], "blue", "Caller audio", "sample or microphone", "16 kHz, 20 ms at a time"),
  box([334, 160, 220, 100], "green", "Log-mel", "one FFT covers", "two 10 ms steps"),
  box([624, 160, 240, 100], "green", "Audio trunk", "2 convolutions, 2 GRUs", "never looks ahead"),
  box([984, 160, 200, 100], "green", "Finished?", "judged by sound"),
  box([1254, 160, 206, 100], "grey", "Lane 1", "Sound only"),
  box([44, 410, 220, 100], "orange", "Bot’s last line", "“What is your", "phone number?”"),
  box([334, 410, 220, 100], "orange", "Word vectors", "12,000 pieces, int8", "word pairs keep the order"),
  box([624, 410, 240, 100], "orange", "Question vector", "32 numbers, worked out", "once per question"),
  box([984, 410, 200, 100], "orange", "Finished?", "sound + question"),
  box([1254, 410, 206, 100], "grey", "Lane 2", "Sound and question"),
  arrow([[264, 210], [332, 210]]), arrow([[554, 210], [622, 210]]), arrow([[864, 210], [982, 210]]), arrow([[1184, 210], [1252, 210]]),
  arrow([[264, 460], [332, 460]]), arrow([[554, 460], [622, 460]]), arrow([[864, 460], [982, 460]], [922, 448, "correction"]), arrow([[1184, 460], [1252, 460]]),
  arrow([[744, 260], [744, 408]], [838, 340, "what the voice did"]), arrow([[1084, 260], [1084, 408]], [1150, 340, "same score"]),
  text(420, 322, "Rust engine compiled to WebAssembly, no other runtime", 17, "#2f9e44"),
  group([14, 572, 980, 178], "purple", "Training: done once, on four CPU cores, no GPU"),
  box([44, 622, 260, 104], "purple", "Pipecat speech", "trains the green boxes", "half replayed as a phone line"),
  box([384, 622, 260, 104], "purple", "Harper Valley calls", "train the orange boxes", "green boxes stay frozen"),
  box([724, 622, 240, 104], "purple", "Shrink and check", "int8 weights", "Python and WASM agree"),
  box([1024, 572, 462, 178], "red", "Sealed until the final test", "LiveKit eot-bench: scored once, after every", "setting was frozen", "Harper Valley test calls: still unopened"),
  box([14, 778, 730, 92], "purple", "Built on, with credit", "CueLight (streaming design, worklet), Pipecat Smart Turn (data),", "Model2Vec potion (word vectors), Silero VAD (speech labels)"),
  box([764, 778, 722, 92], "grey", "Never sent anywhere", "microphone audio, questions, scores", "no server, no account, no key"));
