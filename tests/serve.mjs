// A plain file server on a free port, for the page test and the speed test.
import { createServer } from "node:http";
import { readFileSync } from "node:fs";

const types = { html: "text/html", js: "text/javascript", mjs: "text/javascript", css: "text/css", json: "application/json", wasm: "application/wasm", wav: "audio/wav", png: "image/png" };

export async function serve(folder) {
  const server = createServer((req, res) => {
    const name = new URL(req.url, "http://x").pathname.replace(/\/$/, "/index.html");
    try {
      const body = readFileSync(new URL("." + name, folder));
      res.writeHead(200, { "content-type": types[name.split(".").at(-1)] ?? "application/octet-stream" }).end(body);
    } catch { res.writeHead(404).end(); }
  });
  await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
  return { url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() };
}
