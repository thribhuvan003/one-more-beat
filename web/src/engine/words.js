// Bot line -> word-piece ids. Same split as training/words.py; tests/run_wasm.mjs checks that they agree.
export const TOKENS = 32;

export function wordIds(pieces) {
  const id = new Map(pieces.map((w, i) => [w, i + 1]));
  return (text) => {
    const ids = [];
    for (const word of text.toLowerCase().match(/[a-z]+/g) ?? []) {
      const found = [];
      for (let a = 0; a < word.length; ) {
        let b = word.length;
        while (b > a && !id.has((a ? "##" : "") + word.slice(a, b))) b--;
        if (b === a) { found.length = 0; break; }
        found.push(id.get((a ? "##" : "") + word.slice(a, b)));
        a = b;
      }
      ids.push(...found);
    }
    const last = ids.slice(-TOKENS);
    return [...Array(TOKENS - last.length).fill(0), ...last];
  };
}
