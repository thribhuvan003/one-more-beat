// Microphone -> 16 kHz mono in 20 ms frames. From CueLight (Apache-2.0, sshah03), docs/worklet.js at 1bec2a2.
// Changed: the read position may pass the end of a short block, so only samples that exist are dropped. Upstream
// dropped more than it had, which made 8 s at 48 kHz come out as 129,000 samples instead of 128,000. All input
// channels are averaged, and each frame carries its number.
class To16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    const cutoff = 7600 / sampleRate, taps = 63, m = (taps - 1) / 2;
    this.h = new Float32Array(taps);
    let sum = 0;
    for (let i = 0; i < taps; i++) {
      const x = i - m;
      const sinc = x === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * x) / (Math.PI * x);
      const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (taps - 1));
      this.h[i] = sinc * w;
      sum += this.h[i];
    }
    for (let i = 0; i < taps; i++) this.h[i] /= sum;
    this.past = new Float32Array(taps);
    this.at = 0;
    this.filtered = []; // low-passed samples at the device rate, not yet resampled
    this.t = 0;         // fractional read position in `filtered`
    this.out = new Float32Array(320);
    this.n = 0;
    this.sent = 0;
  }

  process([channels]) {
    if (!channels.length) return true;
    const taps = this.h.length;
    for (let i = 0; i < channels[0].length; i++) {
      let x = 0;
      for (const c of channels) x += c[i] / channels.length;
      this.past[this.at] = x;
      let y = 0;
      for (let k = 0; k < taps; k++) y += this.h[k] * this.past[(this.at - k + taps) % taps];
      this.at = (this.at + 1) % taps;
      this.filtered.push(y);
    }
    while (this.t + 1 < this.filtered.length) {
      const i = Math.floor(this.t), f = this.t - i;
      this.out[this.n++] = this.filtered[i] * (1 - f) + this.filtered[i + 1] * f;
      if (this.n === 320) { this.port.postMessage({ frame: this.out.slice(), index: this.sent++ }); this.n = 0; }
      this.t += this.ratio;
    }
    const drop = Math.min(Math.floor(this.t), this.filtered.length);
    this.filtered = this.filtered.slice(drop);
    this.t -= drop;
    return true;
  }
}
registerProcessor("to16k", To16k);
