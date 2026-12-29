//! One pass over the audio, two answers: has the caller finished, from sound alone and from sound plus the question.
//! Mirrors training/model.py step for step. `tests/` holds both to the same numbers.

mod math;
use math::{MELS, Matrix, Mel, WIN, sigmoid, silu};

pub const FRAME: usize = 320;
const KEEP: usize = WIN - 160; // samples carried into the next frame
const DIM: usize = 2 * MELS;
const EMB: usize = 64;
pub const TOKENS: usize = 32;

struct Linear {
    w: Matrix,
    b: Vec<f32>,
}

impl Linear {
    fn run(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(&self.b);
        self.w.add_to(x, out);
    }
}

struct Norm(Vec<f32>, Vec<f32>);

impl Norm {
    fn run(&self, x: &[f32], out: &mut Vec<f32>) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let k = 1.0 / (var + 1e-5).sqrt();
        out.clear();
        out.extend(x.iter().zip(&self.0).zip(&self.1).map(|((x, w), b)| (x - mean) * k * w + b));
    }
}

/// Each channel over this frame and the two before it, then a mix across channels.
struct Conv {
    taps: [Vec<f32>; 3],
    bias: Vec<f32>,
    mix: Linear,
    past: [Vec<f32>; 2],
}

impl Conv {
    fn run(&mut self, x: &[f32], tmp: &mut Vec<f32>, out: &mut Vec<f32>) {
        let ([a, b, c], [p, q]) = (&self.taps, &self.past);
        tmp.clear();
        tmp.extend((0..x.len()).map(|i| self.bias[i] + p[i] * a[i] + q[i] * b[i] + x[i] * c[i]));
        self.mix.run(tmp, out);
        out.iter_mut().for_each(|v| *v = silu(*v));
        self.past.swap(0, 1);
        self.past[1].copy_from_slice(x);
    }
}

struct Block {
    n1: Norm,
    n2: Norm,
    input: Linear,
    carry: Linear,
    up: Linear,
    down: Linear,
    h: Vec<f32>,
}

impl Block {
    fn run(&mut self, x: &mut [f32], [a, b, c]: &mut [Vec<f32>; 3]) {
        let d = x.len();
        self.n1.run(x, a);
        self.input.run(a, b);
        self.carry.run(&self.h, c);
        for i in 0..d {
            let reset = sigmoid(b[i] + c[i]);
            let keep = sigmoid(b[d + i] + c[d + i]);
            let new = (b[2 * d + i] + reset * c[2 * d + i]).tanh();
            self.h[i] = (1.0 - keep) * new + keep * self.h[i];
            x[i] += self.h[i];
        }
        self.n2.run(x, a);
        self.up.run(a, b);
        let (value, gate) = b.split_at_mut(2 * d);
        value.iter_mut().zip(gate).for_each(|(v, g)| *v *= silu(*g));
        self.down.run(value, c);
        x.iter_mut().zip(c).for_each(|(x, c)| *x += *c);
    }
}

pub struct Engine {
    mel: Mel,
    mean: Vec<f32>,
    std: Vec<f32>,
    convs: [Conv; 2],
    blocks: Vec<Block>,
    norm: Norm,
    head: Linear,
    words: Vec<i8>,
    pair: Linear,
    look: Linear,
    late: f32,
    sound: Linear,
    prior: Vec<f32>,
    question: Vec<f32>,
    pub samples: [f32; KEEP + FRAME],
    pub ids: [u32; TOKENS],
    /// Logits: speaking, finished (sound), finished (sound and question).
    pub out: [f32; 3],
    tmp: [Vec<f32>; 3],
}

/// Reads model.bin: matrices are int8 with one scale per output row, everything else is f32.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> &[u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        self.bytes(4 * n).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn linear(&mut self, ins: usize, outs: usize) -> Linear {
        let scale = self.floats(outs);
        let cols = self.bytes(ins * outs).iter().enumerate().map(|(i, &v)| v as i8 as f32 * scale[i % outs]).collect();
        Linear { w: Matrix { outs, cols }, b: self.floats(outs) }
    }
    fn norm(&mut self, n: usize) -> Norm {
        Norm(self.floats(n), self.floats(n))
    }
    fn conv(&mut self, ins: usize, outs: usize) -> Conv {
        let taps = [self.floats(ins), self.floats(ins), self.floats(ins)];
        Conv { taps, bias: self.floats(ins), mix: self.linear(ins, outs), past: [vec![0.0; ins], vec![0.0; ins]] }
    }
}

impl Engine {
    pub fn new(model: &[u8]) -> Self {
        let mut r = Reader(model);
        let size: Vec<usize> = r.floats(4).iter().map(|&v| v as usize).collect();
        let [d, blocks, q, words] = size[..] else { unreachable!() };
        Engine {
            mel: Mel::new(),
            mean: r.floats(DIM),
            std: r.floats(DIM),
            convs: [r.conv(DIM, d), r.conv(d, d)],
            blocks: (0..blocks)
                .map(|_| Block {
                    n1: r.norm(d),
                    n2: r.norm(d),
                    input: r.linear(d, 3 * d),
                    carry: r.linear(d, 3 * d),
                    up: r.linear(d, 4 * d),
                    down: r.linear(2 * d, d),
                    h: vec![0.0; d],
                })
                .collect(),
            norm: r.norm(d),
            head: r.linear(d, 2),
            pair: r.linear(2 * EMB, q),
            look: r.linear(q, 1),
            late: r.floats(1)[0],
            sound: r.linear(d, q),
            prior: r.floats(q),
            words: r.bytes(words * EMB).iter().map(|&b| b as i8).collect(),
            question: vec![0.0; q],
            samples: [0.0; KEEP + FRAME],
            ids: [0; TOKENS],
            out: [0.0; 3],
            tmp: Default::default(),
        }
    }

    /// Forget the caller's audio. The question stays.
    pub fn reset(&mut self) {
        self.samples.fill(0.0);
        self.convs.iter_mut().flat_map(|c| &mut c.past).for_each(|p| p.fill(0.0));
        self.blocks.iter_mut().for_each(|b| b.h.fill(0.0));
    }

    /// Turn the word ids into the question vector, once per bot line. All zeros means no question.
    pub fn ask(&mut self) {
        self.question.fill(0.0);
        let row = |id: u32| self.words[id as usize * EMB..][..EMB].iter().map(|&v| v as f32 / 32.0);
        let (mut hidden, mut score) = (Vec::new(), Vec::new());
        for t in 0..TOKENS {
            if self.ids[t] == 0 { continue; }
            let before = if t > 0 { self.ids[t - 1] } else { 0 };
            let x: Vec<f32> = row(before).chain(row(self.ids[t])).collect();
            let (mut h, mut s) = (Vec::new(), Vec::new());
            self.pair.run(&x, &mut h);
            h.iter_mut().for_each(|v| *v = v.tanh());
            self.look.run(&h, &mut s);
            score.push(s[0] + self.late * (t as f32 + 1.0 - TOKENS as f32));
            hidden.push(h);
        }
        let top = score.iter().copied().fold(f32::MIN, f32::max);
        let total: f32 = score.iter().map(|s| (s - top).exp()).sum();
        for (h, s) in hidden.iter().zip(score) {
            let w = (s - top).exp() / total;
            self.question.iter_mut().zip(h).for_each(|(q, h)| *q += w * h);
        }
    }

    /// Hear the 320 samples placed at `samples[240..]` and refresh `out`.
    pub fn push(&mut self) {
        let [a, b, c] = &mut self.tmp;
        let mut mel = [0f32; DIM];
        self.mel.pair(&self.samples[..WIN], &self.samples[160..160 + WIN], &mut mel);
        self.samples.copy_within(FRAME.., 0);
        for i in 0..DIM {
            mel[i] = (mel[i] - self.mean[i]) / self.std[i];
        }
        self.convs[0].run(&mel, a, b);
        self.convs[1].run(b, a, c);
        let mut x = std::mem::take(c);
        for block in &mut self.blocks {
            block.run(&mut x, &mut self.tmp);
        }
        let [h, b, _] = &mut self.tmp;
        self.norm.run(&x, h);
        self.head.run(h, b);
        (self.out[0], self.out[1]) = (b[0], b[1]);
        self.sound.run(h, b);
        let q = &self.question;
        let meet: f32 = b.iter().zip(q).map(|(s, q)| s.tanh() * q).sum();
        let prior: f32 = self.prior.iter().zip(q).map(|(p, q)| p * q).sum();
        self.out[2] = self.out[1] + prior + meet / (q.len() as f32).sqrt();
        self.tmp[2] = x;
    }
}

/// The page's view: it writes into memory it was handed and calls these. One thread, one owner per pointer.
#[cfg(target_arch = "wasm32")]
mod page {
    use super::*;

    #[unsafe(no_mangle)]
    pub extern "C" fn alloc(n: usize) -> *mut u8 {
        Box::leak(vec![0u8; n].into_boxed_slice()).as_mut_ptr()
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn load(model: *const u8, n: usize) -> *mut Engine {
        Box::into_raw(Box::new(Engine::new(unsafe { std::slice::from_raw_parts(model, n) })))
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn samples(e: *mut Engine) -> *mut f32 {
        unsafe { (&raw mut (*e).samples).cast::<f32>().add(KEEP) }
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ids(e: *mut Engine) -> *mut u32 {
        unsafe { (&raw mut (*e).ids).cast() }
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn out(e: *const Engine) -> *const f32 {
        unsafe { (&raw const (*e).out).cast() }
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ask(e: *mut Engine) {
        unsafe { (*e).ask() }
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn reset(e: *mut Engine) {
        unsafe { (*e).reset() }
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn push(e: *mut Engine) {
        unsafe { (*e).push() }
    }
}
