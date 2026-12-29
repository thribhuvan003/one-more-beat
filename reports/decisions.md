# Decisions

| Choice | Instead of | Why |
| --- | --- | --- |
| Train on Pipecat's 16 kHz English clips, half passed through a phone line | Training from scratch on 331 bank calls | 64,191 clips against 1,239 answers, and callers use both kinds of line |
| Fresh weights in CueLight's network shape | CueLight's own weights | CueLight chose its models on eot-bench, so its weights would spoil our final test |
| Word pairs over small static vectors | A bag of single words | "I updated your address. Anything else?" must not look like "What is your address?" |
| The question adds a correction to the sound score | Two separate models | One pass over the audio, and no question gives exactly the sound-only score |
| Own Rust engine | ONNX Runtime Web | One small file and a shorter step. See `evaluation/speed.json` |
| Thresholds are quantiles of each rival's scores | One fixed grid of probabilities | A shifted score would otherwise leave a rival with no usable settings |
| Pick the page settings with the model's own speech detector | Reference pause times | The page has no reference times, so its mistakes should count |
| The LiveKit run uses the running score at any point in a pause | One score 200 ms into it | It was better on practice calls, and it is what the page does |

# Mistakes and their guards

| What went wrong | Guard |
| --- | --- |
| CueLight's worklet made 129,000 samples from 8 s at 48 kHz | `tests/worklet.test.mjs`, four rates and two block sizes |
| Eleven bank calls had caller and agent files swapped | `training/check_tracks.py` finds them, `listen_harper.py` lists them |
| Result bars slid over their buttons when the page above them loaded | They now move only when the measure changes |
| Memory growth in WebAssembly emptied old views | `engine.js` takes the views again, `tests/parity.py` runs a question first |
| The page and the scored policy were two copies of one rule | `tests/test_policy.py`, 500 random calls |
| The LiveKit harness did not start with the newest pyarrow | Rehearsed on practice calls before the only real run |
| The near-duplicate search matched eight pairs of calls by a shared low hum | It now ignores sound below 100 Hz, and must still find a known 10 s copy |
