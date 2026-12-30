# One More Beat

**Would you interrupt here?** A browser demo of a voice bot that remembers its own question, so it waits through a caller's pause.

[**Open the live demo**](https://thribhuvan003.github.io/one-more-beat/)

![The same phone number heard by two bots. Sound only cuts in after "three". Sound and question waits for the last digit.](web/public/demo.png)

## Design

![Architecture](web/public/architecture.png)

## Measured

| | One More Beat | Compared with |
| --- | ---: | ---: |
| One 20 ms step in Chrome, one core | **0.17 ms** | 0.37 ms, ONNX Runtime Web, same network |
| Download, compressed | **1.6 MB** | 11.4 MB, Smart Turn v3.2 int8 with ONNX Runtime Web |
| [LiveKit eot-bench](https://github.com/livekit/eot-bench), pauses cut into at 600 ms | **22.8%** | 22.9%, Smart Turn v3.2. 12.9%, LiveKit v1.1-mini |
| LiveKit eot-bench, wait at 5% cut in | **1,384 ms** | 1,384 ms, Smart Turn v3.2. 1,124 ms, LiveKit v1.1-mini |
| Practice bank calls (provisional), pauses cut into at 0.3 s | **51%** | 82%, a 300 ms timer. 68%, same network without the real question |

eot-bench was run once, after every weight and setting was frozen (English, 2,288 turns).

**Limits.** The question helped on bank calls but made no measurable difference on eot-bench. Smart Turn is better on its own test clips (93.1% against 84.5%). The bank-call numbers are provisional: settings were chosen on those calls, and the machine-made pause labels did not pass a listening check (of 40, 24 right, 4 wrong, 12 unsure). The slider on the page shows 52%, not 51%, because there the bot also has to notice the silence by itself. English only.

## Run it

```sh
cd web && npm ci && npm run dev    # the page
./check.sh                         # every check and the speed test
```

[Model card](MODEL_CARD.md) · [Decisions and mistakes](reports/decisions.md) · [Results](evaluation) · [NOTICE](NOTICE)

## Built on

[CueLight](https://github.com/sshah03/CueLight) (network design, worklet) · [Pipecat Smart Turn](https://github.com/pipecat-ai/smart-turn) (training clips) · [Model2Vec](https://github.com/MinishLab/model2vec) (word vectors) · [Harper Valley](https://github.com/cricketclub/gridspace-stanford-harper-valley) (bank calls) · [Silero VAD](https://github.com/snakers4/silero-vad) (speech labels) · [shadcn/ui](https://ui.shadcn.com). Apache-2.0.
