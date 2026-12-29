import r from "./results.json" with { type: "json" }

/** Everything the chat can say. Ways to ask come first, then the answer. Numbers come from results.json. */
export const facts: { asked: string[]; answer: string }[] = [
  {
    asked: ["What does this do?", "What is this project?", "Explain this to me", "What is One More Beat?", "What am I looking at?", "What is this website for?"],
    answer: "Voice bots often start talking while you are only pausing for breath. This one also uses the question it just asked. After “What’s your phone number?” it is more patient with a pause halfway through the digits.",
  },
  {
    asked: ["How does it work?", "Explain the architecture", "What model is this?", "What happens to the audio inside?", "How does the network decide?"],
    answer: "Sound is cut into 20 ms steps. A small streaming network scores each step for two things: is the caller speaking, and have they finished? The bot’s last question becomes 32 numbers that nudge the second score. The bot replies once it has been quiet long enough and the score is high enough.",
  },
  {
    asked: ["Does knowing the question help?", "How much better is it with the question?", "Is it better than sound only?", "Does the question make a difference?", "Does it interrupt less?", "Is it more accurate?", "What improvement did you get?", "What are the results?"],
    answer: r.question[0],
  },
  {
    asked: ["How fast is it?", "How long does one step take?", "What is the latency?", "Does it need a GPU or a graphics card?", "How much computing power does it need?", "Can it run on a phone?"],
    answer: `One 20 ms step took ${r.speed_ms} ms on one processor core in Chrome, with no graphics card. Press “Measure on this device” to see your own number.`,
  },
  {
    asked: ["How is it so small?", "How big is the model?", "Model size", "What is the file size?", "How much does it download?", "How many parameters does it have?"],
    answer: `The model, word vectors and engine are ${r.download_mb} MB together. The network has 954,370 weights stored in 8 bits, and a small Rust engine replaces the usual runtime, which is several times bigger than the model.`,
  },
  {
    asked: ["Why Rust?", "What is WebAssembly for?", "Why not ONNX Runtime?", "What is it built with?", "What stack or framework did you use?", "What technology does it use?", "Which programming language is it written in?"],
    answer: `The engine is Rust compiled to WebAssembly. On the same network and audio it took ${r.speed_ms} ms per step against ${r.speed_onnx_ms} ms for ONNX Runtime Web, and the scores agree. The page is React with shadcn/ui, and training is PyTorch.`,
  },
  {
    asked: ["Where does it fail?", "What are the limits?", "When does it get it wrong?", "What are the weaknesses?", "Does it make mistakes?", "Can I trust it?"],
    answer: r.limits,
  },
  {
    asked: ["Is my voice uploaded?", "Is my microphone recorded?", "Is my mic data sent anywhere?", "Do you save recordings of me?", "Is it private?", "Do you store my data?", "Where does my audio go?", "Is anything sent to a server?"],
    answer: "No. The microphone audio is scored in this tab, 20 ms at a time, and then dropped. There is no server, account or tracking.",
  },
  {
    asked: ["What data was it trained on?", "Which dataset did you use?", "Where does the training data come from?", "Whose voices are in the training set?", "How was it trained?", "How long did training take?"],
    answer: "The sound part learned from about 65,000 English clips published by Pipecat, half of them passed through a simulated phone line. The question part learned from 1,239 answers in Harper Valley, a public set of simulated bank calls. It was trained on four processor cores.",
  },
  {
    asked: ["Who are the people in the recordings?", "Are the calls real?", "Is that a real phone number?", "Are these real customers?"],
    answer: "They are volunteers acting out bank calls for the Gridspace-Stanford Harper Valley set. The names, numbers and addresses are made up.",
  },
  {
    asked: ["Which projects is it built on?", "What is this based on?", "Who deserves credit?", "Is it open source?", "What did you improve?", "What is CueLight?", "What did you reuse?"],
    answer: "It combines CueLight’s streaming network design, Pipecat’s Smart Turn data and Model2Vec word vectors, and adds the question, a smaller and faster engine, and a fix for CueLight’s microphone timing. The code is Apache-2.0, and NOTICE lists every source.",
  },
  {
    asked: ["How was it tested?", "What is eot-bench?", "Which benchmark did you use?", "Did you test on data it had seen?", "How do I know the numbers are honest?", "Can I reproduce the results?"],
    answer: "LiveKit’s public eot-bench was kept sealed until every weight and setting was fixed, then run once. Settings were chosen on other callers than the ones used for training. The repository has one command that repeats the checks.",
  },
  {
    asked: ["What is sound only?", "What is the difference between the two bots?", "What are the two lanes?", "Why are there two rows?"],
    answer: "Both bots hear the same audio through the same network. The first ignores the question. The second gets the nudge from the question. Any difference you see comes from that alone.",
  },
  {
    asked: ["What does the slider do?", "What does patience mean?", "How long does the bot wait?", "Why not just wait longer?"],
    answer: "Waiting longer always cuts in less, but leaves dead air. The slider sets how long both bots may wait on average, so you can compare them at the same patience.",
  },
  {
    asked: ["Who made this?", "Who built it?", "Who is the author?", "How can I contact you?", "Where is the code?", "Show me the GitHub repository"],
    answer: "It was made by thribhuvan003. The code and every measurement are on GitHub, linked as Source at the top.",
  },
  {
    asked: ["Does it work in other languages?", "Which languages are supported?", "Can it understand Hindi?", "Is it only for English?"],
    answer: "English only. It learned from English speech and English questions, and it hasn’t been tested on anything else.",
  },
  {
    asked: ["Are you a real AI?", "Are you a bot or a human?", "Are you ChatGPT?", "How does this chat work?", "Am I talking to a person?"],
    answer: "I’m a small matcher, not a language model. I compare your question with ones I have answers for, using the same word vectors as the demo, all in this tab.",
  },
]
