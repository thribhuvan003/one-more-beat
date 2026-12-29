// Runs web/src/engine/policy.js on DIR/cases.json and prints the reply times.
import { readFileSync } from "node:fs";
import { createLane, STEP } from "../web/src/engine/policy.js";

console.log(JSON.stringify(JSON.parse(readFileSync(process.argv[2])).map(({ lane, logits }) => {
  const fires = createLane(lane);
  return logits.flatMap((l, i) => (fires(l) ? [(i + 1) * STEP] : []));
})));
