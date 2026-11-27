import { createRequire } from "node:module";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

const resolve = createRequire(import.meta.url).resolve;
const { getLlama } = await import(pathToFileURL(resolve("node-llama-cpp")).href);
const llama = await getLlama({ gpu: false, logLevel: "error" });
const model = await llama.loadModel({ modelPath: process.argv[2], gpuLayers: 0, useMmap: true });
const context = await model.createContext({ contextSize: 1024, threads: 6 });
const sequence = context.getSequence();

console.log(JSON.stringify({ ready: true }));
const lines = createInterface({ input: process.stdin });
try {
    for await (const line of lines) {
        const { prompt, letters, generate } = JSON.parse(line);
        const tokens = model.tokenize(prompt, true);
        if (tokens.length + 16 >= 1024) {
            console.log(JSON.stringify({ error: "Prompt exceeds the configured context" }));
            continue;
        }
        const groups = Array.from(letters, letter => [...new Set([letter, " " + letter]
            .map(text => model.tokenize(text, false))
            .filter(ids => ids.length === 1)
            .map(ids => ids[0]))]);
        await sequence.clearHistory();
        const last = tokens.at(-1);
        const options = { temperature: 0 };
        const input = [...tokens.slice(0, -1), [last, { generateNext: {
            token: generate, options, logits: { filter: { tokens: groups.flat() } },
        } }]];
        const first = (await sequence.controlledEvaluate(input)).at(-1).next;
        const maximum = Math.max(...first.logits.values());
        const weights = groups.map(ids => ids.reduce(
            (sum, id) => sum + Math.exp((first.logits.get(id) ?? -Infinity) - maximum), 0));
        const total = weights.reduce((sum, w) => sum + w, 0);
        if (!Number.isFinite(total) || total <= 0) {
            console.log(JSON.stringify({ error: "Invalid option logits" }));
            continue;
        }
        const generated = [];
        let token = first.token;
        while (generate && token != null && !model.isEogToken(token) && generated.length < 16) {
            generated.push(token);
            const next = await sequence.controlledEvaluate([[token, { generateNext: { token: true, options } }]]);
            token = next[0].next.token;
        }
        console.log(JSON.stringify({ probabilities: weights.map(weight => weight / total),
            nTokens: tokens.length, text: model.detokenize(generated) }));
    }
} finally {
    await context.dispose();
    await model.dispose();
}
