"""Chat front end for qbe_run: tokenizer + chat template here, decoding in the engine process.

    python chat.py <qbe_run.exe> <model_dir> [--prompt "..."] [--raw] [--think] [--max-new N] [--temp T] [-- engine args]

Without --prompt it is an interactive chat (empty line or Ctrl+C to quit). The engine keeps the conversation's state,
so each turn only feeds the new tokens.
"""
import argparse
import os
import subprocess
import sys
import time

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("model_dir")
    ap.add_argument("--prompt")
    ap.add_argument("--raw", action="store_true", help="no chat template: continue the text")
    ap.add_argument("--think", action="store_true", help="let the model reason before answering")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    a, engine_args = ap.parse_known_args()
    engine_args = [x for x in engine_args if x != "--"]
    sys.stdout.reconfigure(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model_dir, "tokenizer-compat"))
    eng = subprocess.Popen([a.engine, a.model_dir, *engine_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True, bufsize=1)
    fed = []  # token ids the engine has processed in this conversation
    messages = []

    def ids_for(msgs):
        if a.raw:
            return tok("".join(m["content"] for m in msgs))["input_ids"]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=a.think,
                                       return_dict=False)

    def turn(user):
        nonlocal fed
        messages.append({"role": "user", "content": user})
        full = list(ids_for(messages))
        if full[:len(fed)] == fed and len(full) > len(fed):
            new = full[len(fed):]
        else:
            eng.stdin.write("R\n")
            eng.stdout.readline()
            fed, new = [], full
        eng.stdin.write(f"G {a.max_new} {a.temp} {a.top_p} {a.seed} {len(new)} {' '.join(map(str, new))}\n")
        out, shown = [], ""
        t0 = time.time()
        while True:
            line = eng.stdout.readline()
            if not line:
                raise SystemExit("engine exited")
            if line.startswith("T "):
                out.append(int(line[2:]))
                text = tok.decode(out, skip_special_tokens=True)
                if not text.endswith("�"):  # wait for the rest of a multi-byte character
                    print(text[len(shown):], end="", flush=True)
                    shown = text
            elif line.startswith("E "):
                _, n_fed, feed_ms, n_new, gen_ms, hit = line.split()
                break
            else:
                raise SystemExit("engine: " + line.strip())
        fed = full + out[:-1]  # the last sampled token was not fed
        reply = tok.decode(out, skip_special_tokens=True)
        messages.append({"role": "assistant", "content": reply})
        n_new, gen_ms, feed_ms = int(n_new), float(gen_ms), float(feed_ms)
        steps = max(n_new - 1, 1)
        print(f"\n[prompt {n_fed} tok in {feed_ms / 1000:.1f} s ({int(n_fed) / max(feed_ms, 1) * 1000:.1f} tok/s) | "
              f"generated {n_new} tok at {steps / max(gen_ms, 1) * 1000:.1f} tok/s | expert cache hit {hit}% | "
              f"wall {time.time() - t0:.1f} s]", file=sys.stderr, flush=True)

    if a.prompt is not None:
        turn(a.prompt)
    else:
        try:
            while True:
                user = input("\n> ")
                if not user.strip():
                    break
                turn(user)
        except (KeyboardInterrupt, EOFError):
            pass
    eng.stdin.close()
    eng.wait()


if __name__ == "__main__":
    main()
