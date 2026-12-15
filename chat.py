import json
import os
import torch
from train import LyzyNet, get_device


MODEL_PATH = "lyzy_model.pth"
VOCAB_PATH = "lyzy_vocab.json"
MAX_NEW_TOKENS = 200


def load_lyzy(device: torch.device) -> tuple[LyzyNet, dict[str, int], dict[int, str]]:
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError(
            f"Missing '{MODEL_PATH}' or '{VOCAB_PATH}'. Run 'python train.py' first."
        )

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    stoi = vocab["stoi"]
    itos = {int(k): v for k, v in vocab["itos"].items()}

    ckpt = torch.load(MODEL_PATH, map_location=device)
    cfg = ckpt["config"]

    model = LyzyNet(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        block_size=cfg["block_size"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, stoi, itos


def encode_prompt(text: str, stoi: dict[str, int]) -> list[int]:
    fallback_id = stoi.get(" ", 0)
    return [stoi.get(ch, fallback_id) for ch in text]


def generate_response(
    model: LyzyNet,
    user_msg: str,
    mode: str,
    stoi: dict[str, int],
    itos: dict[int, str],
    device: torch.device,
    temperature: float,
    top_k: int,
) -> str:
    prefix = (
        f"[Research Topic] {user_msg.strip()}"
        if mode == "research"
        else user_msg.strip()
    )
    prompt = f"User: {prefix}\nAssistant: "
    input_ids = encode_prompt(prompt, stoi)
    idx = torch.tensor([input_ids], dtype=torch.long, device=device)

    newline_id = stoi.get("\n")
    stop_ids = {newline_id} if newline_id is not None else set()

    out_ids = model.generate(
        idx=idx,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=temperature,
        top_k=top_k,
        stop_token_ids=stop_ids,
    )[0].tolist()

    gen_ids = out_ids[len(input_ids) :]
    reply = "".join(itos.get(i, "") for i in gen_ids).strip()
    return reply if reply else "(no output generated)"


def main() -> None:
    device = get_device()
    model, stoi, itos = load_lyzy(device)

    mode = "code"
    temperature = 0.7
    top_k = 18

    print("=== Lyzy AI (Offline Coding & Research Assistant) ===")
    print("Commands: '/mode code' | '/mode research' | '/temp 0.6' | '/topk 20' | '/quit'\n")

    while True:
        try:
            user_input = input(f"You [{mode}]: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Lyzy AI.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit"}:
            print("Exiting Lyzy AI.")
            break

        if user_input.startswith("/mode "):
            choice = user_input.split(maxsplit=1)[1].strip().lower()
            if choice in {"code", "research"}:
                mode = choice
                print(f"Switched Lyzy AI to '{mode}' mode.\n")
            else:
                print("Usage: /mode code  OR  /mode research\n")
            continue

        if user_input.startswith("/temp "):
            try:
                val = float(user_input.split(maxsplit=1)[1])
                if val < 0.0:
                    print("Temperature must be zero or higher.\n")
                    continue
                temperature = val
                print(f"Temperature set to {temperature}\n")
            except (IndexError, ValueError):
                print("Usage: /temp 0.7\n")
            continue

        if user_input.startswith("/topk "):
            try:
                val = int(user_input.split(maxsplit=1)[1])
                if val < 1:
                    print("top_k must be at least 1.\n")
                    continue
                top_k = val
                print(f"top_k set to {top_k}\n")
            except (IndexError, ValueError):
                print("Usage: /topk 18\n")
            continue

        reply = generate_response(
            model=model,
            user_msg=user_input,
            mode=mode,
            stoi=stoi,
            itos=itos,
            device=device,
            temperature=temperature,
            top_k=top_k,
        )
        print(f"Lyzy AI: {reply}\n")


if __name__ == "__main__":
    main()
