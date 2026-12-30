import argparse
import torch
from tokenizers import Tokenizer
from train_sft import load_pretrained_model
from lora import load_lora, merge_lora

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="./sft_checkpoints/best.pt")
    parser.add_argument("--tokenizer_path", type=str, default="./tokenizer.json")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--merge_lora", action="store_true")
    return parser.parse_args()

def build_prompt(history, user_input, tokenizer, bos_id, eos_id, block_size):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    user_pre = encode("user:\n")
    ass_pre = encode("assistant:\n")
    current = user_pre + encode(user_input) + [eos_id] + ass_pre
    if len(current) + 1 > block_size:
        return None
    history_ids = []
    for question, answer in reversed(history):
        turn = user_pre + encode(question) + [eos_id] + ass_pre + encode(answer) + [eos_id]
        if len(history_ids) + len(turn) + len(current) + 1 > block_size:
            break
        history_ids = turn + history_ids
    input_ids = [bos_id] + history_ids + current
    return input_ids

if __name__ == "__main__":
    args = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_pretrained_model(args.model_path, device)
    if args.lora_path is not None:
        model = load_lora(model, args.lora_path)
        print("LoRA weights loaded.")
        if args.merge_lora:
            model = merge_lora(model)
            print("LoRA weights merged.")
    model.eval()
    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    history = []
    print("MiKuGPT is ready!")
    print("Enter /clear to clear history.")
    print("Enter /exit to exit.")
    while True:
        user_input = input("\nUser: ").strip()
        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/clear":
            history.clear()
            print("History cleared.")
            continue
        prompt_ids = build_prompt(history, user_input, tokenizer, bos_id, eos_id, config.block_size)
        if prompt_ids is None:
            print("Input is too long!")
            continue
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            top_p=args.top_p,
            eos_token_id=eos_id
        )
        generate_ids = output_ids[0, input_ids.size(1): ]
        answer = tokenizer.decode(generate_ids.tolist(), skip_special_tokens=True)
        print(f"MiKuGPT: {answer}")
        history.append((user_input, answer))
