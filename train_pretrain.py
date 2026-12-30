import argparse
import math
import time
import torch
from pathlib import Path
from tqdm import tqdm
from config import GPTConfig
from model import MiKuGPT
from dataset import create_dataloaders

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()

def create_optimizer(model, args):
    decay_params = []
    no_decay_params = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    optim_groups = [
        {
            "params": decay_params,
            "weight_decay": args.weight_decay
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0
        }
    ]
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8
    )
    return optimizer

def get_lr(step, warm_steps, total_steps, max_lr, min_lr):
    if step <= warm_steps:
        return max_lr * step / warm_steps
    if step >= total_steps:
        return min_lr
    prog = (step - warm_steps) / (total_steps - warm_steps)
    coef = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_lr + coef * (max_lr - min_lr)

def forward_batch(model, x, y, device, use_amp):
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_amp
    ):
        _, loss = model(x, y)
    return loss

@torch.no_grad()
def evaluate(model, val_loader, device, use_amp):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in tqdm(val_loader, desc="Evaluating", leave=False):
        loss = forward_batch(model, x, y, device, use_amp)
        num_tokens = y.numel()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
    avg_loss = total_loss / total_tokens
    model.train()
    return avg_loss

def save_checkpoint(model, optimizer, config, args, global_step, best_val_loss, save_path):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": vars(config),
        "args": vars(args),
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state()
            if torch.cuda.is_available()
            else None
        )
    }
    temp_path = save_path.with_suffix(".tmp")
    torch.save(checkpoint, temp_path)
    temp_path.replace(save_path)

def load_checkpoint(model, optimizer, resume_path):
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    global_step = checkpoint["global_step"]
    best_val_loss = checkpoint["best_val_loss"]
    torch.set_rng_state(checkpoint["rng_state"])
    if torch.cuda.is_available() and checkpoint["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"])
    print(f"Resume from step: {global_step}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    return global_step, best_val_loss

if __name__ == "__main__":
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and args.dtype == "bfloat16"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    config = GPTConfig()
    model = MiKuGPT(config).to(device) 
    optimizer = create_optimizer(model, args)
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        block_size=config.block_size,
        num_workers=args.num_workers
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    global_step = 0
    best_val_loss = float("inf")

    if args.resume is not None:
        global_step, best_val_loss = load_checkpoint(model, optimizer, args.resume)
    start_epoch, start_step = divmod(global_step, steps_per_epoch)
    print(f"Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loader.generator.manual_seed(args.seed + epoch)
        train_iter = iter(train_loader)
        first_step = start_step if epoch == start_epoch else 0
        if first_step > 0:
            skip_batches = first_step * args.grad_accum_steps
            for _ in range(skip_batches):
                next(train_iter)
        pbar = tqdm(range(first_step, steps_per_epoch), initial=first_step, total=steps_per_epoch, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step in pbar:
            lr = get_lr(global_step + 1, warmup_steps, total_steps, args.lr, args.min_lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            accum_steps = min(args.grad_accum_steps, len(train_loader) - step * args.grad_accum_steps)
            train_loss = 0.0
            for _ in range(accum_steps):
                x, y = next(train_iter)
                loss = forward_batch(model, x, y, device, use_amp)
                loss = loss / accum_steps
                loss.backward()
                train_loss += loss.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            global_step += 1
            if global_step % args.log_interval == 0:
                pbar.set_postfix(
                    loss=f"{train_loss.item():.4f}",
                    lr=f"{lr:.2e}",
                    grad_norm=f"{grad_norm.item():.4f}"
                )
            epoch_end = step + 1 == steps_per_epoch
            if global_step % args.eval_interval == 0 or epoch_end:
                val_loss = evaluate(model, val_loader, device, use_amp)
                tqdm.write(
                    f"Step {global_step} | "
                    f"Validation Loss: {val_loss:.4f}"
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = save_dir / "best.pt"
                    temp_path = save_dir / "best.tmp"
                    torch.save({
                        "model": model.state_dict(),
                        "config": vars(config),
                        "global_step": global_step,
                        "val_loss": val_loss
                    }, temp_path)
                    temp_path.replace(best_path)
                    tqdm.write("Best model saved!")
            if global_step % args.save_interval == 0 or global_step % args.eval_interval == 0 or epoch_end:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    args=args,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    save_path=save_dir / "last.pt"
                )
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
