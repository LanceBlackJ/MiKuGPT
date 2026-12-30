import argparse
import math
import torch
from pathlib import Path
from tqdm import tqdm
from dataset import SFTDataset, create_dataloaders
from train_pretrain import create_optimizer, get_lr, forward_batch, save_checkpoint, load_checkpoint
from train_sft import load_pretrained_model, evaluate
from lora import inject_lora, save_lora

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./lora_data")
    parser.add_argument("--save_dir", type=str, default="./lora_checkpoints")
    parser.add_argument("--pretrained_path", type=str, default="./sft_checkpoints/best.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and args.dtype == "bfloat16"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model, config = load_pretrained_model(args.pretrained_path, device)
    model = inject_lora(model, r=args.r, alpha=args.alpha, dropout=args.lora_dropout)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable ratio: {trainable_params / total_params * 100:.4f}%")
    optimizer = create_optimizer(model, args)
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        block_size=config.block_size,
        num_workers=args.num_workers,
        dataset_cls=SFTDataset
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
        pbar = tqdm(
            range(first_step, steps_per_epoch),
            initial=first_step,
            total=steps_per_epoch,
            desc=f"Epoch {epoch + 1}/{args.epochs}"
        )
        for step in pbar:
            lr = get_lr(global_step + 1, warmup_steps, total_steps, args.lr, args.min_lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            accum_steps = min(args.grad_accum_steps, len(train_loader) - step * args.grad_accum_steps)
            batches = [next(train_iter) for _ in range(accum_steps)]
            token_counts = [(y != -100).sum().item() for _, y in batches]
            total_tokens = sum(token_counts)
            train_loss = 0.0
            for (x, y), num_tokens in zip(batches, token_counts):
                loss = forward_batch(model, x, y, device, use_amp)
                loss = loss * (num_tokens / total_tokens)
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
                    save_lora(model, temp_path)
                    temp_path.replace(best_path)
                    tqdm.write("Best LoRA weights saved!")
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
    print("LoRA training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    