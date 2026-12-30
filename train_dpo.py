import argparse
import math
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm

from dataset import DPODataset, create_dataloaders
from train_sft import load_pretrained_model
from train_pretrain import (
    create_optimizer,
    get_lr,
    save_checkpoint,
    load_checkpoint
)


def parse():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default="./dpo_data")
    parser.add_argument("--save_dir", type=str, default="./dpo_checkpoints")
    parser.add_argument("--pretrained_path", type=str, default="./sft_checkpoints/best.pt")

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--min_lr", type=float, default=5e-7)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)

    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--beta", type=float, default=0.1)

    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=500)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--resume", type=str, default=None)

    return parser.parse_args()


# 计算整段回答的对数概率
def get_log_prob(logits, labels):
    mask = labels != -100

    safe_labels = labels.masked_fill(~mask, 0)

    log_probs = F.log_softmax(logits.float(), dim=-1)

    token_log_probs = log_probs.gather(
        dim=-1,
        index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)

    token_log_probs = token_log_probs.masked_fill(~mask, 0.0)

    return token_log_probs.sum(dim=-1)


# 计算 DPO 损失及偏好准确率
def dpo_loss(
    policy_chosen_logps,
    policy_rejected_logps,
    ref_chosen_logps,
    ref_rejected_logps,
    beta=0.1
):
    policy = policy_chosen_logps - policy_rejected_logps

    ref = ref_chosen_logps - ref_rejected_logps

    logits = beta * (policy - ref)

    loss = -F.logsigmoid(logits)

    accuracy = (logits > 0).float().mean()

    return loss.mean(), accuracy


# 前向传播
def forward_batch(model, ref_model, batch, device, use_amp, beta):
    chosen_x, chosen_y, rejected_x, rejected_y = batch

    input_ids = torch.cat(
        [chosen_x, rejected_x],
        dim=0
    ).to(device)

    labels = torch.cat(
        [chosen_y, rejected_y],
        dim=0
    ).to(device)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_amp
    ):
        # Reference Model
        with torch.no_grad():
            ref_logits, _ = ref_model(input_ids)

            ref_logps = get_log_prob(
                ref_logits,
                labels
            )

            del ref_logits

        # Policy Model
        policy_logits, _ = model(input_ids)

        policy_logps = get_log_prob(
            policy_logits,
            labels
        )

    # 分离 Chosen 和 Rejected
    policy_chosen_logps, policy_rejected_logps = (
        policy_logps.chunk(2, dim=0)
    )

    ref_chosen_logps, ref_rejected_logps = (
        ref_logps.chunk(2, dim=0)
    )

    loss, accuracy = dpo_loss(
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        beta
    )

    return loss, accuracy


# 验证模型
@torch.no_grad()
def evaluate(model, ref_model, val_loader, device, use_amp, beta):
    was_training = model.training

    model.eval()
    ref_model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    total_samples = 0

    for batch in tqdm(val_loader, desc="Evaluating", leave=False):
        loss, accuracy = forward_batch(
            model,
            ref_model,
            batch,
            device,
            use_amp,
            beta
        )

        batch_size = batch[0].size(0)

        total_loss += loss.item() * batch_size
        total_accuracy += accuracy.item() * batch_size
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_accuracy = total_accuracy / total_samples

    model.train(was_training)

    return avg_loss, avg_accuracy


if __name__ == "__main__":
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and args.dtype == "bfloat16"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model, config = load_pretrained_model(args.pretrained_path, device)
    ref_model, _ = load_pretrained_model(args.pretrained_path, device)
    for param in ref_model.parameters():
        param.requires_grad = False
    model.eval()
    ref_model.eval()
    optimizer = create_optimizer(model, args)
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        block_size=config.block_size,
        num_workers=args.num_workers,
        dataset_cls=DPODataset
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    global_step = 0
    best_val_loss = float("inf")
    if args.resume is not None:
        global_step, best_val_loss = load_checkpoint(model,optimizer, args.resume)
    start_epoch, start_step = divmod(global_step, steps_per_epoch)
    print(f"Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Beta: {args.beta}")
    for epoch in range(start_epoch, args.epochs):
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
            train_loss = 0.0
            train_accuracy = 0.0
            for _ in range(accum_steps):
                batch = next(train_iter)
                loss, accuracy = forward_batch(model, ref_model, batch, device, use_amp, args.beta)
                loss = loss / accum_steps
                loss.backward()
                train_loss += loss.detach()
                train_accuracy += accuracy.detach() / accum_steps
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            global_step += 1
            if global_step % args.log_interval == 0:
                pbar.set_postfix(
                    loss=f"{train_loss.item():.4f}",
                    acc=f"{train_accuracy.item():.4f}",
                    lr=f"{lr:.2e}",
                    grad_norm=f"{grad_norm.item():.4f}"
                )
            epoch_end = step + 1 == steps_per_epoch
            if global_step % args.eval_interval == 0 or epoch_end:
                val_loss, val_accuracy = evaluate(model, ref_model, val_loader, device, use_amp, args.beta)
                tqdm.write(
                    f"Step {global_step} | "
                    f"Validation Loss: {val_loss:.4f} | "
                    f"Validation Accuracy: {val_accuracy:.4f}"
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = save_dir / "best.pt"
                    temp_path = save_dir / "best.tmp"
                    torch.save({
                        "model": model.state_dict(),
                        "config": vars(config),
                        "global_step": global_step,
                        "val_loss": val_loss,
                        "val_accuracy": val_accuracy
                    }, temp_path)
                    temp_path.replace(best_path)
                    tqdm.write("Best DPO model saved!")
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
    print("DPO training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")