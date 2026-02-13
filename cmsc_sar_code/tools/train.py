from __future__ import annotations
import argparse
from pathlib import Path
import csv
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cmsc_sar.data.dataset import SkeletonDataset, SyntheticSkeletonDataset, default_collate
from cmsc_sar.data.transforms import TransformConfig
from cmsc_sar.models import CMSCSAR
from cmsc_sar.utils.seed import set_seed
from cmsc_sar.utils.metrics import top1_acc, AverageMeter

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', type=str, default='')
    ap.add_argument('--val', type=str, default='')
    ap.add_argument('--num-classes', type=int, required=True)
    ap.add_argument('--seq-len', type=int, default=64)
    ap.add_argument('--joints', type=int, default=25)
    ap.add_argument('--in-c', type=int, default=3)
    ap.add_argument('--feat-dim', type=int, default=256)
    ap.add_argument('--uni-dim', type=int, default=128)
    ap.add_argument('--csme-layers', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--lambda-topo', type=float, default=1e-3)
    ap.add_argument('--lambda-align', type=float, default=1e-3)
    ap.add_argument('--lambda-route', type=float, default=1e-4)
    ap.add_argument('--lambda-scc', type=float, default=1e-3)
    ap.add_argument('--delta-sep', type=float, default=1.0)
    ap.add_argument('--save', type=str, default='runs/cmsc_sar.pt')
    ap.add_argument('--resume', type=str, default='')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--log-csv', type=str, default='runs/log.csv')
    # transform knobs
    ap.add_argument('--to-bone', action='store_true')
    ap.add_argument('--to-velocity', action='store_true')
    ap.add_argument('--jitter-std', type=float, default=0.0)
    ap.add_argument('--no-aug', action='store_true')
    return ap.parse_args()

@torch.no_grad()
def evaluate(model: CMSCSAR, loader: DataLoader, device: str):
    model.eval()
    acc_m = AverageMeter()
    loss_m = AverageMeter()
    for batch in loader:
        x, y = batch.x.to(device), batch.y.to(device)
        out = model(x, y)
        loss = model.compute_loss(out, y)
        acc = top1_acc(out['fused_logits'], y)
        loss_m.update(loss.item(), n=x.size(0))
        acc_m.update(acc, n=x.size(0))
    return loss_m.avg, acc_m.avg

def main():
    args = parse_args()
    set_seed(args.seed)

    cfg_train = TransformConfig(
        seq_len=args.seq_len,
        random_crop=not args.no_aug,
        random_shift=not args.no_aug,
        random_rot=not args.no_aug,
        random_scale=not args.no_aug,
        jitter_std=args.jitter_std,
        normalize=True,
        to_bone=args.to_bone,
        to_velocity=args.to_velocity,
    )
    cfg_val = TransformConfig(seq_len=args.seq_len, random_crop=False, random_shift=False, random_rot=False, random_scale=False, normalize=True, to_bone=args.to_bone, to_velocity=args.to_velocity)

    if args.train and Path(args.train).exists():
        train_ds = SkeletonDataset(args.train, cfg=cfg_train, seed=args.seed)
    else:
        train_ds = SyntheticSkeletonDataset(n=4096, num_classes=args.num_classes, T=args.seq_len, V=args.joints, C=args.in_c, seed=args.seed)

    if args.val and Path(args.val).exists():
        val_ds = SkeletonDataset(args.val, cfg=cfg_val, seed=args.seed+1)
    else:
        val_ds = SyntheticSkeletonDataset(n=1024, num_classes=args.num_classes, T=args.seq_len, V=args.joints, C=args.in_c, seed=args.seed+1)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=default_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=default_collate)

    model = CMSCSAR(
        num_classes=args.num_classes,
        V=args.joints,
        in_c=args.in_c,
        feat_dim=args.feat_dim,
        uni_dim=args.uni_dim,
        csme_layers=args.csme_layers,
        lambda_topo=args.lambda_topo,
        lambda_align=args.lambda_align,
        lambda_route=args.lambda_route,
        lambda_scc=args.lambda_scc,
        delta_sep=args.delta_sep,
    ).to(args.device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    start_epoch = 1
    best = 0.0
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(ckpt['model'], strict=True)
        if 'opt' in ckpt:
            opt.load_state_dict(ckpt['opt'])
        if 'scaler' in ckpt and args.amp:
            scaler.load_state_dict(ckpt['scaler'])
        start_epoch = int(ckpt.get('epoch', 0)) + 1
        best = float(ckpt.get('best', 0.0))
        print(f"Resumed from {args.resume}: start_epoch={start_epoch} best={best:.4f}")

    # CSV header
    if not log_path.exists():
        with open(log_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['epoch','train_loss','train_acc','val_loss','val_acc','best'])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        loss_m = AverageMeter()
        acc_m = AverageMeter()

        for batch in pbar:
            x, y = batch.x.to(args.device), batch.y.to(args.device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                out = model(x, y)
                loss = model.compute_loss(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            acc = top1_acc(out['fused_logits'].detach(), y)
            loss_m.update(loss.item(), x.size(0))
            acc_m.update(acc, x.size(0))
            pbar.set_postfix(loss=f"{loss_m.avg:.4f}", acc=f"{acc_m.avg:.4f}")

        vloss, vacc = evaluate(model, val_loader, args.device)
        print(f"[Epoch {epoch}] train_loss={loss_m.avg:.4f} train_acc={acc_m.avg:.4f} | val_loss={vloss:.4f} val_acc={vacc:.4f}")

        if vacc > best:
            best = vacc
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch, 'best': best, 'args': vars(args)}, save_path)
            print(f"  -> saved best to {save_path} (best_acc={best:.4f})")

        with open(log_path, 'a', newline='') as f:
            w = csv.writer(f)
            w.writerow([epoch, f"{loss_m.avg:.6f}", f"{acc_m.avg:.6f}", f"{vloss:.6f}", f"{vacc:.6f}", f"{best:.6f}"])

if __name__ == '__main__':
    main()
