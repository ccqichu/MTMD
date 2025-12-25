import os
import argparse
import random
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import CLIPProcessor
import wandb

from model import MV_CLIP
from data_set import MyDataset
from train_ddp import train_ddp


def set_args():
    parser = argparse.ArgumentParser()
    # Keep original args for compatibility; device will be ignored in DDP.
    parser.add_argument('--device', default='0', type=str, help='[IGNORED in DDP] device number')
    parser.add_argument('--model', default='MV_CLIP', type=str, choices=['MV_CLIP'])
    parser.add_argument('--text_name', default='text_json_final', type=str)
    parser.add_argument('--simple_linear', default=False, type=bool)
    parser.add_argument('--num_train_epochs', default=10, type=int)
    parser.add_argument('--train_batch_size', default=32, type=int)
    parser.add_argument('--dev_batch_size', default=32, type=int)
    parser.add_argument('--label_number', default=2, type=int)
    parser.add_argument('--text_size', default=512, type=int)
    parser.add_argument('--image_size', default=768, type=int)
    parser.add_argument("--adam_epsilon", default=1e-8, type=float)
    parser.add_argument("--optimizer_name", type=str, default='adam')
    parser.add_argument('--learning_rate', default=5e-4, type=float)
    parser.add_argument('--clip_learning_rate', default=1e-6, type=float)
    parser.add_argument('--max_len', default=77, type=int)
    parser.add_argument('--layers', default=3, type=int)
    parser.add_argument('--max_grad_norm', default=5.0, type=float)
    parser.add_argument('--weight_decay', default=0.05, type=float)
    parser.add_argument('--warmup_proportion', default=0.2, type=float)
    parser.add_argument('--dropout_rate', default=0.1, type=float)
    parser.add_argument('--output_dir', default='../output_dir/', type=str)
    parser.add_argument('--limit', default=None, type=int)
    parser.add_argument('--seed', type=int, default=42)
    # dataloader workers
    parser.add_argument('--num_workers', type=int, default=4)
    return parser.parse_args()


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def setup_distributed():
    # torchrun sets these env vars
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return device, local_rank, rank, world_size


def main():
    args = set_args()
    seed_everything(args.seed)

    device, local_rank, rank, world_size = setup_distributed()

    # Only the main process writes logs to W&B to avoid duplication
    if is_main_process():
        wandb.init(
            project="MMSD2.0",
            notes="ddp",
            tags=["ddp", "mm"],
            config=vars(args),
        )
        wandb.watch_called = False
    else:
        # disable wandb on non-main processes
        os.environ["WANDB_DISABLED"] = "true"

    # Datasets
    train_data = MyDataset(mode='train', text_name=args.text_name, limit=args.limit)
    dev_data = MyDataset(mode='valid', text_name=args.text_name, limit=None)
    test_data = MyDataset(mode='test', text_name=args.text_name, limit=None)

    if args.model != 'MV_CLIP':
        raise RuntimeError('Error model name!')

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = MV_CLIP(args).to(device)

    # Wrap with DDP
    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # Watch only on main process
    if is_main_process():
        wandb.watch(model if not isinstance(model, DDP) else model.module, log="all")

    # Train
    train_ddp(args, model, device, train_data, dev_data, test_data, processor, is_main=is_main_process())

    # Clean up
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
