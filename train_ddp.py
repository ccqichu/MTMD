import os
import logging
from tqdm import tqdm, trange
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from data_set import MyDataset
from sklearn import metrics
import wandb

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


def _to_device(batch, device, processor, args):
    text_list, image_list, label_list, id_list = batch
    inputs = processor(text=text_list, images=image_list, padding='max_length',
                       truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
    labels = torch.tensor(label_list, dtype=torch.long, device=device)
    return inputs, labels, id_list


def evaluate_on_main(args, model, device, data, processor, macro=False, mode='test'):
    """Run evaluation only on the main process to simplify metric aggregation."""
    model_to_eval = model.module if hasattr(model, "module") else model
    model_to_eval.eval()

    data_loader = DataLoader(
        data,
        batch_size=args.dev_batch_size,
        collate_fn=MyDataset.collate_func,
        shuffle=False,
        num_workers=getattr(args, "num_workers", 4),
        pin_memory=True
    )

    n_correct, n_total = 0, 0
    t_targets_all, t_outputs_all = None, None
    sum_loss = 0.0
    sum_step = 0

    with torch.no_grad():
        for t_batch in data_loader:
            inputs, labels, _ = _to_device(t_batch, device, processor, args)
            loss, logits = model_to_eval(inputs, labels=labels)
            sum_loss += float(loss.item())
            sum_step += 1

            outputs = torch.argmax(logits, dim=-1)
            n_correct += (outputs == labels).sum().item()
            n_total += outputs.size(0)

            if t_targets_all is None:
                t_targets_all = labels.detach().cpu()
                t_outputs_all = outputs.detach().cpu()
            else:
                t_targets_all = torch.cat((t_targets_all, labels.detach().cpu()), dim=0)
                t_outputs_all = torch.cat((t_outputs_all, outputs.detach().cpu()), dim=0)

    if mode == 'test':
        wandb.log({'test_loss': sum_loss / max(sum_step, 1)})
    else:
        wandb.log({'dev_loss': sum_loss / max(sum_step, 1)})

    if not macro:
        acc = n_correct / max(n_total, 1)
        f1 = metrics.f1_score(t_targets_all.numpy(), t_outputs_all.numpy())
        precision = metrics.precision_score(t_targets_all.numpy(), t_outputs_all.numpy())
        recall = metrics.recall_score(t_targets_all.numpy(), t_outputs_all.numpy())
    else:
        acc = n_correct / max(n_total, 1)
        f1 = metrics.f1_score(t_targets_all.numpy(), t_outputs_all.numpy(), labels=[0, 1], average='macro')
        precision = metrics.precision_score(t_targets_all.numpy(), t_outputs_all.numpy(), labels=[0, 1], average='macro')
        recall = metrics.recall_score(t_targets_all.numpy(), t_outputs_all.numpy(), labels=[0, 1], average='macro')
    return acc, f1, precision, recall


def train_ddp(args, model, device, train_data, dev_data, test_data, processor, is_main: bool):
    if not os.path.exists(args.output_dir) and is_main:
        os.makedirs(args.output_dir, exist_ok=True)

    # Samplers
    if dist.is_initialized():
        train_sampler = DistributedSampler(train_data, shuffle=True, drop_last=False)
    else:
        train_sampler = None

    train_loader = DataLoader(
        dataset=train_data,
        batch_size=args.train_batch_size,
        collate_fn=MyDataset.collate_func,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=getattr(args, "num_workers", 4),
        pin_memory=True
    )

    total_steps = int(len(train_loader) * args.num_train_epochs)

    # Optimizer / Scheduler (copying logic from original code)
    if args.optimizer_name == 'adafactor':
        from transformers.optimization import Adafactor, AdafactorSchedule
        optimizer = Adafactor(
            model.parameters(),
            lr=None,
            weight_decay=args.weight_decay,
            relative_step=True,
            scale_parameter=True,
            warmup_init=True
        )
        scheduler = AdafactorSchedule(optimizer)
    elif args.optimizer_name == 'adam':
        from transformers.optimization import AdamW, get_linear_schedule_with_warmup
        if args.model == 'MV_CLIP':
            clip_params = list(map(id, (model.module if hasattr(model, "module") else model).model.parameters()))
            base_params = filter(lambda p: id(p) not in clip_params, (model.module if hasattr(model, "module") else model).parameters())
            optimizer = AdamW([
                    {"params": base_params},
                    {"params": (model.module if hasattr(model, "module") else model).model.parameters(), "lr": args.clip_learning_rate}
                ], lr=args.learning_rate, weight_decay=args.weight_decay)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(args.warmup_proportion * total_steps),
                num_training_steps=total_steps
            )
        else:
            optimizer = AdamW((model.module if hasattr(model, "module") else model).parameters(),
                              lr=args.learning_rate, eps=args.adam_epsilon, weight_decay=args.weight_decay)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(args.warmup_proportion * total_steps),
                num_training_steps=total_steps
            )
    else:
        raise Exception('Wrong Optimizer Name!!!')

    max_acc = 0.0
    for i_epoch in trange(0, int(args.num_train_epochs), desc="Epoch", disable=False):
        if isinstance(train_sampler, DistributedSampler):
            train_sampler.set_epoch(i_epoch)

        sum_loss = 0.0
        sum_step = 0
        iter_bar = tqdm(train_loader, desc="Iter (loss=X.XXX)", disable=False)

        (model.module if hasattr(model, "module") else model).train()

        for step, batch in enumerate(iter_bar):
            inputs, labels, _ = _to_device(batch, device, processor, args)

            loss, score = (model.module if hasattr(model, "module") else model)(inputs, labels=labels)
            sum_loss += float(loss.item())
            sum_step += 1

            iter_bar.set_description("Iter (loss=%5.3f)" % loss.item())
            loss.backward()
            optimizer.step()
            if args.optimizer_name == 'adam':
                scheduler.step()
            optimizer.zero_grad()

        # Log train loss only on main
        if is_main:
            wandb.log({'train_loss': sum_loss / max(sum_step, 1), 'epoch': i_epoch})

        # Sync all processes before evaluation
        if dist.is_initialized():
            dist.barrier()

        # Evaluate on main process only (avoids all-reduce of predictions)
        if is_main:
            dev_acc, dev_f1, dev_precision, dev_recall = evaluate_on_main(args, model, device, dev_data, processor, macro=False, mode='dev')
            wandb.log({'dev_acc': dev_acc, 'dev_f1': dev_f1, 'dev_precision': dev_precision, 'dev_recall': dev_recall})
            logging.info("i_epoch=%s dev_acc=%s dev_f1=%s dev_precision=%s dev_recall=%s",
                         i_epoch, dev_acc, dev_f1, dev_precision, dev_recall)

            if dev_acc > max_acc:
                max_acc = dev_acc
                path_to_save = os.path.join(args.output_dir, args.model)
                os.makedirs(path_to_save, exist_ok=True)
                model_to_save = (model.module if hasattr(model, "module") else model)
                torch.save(model_to_save.state_dict(), os.path.join(path_to_save, 'model.pt'))

                # Test (both macro & micro like original)
                test_acc, test_f1, test_precision, test_recall = evaluate_on_main(args, model, device, test_data, processor, macro=True, mode='test')
                _, test_f1_, test_precision_, test_recall_ = evaluate_on_main(args, model, device, test_data, processor, macro=False, mode='test')
                wandb.log({'test_acc': test_acc, 'macro_test_f1': test_f1,
                           'macro_test_precision': test_precision, 'macro_test_recall': test_recall,
                           'micro_test_f1': test_f1_, 'micro_test_precision': test_precision_, 'micro_test_recall': test_recall_})
                logging.info("i_epoch=%s test_acc=%s macro_f1=%s macro_prec=%s macro_recall=%s micro_f1=%s micro_prec=%s micro_recall=%s",
                             i_epoch, test_acc, test_f1, test_precision, test_recall, test_f1_, test_precision_, test_recall_)

        # Free some memory
        torch.cuda.empty_cache()

        # Sync at end of epoch
        if dist.is_initialized():
            dist.barrier()

    if is_main:
        logger.info('Train done')
