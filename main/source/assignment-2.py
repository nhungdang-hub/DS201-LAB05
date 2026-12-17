import os
from shutil import copyfile

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from seqeval.metrics import precision_score, recall_score, f1_score

from data_utils.phoner import PhoNER, Vocab, collate_fn
from modules.sequential_labeling import TransformerModel

device = "cuda" if torch.cuda.is_available() else "cpu"
scorers = {
    "f1": f1_score,
    "precision": precision_score,
    "recall": recall_score
}


def train(epoch: int, model: nn.Module, dataloader: DataLoader, optim: torch.optim.Optimizer, scheduler: LambdaLR):
    model.train()

    running_loss = .0
    with tqdm(desc='Epoch %d - Training' % epoch, unit='it', total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            input_ids = items["input_ids"].to(device)
            labels = items["label"].to(device)

            _, loss = model(input_ids, labels)

            optim.zero_grad()
            loss.backward()
            optim.step()
            scheduler.step()
            running_loss += loss.item()

            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()

    return running_loss / len(dataloader)


def compute_scores(predictions: list, labels: list) -> dict:
    return {name: float(scorer(labels, predictions, zero_division=0)) for name, scorer in scorers.items()}


def evaluate_metrics(epoch: int, model: nn.Module, dataloader: DataLoader) -> dict:
    model.eval()
    vocab = model.vocab
    all_labels = []
    all_predictions = []
    with tqdm(desc='Epoch %d - Evaluating' % epoch, unit='it', total=len(dataloader)) as pbar:
        for items in dataloader:
            input_ids = items["input_ids"].to(device)
            labels = items["label"].to(device)
            with torch.no_grad():
                logits, _ = model(input_ids, labels)

            logits[..., vocab.pad_idx] = float("-inf")
            predictions = logits.argmax(dim=-1)

            for pred_row, label_row in zip(predictions.cpu().tolist(), labels.cpu().tolist()):
                keep = [i for i, l in enumerate(label_row) if l != vocab.pad_idx]
                all_labels.append(vocab.decode_tags([label_row[i] for i in keep]))
                all_predictions.append(vocab.decode_tags([pred_row[i] for i in keep]))

            pbar.update()

    return compute_scores(all_predictions, all_labels)


def save_checkpoint(dict_to_save: dict, checkpoint_path: str):
    os.makedirs(checkpoint_path, exist_ok=True)
    torch.save(dict_to_save, os.path.join(checkpoint_path, "last_model.pth"))


def main(
        d_model: int,
        layer_dim: int,
        head: int,
        d_ff: int,
        dropout: float,
        path: str,
        train_path: str,
        dev_path: str,
        test_path: str,
        learning_rate: float,
        checkpoint_path: str = "checkpoints",
        batch_size: int = 16,
        allowed_patience: int = 10,
        max_epochs: int = 100):

    vocab = Vocab(path)

    train_dataset = PhoNER(train_path, vocab)
    dev_dataset = PhoNER(dev_path, vocab)
    test_dataset = PhoNER(test_path, vocab)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
    dev_dataloader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    def lambda_lr(step):
        warm_up = 1000
        step += 1
        return (d_model ** -.5) * min(step ** -.5, step * warm_up ** -1.5)

    epoch = 0
    score_name = "f1"
    best_score = -1  
    patience = 0

    model = TransformerModel(d_model, head, layer_dim, d_ff, dropout, vocab).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)
    scheduler = LambdaLR(optim, lambda_lr)

    while epoch < max_epochs:
        train(epoch, model, train_dataloader, optim, scheduler)
        scores = evaluate_metrics(epoch, model, dev_dataloader)
        print(f"Dev scores: {scores}")
        score = scores[score_name]

        is_the_best_model = False
        if score > best_score:
            best_score = score
            patience = 0
            is_the_best_model = True
        else:
            patience += 1

        save_checkpoint({
            "epoch": epoch,
            "best_score": best_score,
            "patience": patience,
            "state_dict": model.state_dict(),
            "optimizer": optim.state_dict(),
            "scheduler": scheduler.state_dict()
        }, checkpoint_path)

        if is_the_best_model:
            copyfile(
                os.path.join(checkpoint_path, "last_model.pth"),
                os.path.join(checkpoint_path, "best_model.pth")
            )

        if patience == allowed_patience:
            break

        epoch += 1

    best = torch.load(os.path.join(checkpoint_path, "best_model.pth"), map_location=device)
    model.load_state_dict(best["state_dict"])
    scores = evaluate_metrics(best["epoch"], model, test_dataloader)
    print(f"Test scores: {scores}")


if __name__ == "__main__":
    main(
        d_model=512,
        head=8,
        layer_dim=3,
        d_ff=2048,
        dropout=0.1,
        learning_rate=1.0,
        path="data/PhoNER",
        train_path="data/PhoNER/train_syllable.json",
        dev_path="data/PhoNER/dev_syllable.json",
        test_path="data/PhoNER/test_syllable.json",
        checkpoint_path="checkpoints/phoner"
    )
