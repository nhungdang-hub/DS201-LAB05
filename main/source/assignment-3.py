"""Bài 3: Transformer 3 lớp Encoder + 3 lớp Decoder - dịch máy Anh -> Việt trên PhoMT."""
import os
from shutil import copyfile

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from rouge_score.rouge_scorer import RougeScorer
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
"""
pip install rouge-score nltk
"""

from data_utils.phomt import PhoMTDataset, Vocab, collate_fn
from modules.machine_translation import TransformerModel

device = "cuda" if torch.cuda.is_available() else "cpu"


class WhitespaceTokenizer:
    def tokenize(self, text: str) -> list:
        return text.split()


rouge = RougeScorer(["rougeL"], tokenizer=WhitespaceTokenizer())


class ExactMatchResources:
    # Vietnamese evaluation uses exact tokens, without English stems or WordNet synonyms.
    def stem(self, token):
        return token

    def synsets(self, token):
        return []


exact_match = ExactMatchResources()


def train(epoch: int, model: nn.Module, dataloader: DataLoader, optim: torch.optim.Optimizer, scheduler: LambdaLR):
    model.train()

    running_loss = .0
    with tqdm(desc='Epoch %d - Training' % epoch, unit='it', total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)

            _, loss = model(input_ids, output_ids)

            optim.zero_grad()
            loss.backward()
            optim.step()
            scheduler.step()
            running_loss += loss.item()

            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()

    return running_loss / len(dataloader)


def compute_scores(refs: list, hypos: list) -> dict:
    if not refs or len(refs) != len(hypos) or any(not ref.strip() for ref in refs):
        raise ValueError("Evaluation requires non-empty references and equally many hypotheses")
    rouge_l = [rouge.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hypos)]
    meteor = [meteor_score([r.split()], h.split(), stemmer=exact_match, wordnet=exact_match)
              if h.strip() else 0.0 for r, h in zip(refs, hypos)]
    # BLEU tính trên toàn bộ corpus (chuẩn), không lấy trung bình từng câu
    bleu = corpus_bleu(
        [[r.split()] for r in refs], [h.split() for h in hypos],
        smoothing_function=SmoothingFunction().method1
    )
    return {
        "rouge-L": sum(rouge_l) / len(rouge_l),
        "meteor": sum(meteor) / len(meteor),
        "bleu": float(bleu),
    }


def evaluate_metrics(epoch: int, model: nn.Module, dataloader: DataLoader, n_examples: int = 3) -> dict:
    model.eval()
    all_refs, all_hypos = [], []
    with tqdm(desc='Epoch %d - Evaluating' % epoch, unit='it', total=len(dataloader)) as pbar:
        for items in dataloader:
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"]
            predicted_ids = model.generate(input_ids)

            all_refs.extend(model.vocab.decode_sentence(output_ids, "vietnamese"))
            all_hypos.extend(model.vocab.decode_sentence(predicted_ids, "vietnamese"))

            pbar.update()

    for ref, hypo in list(zip(all_refs, all_hypos))[:n_examples]:
        print(f"  REF : {ref}\n  HYPO: {hypo}")

    return compute_scores(all_refs, all_hypos)


def save_checkpoint(dict_to_save: dict, checkpoint_path: str):
    os.makedirs(checkpoint_path, exist_ok=True)
    torch.save(dict_to_save, os.path.join(checkpoint_path, "last_model.pth"))


def main(
        d_model: int,
        head: int,
        n_layer: int,
        d_ff: int,
        dropout: float,
        data_path: str,
        train_path: str,
        dev_path: str,
        test_path: str,
        learning_rate: float = 1.0,
        checkpoint_path: str = "checkpoints",
        batch_size: int = 32,
        eval_batch_size: int = 64,
        allowed_patience: int = 5,
        max_epochs: int = 50):

    vocab = Vocab(data_path, src_language="english", tgt_language="vietnamese")

    train_dataset = PhoMTDataset(train_path, vocab)
    dev_dataset = PhoMTDataset(dev_path, vocab)
    test_dataset = PhoMTDataset(test_path, vocab)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
    dev_dataloader = DataLoader(dev_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    def lambda_lr(step):
        warm_up = 4000
        step += 1
        return (d_model ** -.5) * min(step ** -.5, step * warm_up ** -1.5)

    score_name = "bleu"
    epoch = 0
    best_score = -1  
    patience = 0

    model = TransformerModel(
        d_model=d_model,
        head=head,
        n_enc_layer=n_layer,
        n_dec_layer=n_layer,
        d_ff=d_ff,
        dropout=dropout,
        vocab=vocab
    ).to(device)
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
        n_layer=3,
        d_ff=2048,
        dropout=0.1,
        learning_rate=1.0,
        data_path="data/PhoMT",
        train_path="data/PhoMT/small-train.json",
        dev_path="data/PhoMT/small-dev.json",
        test_path="data/PhoMT/small-test.json",
        checkpoint_path="checkpoints/phomt"
    )
