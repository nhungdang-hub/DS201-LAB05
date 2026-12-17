"""Train the three lab models sequentially with persistent, resumable results."""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


JOBS = {
    'viocd': (1, 'UIT-ViOCD', '{}.json', 'UIT_ViOCD'),
    'phoner': (2, 'PhoNER', '{}_syllable.json', 'PhoNER'),
    'phomt': (3, 'PhoMT', 'small-{}.json', 'PhoMTDataset'),
}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda scalar: scalar.item()), encoding='utf-8')
    os.replace(temporary, path)


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def bio_errors(tags):
    previous = 'O'
    count = 0
    for tag in tags:
        if tag.startswith('I-') and previous not in ('B-' + tag[2:], tag):
            count += 1
        previous = tag
    return count


def data_statistics(task, datasets, vocab):
    result = {}
    for split, dataset in datasets.items():
        lengths, labels = [], Counter()
        unknown, total, truncated, invalid_bio = 0, 0, 0, 0
        languages = ['english', 'vietnamese'] if task == 'phomt' else [None]
        language_stats = {}
        for language in languages:
            lengths = []
            unknown = total = truncated = 0
            for item in dataset.items:
                if task == 'phoner':
                    tokens = [vocab.normalize(word) for word in item['words']]
                    limit, lookup = 512, vocab.stoi
                    labels.update(item['tags'])
                    invalid_bio += bio_errors(item['tags'])
                else:
                    tokens = vocab.tokenize(item[language] if language else item['review'])
                    limit = 254
                    lookup = vocab.stoi[language] if language else vocab.stoi
                    if language is None:
                        labels.update([item['domain']])
                lengths.append(len(tokens))
                truncated += len(tokens) > limit
                used = tokens[:limit]
                total += len(used)
                unknown += sum(token not in lookup for token in used)
            language_stats[language or 'text'] = {
                'min_tokens': min(lengths), 'max_tokens': max(lengths),
                'mean_tokens': sum(lengths) / len(lengths),
                'truncated_samples': truncated, 'unknown_tokens': unknown,
                'tokens_after_truncation': total, 'unknown_rate': unknown / max(total, 1),
            }
        result[split] = dict(samples=len(dataset), lengths=language_stats,
                             labels=dict(labels), invalid_bio_transitions=invalid_bio)
    return result


@torch.no_grad()
def evaluate_test(task, module, model, loader, device):
    model.eval()
    vocab = model.vocab
    predictions, labels, examples = [], [], []
    cursor = 0
    for batch in loader:
        if task == 'phomt':
            generated = model.generate(batch['english'].to(device))
            predicted = vocab.decode_sentence(generated, 'vietnamese')
            actual = vocab.decode_sentence(batch['vietnamese'], 'vietnamese')
            for ref, hypo in zip(actual, predicted):
                examples.append(dict(source=loader.dataset.items[cursor]['english'],
                                     reference=ref, hypothesis=hypo))
                cursor += 1
        else:
            logits, _ = model(batch['input_ids'].to(device), batch['label'].to(device))
            if task == 'phoner':
                logits[..., vocab.pad_idx] = float('-inf')
            predicted, actual = logits.argmax(-1).cpu().tolist(), batch['label'].tolist()
            if task == 'phoner':
                actual = [vocab.decode_tags([tag for tag in row if tag != vocab.pad_idx]) for row in actual]
                predicted = [vocab.decode_tags(row[:len(gold)]) for row, gold in zip(predicted, actual)]
            for ref, hypo in zip(actual, predicted):
                item = loader.dataset.items[cursor]
                if task == 'viocd':
                    examples.append(dict(text=item['review'], label=vocab.i2l[ref],
                                         prediction=vocab.i2l[hypo], correct=ref == hypo))
                else:
                    examples.append(dict(tokens=item['words'][:len(ref)], labels=ref,
                                         predictions=hypo, invalid_bio=bio_errors(hypo)))
                cursor += 1
        predictions.extend(predicted)
        labels.extend(actual)
    scores = (module.compute_scores(labels, predictions) if task == 'phomt'
              else module.compute_scores(predictions, labels))
    return scores, examples, labels, predictions


def run_job(task, output_dir, data_dir, *, settings=None, device='cuda'):
    output_dir, data_dir = Path(output_dir), Path(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    number, _, pattern, dataset_name = JOBS[task]
    config = dict(task=task, seed=42, d_model=512, head=8, layers=3, d_ff=2048,
                  dropout=0.1, learning_rate=1.0, batch_size=32 if task == 'phomt' else 16,
                  eval_batch_size=32 if task == 'phomt' else 16,
                  max_epochs=50 if task == 'phomt' else 100,
                  patience=5 if task == 'phomt' else 10,
                  warmup=4000 if task == 'phomt' else 1000, max_tgt_len=256)
    if task == 'phomt':
        config['evaluation'] = dict(tokenization='lowercase whitespace; target truncated to 254 tokens plus BOS/EOS',
                                    bleu='corpus BLEU, smoothing method1, scale 0-1',
                                    meteor='NLTK exact token alignment; no stemming or synonyms')
    config.update(settings or {})
    config['data_sha256'] = {split: hashlib.sha256((data_dir / pattern.format(split)).read_bytes()).hexdigest()
                             for split in ('train', 'dev', 'test')}
    config_path = output_dir / 'config.json'
    if config_path.exists():
        old_config = json.loads(config_path.read_text(encoding='utf-8'))
        if {k: v for k, v in old_config.items() if k != 'max_epochs'} != {k: v for k, v in config.items() if k != 'max_epochs'}:
            raise ValueError('Resume configuration differs; use a new output directory')
    write_json(config_path, config)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    script = Path(__file__).resolve().parent / f'assignment-{number}.py'
    spec = importlib.util.spec_from_file_location(f'assignment_{number}', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.device = device
    vocab = module.Vocab(str(data_dir))
    write_json(output_dir / 'vocab.json', vars(vocab))
    dataset_class = getattr(module, dataset_name)
    datasets = {split: dataset_class(str(data_dir / pattern.format(split)), vocab)
                for split in ('train', 'dev', 'test')}
    if not all(len(dataset) for dataset in datasets.values()):
        raise ValueError('All dataset splits must be non-empty')
    write_json(output_dir / 'data-statistics.json', data_statistics(task, datasets, vocab))
    loaders = {split: DataLoader(dataset, batch_size=config['batch_size'] if split == 'train' else config['eval_batch_size'],
                               shuffle=split == 'train', num_workers=0, collate_fn=module.collate_fn)
               for split, dataset in datasets.items()}
    args = dict(d_model=config['d_model'], head=config['head'], d_ff=config['d_ff'], dropout=config['dropout'], vocab=vocab)
    args.update(dict(n_enc_layer=config['layers'], n_dec_layer=config['layers'], max_tgt_len=config['max_tgt_len'])
                if task == 'phomt' else dict(n_layer=config['layers']))
    model = module.TransformerModel(**args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], betas=(0.9, 0.98), eps=1e-9)
    def schedule(step):
        step += 1
        return config['d_model'] ** -0.5 * min(step ** -0.5, step * config['warmup'] ** -1.5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start_epoch, best_score, patience = 0, -1., 0
    last_path, best_path = output_dir / 'last_model.pth', output_dir / 'best_model.pth'
    history_path = output_dir / 'history.jsonl'
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        start_epoch, best_score, patience = saved['epoch'] + 1, saved['best_score'], saved['patience']
        torch.set_rng_state(saved['rng_state'])
        if device == 'cuda' and saved['cuda_rng_state'] is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
        history = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines()] if history_path.exists() else []
        if not history or history[-1]['epoch'] < saved['epoch']:
            with history_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(saved['record']) + '\n')
        if not best_path.exists():
            raise ValueError('Missing best checkpoint; restore it before resuming')
        del saved
    metric = 'bleu' if task == 'phomt' else 'f1'
    print(json.dumps(dict(event='start', task=task, next_epoch=start_epoch, config=config)), flush=True)
    for epoch in range(start_epoch, config['max_epochs']):
        if patience >= config['patience']:
            break
        started = time.monotonic()
        loss = module.train(epoch, model, loaders['train'], optimizer, scheduler)
        if not math.isfinite(loss):
            raise ValueError(f'Non-finite training loss in {task} epoch {epoch}')
        scores = module.evaluate_metrics(epoch, model, loaders['dev'])
        if not all(math.isfinite(value) for value in scores.values()):
            raise ValueError(f'Non-finite development scores in {task} epoch {epoch}')
        improved = scores[metric] > best_score
        best_score, patience = (scores[metric], 0) if improved else (best_score, patience + 1)
        record = dict(epoch=epoch, train_loss=loss, dev=scores, best_score=best_score,
                      patience=patience, seconds=time.monotonic() - started, learning_rate=optimizer.param_groups[0]['lr'])
        state = dict(epoch=epoch, best_score=best_score, patience=patience,
                     state_dict=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state_all() if device == 'cuda' else None,
                     record=record)
        # Save a new best first, so an interrupted write never replaces the previous last checkpoint.
        if improved:
            save_checkpoint(best_path, state)
        save_checkpoint(last_path, state)
        with history_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        write_json(output_dir / 'status.json', dict(state='training', **record))
        print(json.dumps(dict(event='epoch', task=task, **record)), flush=True)
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(best['state_dict'])
    scores, examples, labels, predictions = evaluate_test(task, module, model, loaders['test'], device)
    write_json(output_dir / 'test-metrics.json', dict(best_epoch=best['epoch'], scores=scores))
    write_json(output_dir / 'test-predictions.json', examples)
    if task == 'viocd':
        from sklearn.metrics import confusion_matrix
        write_json(output_dir / 'confusion-matrix.json', dict(labels=vocab.i2l,
                   matrix=confusion_matrix(labels, predictions, labels=list(range(vocab.n_labels))).tolist()))
    elif task == 'phoner':
        from seqeval.metrics import classification_report
        write_json(output_dir / 'entity-report.json', classification_report(labels, predictions, output_dict=True, zero_division=0))
    write_json(output_dir / 'status.json', dict(state='finished', best_epoch=best['epoch'], scores=scores))
    print(json.dumps(dict(event='finished', task=task, best_epoch=best['epoch'], scores=scores)), flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--data-root', default=Path('data'), type=Path)
    parser.add_argument('--tasks', nargs='+', choices=JOBS, default=list(JOBS))
    parser.add_argument('--student-id', default='')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for the main Colab run')
    args.run_root.mkdir(parents=True, exist_ok=True)
    source = args.run_root / 'source'
    source.mkdir(exist_ok=True)
    for folder in ('modules', 'data_utils', 'tests'):
        shutil.copytree(folder, source / folder, dirs_exist_ok=True)
    for filename in ('train_colab.py', 'assignment-1.py', 'assignment-2.py', 'assignment-3.py', 'requirements.txt'):
        shutil.copy2(filename, source / filename)
    write_json(args.run_root / 'environment.json', dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0), seed=42, tasks=args.tasks, student_id=args.student_id))
    for task in args.tasks:
        write_json(args.run_root / 'status.json', dict(state='running', task=task))
        run_job(task, args.run_root / task, args.data_root / JOBS[task][1])
        plot_history(args.run_root / task, task)
        gc.collect()
        torch.cuda.empty_cache()
    write_json(args.run_root / 'status.json', dict(state='finished', tasks=args.tasks))
    print('ALL THREE MAIN TRAINING JOBS FINISHED', flush=True)


def plot_history(folder, task):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = [json.loads(line) for line in (folder / 'history.jsonl').read_text(encoding='utf-8').splitlines()]
    epochs = [row['epoch'] + 1 for row in history]
    metric = 'bleu' if task == 'phomt' else 'f1'
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row['train_loss'] for row in history])
    axes[0].set(xlabel='Epoch', ylabel='Mean batch training loss', title=task)
    axes[1].plot(epochs, [row['dev'][metric] for row in history])
    axes[1].set(xlabel='Epoch', ylabel='Development ' + metric, ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(folder / 'learning-curves.png', dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    main()
