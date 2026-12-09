#!/usr/bin/env python3
"""Train an isolated CRNN pilot from random weights; never replace production OCR."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiparklog.training.course_ocr import ALPHABET, load_snapshot


# Убирает blank и последовательные повторения, сохраняя повтор после blank.
def decode_ctc(tokens):
    result, previous = [], None
    for token in tokens:
        if token and token != previous:
            result.append(ALPHABET[token-1])
        previous = token
    return ''.join(result)


# Вычисляет расстояние Левенштейна для CER.
def edit_distance(expected, actual):
    previous = list(range(len(actual)+1))
    for i, char in enumerate(expected, 1):
        current = [i]
        for j, other in enumerate(actual, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(char!=other)))
        previous = current
    return previous[-1]


# Создаёт CNN, двунаправленный LSTM и классификатор символов с CTC blank.
def build_model():
    import torch
    from torch import nn

    # Часть исторического CRNN-пилота: CourseCRNN.
    class CourseCRNN(nn.Module):
        # Часть исторического CRNN-пилота: __init__.
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)))
            self.sequence = nn.LSTM(128, 64, bidirectional=True, batch_first=True)
            self.classifier = nn.Linear(128, len(ALPHABET)+1)

        # Часть исторического CRNN-пилота: forward.
        def forward(self, inputs):
            features = self.cnn(inputs).mean(dim=2).transpose(1, 2)
            features, _ = self.sequence(features)
            return self.classifier(features).log_softmax(-1).transpose(0, 1)

    return CourseCRNN()


# Запускает отдельный эксперимент; сохранение не меняет рабочую OCR-модель.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--evaluate-test', action='store_true', help='Evaluate test once after selection by validation')
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1:
        parser.error('Epochs, batch size and threads must be positive')
    if args.output.exists():
        parser.error('Output exists; use a new run directory')
    import torch
    from PIL import Image
    from torch import nn
    from torch.utils.data import DataLoader

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    manifest = load_snapshot(args.dataset)
    rows = [r for r in manifest['samples'] if r['split']=='train']
    if not rows:
        parser.error('Training split is empty')
    # Преобразует JPEG в серый tensor 1×32×128 и номер в индексы символов.
    def encode(source_rows):
        encoded = []
        for row in source_rows:
            with Image.open(args.dataset/row['image_path']) as image:
                image = image.convert('L').resize((128, 32), Image.Resampling.BILINEAR)
                tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                tensor = tensor.reshape(1,32,128).to(torch.float32)/127.5-1
            target = torch.tensor([ALPHABET.index(c)+1 for c in row['plate_text']], dtype=torch.long)
            encoded.append((tensor, target))
        return encoded

    encoded = encode(rows)
    validation = encode([r for r in manifest['samples'] if r['split']=='validation'])
    if args.evaluate_test and (not validation or not any(r['split']=='test' for r in manifest['samples'])):
        parser.error('Test evaluation requires nonempty validation and test splits')

    # Собирает batch изображений и объединённые CTC target с длинами.
    def collate(batch):
        return (torch.stack([x[0] for x in batch]), torch.cat([x[1] for x in batch]),
                torch.tensor([len(x[1]) for x in batch], dtype=torch.long))

    loader = DataLoader(encoded, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    model = build_model()
    initial = {k: v.detach().clone() for k,v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)

    # Считает exact match, CER и loss по переданному набору без обновления весов.
    def evaluate(examples):
        model.eval()
        exact = edits = characters = samples = 0
        total_loss = 0.
        with torch.inference_mode():
            for images, targets, lengths in DataLoader(examples, batch_size=args.batch_size, collate_fn=collate):
                outputs = model(images)
                input_lengths = torch.full((len(images),), outputs.shape[0], dtype=torch.long)
                loss = criterion(outputs, targets, input_lengths, lengths)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite evaluation loss')
                total_loss += loss.item()*len(images)
                offset = 0
                for tokens, length in zip(outputs.argmax(2).transpose(0,1).tolist(), lengths.tolist()):
                    expected = ''.join(ALPHABET[i-1] for i in targets[offset:offset+length].tolist())
                    offset += length
                    actual = decode_ctc(tokens)
                    exact += actual==expected
                    edits += edit_distance(expected, actual)
                    characters += len(expected)
                    samples += 1
        return {'images':samples,'exact':exact,'exact_match':exact/samples,
                'cer':edits/characters,'ctc_loss':total_loss/samples}

    args.output.mkdir(parents=True)
    started = time.perf_counter()
    history = []
    best_score = best_state = selected_epoch = None
    for epoch in range(args.epochs):
        model.train()
        total = count = 0
        for images, targets, lengths in loader:
            optimizer.zero_grad()
            logits = model(images)
            input_lengths = torch.full((len(images),), logits.shape[0], dtype=torch.long)
            loss = criterion(logits, targets, input_lengths, lengths)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss; no deployable result')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += loss.item()*len(images)
            count += len(images)
        record = {'epoch': epoch+1, 'train_ctc_loss': total/count}
        if validation:
            record['validation'] = evaluate(validation)
            score = (record['validation']['exact_match'], -record['validation']['cer'],
                     -record['validation']['ctc_loss'])
            if best_score is None or score > best_score:
                best_score, selected_epoch = score, epoch+1
                best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        history.append(record)
        print(json.dumps(history[-1]), flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    # Test pixels and labels are evaluated only after the validation choice is frozen.
    test_metrics = evaluate(encode([r for r in manifest['samples'] if r['split']=='test'])) if args.evaluate_test else None
    changed = any(not torch.equal(initial[k], v) for k,v in model.state_dict().items())
    if not changed:
        raise ValueError('No weights changed')
    checkpoint = args.output/'pilot.pt'
    torch.save({'architecture':'course-crnn-v1','alphabet':ALPHABET,
                'state_dict':model.state_dict(),'dataset_sha256':manifest['dataset_sha256']}, checkpoint)
    metrics = {'status':'TRAINING_PIPELINE_PASSED', 'quality_validated':False,
               'initialization':'random', 'production_deployed':False,
               'dataset_sha256':manifest['dataset_sha256'], 'train_images':len(rows),
               'seed':args.seed,'epochs':args.epochs,'batch_size':args.batch_size,
               'torch_version':str(torch.__version__), 'device':'cpu',
               'parameters':sum(p.numel() for p in model.parameters()),
               'elapsed_seconds':time.perf_counter()-started,'weights_changed':changed,
               'selected_epoch':selected_epoch,'selected_by':'validation exact_match, CER, loss' if validation else None,
               'test_evaluated':args.evaluate_test,'test_metrics':test_metrics,'history':history,
               'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    (args.output/'run.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == '__main__':
    main()
