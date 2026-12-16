"""Train a passage-grounded reader and jointly adapt it to the reduced NQ index."""
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from src.rag.evaluation import answer_tokens
from src.rag.generation import BartGenerator, GENERATOR_MODEL
from src.rag.natural_questions import normalize_question, read_questions, write_json
from src.rag.retrieval import Passage
from src.rag.training import rag_sequence_loss
from src.rag.wiki_index import WikiFaissRetriever, file_sha256, MANIFEST_FILE

def contains(text, answer):
    return (' ' + ' '.join(answer_tokens(answer)) + ' ') in (' ' + ' '.join(answer_tokens(text)) + ' ')

def main():
    root = Path('data/nq')
    index = Path('data/wiki/nq-100k')
    out = root / 'joint-grounded'
    out.mkdir(exist_ok=False)
    rng = random.Random(42)
    torch.manual_seed(42)
    device = torch.device('cuda')
    train = read_questions(root / 'raw/nq-train.qa.csv')
    dev = read_questions(root / 'raw/nq-dev.qa.csv')
    gold = json.load(gzip.open(root / 'raw/nq-train_gold_info.json.gz'))['data']
    rng.shuffle(gold)
    retriever = WikiFaissRetriever(index, device)
    titles = defaultdict(list)
    for passage in retriever.passages:
        titles[passage.title.strip('"').casefold()].append(passage)
    reader = []
    joint = []
    seen = set()
    for row in gold:
        key = normalize_question(row['question'])
        if key in seen or key in dev or key not in train:
            continue
        seen.add(key)
        example = train[key]
        for answer in row['short_answers']:
            if answer not in example.answers or not answer.strip():
                continue
            if any(contains(p.text, answer) for p in titles.get(row['title'].casefold(), [])):
                joint.append((example, answer))
            if len(reader) < 6000 and contains(row['context'], answer):
                reader.append((example, answer, Passage(row['title'], row['context'])))
            break
    model = BartGenerator(device)
    bart = model.model.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(bart.parameters(), lr=3e-5, fused=True)
    for start in range(0, len(reader), 8):
        batch = reader[start:start+8]
        inputs = [model.context_inputs(e.question, [p]) for e, _, p in batch]
        labels = model.tokenizer(text_target=[a for _, a, _ in batch], padding=True, return_tensors='pt').input_ids.to(device)
        labels[labels == model.tokenizer.pad_token_id] = -100
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = bart(**{k:torch.cat([x[k] for x in inputs]) for k in inputs[0]}, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bart.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    del optimizer
    query = retriever.question_encoder.encoder.requires_grad_(True).train()
    optimizer = torch.optim.AdamW([{'params':bart.parameters(),'lr':3e-6},{'params':query.parameters(),'lr':1e-6}], fused=True)
    for start in range(0, len(joint), 8):
        batch = joint[start:start+8]
        for example, answer in batch:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = rag_sequence_loss(example.question, answer, retriever, model, 5)
            (loss / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(list(bart.parameters())+list(query.parameters()), 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    metadata = dict(generator=GENERATOR_MODEL, generator_revision=bart.config._commit_hash, context_format='reference',
                    index_manifest_sha256=file_sha256(index/MANIFEST_FILE), reader_questions=len(reader),
                    joint_questions=len(joint), seed=42, train_ids=sorted({r[0].id for r in reader+joint}))
    torch.save(dict(metadata=metadata, bart=bart.state_dict(), question_encoder=query.state_dict()),out/'weights.pt')
    write_json(out/'training.json',metadata)

if __name__ == '__main__':
    main()

