"""Freeze balanced T0 requests per direction from eligible target-unit windows."""
import argparse
import json
from pathlib import Path

import main as m
from Code.data import WindowDataset
from Code.predict import SequencePredictor
from torch.utils.data import DataLoader
from tqdm import tqdm

REFERENCE = m.ROOT / 'Code/Output/cross_engine_dual_top3_results_only_both_100_20261013/protocol.json'
SPLITS = m.ROOT / 'Code/Output/local_llm_vtmamba_20261012'
LABELS = list(range(6))


def eligible_endpoints(frame, unit, pool):
    # Same 30-row causal window and <=2 minute continuity as WindowDataset.
    endpoints = m.np.arange(29, len(frame))
    minutes = frame.Timestamp.diff().dt.total_seconds().to_numpy() / 60
    gaps = m.np.cumsum((minutes <= 0) | (minutes > 2))
    endpoints = endpoints[gaps[endpoints] == gaps[endpoints - 29]]
    if pool == 'heldout':
        with m.np.load(SPLITS / f'split_{unit}.npz') as split:
            endpoints = endpoints[m.np.isin(endpoints, split['test'])]
            for offset in range(30):
                if split['raw_train_mask'][endpoints - offset].any():
                    raise ValueError('Held-out window overlaps the target training partition')
    return endpoints[m.np.isin(frame.label_id_clean.to_numpy()[endpoints], LABELS)]


def sample_endpoints(frame, endpoints, total, seed):
    labels = frame.label_id_clean.to_numpy()[endpoints]
    counts = m.np.array([(labels == label).sum() for label in LABELS])
    if total < len(LABELS) or not counts.all():
        raise ValueError('Sampling pool or requested count cannot cover all six evaluation classes')
    rng = m.np.random.default_rng(seed)
    quotas = m.np.full(len(LABELS), total // len(LABELS), dtype=m.np.int64)
    quotas[rng.permutation(len(LABELS))[:total % len(LABELS)]] += 1
    if (quotas > counts).any():
        return None, dict(zip(map(str, LABELS), map(int, counts))), dict(zip(map(str, LABELS), map(int, quotas)))
    chosen = m.np.concatenate([rng.choice(endpoints[labels == label], int(n), replace=False)
                               for label, n in zip(LABELS, quotas)])
    rng.shuffle(chosen)
    return chosen, dict(zip(map(str, LABELS), map(int, counts))), dict(zip(map(str, LABELS), map(int, quotas)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', choices=['all-valid', 'heldout'], default='all-valid')
    parser.add_argument('--samples-per-direction', type=int, default=600, help='Balanced sample count in each selected direction')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--direction', choices=['both', '303to304', '304to303'], default='both')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true', help='Read data and show sample counts without inference or file writes')
    args = parser.parse_args()
    if args.samples_per_direction < 6 or args.seed < 0 or args.batch_size < 1:
        parser.error('Require samples-per-direction >= 6, seed >= 0 and batch-size >= 1')
    if args.output.exists() and not args.plan_only:
        raise FileExistsError(f'Choose a new output directory: {args.output}')
    directions = ('303to304', '304to303') if args.direction == 'both' else (args.direction,)
    reference = m.read_json(REFERENCE)
    frames, samples, plans = {}, {}, {}
    for direction in directions:
        source, unit = direction.split('to')
        path = m.resolve_csv(unit)
        if m.sha256(path) != reference['data'][unit]:
            raise ValueError(f'Data changed since the frozen T0 protocol: {path}')
        frame = frames[unit] = m.load_frame(unit)
        pool = eligible_endpoints(frame, unit, args.pool)
        chosen, population_counts, sample_counts = sample_endpoints(frame, pool, args.samples_per_direction, args.seed + int(unit))
        samples[direction] = chosen
        plans[direction] = dict(source=source, target=unit, raw_rows=len(frame), eligible_windows=len(pool),
                                samples=sum(sample_counts.values()), population_class_counts=population_counts,
                                sample_class_counts=sample_counts, effective_seed=args.seed + int(unit),
                                effective_fraction=sum(sample_counts.values()) / len(pool),
                                can_sample=chosen is not None,
                                insufficient_classes={k: dict(available=population_counts[k], requested=n)
                                                      for k, n in sample_counts.items() if n > population_counts[k]},
                                max_equal_class_total=6 * min(population_counts.values()))
    plan = dict(variant='full', pool=args.pool, samples_per_direction=args.samples_per_direction, sampling_seed=args.seed,
                sampling='Equal total per selected direction; six balanced class quotas per direction, remainder classes randomized; without replacement',
                directions=plans, total=sum(p['samples'] for p in plans.values()), api_called=False)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return
    if not all(p['can_sample'] for p in plans.values()):
        raise ValueError('Balanced sampling without replacement exceeds class capacity; inspect insufficient_classes above and choose a smaller total')

    m.torch.set_num_threads(4)
    m.USE_VTMAMBA = m.USE_KNOWLEDGE = True
    engine = m.KnowledgeEngine()
    expected_sources = {key.replace('\\', '/'): value for key, value in reference['engine_sources'].items()}
    actual_sources = {key.replace('\\', '/'): value for key, value in engine.hashes.items()}
    if expected_sources != actual_sources or engine.settings != reference['engine_settings']:
        raise ValueError('Knowledge or rule settings changed since the frozen T0 protocol')
    if m.sha256(m.KB / 'scripts/Knowledge_Engine.py') != reference['engine_sha256']:
        raise ValueError('Knowledge engine code changed since the frozen T0 protocol')
    records = {r['id']: r for r in (json.loads(line) for line in
               (m.KB / 'Knowledge_Base.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip())}
    catalogs = {}
    for row in m.read_json(m.PREVIOUS / 'requests.json'):
        unit = row['direction'].split('to')[1]
        text = row['prompt'].split('目标机组允许类别：', 1)[1].split('\n', 1)[0]
        catalogs[unit] = {int(k): v for k, v in json.loads(text).items() if int(k) in LABELS}
    if m.sha256(m.PREVIOUS / 'requests.json') != reference['previous_requests_sha256']:
        raise ValueError('Frozen class catalog source changed')
    weights = {}
    for source in {direction.split('to')[0] for direction in directions}:
        path = m.ROOT / f'Model/VTMamba/VTMamba_{source}.pt'
        weights[source] = m.sha256(path)
        if weights[source] != reference['weights'][source]:
            raise ValueError(f'VTMamba checkpoint changed: {path}')
    args.output.mkdir(parents=True, exist_ok=False)
    temporary = args.output / 'requests.json.tmp'
    first = True
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write('[\n')
        for direction in directions:
            source, unit = direction.split('to')
            frame, endpoints = frames[unit], samples[direction]
            model = SequencePredictor(m.ROOT / f'Model/VTMamba/VTMamba_{source}.pt', args.device)
            if model.config.window != 30 or model.max_gap_minutes != 2:
                raise ValueError('Checkpoint window settings differ from the frozen T0 protocol')
            dataset = WindowDataset(frame, model.preprocessor, model.classes_, window=30,
                                    max_gap_minutes=2, endpoints=endpoints)
            table = frame.iloc[endpoints][['original_row_id', 'Timestamp', 'label_id_clean']].copy()
            table.insert(0, 'endpoint', endpoints)
            table.insert(0, 'id', [f'{direction}_{int(ep)}' for ep in endpoints])
            table.insert(1, 'direction', direction)
            table.to_csv(args.output / f'samples_{unit}.csv', index=False, encoding='utf-8-sig')
            with tqdm(total=len(dataset), desc=f'Freeze {direction}', unit='sample') as progress:
                for x, _, batch_endpoints in DataLoader(dataset, batch_size=args.batch_size):
                    probabilities = model.predict_windows(x)
                    for endpoint, vector in zip(batch_endpoints.tolist(), probabilities):
                        item = dict(id=f'{direction}_{endpoint}', direction=direction, endpoint=endpoint,
                                    truth=int(frame.iloc[endpoint].label_id_clean), allowed=LABELS,
                                    probabilities={str(int(k)): float(v) for k, v in zip(model.classes_, vector)})
                        request = m.build_request(item, frames, catalogs, engine, records)
                        if not first:
                            stream.write(',\n')
                        stream.write(json.dumps(request, ensure_ascii=False, allow_nan=False))
                        first = False
                    progress.update(len(batch_endpoints))
            del model, dataset
        stream.write('\n]\n')
    temporary.replace(args.output / 'requests.json')
    code = ['Code/main.py', 'Code/prepare_full_requests.py', 'Code/data.py', 'Code/predict.py', 'Model/VTMamba/model.py']
    protocol = dict(**plan, evaluation_labels=LABELS, excluded_classes=[7], window=30, max_gap_minutes=2,
                    data={unit: reference['data'][unit] for unit in frames}, weights=weights,
                    knowledge_sha256=reference['knowledge_sha256'], engine_sources=actual_sources,
                    engine_settings=engine.settings, engine_sha256=reference['engine_sha256'],
                    reference_protocol_sha256=m.sha256(REFERENCE), catalog_requests_sha256=m.sha256(m.PREVIOUS / 'requests.json'),
                    requests_sha256=m.sha256(args.output / 'requests.json'),
                    code_sha256={name: m.sha256(m.ROOT / name) for name in code},
                    use_vtmamba=True, use_knowledge_base=True, use_rule_engine=True, use_cot_prompt=True,
                    evaluation='label_id_clean; invalid answers count as errors; send every selected sample to LLM',
                    candidate_rule=reference['candidate_rule'], knowledge=reference['knowledge'])
    if args.pool == 'heldout':
        protocol['split_sha256'] = {unit: m.sha256(SPLITS / f'split_{unit}.npz') for unit in frames}
    m.save_json(args.output / 'protocol.json', protocol)
    m.save_json(args.output / 'status.json', dict(state='prepared_not_started', samples=plan['total'], api_called=False))
    print(f'Frozen {plan["total"]} T0 requests in {args.output}', flush=True)


if __name__ == '__main__':
    main()
