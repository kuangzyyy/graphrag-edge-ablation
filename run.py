"""Run a paired Top-K ranking experiment and export auditable edge deletions."""

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import statistics
import string
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from graph_reader import EvidencePath, Reader, bm25_pool, candidate_paths, words


METHODS = ("BM25", "BM25-div", "IG", "IG-div", "IG-del")
K = 3
SEED = 20261217
SAMPLE_SIZE = 400
DEV_SHA256 = "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea"
EPSILON = 0.05


def normalize(answer):
    text = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_metrics(prediction, gold):
    p, g = normalize(prediction), normalize(gold)
    em = float(p == g)
    special = {"yes", "no", "noanswer"}
    if p != g and ({p, g} & special):
        return em, 0.0
    predicted, expected = p.split(), g.split()
    common = sum((Counter(predicted) & Counter(expected)).values())
    f1 = 2 * common / (len(predicted) + len(expected)) if common else 0.0
    return em, f1


def evidence_metrics(predictions, gold):
    hits = len(predictions & gold)
    precision = hits / len(predictions) if predictions else 0.0
    recall = hits / len(gold) if gold else 0.0
    f1 = 2 * hits / (len(predictions) + len(gold)) if hits else 0.0
    return precision, recall, f1


@dataclass(frozen=True)
class ScoredPath:
    path: EvidencePath
    ig: tuple[float, float]
    deletion: tuple[float, float]
    gain: float
    minimum_necessity: float


def score_paths(paths, reader):
    before = reader.read(())[0]
    scale = math.log2(len(reader.answers)) or 1.0
    scored = []
    for path in paths:
        h_first = reader.read((path.first,))[0]
        h_second = reader.read((path.second,))[0]
        after = reader.read(path.nodes)[0]
        deletion = h_second - after, h_first - after
        scored.append(ScoredPath(
            path, (before - h_first, h_first - after), deletion,
            (before - after) / scale, max(0.0, min(deletion)) / scale,
        ))
    return scored


def select(paths, method):
    remaining = list(paths)
    chosen = []
    covered = set()
    while remaining and len(chosen) < K:
        def priority(candidate):
            path = candidate.path
            value = path.bm25
            if method in {"IG", "IG-div", "IG-del"}:
                value += 0.8 * candidate.gain
            if method == "IG-del":
                value += 0.4 * candidate.minimum_necessity
            if method in {"BM25-div", "IG-div", "IG-del"}:
                value -= 0.6 * len(covered.intersection(path.nodes)) / len(path.nodes)
            return -value, path.first, path.second

        winner = min(remaining, key=priority)
        remaining.remove(winner)
        # A reverse traversal offers the same sentence evidence to this reader.
        if any(set(winner.path.nodes) == set(row.path.nodes) for row in chosen):
            continue
        chosen.append(winner)
        covered.update(winner.path.nodes)
    return chosen


def relation_instance(scored, position, pool):
    path = scored.path
    target = pool[path.nodes[position]]
    source = ("QUESTION", -1) if position == 0 else pool[path.first].key
    return {
        "source": source, "target": target.key,
        "relation": "bm25_hit" if position == 0 else path.relation,
        "witness": "question terms" if position == 0 else path.witness,
        "target_text": target.text,
    }


def evaluate(selection, pool, reader, gold_answer, gold_facts):
    occurrences = [node for row in selection for node in row.path.nodes]
    selected_nodes = set(occurrences)
    predicted_facts = {pool[node].key for node in selected_nodes}
    entropy, predicted, _ = reader.read(occurrences)
    em, f1 = answer_metrics(predicted, gold_answer)
    precision, recall, sp_f1 = evidence_metrics(predicted_facts, gold_facts)
    paths = []
    for index, row in enumerate(selection):
        path = row.path
        h_path, pred_path, _ = reader.read(path.nodes)
        _, path_recall, _ = evidence_metrics({pool[n].key for n in path.nodes}, gold_facts)
        edges = []
        for position in range(2):
            kept = path.nodes[1 - position]
            h_ablated, pred_ablated, _ = reader.read((kept,))
            _, recall_ablated, _ = evidence_metrics({pool[kept].key}, gold_facts)
            occurrence = 2 * index + position
            kept_topk = occurrences[:occurrence] + occurrences[occurrence + 1:]
            h_topk, pred_topk, _ = reader.read(kept_topk)
            _, recall_topk, _ = evidence_metrics({pool[n].key for n in kept_topk}, gold_facts)
            edges.append({
                **relation_instance(row, position, pool),
                "ig": row.ig[position],
                "local_entropy_after": h_ablated, "local_delta_h": row.deletion[position],
                "local_answer_after": pred_ablated, "local_delta_recall": path_recall - recall_ablated,
                "topk_entropy_after": h_topk, "topk_delta_h": h_topk - entropy,
                "topk_answer_after": pred_topk, "topk_delta_recall": recall - recall_topk,
                "topk_redundant": abs(h_topk - entropy) < EPSILON
                and normalize(pred_topk) == normalize(predicted) and recall == recall_topk,
            })
        paths.append({
            "bm25": path.bm25, "gain_norm": row.gain,
            "necessity_norm": row.minimum_necessity,
            "entropy": h_path, "answer": pred_path, "recall": path_recall, "edges": edges,
        })
    metrics = {
        "em": em, "answer_f1": f1, "sp_p": precision, "sp_r": recall, "sp_f1": sp_f1,
        "full_coverage": float(recall == 1.0),
        "path_count": len(selection), "hops_per_path": 2 if selection else 0,
        "tokens": sum(len(words(pool[node].text)) for node in sorted(selected_nodes)),
        "duplicate_rate": 1 - len(selected_nodes) / len(occurrences) if occurrences else 0.0,
        "entropy": entropy,
    }
    return {"metrics": metrics, "answer": predicted, "paths": paths}


def run_question(row):
    question, context = row["question"], row["context"]
    pool = bm25_pool(question, context)
    reader = Reader(question, pool)
    paths = score_paths(candidate_paths(pool), reader)
    selected = {method: select(paths, method) for method in METHODS}
    # Labels enter only after every candidate and ranking has been fixed.
    gold = {tuple(fact) for fact in row["supporting_facts"]}
    answers = {
        method: evaluate(chosen, pool, reader, row["answer"], gold)
        for method, chosen in selected.items()
    }
    path_facts = {tuple(pool[i].key) for item in paths for i in item.path.nodes}
    return {
        "id": row["_id"], "type": row["type"], "level": row["level"], "question": question,
        "answer": row["answer"], "gold_facts": sorted(gold),
        "pool_size": len(pool), "paths": len({tuple(sorted(x.path.nodes)) for x in paths}),
        "candidate_answers": len(reader.answers),
        "answer_in_vocabulary": normalize(row["answer"]) in {normalize(a) for a in reader.answers},
        "empty_entropy": reader.read(())[0],
        "full_pool_coverage": gold <= {node.key for node in pool},
        "full_path_pool_coverage": gold <= path_facts, "methods": answers,
    }


def paired_interval(left, right, rng, resamples=2000):
    differences = [new - old for old, new in zip(left, right, strict=True)]
    size = len(differences)
    means = sorted(sum(rng.choices(differences, k=size)) / size for _ in range(resamples))
    return {
        "mean": statistics.mean(differences),
        "lo": means[int(0.025 * resamples)],
        "hi": means[int(0.975 * resamples) - 1],
    }


def summarize(rows):
    result = {}
    rng = random.Random(SEED + 1)
    for method in METHODS:
        evaluations = [row["methods"][method] for row in rows]
        result[method] = {
            metric: statistics.mean(item["metrics"][metric] for item in evaluations)
            for metric in evaluations[0]["metrics"]
        }
        result[method]["by_type"] = {
            kind: {
                metric: statistics.mean(row["methods"][method]["metrics"][metric]
                                        for row in subset)
                for metric in ("em", "answer_f1", "sp_f1", "full_coverage")
            }
            for kind in sorted({row["type"] for row in rows})
            if (subset := [row for row in rows if row["type"] == kind])
        }
        result[method]["by_hop"] = []
        result[method]["paired_vs_bm25"] = {
            metric: paired_interval(
                [row["methods"]["BM25"]["metrics"][metric] for row in rows],
                [item["metrics"][metric] for item in evaluations], rng,
            )
            for metric in ("em", "answer_f1", "sp_f1", "full_coverage")
        } if method != "BM25" else {}
        if method == "IG-del":
            result[method]["paired_vs_ig_div"] = {
                metric: paired_interval(
                    [row["methods"]["IG-div"]["metrics"][metric] for row in rows],
                    [item["metrics"][metric] for item in evaluations], rng,
                )
                for metric in ("em", "answer_f1", "sp_f1", "full_coverage")
            }
        for hop in range(2):
            edges = [path["edges"][hop] for item in evaluations for path in item["paths"]]
            fields = ("ig", "local_delta_h", "local_delta_recall", "topk_delta_h",
                      "topk_delta_recall", "topk_redundant")
            result[method]["by_hop"].append({
                "n": len(edges),
                **{field: statistics.mean(edge[field] for edge in edges) if edges else 0.0
                   for field in fields},
                "ig_negative": sum(edge["ig"] < -1e-9 for edge in edges) / len(edges) if edges else 0.0,
            })
    return result


def load_data(path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if path.suffix == ".gz":
        frozen = json.loads(gzip.decompress(raw))
        if frozen["source_sha256"] != DEV_SHA256 or frozen["seed"] != SEED:
            raise ValueError("Unexpected frozen dataset manifest")
        rows = frozen["rows"]
    else:
        if digest != DEV_SHA256:
            raise ValueError("The JSON SHA-256 differs from the original HotpotQA Dev distractor file")
        full = json.loads(raw)
        rows = random.Random(SEED).sample(sorted(full, key=lambda r: r["_id"]), SAMPLE_SIZE)
    if len(rows) != SAMPLE_SIZE or len({row["_id"] for row in rows}) != SAMPLE_SIZE:
        raise ValueError("Expected 400 distinct samples")
    return rows, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=root / "sample_400.json.gz")
    parser.add_argument("--out", type=Path, default=root / "results")
    args = parser.parse_args()
    rows, digest = load_data(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    evaluated = [run_question(row) for row in rows]
    summary = {
        "n": len(rows), "seed": SEED, "top_k": K, "source_sha256": DEV_SHA256,
        "input_sha256": digest, "by_type": dict(Counter(row["type"] for row in rows)),
        "by_level": dict(Counter(row["level"] for row in rows)),
        "pool_size": statistics.mean(row["pool_size"] for row in evaluated),
        "mean_paths": statistics.mean(row["paths"] for row in evaluated),
        "short_budget_count": sum(row["paths"] < K for row in evaluated),
        "gold_answer_in_vocabulary": statistics.mean(row["answer_in_vocabulary"] for row in evaluated),
        "all_facts_in_pool": statistics.mean(row["full_pool_coverage"] for row in evaluated),
        "all_facts_on_candidate_paths": statistics.mean(row["full_path_pool_coverage"] for row in evaluated),
        "methods": summarize(evaluated),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.out / "per_question.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for row in evaluated:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Completed {len(rows)} questions. Results: {args.out}")


if __name__ == "__main__":
    main()
