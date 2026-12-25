"""Local evidence graph and an untrained, fixed answer reader."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations


WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
NAME = re.compile(
    r"\b[A-Z][A-Za-z'’-]*(?: (?:of |the |and |de |van )?[A-Z][A-Za-z'’-]*){0,4}\b"
)
NUMBER = re.compile(r"\b\d{1,4}(?:,\d{3})*(?:\.\d+)?\b")
DATE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December) \d{1,2}(?:, \d{4})?\b"
)
STOP = set("""
    a an and are as at be been by did do does for from had has have how i in is it
    its of on or that the their there these they this to was were what when where
    which who whom whose will with would you he she his her also such not than
    both first last some may can one two all but then into other during after
    before most more many any about each over same s
""".split())
VERTEX_BUDGET = 24
ANSWER_BUDGET = 32
TEMPERATURE = 1.2


def words(text):
    return WORD.findall(text.lower())


def keywords(text):
    return [word for word in words(text) if word not in STOP]


def has_phrase(text_tokens, phrase_tokens):
    size = len(phrase_tokens)
    return bool(size) and any(
        text_tokens[i:i + size] == phrase_tokens
        for i in range(len(text_tokens) - size + 1)
    )


def title_name(title):
    return re.sub(r"\s+\([^()]*\)$", "", title).strip()


def names(text):
    for match in NAME.finditer(text):
        label = re.sub(r"^(?:The|A|An|In|On|At|By|From) ", "", match.group())
        if keywords(label):
            yield label, match.start()


@dataclass(frozen=True)
class Evidence:
    title: str
    sid: int
    text: str
    relevance: float

    @property
    def key(self):
        return self.title, self.sid


@dataclass(frozen=True)
class EvidencePath:
    first: int
    second: int
    relation: str
    witness: str
    bm25: float

    @property
    def nodes(self):
        return self.first, self.second


def bm25_pool(question, context):
    documents = [
        (title, sid, sentence.strip())
        for title, sentences in context
        for sid, sentence in enumerate(sentences)
        if sentence.strip()
    ]
    if not documents:
        return []
    terms = [keywords(title_name(title) + " " + text) for title, _, text in documents]
    df = Counter(word for document in terms for word in set(document))
    query = set(keywords(question))
    n = len(terms)
    length = max(sum(map(len, terms)) / n, 1)
    idf = {
        word: math.log1p((n - df[word] + 0.5) / (df[word] + 0.5))
        for word in sorted(query)
    }
    scored = []
    for (title, sid, text), tokens in zip(documents, terms):
        counts = Counter(tokens)
        norm = 1.2 * (0.25 + 0.75 * len(tokens) / length)
        score = sum(
            weight * (2.2 * counts[word]) / (counts[word] + norm)
            for word, weight in idf.items()
        )
        scored.append(Evidence(title, sid, text, score))
    ranked = sorted(scored, key=lambda node: (-node.relevance, node.title, node.sid))
    selected = set()
    per_title = Counter()
    for node in ranked:
        if per_title[node.title] < 2 and len(selected) < VERTEX_BUDGET:
            selected.add(node.key)
            per_title[node.title] += 1
    for node in ranked:
        if len(selected) == VERTEX_BUDGET:
            break
        selected.add(node.key)
    return [node for node in ranked if node.key in selected]


def candidate_paths(pool):
    if not pool:
        return []
    scale = pool[0].relevance or 1.0
    tokens = [words(node.text) for node in pool]
    titles = [words(title_name(node.title)) for node in pool]
    entities = [{tuple(words(label)) for label, _ in names(node.text)} for node in pool]
    paths = []
    for i, j in combinations(range(len(pool)), 2):
        left, right = pool[i], pool[j]
        if left.title == right.title:
            if abs(left.sid - right.sid) != 1:
                continue
            relation, witness = "adjacent", left.title
        elif has_phrase(tokens[i], titles[j]):
            relation, witness = "title_mention", right.title
        elif has_phrase(tokens[j], titles[i]):
            relation, witness = "title_mention", left.title
        elif shared := entities[i] & entities[j]:
            relation, witness = "shared_entity", " ".join(min(shared))
        else:
            continue
        for first, second in ((i, j), (j, i)):
            if pool[first].relevance > 0:
                paths.append(EvidencePath(
                    first, second, relation, witness,
                    (left.relevance + right.relevance) / (2 * scale),
                ))
    return paths


def question_kind(question):
    lead = words(question)[:4]
    if not lead:
        return "entity"
    if lead[0] in {"is", "are", "was", "were", "do", "did", "does", "has", "have",
                   "had", "can", "could", "will", "would"}:
        return "polar"
    if lead[0] == "when" or lead[:2] == ["what", "year"] or lead[:3] == ["in", "what", "year"]:
        return "date"
    if lead[:2] in (["how", "many"], ["how", "much"], ["how", "old"]):
        return "number"
    return "entity"


def answer_votes(question, node, scale, kind):
    query = set(keywords(question))
    question_tokens = words(question)
    if kind == "date":
        spans = [(m.group(), m.start(), 0.6) for m in DATE.finditer(node.text)]
        spans += [(m.group(), m.start(), 0.35) for m in NUMBER.finditer(node.text)
                  if m.group().isdigit() and 1000 <= int(m.group()) <= 2099]
    elif kind == "number":
        spans = [(m.group(), m.start(), 0.3) for m in NUMBER.finditer(node.text)]
    else:
        spans = [(label, offset, 0.13 * min(len(words(label)), 3))
                 for label, offset in names(node.text)]
        spans.append((title_name(node.title), 0, 0.1))
    votes = {}
    for label, offset, bonus in spans:
        label_tokens = words(label)
        if not keywords(label) or has_phrase(question_tokens, label_tokens):
            continue
        neighborhood = set(keywords(node.text[max(0, offset - 70):offset + len(label) + 70]))
        coverage = len(neighborhood & query) / max(len(query), 1)
        strength = 0.3 + 1.6 * node.relevance / scale + 1.4 * coverage + bonus
        if kind == "entity" and offset == 0 and len(label_tokens) == 1:
            strength -= 0.25
        key = " ".join(label_tokens)
        if key not in votes or strength > votes[key][1]:
            votes[key] = label, strength
    return votes


class Reader:
    """Uses max evidence per answer, then a softmax over a frozen vocabulary."""

    def __init__(self, question, pool):
        kind = question_kind(question)
        if kind == "polar":
            self.answers = ("noanswer", "yes", "no")
            self.votes = [{} for _ in pool]
        else:
            scale = (pool[0].relevance or 1.0) if pool else 1.0
            raw = [answer_votes(question, node, scale, kind) for node in pool]
            best = {}
            for votes in raw:
                for key, value in votes.items():
                    if key not in best or value[1] > best[key][1]:
                        best[key] = value
            candidates = sorted(best, key=lambda key: (-best[key][1], key))[:ANSWER_BUDGET]
            self.answers = ("noanswer", *(best[key][0] for key in candidates))
            indices = {key: i for i, key in enumerate(candidates, start=1)}
            self.votes = [
                {indices[key]: value[1] for key, value in votes.items() if key in indices}
                for votes in raw
            ]
        self.cache = {}

    def read(self, nodes):
        key = tuple(sorted(set(nodes)))
        if key not in self.cache:
            logits = [0.0] * len(self.answers)
            for node in key:
                for answer, strength in self.votes[node].items():
                    logits[answer] = max(logits[answer], strength)
            weights = [math.exp(value / TEMPERATURE) for value in logits]
            total = sum(weights)
            probabilities = tuple(weight / total for weight in weights)
            entropy = -sum(p * math.log2(p) for p in probabilities)
            best = max(range(len(logits)), key=logits.__getitem__)
            self.cache[key] = (entropy, self.answers[best], probabilities)
        return self.cache[key]
