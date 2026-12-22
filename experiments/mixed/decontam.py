"""Reproducible lexical decontamination; does not claim semantic/pretraining purity."""

import collections
import hashlib
import re
import unicodedata


def words(text):
    """Normalize Unicode and split the text into comparable words."""
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).lower())


def grams(w, n):
    """Yield contiguous word sequences of the requested length."""
    return {
        hashlib.blake2b(" ".join(w[i : i + n]).encode(), digest_size=16).digest()
        for i in range(len(w) - n + 1)
    }


class LexicalAudit:
    def __init__(self, texts):
        """Index held-out texts by their normalized n-grams."""
        self.long = set()
        self.index = collections.defaultdict(list)
        self.sizes = []
        self.counts = collections.Counter()
        self.examples = []
        self.cache = {}
        for label, text in texts:
            w = words(text)
            self.long.update(grams(w, 13))
            s = grams(w, 5) if len(w) >= 20 else set()
            self.sizes.append((label, len(s)))
            if s:
                i = len(self.sizes) - 1
                for g in s:
                    self.index[g].append(i)

    def reason(self, text):
        """Return the lexical overlap rule that excludes a candidate, if any."""
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        w = words(text)
        longhit = bool(grams(w, 13) & self.long)
        if longhit:
            reason = "normalized_13_word_overlap"
        else:
            s = grams(w, 5) if len(w) >= 20 else set()
            hits = collections.Counter(i for g in s for i in self.index.get(g, []))
            reason = None
            for i, n in hits.items():
                denominator = min(len(s), self.sizes[i][1])
                if denominator >= 16 and n / denominator >= 0.5:
                    reason = "fivegram_containment_ge_0.5"
                    break
        self.cache[key] = reason
        if reason:
            self.counts[reason] += 1
            if len(self.examples) < 100:
                self.examples.append({"candidate_sha256": key, "reason": reason})
        return reason

    def report(self):
        """Summarize the lexical audit."""
        return {
            "criteria": {
                "normalized_exact_words": 13,
                "near_duplicate_word_ngram": 5,
                "near_duplicate_min_words": 20,
                "near_duplicate_containment_threshold": 0.5,
            },
            "rejections_unique": dict(self.counts),
            "examples": self.examples,
            "limitations": "Lexical matching, not guaranteed paraphrase detection. Common vocabulary/short answers are not treated as contamination. Does not inspect Meta pretraining.",
        }
