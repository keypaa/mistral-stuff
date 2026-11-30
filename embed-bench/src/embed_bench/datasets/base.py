from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvalSet:
    language: str
    queries: list[str]
    qrels: list[frozenset[str]]
    corpus_ids: list[str]
    corpus_texts: list[str]

    @property
    def size(self) -> int:
        return len(self.corpus_ids)
