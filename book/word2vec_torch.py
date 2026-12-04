# book/word2vec_torch.py
"""Word2Vec (skip-gram with negative sampling) in PyTorch.

`gensim` is not in the libraries allowed by the assignment, PyTorch is, so the model is written here.
Everything is learned from the token lists you pass in (pass TRAIN only).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RANDOM_STATE = 42


def build_vocab(token_lists, min_count=5):
    """Words with frequency >= min_count, most frequent first.

    Returns (vocab, counts): vocab = {word: id}, counts = int array aligned with the ids.
    """
    frequency = {}
    for tokens in token_lists:
        for token in tokens:
            frequency[token] = frequency.get(token, 0) + 1
    kept = sorted(((w, c) for w, c in frequency.items() if c >= min_count), key=lambda item: (-item[1], item[0]))
    vocab = {word: index for index, (word, _) in enumerate(kept)}
    counts = np.array([count for _, count in kept], dtype=np.int64)
    return vocab, counts


def encode_corpus(token_lists, vocab):
    """Flatten the corpus into one id array (unknown words dropped) plus the document id of each position."""
    ids, doc_ids = [], []
    for doc_index, tokens in enumerate(token_lists):
        doc_ids_here = [vocab[t] for t in tokens if t in vocab]
        ids.extend(doc_ids_here)
        doc_ids.extend([doc_index] * len(doc_ids_here))
    return np.array(ids, dtype=np.int64), np.array(doc_ids, dtype=np.int64)


def make_skipgram_pairs(corpus_ids, doc_ids, counts, window=5, subsample_t=1e-4, rng=None):
    """Build (center, context) id pairs for ONE epoch.

    1. Subsampling: a word with frequency f (share of all tokens) is kept with probability
       min(1, sqrt(t / f)), so very common words ("movie", "film") lose most of their occurrences.
    2. Dynamic window: each position draws a window size b in 1..window; context words farther than b
       are skipped (nearer words are therefore used more often).
    Pairs never cross a document boundary. Returns two int32 arrays (centers, contexts).
    """
    rng = rng or np.random.default_rng(RANDOM_STATE)
    freq = counts / counts.sum()
    keep_prob = np.minimum(1.0, np.sqrt(subsample_t / freq))
    keep = rng.random(len(corpus_ids)) < keep_prob[corpus_ids]
    ids, docs = corpus_ids[keep], doc_ids[keep]
    reach = rng.integers(1, window + 1, size=len(ids))
    centers, contexts = [], []
    for offset in range(1, window + 1):
        same_doc = docs[:-offset] == docs[offset:]
        # the pair (i, i + offset) is used in both directions, each with its own window draw
        forward = same_doc & (reach[:-offset] >= offset)     # center i, context i + offset
        backward = same_doc & (reach[offset:] >= offset)     # center i + offset, context i
        centers.append(ids[:-offset][forward]); contexts.append(ids[offset:][forward])
        centers.append(ids[offset:][backward]); contexts.append(ids[:-offset][backward])
    return np.concatenate(centers).astype(np.int32), np.concatenate(contexts).astype(np.int32)


class SkipGramNS(nn.Module):
    """Skip-gram with negative sampling: loss = -log s(u_o . v_c) - sum_k log s(-u_nk . v_c)."""

    def __init__(self, vocab_size, embedding_dim=100):
        super().__init__()
        self.center = nn.Embedding(vocab_size, embedding_dim)    # v_c (the vectors we keep)
        self.context = nn.Embedding(vocab_size, embedding_dim)   # u_o
        bound = 0.5 / embedding_dim
        nn.init.uniform_(self.center.weight, -bound, bound)
        nn.init.zeros_(self.context.weight)

    def forward(self, center_ids, context_ids, negative_ids):
        v = self.center(center_ids)                               # (B, D)
        positive_score = (v * self.context(context_ids)).sum(dim=1)                       # (B,)
        negative_score = torch.bmm(self.context(negative_ids), v.unsqueeze(2)).squeeze(2)  # (B, K)
        loss = -F.logsigmoid(positive_score) - F.logsigmoid(-negative_score).sum(dim=1)
        return loss.mean()


def train_word2vec(token_lists, min_count=5, embedding_dim=100, window=5, n_negative=5, subsample_t=1e-4,
                   n_epochs=3, batch_size=16_384, learning_rate=0.003, seed=RANDOM_STATE):
    """Train skip-gram negative sampling on `token_lists` (TRAIN only).

    Negative words are drawn from the unigram distribution raised to the power 0.75.
    Returns (vocab, embeddings, loss_history, n_pairs_per_epoch): embeddings is a (V, D) float32 array,
    loss_history the mean loss of each epoch, n_pairs_per_epoch the number of pairs of each epoch.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vocab, counts = build_vocab(token_lists, min_count)
    corpus_ids, doc_ids = encode_corpus(token_lists, vocab)

    noise = counts.astype(np.float64) ** 0.75
    noise_table = torch.from_numpy(
        np.repeat(np.arange(len(vocab)), np.round(noise / noise.sum() * 10_000_000).astype(np.int64))
    )

    model = SkipGramNS(len(vocab), embedding_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_history, n_pairs_per_epoch = [], []
    for _ in range(n_epochs):
        centers, contexts = make_skipgram_pairs(corpus_ids, doc_ids, counts, window, subsample_t, rng)
        n_pairs_per_epoch.append(len(centers))
        order = torch.from_numpy(rng.permutation(len(centers)))
        centers_t, contexts_t = torch.from_numpy(centers).long()[order], torch.from_numpy(contexts).long()[order]
        total_loss, n_batches = 0.0, 0
        for start in range(0, len(centers_t), batch_size):
            batch_c = centers_t[start:start + batch_size]
            batch_o = contexts_t[start:start + batch_size]
            negatives = noise_table[torch.randint(len(noise_table), (len(batch_c), n_negative))]
            loss = model(batch_c, batch_o, negatives)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        loss_history.append(total_loss / n_batches)
    embeddings = model.center.weight.detach().numpy().copy()
    return vocab, embeddings, loss_history, n_pairs_per_epoch


def most_similar(word, vocab, embeddings, k=6):
    """The k words with the highest cosine similarity to `word` (the word itself excluded): [(word, cosine)]."""
    normed = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    scores = normed @ normed[vocab[word]]
    scores[vocab[word]] = -np.inf
    inverse = {index: w for w, index in vocab.items()}
    return [(inverse[i], float(scores[i])) for i in np.argsort(-scores)[:k]]


def document_vectors(token_lists, vocab, embeddings):
    """Review vector = MEAN of the vectors of its in-vocabulary words (zero vector if it has none).

    Returns (matrix of shape (n_docs, D), n_empty) where n_empty counts reviews with no known word.
    """
    matrix = np.zeros((len(token_lists), embeddings.shape[1]), dtype=np.float32)
    n_empty = 0
    for row, tokens in enumerate(token_lists):
        known = [vocab[t] for t in tokens if t in vocab]
        if known:
            matrix[row] = embeddings[known].mean(axis=0)
        else:
            n_empty += 1
    return matrix, n_empty
