# book/text_prep.py
"""Text normalization pipeline for IMDB reviews (standard library `re` only).

Every step is a pure function (str -> str) that learns nothing from data, so applying it to the
test set cannot leak information. Regexes are compiled once, here, because the pipeline runs on
about 25k reviews x 6 steps.
"""
import re

# --- thresholds for rating tokens (fixed by convention on a 10-point scale, never tuned on labels)
RATING_LOW_MAX = 4      # x <= 4          -> ratinglow
RATING_HIGH_MIN = 7     # x >= 7          -> ratinghigh ; 4 < x < 7 -> ratingmid

# --- regex constants
# A tag starts with "<" glued to a letter or "/", so "< $600" is not a tag.
HTML_TAG_PATTERN = re.compile(r"</?[a-z][a-z0-9]*\b[^<>]*>")
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+")
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# "@" must start a token and be followed by a letter: "f@ck" is not a mention.
MENTION_PATTERN = re.compile(r"(?<!\S)@[a-z_]\w*")
# "#" must start a token and be followed by a letter: "#1" is not a hashtag.
HASHTAG_PATTERN = re.compile(r"(?<!\S)#[a-z]\w*")
# "x/10", "7.5/10", "8 / 10"; not preceded by a digit/dot/slash, not followed by a digit/slash (dates).
RATING_PATTERN = re.compile(r"(?<![\d./])(\d{1,2}(?:\.\d+)?)\s*/\s*10(?![\d/])")
NON_LETTER_PATTERN = re.compile(r"[^a-z\s']")          # digits, punctuation, symbols (apostrophe handled apart)
LONE_APOSTROPHE_PATTERN = re.compile(r"(?<![a-z])'|'(?![a-z])")  # keep ' only between two letters
WHITESPACE_PATTERN = re.compile(r"\s+")


def lowercase(text):
    """Convert to lowercase so 'Movie' and 'movie' are one word."""
    return text.lower()


def remove_html(text):
    """Replace HTML tags by ONE space (not ''), so 'end.<br /><br />The' does not glue into 'end.The'.

    Condition: '<' must be followed by a letter or '/', so a plain '< $600' is kept.
    """
    return HTML_TAG_PATTERN.sub(" ", text)


def remove_urls(text):
    """Remove URLs (http(s)://..., www....) and e-mail addresses (most '@' in IMDB are e-mails)."""
    text = URL_PATTERN.sub(" ", text)
    return EMAIL_PATTERN.sub(" ", text)


def remove_mentions_hashtags(text):
    """Remove @mention and #hashtag. Strict: the symbol starts a token and is followed by a letter."""
    text = MENTION_PATTERN.sub(" ", text)
    return HASHTAG_PATTERN.sub(" ", text)


def _rating_token(match):
    score = float(match.group(1))
    if score > 10:  # not a valid score on a 10-point scale: leave it for the digit-removal rule
        return match.group(0)
    if score <= RATING_LOW_MAX:
        return " ratinglow "
    if score >= RATING_HIGH_MIN:
        return " ratinghigh "
    return " ratingmid "


def remove_special_chars_numbers(text):
    """Remove digits and special characters, with three conditions.

    1. 'x/10' scores become a word token (ratinglow / ratingmid / ratinghigh) BEFORE digits go.
    2. An apostrophe is kept only between two letters ("don't", "it's").
    3. Every other digit/symbol (including '!' and '?') becomes a space.
    """
    text = RATING_PATTERN.sub(_rating_token, text)
    text = NON_LETTER_PATTERN.sub(" ", text)
    return LONE_APOSTROPHE_PATTERN.sub(" ", text)


def normalize_whitespace(text):
    """Collapse any run of whitespace into one space and strip both ends."""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


NORMALIZATION_STEPS = [
    ("lowercase", lowercase),
    ("remove_html", remove_html),
    ("remove_urls", remove_urls),
    ("remove_mentions_hashtags", remove_mentions_hashtags),
    ("remove_special_chars_numbers", remove_special_chars_numbers),
    ("normalize_whitespace", normalize_whitespace),
]


def normalize_text(text, steps=NORMALIZATION_STEPS):
    """Apply the steps in order (the output of step k is the input of step k+1)."""
    for _, step_function in steps:
        text = step_function(text)
    return text


# ======================================================================================
# Tokenization helpers (step 13). Added after the normalization code above; nothing above changed.
# nltk / tokenizers are imported inside the functions so importing this module stays light.
# ======================================================================================

# Sentence-level tokenization needs sentence-ending punctuation (. ! ?), which step 5 of the full
# pipeline deletes. So sentence-level uses this "light" version: same steps, minus step 5.
LIGHT_NORMALIZATION_STEPS = [
    (name, function) for name, function in NORMALIZATION_STEPS if name != "remove_special_chars_numbers"
]


def word_tokens(text):
    """Word-level tokens with NLTK's Treebank-style word_tokenize ("don't" -> "do", "n't")."""
    from nltk.tokenize import word_tokenize
    return word_tokenize(text)


def sentence_tokens(text):
    """Sentence-level tokens with NLTK's Punkt sentence splitter (each sentence is one token)."""
    from nltk.tokenize import sent_tokenize
    return sent_tokenize(text)


def char_tokens(text):
    """Character-level tokens: every character, spaces included (spaces mark word boundaries)."""
    return list(text)


def train_bpe(texts, vocab_size, unk_token="[UNK]"):
    """Train a BPE tokenizer (HuggingFace `tokenizers`) on `texts` (pass TRAIN texts only)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tokenizer = Tokenizer(models.BPE(unk_token=unk_token))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()   # splits on \w+|[^\w\s]+ before merging
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[unk_token], show_progress=False)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def vocab_and_oov(train_token_lists, test_token_lists, vocab=None):
    """Vocabulary size, OOV rates and sequence length for one tokenization strategy.

    vocab=None -> vocabulary = distinct tokens of the TRAIN lists. Pass a set to use a restricted
    vocabulary. OOV and length are measured on the TEST lists only.
    OOV by token counts occurrences; OOV by type counts distinct test tokens.
    """
    if vocab is None:
        vocab = {token for tokens in train_token_lists for token in tokens}
    n_tokens = n_oov_tokens = 0
    test_types = set()
    lengths = []
    for tokens in test_token_lists:
        lengths.append(len(tokens))
        n_tokens += len(tokens)
        n_oov_tokens += sum(token not in vocab for token in tokens)
        test_types.update(tokens)
    n_oov_types = sum(token not in vocab for token in test_types)
    lengths = sorted(lengths)
    middle = len(lengths) // 2
    median_len = lengths[middle] if len(lengths) % 2 else (lengths[middle - 1] + lengths[middle]) / 2
    return {
        "vocab_size": len(vocab),
        "oov_token_rate": n_oov_tokens / n_tokens if n_tokens else 0.0,
        "oov_type_rate": n_oov_types / len(test_types) if test_types else 0.0,
        "mean_len": n_tokens / len(lengths),
        "median_len": median_len,
    }


# ======================================================================================
# Stop-word helpers (step 14). Added after the tokenization code above; nothing above changed.
# ======================================================================================

# Negation subset of NLTK's English stop-word list: "no", "nor", "not", every "...n't" form, and the
# fragments ("don", "didn", ...) that appear in the list next to their "...n't" form. Fixed by rule,
# never learned from data. Explicit set so the notebook can print it.
NEGATION_WORDS = frozenset({
    "no", "nor", "not",
    "aren't", "couldn't", "didn't", "doesn't", "don't", "hadn't", "hasn't", "haven't", "isn't",
    "mightn't", "mustn't", "needn't", "shan't", "shouldn't", "wasn't", "weren't", "won't", "wouldn't",
    "aren", "couldn", "didn", "doesn", "don", "hadn", "hasn", "haven", "isn", "mightn", "mustn",
    "needn", "shan", "shouldn", "wasn", "weren", "won", "wouldn",
})


def get_stopword_variants():
    """Three fixed stop-word sets: nothing removed, NLTK English list, NLTK list minus negations.

    Needs the NLTK 'stopwords' corpus (nltk.download("stopwords")).
    """
    from nltk.corpus import stopwords
    nltk_stopwords = set(stopwords.words("english"))
    return {
        "none": set(),
        "nltk": nltk_stopwords,
        "nltk_keep_negation": nltk_stopwords - NEGATION_WORDS,
    }


def remove_stopwords(tokens, stopword_set):
    """Keep the tokens that are not in `stopword_set` (tokens are already lowercase)."""
    return [token for token in tokens if token not in stopword_set]


def identity_analyzer(tokens):
    """Analyzer for CountVectorizer when the documents are already token lists (picklable, unlike a lambda)."""
    return tokens


# ======================================================================================
# Stemming / lemmatization helpers (step 15). Added after the stop-word code above; nothing above changed.
# ======================================================================================

def penn_to_wordnet(tag):
    """Map a Penn Treebank POS tag to a WordNet POS letter: J* -> adjective, V* -> verb, R* -> adverb, else noun."""
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("R"):
        return "r"
    return "n"


def lemmatize_with_pos(tokens):
    """WordNet lemmas of a FULL token list (the tagger needs the sentence context). Same length as `tokens`.

    Needs the NLTK resources 'wordnet', 'omw-1.4' and 'averaged_perceptron_tagger_eng'.
    """
    import nltk
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(token, penn_to_wordnet(tag)) for token, tag in nltk.pos_tag(tokens)]


def build_root_map(vocab, root_fn):
    """Map every word of `vocab` to its root: {word: root_fn(word)}."""
    return {word: root_fn(word) for word in vocab}


def collision_stats(root_map):
    """Collision rate of a word -> root map (the definition of the assignment).

    collision_rate = share of distinct words that share their root with at least one OTHER word.
    vocab_reduction = 1 - (number of distinct roots / number of distinct words).
    largest_groups = the 5 roots with the most words: list of (root, group size, up to 8 example words).
    """
    groups = {}
    for word, root in root_map.items():
        groups.setdefault(root, []).append(word)
    n_words, n_roots = len(root_map), len(groups)
    n_colliding = sum(len(words) for words in groups.values() if len(words) > 1)
    largest = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))[:5]
    return {
        "collision_rate": n_colliding / n_words if n_words else 0.0,
        "vocab_reduction": 1 - n_roots / n_words if n_words else 0.0,
        "n_words": n_words,
        "n_roots": n_roots,
        "largest_groups": [(root, len(words), sorted(words)[:8]) for root, words in largest],
    }


# ======================================================================================
# Vectorization helpers (step 16). Added after the stemming code above; nothing above changed.
# ======================================================================================

class NgramAnalyzer:
    """Analyzer for TfidfVectorizer when documents are token lists: all n-grams of length 1..n.

    A class (not a closure) so the fitted vectorizer can be pickled. n-grams are joined by a space,
    e.g. NgramAnalyzer(2)(["a", "b", "c"]) = ["a", "b", "c", "a b", "b c"].
    """

    def __init__(self, n):
        self.n = n

    def __call__(self, tokens):
        grams = list(tokens)  # unigrams first
        for length in range(2, self.n + 1):
            grams.extend(" ".join(tokens[i:i + length]) for i in range(len(tokens) - length + 1))
        return grams


# ======================================================================================
# Sampling helper (step 17). Added after the vectorization code above; nothing above changed.
# ======================================================================================

def stratified_eval_sample(labels, n_per_class, random_state, classes=("neg", "pos")):
    """Sorted indices of a class-balanced random sample (`n_per_class` per class, no replacement).

    Same recipe as the evaluation sample of chapter 6: one default_rng(random_state), classes drawn
    in the order given. Depends on labels only, so it learns nothing from the text.
    """
    import numpy as np
    labels = np.asarray(labels)
    rng = np.random.default_rng(random_state)
    return np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == label), size=n_per_class, replace=False)
        for label in classes
    ]))
