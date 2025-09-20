# importing the needed libraries
import pandas as pd
import math

# Defining the character vocabulary and assigning a start of the work token
alphabet_list = "abcdefghijklmnopqrstuvwxyz"
start = "#"


# Creat the language model
class Language_Model:
    # adding laplace k-smoothing and the mix of unigram/bigram probability
    def __init__(
        self, bigrams_csv, unigrams_csv=None, k=1.0, uni_weight=0.2, word=None
    ):
        self.k = k
        self.uni_weight = max(0.0, min(1.0, uni_weight))
        self.word = set(w.lower() for w in word) if word else None

        # Load the bigram count, ex, ('t','r') is assigned to count

        bigram_model = pd.read_csv(bigrams_csv)
        self.bigram = {}
        for _, r in bigram_model.iterrows():
            bigram = str(r["bigram"])
            if isinstance(bigram, str) and len(bigram) == 2:
                prev_word, cur_word = bigram[0], bigram[1]
                self.bigram[(prev_word, cur_word)] = int(r["count"])

        self.bigram_tot = {
            prev_word: sum(self.bigram.get((prev_word, c), 0) for c in alphabet_list)
            for prev_word in [start] + list(alphabet_list)
        }
        # Load the unigram count

        self.unigram = {}
        self.unigram_total = 0
        if unigrams_csv:
            unigram_model = pd.read_csv(unigrams_csv)
            for _, r in unigram_model.iterrows():
                ch = str(r["unigram"]).lower()
                cnt = int(r["count"])
                if ch in alphabet_list:
                    self.unigram[ch] = cnt
                    self.gram += cnt

    # Laplace-smoothed the probability over vocab that uses the start token
    def bigram_prob(self, prev_word, ch):
        V = len(alphabet_list) + 1
        num = self.bigram.get((prev_word, ch), 0) + self.k
        den = self.bigram_tot.get(prev_word, 0) + self.k * V
        return num / max(1e-12, den)

    # Laplace-smoothed the probability over vocab that uses the start token
    def unigram_prob(self, char):
        if self.gram == 0:
            return 1.0 / len(alphabet_list)
        num = self.unigram.get(char, 0) + self.k
        den = self.gram + self.k * len(alphabet_list)
        return num / max(1e-12, den)

    # Assigning each word with its probability
    def get_prob(self, word):
        w = str(word).lower()
        if not w or any(ch not in alphabet_list for ch in w):
            return 0.0
        if self.word is not None and w not in self.word:
            return 0.0
        p = 1.0
        prev_word = start
        lam = self.uni_weight
        for char in w:
            p_bi = self(prev_word, char)
            p_uni = self(char)
            p *= lam * p_uni + (1 - lam) * p_bi
            prev_word = char
        return max(p, 1e-15)


# Create channel model
class Noisy_Channel_Model:
    def __init__(
        self,
        additions_csv,
        deletions_csv,
        substitutions_csv,
        error_rate=0.1,
        smooth=1.0,
        transpose_mass=0.05,
    ):
        self.error_rate = error_rate
        self.smooth = smooth
        self.transpose_mass = transpose_mass
        # Insertions
        self.add = {}
        dfa = pd.read_csv(additions_csv)
        for _, r in dfa.iterrows():
            p, ch, c = str(r["prefix"]), str(r["added"]), int(r["count"])
            self.add[(p, ch)] = c
        self.add_tot = {
            p: sum(self.add.get((p, a), 0) for a in alphabet_list)
            for p in [start] + list(alphabet_list)
        }
        # Deletions
        self.delete = {}
        dfd = pd.read_csv(deletions_csv)
        for _, r in dfd.iterrows():
            p, ch, c = str(r["prefix"]), str(r["deleted"]), int(r["count"])
            self.delete[(p, ch)] = c
        self.del_tot = {
            p: sum(self.delete.get((p, a), 0) for a in alphabet_list)
            for p in [start] + list(alphabet_list)
        }
        # Substitutions
        self.sub = {}
        dfs = pd.read_csv(substitutions_csv)
        for _, r in dfs.iterrows():
            a, b, c = str(r["original"]), str(r["substituted"]), int(r["count"])
            if a != b:
                self.sub[(a, b)] = c
        self.sub_tot = {
            a: sum(self.sub.get((a, b), 0) for b in alphabet_list if b != a)
            for a in alphabet_list
        }

    # defining transposition, checking an edit between x and y
    def transpose(self, y, x):
        if len(y) != len(x):
            return False
        for i in range(len(y) - 1):
            if y[i] != x[i]:
                return (
                    y[i] == x[i + 1] and y[i + 1] == x[i] and y[i + 2 :] == x[i + 2 :]
                )
        return False

    # Check if x is equal to u
    def classify(self, x, y):
        if x == y:
            return ("none", ())
        # Insertion
        if len(x) == len(y) + 1:
            i = 0
            while i < len(y) and x[i] == y[i]:
                i += 1
            prefix = start if i == 0 else y[i - 1]
            added = x[i] if i < len(x) else x[-1]
            return ("ins", (prefix, added))
        # Deletion
        if len(y) == len(x) + 1:
            i = 0
            while i < len(x) and x[i] == y[i]:
                i += 1
            prefix = start if i == 0 else x[i - 1]
            deleted = y[i] if i < len(y) else y[-1]
            return ("del", (prefix, deleted))
        # Substitution
        diffs = [(i, (yc, xc)) for i, (yc, xc) in enumerate(zip(y, x)) if yc != xc]
        if len(diffs) == 1:
            i, (yc, xc) = diffs[0]
            return ("sub", (yc, xc))
        # Transposition
        if self.transpose(y, x):
            return ("trans", (None, None))

        return (None, None)

    # Channel probability, if no edit then 1-error rate
    def get_prob(self, noisy_x, clean_y):
        x, y = noisy_x.lower(), clean_y.lower()
        op, det = self.classify(x, y)
        if op == "none":
            return 1.0 - self.error_rate
        if op is None:
            return 1e-12

        # Get the smoothed relative frequency, then scale by error rate
        if op == "ins":
            pfx, ch = det
            num = self.add.get((pfx, ch), 0) + self.smooth
            den = self.add_tot.get(pfx, 0) + self.smooth * len(alphabet_list)
            p = num / max(1e-12, den)
        elif op == "del":
            pfx, ch = det
            num = self.delete.get((pfx, ch), 0) + self.smooth
            den = self.del_tot.get(pfx, 0) + self.smooth * len(alphabet_list)
            p = num / max(1e-12, den)
        elif op == "sub":
            a, b = det
            num = self.sub.get((a, b), 0) + self.smooth
            den = self.sub_tot.get(a, 0) + self.smooth * (len(alphabet_list) - 1)
            p = num / max(1e-12, den)
        elif op == "trans":
            p = max(1e-9, self.transpose_mass)
        else:
            p = 1e-12

        return self.error_rate * p


# This holds both the probabilistic models
class NoisyChannelModel:
    def __init__(self, language_model_data, channel_model_data):
        self.language_model = self.load_lang_model(language_model_data)
        self.channel_model = self.load_channel_model(channel_model_data)

    # Build the language model with smoothing
    def load_lang_model(self, data):
        return Language_Model(
            bigrams_csv=data["bigrams_csv"],
            unigrams_csv=data.get("unigrams_csv"),
            k=data.get("k", 1.0),
            uni_weight=data.get("uni_weight", 0.2),
            word=data.get("word"),
        )

    # Build the model with parameters
    def load_channel_model(self, data):
        return Noisy_Channel_Model(
            additions_csv=data["additions_csv"],
            deletions_csv=data["deletions_csv"],
            substitutions_csv=data["substitutions_csv"],
            error_rate=data.get("error_rate", 0.1),
            smooth=data.get("smooth", 1.0),
            transpose_mass=data.get("transpose_mass", 0.05),
        )

    # Generating the candidates
    def generate_final_candidates(self, noisy_input):
        w = noisy_input.lower()
        cands = {w}
        for i in range(len(w)):
            cands.add(w[:i] + w[i + 1 :])
        for i in range(len(w) + 1):
            for ch in alphabet_list:
                cands.add(w[:i] + ch + w[i:])
        for i in range(len(w)):
            for ch in alphabet_list:
                if ch != w[i]:
                    cands.add(w[:i] + ch + w[i + 1 :])
        for i in range(len(w) - 1):
            if w[i] != w[i + 1]:
                cands.add(w[:i] + w[i + 1] + w[i] + w[i + 2 :])
        if self.language_model.word is not None:
            cands = {c for c in cands if c in self.language_model.word}
        return cands

    # Score the values and select them
    def correct(self, noisy_input):
        final_candidates = self.generate_final_candidates(noisy_input)
        best, best_score = None, -float("inf")
        for y in final_candidates:
            channel_prob = self.channel_model.get_prob(noisy_input, y)  # P(x|y)
            language_prob = self.language_model.get_prob(y)  # P(y)
            score = channel_prob * language_prob
            if score > best_score:
                best, best_score = y, score
        return best or noisy_input.lower()
