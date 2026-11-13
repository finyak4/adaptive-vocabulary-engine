import Levenshtein
import spacy
from unidecode import unidecode
from wordfreq import zipf_frequency

nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
texts = [
    "I need to figure it out by tomorrow. The dog ran away.",
    "He deposited money in the bank. Then he gave up.",
]
lt = """Tom did play hookey, and he had a very good time. He got
back home barely in season to help Jim, the small colored
boy, saw next-day’s wood and split the kindlings before supper — at least he was there in time to tell his adventures to
Jim while Jim did three-fourths of the work. Tom’s younger brother (or rather half-brother) Sid was already through
with his part of the work (picking up chips), for he was a
quiet boy, and had no adventurous, troublesome ways.
While Tom was eating his supper, and stealing sugar as
opportunity offered, Aunt Polly asked him questions that
were full of guile, and very deep — for she wanted to trap
him into damaging revealments. Like many other simple-hearted souls, it was her pet vanity to believe she was
endowed with a talent for dark and mysterious diplomacy,
and she loved to contemplate her most transparent devices
as marvels of low cunning. Said she:
‘Tom, it was middling warm in school, warn’t it?’
‘Yes’m.’
‘Powerful warm, warn’t it?’
‘Yes’m.’
‘Didn’t you want to go in a-swimming, Tom?’
A bit of a scare shot through Tom — a touch of uncomfortable suspicion. He searched Aunt Polly’s face, but it told
him nothing. So he said:"""

lt2 = """
Yesterday, I woke up early because I needed to carry out an important project at work. After breakfast, I looked over my notes and came across an interesting article that gave me a new idea. I decided to write down some key points before heading to the office. When I arrived, my colleague asked me to look into a problem with our software. We worked together to figure out what was wrong and finally came up with a solution. During the meeting, our manager asked us to bring up a few additional concerns. Although the task was challenging, we managed to get through everything before the deadline. At the end of the day, I put off my other tasks until the next morning and went home feeling satisfied.
"""
texts = [
    "I need to figure it out by tomorrow. The dog ran away.",
    "He deposited money in the bank. Then he gave up.",
    lt,
    lt2,
]

nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])


def extract_vocabulary_complete(texts):
    results = []

    for doc in nlp.pipe(texts, batch_size=50):
        doc_vocab = set()
        multi_word_tokens = set()

        for token in doc:
            if token.pos_ == "VERB":
                # Find attached particles (prt) and prepositions (prep)
                particles = [child for child in token.children if child.dep_ == "prt"]
                prepositions = [
                    child for child in token.children if child.dep_ == "prep"
                ]

                # 1. Handle 3-part phrasal verbs (e.g., "come up with")
                if particles and prepositions:
                    # We just take the first particle and first preposition for simplicity
                    lemma = (
                        f"{token.lemma_} {particles[0].lemma_} {prepositions[0].lemma_}"
                    )
                    doc_vocab.add((lemma, "PHRASAL_VERB"))
                    multi_word_tokens.update([token, particles[0], prepositions[0]])

                # 2. Handle standard Verb + Particle (e.g., "wake up")
                elif particles:
                    lemma = f"{token.lemma_} {particles[0].lemma_}"
                    doc_vocab.add((lemma, "PHRASAL_VERB"))
                    multi_word_tokens.update([token, particles[0]])

                # 3. Handle Verb + Preposition Candidates (e.g., "look into", "come across")
                elif prepositions:
                    lemma = f"{token.lemma_} {prepositions[0].lemma_}"
                    doc_vocab.add((lemma, "PREP_VERB_CANDIDATE"))

        for token in doc:
            if (
                token.is_punct
                or token.is_space
                or token.like_num
                or token.pos_ == "PROPN"
                or token in multi_word_tokens
            ):
                continue

            if token.dep_ == "prt":
                continue

            doc_vocab.add((token.lemma_, token.pos_))

        results.append(list(doc_vocab))

    return results


# extracted = extract_vocabulary_complete(texts)

# for word, pos in extracted[3]:
#     if pos == "PREP_VERB_CANDIDATE" or pos == "PHRASAL_VERB":
#         print(f"- {word} ({pos})")

# print(unidecode("українська"))
input1 = "cryptography"
input2 = "криптографія"
input3 = "kryptografia"

dist_calc = Levenshtein.ratio(unidecode(input1), unidecode(input2))

print(f"The Levenshtein distance between {input1} and {input2} is : {dist_calc}")

dist_calc2 = Levenshtein.ratio(unidecode(input1), unidecode(input3))

print(f"The Levenshtein distance between {input1} and {input3} is : {dist_calc2}")

print(zipf_frequency(input1, "en"))
print("-----------")
print(zipf_frequency(input2, "uk"))
print("-----------")
print(zipf_frequency(input3, "pl"))
