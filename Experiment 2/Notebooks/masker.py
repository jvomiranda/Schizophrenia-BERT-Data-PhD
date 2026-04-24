import spacy
nlp = spacy.load("en_core_web_trf")
import pandas as pd
import re
from collections import Counter
"""This code contains several division representations (e.g., "-----") during tagging scheme due to how dense
it is, making it visually complicated to follow"""
# Standalone function that reproduces all the tagging from POS_tagger.ipynb

def mask_custom_tag_in_noun_chunks(text, target_custom_tag, nlp):
    doc = nlp(text)

    mask_token_ids = set()

    if target_custom_tag not in {"relativizer", "complementizer", "adjunctizer", "coordinator"}:

        allowed_tags = [
            "PRP", "PRP$", "WP", "WP$",
            "DT", "PDT", "WDT",
            "JJ", "JJR", "JJS",
            "NN", "NNS", "NNP", "NNPS",
            "IN", "TO", "POS", "NUM", "CD",
            "RB", "RBR", "RBS", "WRB", "VBG"
        ]

        wh_pronouns = ["whatever", "whichever", "whoever",
                       "whomever", "whenever", "wherever",
                       "however", "whatsoever", "wheresoever",
                       "whomsoever", "who", "what", "which",
                       "when", "where", "whose"]

        wh_pronouns_standalone = [
            "whatever", "whichever", "whoever",
            "whomever", "whenever", "wherever",
            "who", "what"
        ]

        quant_pronouns = [
            "something", "someone", "somebody", "nobody", "nothing",
            "anything", "anyone", "anybody", "everything", "everyone",
            "somewhere", "anywhere", "everywhere", "nowhere", "no one",
            "neither", "each", "either", "one", "none", "another",
            "several", "few", "many", "much", "more", "most", "all",
            "other", "others", "plenty", "lots", "lot", "a lot",
            "enough", "fewer", "aught", "naught", "both", "alot",
            "everybody"
        ]

        poss_pronouns_standalone = ["mine", "hers", "his", "yours", "ours", "theirs", "its"]
        no_pers_num_prons = ["WH_PRE_NOUN", "WH_PRON", "QUANT_PRON"]

        for token in doc:
            if token.lower_ in {"there", "it"} and token.dep_ == "expl":
                custom_tag = "EXPL_PRON"
                if custom_tag == target_custom_tag:
                    mask_token_ids.add(token.i)

        absorbed_tokens = set()

        # -------------------------
        # MAIN NOUN CHUNK LOOP
        # -------------------------
        for chunk in doc.noun_chunks:

            if chunk.root.tag_ == "WDT" and chunk.root.text.lower() not in wh_pronouns_standalone:
                continue

            if chunk.root.i in absorbed_tokens:
                continue

            extended_tokens = list(chunk)
            root = chunk.root

            # --- PP ATTACHMENTS ---
            for prep in root.children:
                if prep.dep_ == "prep":
                    extended_tokens.append(prep)
                    for pobj in prep.children:
                        if pobj.dep_ == "pobj":
                            extended_tokens.append(pobj)
                            for mod in pobj.children:
                                if mod.dep_ in {"amod", "compound", "det", "poss"}:
                                    extended_tokens.append(mod)
                                    if mod.dep_ == "amod":
                                        for adv in mod.children:
                                            if adv.dep_ == "advmod":
                                                extended_tokens.append(adv)

            extended_tokens = sorted(set(extended_tokens), key=lambda t: t.i)
            for tok in extended_tokens:
                absorbed_tokens.add(tok.i)

            # -------------------------
            # TOKEN-LEVEL CLASSIFICATION
            # -------------------------
            for token in extended_tokens:

                tag = token.tag_ if token.tag_ in allowed_tags else None
                if not tag:
                    continue

                custom_tag = None
                person = token.morph.get("Person")
                number = token.morph.get("Number")
                # --- Article and quantifier classification ---
                if token.text.lower() in {"some", "few", "several", "many", "all", "much", "lot", "lots", "half", "both",
                                          "plenty", "any", "enough", "every", "no", "double", "triple", "twice",
                                          "none", "most", "many", "more", "plenty",
                                          "enough", "fewer", "aught", "naught", "each", "fewest",
                                          "least"} and token.tag_ in {"DT", "JJS", "JJ", "JJR", "PDT", "NN"}:
                    custom_tag = "QUANTIFIER"

                if token.tag_ == "PDT":
                    if not custom_tag:
                        custom_tag = "INTENSITY_MOD"

                if token.text.lower() == "the":
                    custom_tag = "DEFINITE_ARTICLE"

                if token.text.lower() in {"a", "an"}:
                    custom_tag = "DET_INDEF"


                elif token.pos_ == "NUM":
                    custom_tag = "NUMERAL"

                if token.text.lower() in {"'s", "'"} and token.tag_ in {"POS"}:
                    custom_tag = "POSS_S"

                if token.tag_ == "IN":
                    custom_tag = "PREP"

                # --- Pronouns ---

                if token.pos_ == "PRON" or token.pos_ == "DET":
                    if token.dep_ != "expl":
                        if token.tag_ == "PRP$" or token.text.lower() in poss_pronouns_standalone:
                            custom_tag = "POSS_PRON"
                            if person:
                                custom_tag = f"{custom_tag}_{person[0]}_P".strip()
                            if number:
                                custom_tag = f"{custom_tag}_{number[0]}".strip()
                        if token.text.lower() in wh_pronouns:
                            if token.dep_ == "det" and token.tag_ == "WDT":
                                custom_tag = "WH_PRE_NOUN"  # "What book", "which cat"

                        if token.text.lower() in quant_pronouns:
                            custom_tag = "QUANT_PRON"  # something, someone, anyone, everyone, all, etc. standalone

                if token.pos_ == "PRON" and token.dep_ != "expl":
                    if token.morph.get("PronType") == ["Prs"]:
                        if token.tag_ == "PRP$" or token.text.lower() in poss_pronouns_standalone:
                            custom_tag = "POSS_PRON"
                        elif token.text.lower() in {
                            "himself", "herself", "itself", "themselves",
                            "myself", "ourselves", "yourself", "yourselves"
                        }:
                            custom_tag = "ANAPH_PRON"
                        else:
                            custom_tag = "PERS_PRON"

                    if token.morph.get("PronType") == ["Dem"]:
                        if token.text.lower() in {"that", "these", "this",
                                                  "those"}:  # Counts when demonstrative is a standalone
                            custom_tag = "DEM_PRON"
                    if token.text.lower() in wh_pronouns:
                        if token.tag_ == "WP":
                            custom_tag = "WH_PRON"

                    # Add grammatical features like person and number
                    if person and custom_tag not in no_pers_num_prons:
                        custom_tag = f"{custom_tag}_{person[0]}_P".strip()
                    if number and custom_tag not in no_pers_num_prons:
                        custom_tag = f"{custom_tag}_{number[0]}".strip()
                    if custom_tag == "PERS_PRON" or custom_tag == "POSS_PRON":
                        if not person and not number:
                            custom_tag = "UNK_PRON"

                elif token.text.lower() in {"that", "these", "this", "those"}:
                    custom_tag = "DEM_DET"  # Counts when demonstrative defines a noun (e.g., "those books")


                elif token.pos_ == "NOUN" and len(extended_tokens) == 1:
                    custom_tag = "BARE_NOUN"

                if tag == "TO":
                    custom_tag = "TO_INF"
                ################################
                ########### TAG NORMALIZATION ###
                #################################
                if custom_tag:
                    tag = None
                    if "1_P" in custom_tag:
                        custom_tag = "PRO_1P"
                    elif "2_P" in custom_tag:
                        custom_tag = "PRO_2P"
                    elif "3_P" in custom_tag:
                        custom_tag = "PRO_3P"

                    if custom_tag == "IN" or tag == "IN":
                        custom_tag = "PREP"

                    if custom_tag in {"WH_PRON", "WH_PRE_NOUN"}:
                        custom_tag = "WH"

                    if custom_tag in {"QUANTIFIER", "QUANT_PRON"}:
                        custom_tag = "QUANT"

                    if custom_tag == "DEFINITE_ARTICLE" or "DEM" in str(custom_tag):
                        custom_tag = "DET"

                if tag in {"JJ", "JJR", "JJS", "VBG"}:
                    custom_tag = "ADJECTIVE"

                if tag in {"RB", "RBR", "RBS"}:
                    custom_tag = "ADVERB"

                if tag in {"WRB", "WP", "WP$"}:
                    custom_tag = "WH"

                if tag in {"NN", "NNS", "NNP", "NNPS"}:
                    custom_tag = "NOUN"

                # -------------------------
                # BELOW TOKEN IS RECOGNIZED AS A REQUIRING MASKING
                # -------------------------
                if custom_tag == target_custom_tag:
                    mask_token_ids.add(token.i)

    else:
        #clause_deps = {"ccomp", "xcomp", "advcl", "acl", "relcl", "pcomp", "csubj", "csubjpass"} # Not necessary
        relativizers = {"who", "whom", "whose", "which", "that"}
        complementizers = {"that", "if", "whether"}
        adjunctizers = {"because", "when", "although", "since", "while", "after", "before", "unless", "though", "once", "whereas", "where", "until", "as"}
        coordinators = {"and", "or", "but", "nor", "yet", "so"}


        for sent in doc.sents:
          for token in sent:
              custom_tag = None
              if (token.lower_ in relativizers and token.dep_ in {"nsubj", "obj", "nmod", "poss", "dobj", "pobj", "dative"}):
                  ancestors_list = []
                  for ancestor in token.ancestors:
                    ancestors_list.append(str(ancestor.dep_))
                  if "relcl" in ancestors_list:
                    custom_tag = "relativizer"
              elif token.lower_ in complementizers:
                  if token.dep_ == "mark":
                    custom_tag = "complementizer"
                  elif token.dep_ == "advmod":
                    ancestors_list = []
                    for ancestor in token.ancestors:
                      ancestors_list.append(str(ancestor.dep_))
                    if "advcl" in ancestors_list:
                      custom_tag = "complementizer"
              elif token.lower_ in adjunctizers:
                  if token.dep_ == "mark":
                    custom_tag = "adjunctizer"
                  elif token.dep_ == "advmod":
                    ancestors_list = []
                    for ancestor in token.ancestors:
                      ancestors_list.append(str(ancestor.dep_))
                    if "advcl" in ancestors_list:
                      custom_tag = "adjunctizer"
              elif token.lower_ in coordinators and token.dep_ == "cc":
                  custom_tag = "coordinator"

              if custom_tag == target_custom_tag:
                    mask_token_ids.add(token.i)



    # MASK TEXT

    masked_text = ""

    for token in doc:
        if token.i in mask_token_ids:
            masked_text += "[MASK]" + token.whitespace_
        else:
            masked_text += token.text + token.whitespace_

    return masked_text.strip()

# Test
text = "He spoke to me and my friend. He told me that you are a bandit and a bad person. WHat do you trust? He told me of the destruction of Rome and that he liked dogs when we were together. He said he likes himself. He spoke of you. He doesn't know which book I like. Whose book is this?"

masked = mask_custom_tag_in_noun_chunks(
    text,
    target_custom_tag="PRO_1P",
    nlp=nlp
)

print(masked)

CUSTOM_TAGS = [
    "relativizer",
    "complementizer",
    "adjunctizer",
    "coordinator",
    "PRO_1P",
    "PRO_2P",
    "PRO_3P",
    "EXPL_PRON",
    "DET",
    "DET_INDEF",
    "WH",
    "NOUN",
    "BARE_NOUN",
    "ADJECTIVE",
    "ADVERB",
    "PREP",
    "NUMERAL",
    "QUANT",
    "INTENSITY_MOD",
    "TO_INF",
    "POSS_S",
]

from tqdm import tqdm



# LOAD CSV

input_csv_path = ".csv"
output_csv_path = ".csv"

df = pd.read_csv(input_csv_path)

assert "text" in df.columns, "CSV must contain a 'text' column"


# APPLY MASKING

for custom_tag in tqdm(CUSTOM_TAGS, desc="Masking custom tags"):

    col_name = f"masked_{custom_tag}"

    df[col_name] = df["text"].apply(
        lambda x: mask_custom_tag_in_noun_chunks(
            x,
            target_custom_tag=custom_tag,
            nlp=nlp
        )
    )


# SAVE OUTPUT

df.to_csv(output_csv_path, index=False)

print(f"Masked CSV saved to: {output_csv_path}")

from google.colab import files
files.download(".csv")