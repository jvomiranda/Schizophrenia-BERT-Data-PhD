"""
This code was originally developed for Google Colab. As such, it includes
commands specific to Colab (e.g., "!pip install" for dependencies that are not inherent to its virtual environments).

However, the code can be easily adapted to run in a local environment via minor adjustments.
"""
"""This code contains several division representations (e.g., "-----") during tagging scheme due to how dense
it is, making it visually complicated to follow"""
!pip install -U spacy transformers
!python -m spacy download en_core_web_trf

import spacy
nlp = spacy.load("en_core_web_trf")
from google.colab import files
import pandas as pd
import re
from collections import Counter

uploaded = files.upload()
# Files uploaded for processing are included in Experiment 1 folders (e.g., datasets)

# Function to annotate noun chunks

def get_noun_chunk_details(doc):
    noun_chunks_info = []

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
                   "however", "whatsoever", "wheresoever","whomsoever", "who",
                   "what", "which", "when", "where", "whose"]
    wh_pronouns_standalone = ["whatever", "whichever", "whoever", "whomever", "whenever", "wherever", "who", "what"] # can often be standalone arguments

    quant_pronouns = ["something", "someone", "somebody", "nobody", "nothing",
                      "anything", "anyone", "anybody", "everything", "everyone",
                      "somewhere", "anywhere", "everywhere", "nowhere", "no one",
                      "neither", "each", "either", "one", "none", "another",
                      "several", "few", "many", "much", "more", "most", "all",
                      "other", "others", "plenty", "lots", "lot", "a lot",
                      "enough", "fewer", "aught", "naught", "all", "both", "alot",
                      "everybody"] # possible standalone subjects

    poss_pronouns_standalone = ["mine", "hers", "his", "yours", "ours",
                                "theirs", "its"]
    no_pers_num_prons = ["WH_PRE_NOUN", "WH_PRON", "QUANT_PRON"]

    # Handle expletive "there" / "it"
    # This has to be outside of the main loop because noun chunks does not recognize expletives as part of chunks
    for token in doc:
        if token.lower_ in {"there", "it"} and token.dep_ == "expl":
            noun_chunks_info.append({
                "noun_chunk": token.text,
                "details": [{
                    "text": token.text,
                    "tag": None,
                    "custom_tag": "EXPL_PRON",
                    "person": None,
                    "number": None,
                }],
            })

    absorbed_tokens = set()
    # --- MAIN NOUN CHUNK LOOP ---
    for chunk in doc.noun_chunks:
        if chunk.root.tag_ == "WDT" and chunk.root.text.lower() not in wh_pronouns_standalone:
            continue

        # Skip chunks whose root was absorbed into a larger expanded NP
        if chunk.root.i in absorbed_tokens:
            continue
        extended_tokens = list(chunk)

        root = chunk.root

        # --- PP ATTACHMENTS (UD style) ---
        for prep in root.children:

            if prep.dep_ == "prep":

                extended_tokens.append(prep)

                # Add its prepositions (case markers)
                for pobj in prep.children:
                    if pobj.dep_ == "pobj":
                        extended_tokens.append(pobj)

                    # Inlcude modifiers of the pobj
                    for mod in pobj.children:
                      if mod.dep_ in {"amod", "compound", "det", "poss"}:
                        extended_tokens.append(mod)
                        if mod.dep_ == "amod":
                            for adv in mod.children:
                                if adv.dep_ == "advmod":
                                    extended_tokens.append(adv)

        # --- DETACHED NOUN CHUNKS ---
        # Remove duplicates & sort by token index order
        extended_tokens = sorted(set(extended_tokens), key=lambda t: t.i)
        for tok in extended_tokens:
          absorbed_tokens.add(tok.i)

        # ----------------------
        # PROCESS EACH TOKEN
        # ----------------------
        details = []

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
                                        "enough", "fewer", "aught", "naught", "each", "fewest", "least"} and token.tag_ in {"DT", "JJS", "JJ", "JJR", "PDT", "NN"}:
                custom_tag = "QUANTIFIER"

            if token.tag_ == "PDT":
                if not custom_tag:
                    custom_tag = "INTENSITY_MOD"

            if token.text.lower() == "the":
                custom_tag = "DEFINITE_ARTICLE"


            if token.text.lower() in {"a", "an"}:
                custom_tag = "INDEFINITE_ARTICLE"


            elif token.pos_ == "NUM":
                custom_tag = "NUMERAL"

            if token.text.lower() in {"'s", "'"} and token.tag_ in {"POS"}:
                custom_tag = "POSS_S"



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
                            custom_tag = "WH_PRE_NOUN" # "What book", "which cat"


                    if token.text.lower() in quant_pronouns:
                        custom_tag = "QUANT_PRON" #something, someone, anyone, everyone, all, etc. standalone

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
                    if token.text.lower() in {"that", "these", "this", "those"}: # Counts when demonstrative is a standalone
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
                custom_tag = "DEM_DET" # Counts when demonstrative defines a noun (e.g., "those books")


            elif token.pos_ == "NOUN" and len(extended_tokens) == 1:
                custom_tag = "BARE_NOUN"

            if custom_tag:
                tag = None

            details.append({
                "text": token.text,
                "tag": tag,
                "custom_tag": custom_tag,
                "person": person[0] if person else None,
                "number": number[0] if number else None,
            })

        # ----- Final NP classification -----

        noun_chunks_info.append({
            "noun_chunk": " ".join(tok.text for tok in extended_tokens),
            "details": details,
        })

    return noun_chunks_info

# Function to annotate sentential domain
def get_sentence_embedding_and_connectives(sent):
    clause_deps = {"ccomp", "xcomp", "advcl", "acl", "relcl", "pcomp", "csubj", "csubjpass"}
    relativizers = {"who", "whom", "whose", "which", "that"}
    complementizers = {"that", "if", "whether"}
    adjunctizers = {"because", "when", "although", "since", "while", "after", "before", "unless", "though", "once", "whereas", "where", "until", "as"}
    coordinators = {"and", "or", "but", "nor", "yet", "so"}

    def clause_depth(token):
        max_child_depth = 0
        for child in token.children:
            child_depth = clause_depth(child)
            if child.dep_ in clause_deps and child.pos_ in {"VERB", "AUX"}:
                # count as embedded clause
                child_depth += 1
            max_child_depth = max(max_child_depth, child_depth)
        return max_child_depth

    def inf_coord_clause_depth(sent):
        depth = 0
        for token in sent:
          if token.dep_ == "conj" and "VERB" in token.pos_:
              depth += 1
        return depth


    rel_count = comp_count = adj_count = coord_count = acl_count = vbg_count = 0
    for token in sent:
        if (token.lower_ in relativizers and token.dep_ in {"nsubj", "obj", "nmod", "poss", "dobj", "pobj", "dative"}):
            ancestors_list = []
            for ancestor in token.ancestors:
              ancestors_list.append(str(ancestor.dep_))
            if "relcl" in ancestors_list:
              rel_count += 1
        elif token.lower_ in complementizers:
            if token.dep_ == "mark":
              comp_count += 1
            elif token.dep_ == "advmod":
              ancestors_list = []
              for ancestor in token.ancestors:
                ancestors_list.append(str(ancestor.dep_))
              if "advcl" in ancestors_list:
                comp_count += 1
        elif token.lower_ in adjunctizers:
            if token.dep_ == "mark":
              adj_count += 1
            elif token.dep_ == "advmod":
              ancestors_list = []
              for ancestor in token.ancestors:
                ancestors_list.append(str(ancestor.dep_))
              if "advcl" in ancestors_list:
                adj_count += 1
        elif token.lower_ in coordinators and token.dep_ == "cc":
            coord_count += 1
        elif token.dep_ == "acl":
            acl_count += 1
        elif token.tag_ == "VBG":
            vbg_count += 1

    return {
        "text": sent.text,
        "embedding_depth_1": clause_depth(sent.root),
        "sent_coordinations": inf_coord_clause_depth(sent),
        "relativizers": rel_count,
        "complementizers": comp_count,
        "adjunctizers": adj_count,
        "coordinators": coord_count,
        "reduced_relative": acl_count,
        "gerundive": vbg_count
    }

# Application function
def analyze_text(text):
    if isinstance(text, str):
        text = text.strip()
    doc = nlp(text)
    results = []
    for sent in doc.sents:
        sent_info = get_sentence_embedding_and_connectives(sent)
        noun_chunk_info = get_noun_chunk_details(sent)
        results.append({
            **sent_info,
            "noun_chunks": noun_chunk_info
        })
    return results

# Test
text_test = """
The boy that desired to play football and to swim fell before studying
"""
analysis_test = analyze_text(text_test)
analysis_test

input_csv = r".csv"
df = pd.read_csv(input_csv)

# Process only the first 5 rows
for idx, row in df.head(5).iterrows():
    text = row["text"]
    analysis = analyze_text(text)
    print(f"Row {idx} analysis:", analysis)

# CSV RUNNER FUNCTION

def analyze_dataframe(input_csv, output_csv):
    df = pd.read_csv(input_csv)
    rows = []

    for idx, row in df.iterrows():
        text = row["text"]
        analysis = analyze_text(text)

        # Aggregate counts
        tag_counter = Counter()
        custom_counter = Counter()
        depths1 = []
        sent_coordinations = []
        rels = comps = adjs = coords = acls = vbgs = 0


        for sent in analysis:
            #print(sent) # Unhash to see sentence infos
            depths1.append(sent["embedding_depth_1"])
            sent_coordinations.append(sent["sent_coordinations"])
            rels += sent["relativizers"]
            comps += sent["complementizers"]
            adjs += sent["adjunctizers"]
            coords += sent["coordinators"]
            acls += sent["reduced_relative"]
            vbgs += sent["gerundive"]

            for chunk in sent["noun_chunks"]:
                #print(chunk) # Unhash to see DP infos

                # Count tags and custom tags
                for token in chunk["details"]:
                    if token["tag"]:
                        tag_counter[token["tag"]] += 1
                    if token["custom_tag"]:
                        custom_counter[token["custom_tag"]] += 1

        num_sentences = len(analysis)

        # Start with the original columns for this row
        result_row = row.to_dict()

        # Add new analysis columns
        result_row.update({
            "num_sentences": num_sentences,
            "embedding_depth_1": sum(depths1),
            "sent_coordinations": sum(sent_coordinations),
            "relativizers": rels,
            "complementizers": comps,
            "adjunctizers": adjs,
            "coordinators": coords,
            "reduced_relatives": acls,
            "gerundives": vbgs

        })

        # Add all tag/custom_tag counts
        for tag, count in tag_counter.items():
            result_row[f"{tag}"] = count
        for ctag, count in custom_counter.items():
            result_row[f"{ctag}"] = count

        rows.append(result_row)

    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Analysis complete. Saved to {output_csv}")

# RUN CSV
analyze_dataframe(".csv", "output_analysis.csv")

files.download("output_analysis.csv")

# Code to normalize every POS frequency by word count
import pandas as pd
from google.colab import files


# CONFIG
input_csv = ".csv"
output_csv = ".csv"
word_count_col = "word_count"

# LOAD FILE
df = pd.read_csv(input_csv)

# CHECK THAT "word_count" EXISTS
if word_count_col not in df.columns:
    raise ValueError(f'The input CSV does not contain a "{word_count_col}" column.')

# LOOP FROM 15th COLUMN TO LAST
# Check if POS tags start from 15th Column before running
start_col_index = df.columns.get_loc("word_count") + 1

for i in range(start_col_index, len(df.columns)):
    col_name = df.columns[i]

    # Name of new column
    new_col_name = f"N_{col_name}"

    # Division
    df[new_col_name] = df[col_name] / df[word_count_col]

# SAVE RESULT
df.to_csv(output_csv, index=False)

print(f"Done! New CSV saved as {output_csv}")
files.download(output_csv)

# Function to fill empty POS ratios with the value of 0 (zero)
import pandas as pd
from google.colab import files

# INPUT AND OUTPUT FILES
input_file = "csv"
output_file = ".csv"

# LOAD CSV
df = pd.read_csv(input_file)

# DENTIFY COLUMNS WORD_COUNT TO LAST
start_col_index = df.columns.get_loc("word_count") + 1
cols_to_fix = df.columns[start_col_index:]

# REPLACE EMPTY/NaN VALUES WITH 0
df[cols_to_fix] = df[cols_to_fix].fillna(0)

# Also replace actual empty strings with 0
df[cols_to_fix] = df[cols_to_fix].replace("", 0)

# SAVE CLEANED CSV
df.to_csv(output_file, index=False)

print(f"Fixed file saved as: {output_file}")

files.download(output_file)