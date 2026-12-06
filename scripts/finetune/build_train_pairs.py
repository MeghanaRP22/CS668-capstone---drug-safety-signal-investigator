"""Build the fine-tuning pair list from two public reference sets, leaving out every test drug.

    uv run --with pyreadr python scripts/finetune/build_train_pairs.py

Sources (OHDSI MethodEvaluation package, data/*.rda, saved under data/raw/ohdsi_refsets/):
  OMOP reference set (Ryan et al., Drug Saf 2013): 399 drug-outcome pairs, 4 outcomes, 165 positive / 234 negative.
  EU-ADR reference set (Coloma et al., Drug Saf 2013): 93 pairs, 10 events.

Leakage control: any pair whose drug contains, or is contained in, one of the 44 Harpaz test drugs (salts and
combinations included) is dropped, and reference.load_pair_file refuses the file if one slips through.

Each pair gets one cut-off month, drawn at random (seed 7) between January 2007 and December 2013, the same way for
positives and negatives, so the date says nothing about the answer. The pair's "anchor" is the first day of the next
month, so running with --months 0 gives a cut-off on the last day of the drawn month.

Writes data/finetune/train_pairs.csv and data/finetune/event_terms.json (MedDRA preferred terms for the events that
the Harpaz definitions do not cover).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from verisignal import reference  # noqa: E402

RAW = ROOT / "data" / "raw" / "ohdsi_refsets"
OUT = ROOT / "data" / "finetune"
SEED = 7

# Reference-set outcome -> our event name. "Anaphylaxis" reuses the Harpaz definition of the same name.
EVENTS = {
    "OMOP Acute Liver Failure 1": "Acute liver injury",
    "OMOP Acute myocardial Infarction  1": "Acute myocardial infarction",
    "OMOP Acute Renal Failure 1": "Acute kidney injury",
    "HOI Upper GI #3": "Upper gastrointestinal bleeding",
    "OMOP Aplastic Anemia 1": "Aplastic anemia",
    "Anaphylaxis #1": "Anaphylaxis",
    "Cardiac Valve Fibrosis #1": "Cardiac valve disease",
    "Leukopenia Including Neutropenia and Agranulocytosis": "Neutropenia or agranulocytosis",
    "Rhabdomyolysis #1": "Rhabdomyolysis",
    "Stevens-Johnson Syndrome #1": "Stevens-Johnson syndrome",
}

# Narrow MedDRA preferred terms for the events above that Harpaz does not define (FAERS codes reactions as PTs).
EVENT_TERMS = {
    "Acute liver injury": ["Acute hepatic failure", "Cholestatic liver injury", "Drug-induced liver injury",
                           "Hepatic failure", "Hepatic necrosis", "Hepatitis", "Hepatitis acute", "Hepatitis fulminant",
                           "Hepatocellular injury", "Hepatotoxicity", "Jaundice", "Liver injury", "Mixed liver injury"],
    "Acute myocardial infarction": ["Acute myocardial infarction", "Myocardial infarction",
                                    "Silent myocardial infarction"],
    "Acute kidney injury": ["Acute kidney injury", "Acute prerenal failure", "Renal failure", "Renal failure acute",
                            "Renal tubular necrosis"],
    "Upper gastrointestinal bleeding": ["Duodenal haemorrhage", "Duodenal ulcer haemorrhage", "Gastric haemorrhage",
                                        "Gastric ulcer haemorrhage", "Gastrointestinal haemorrhage", "Haematemesis",
                                        "Melaena", "Oesophageal haemorrhage", "Peptic ulcer haemorrhage",
                                        "Upper gastrointestinal haemorrhage"],
    "Aplastic anemia": ["Aplastic anaemia", "Bone marrow failure", "Pancytopenia"],
    "Cardiac valve disease": ["Aortic valve incompetence", "Cardiac valve disease", "Mitral valve incompetence",
                              "Tricuspid valve incompetence"],
    "Neutropenia or agranulocytosis": ["Agranulocytosis", "Febrile neutropenia", "Leukopenia", "Neutropenia",
                                       "Neutrophil count decreased", "White blood cell count decreased"],
    "Rhabdomyolysis": ["Myoglobinuria", "Rhabdomyolysis"],
    "Stevens-Johnson syndrome": ["Stevens-Johnson syndrome", "Toxic epidermal necrolysis"],
}

# Reference-set names that openFDA would not match as written.
DRUG_NAMES = {
    "estrogens, conjugated (usp)": "Conjugated estrogens",
    "regular insulin, human": "Insulin human",
    "sodium phosphate, monobasic": "Sodium phosphate",
}


def load(name: str, source: str) -> pd.DataFrame:
    df = next(iter(pyreadr.read_r(RAW / f"{name}.rda").values()))
    return pd.DataFrame({"source": source, "source_drug": df.exposureName, "source_outcome": df.outcomeName,
                         "positive": df.groundTruth.astype(int)})


def main() -> None:
    df = pd.concat([load("omopReferenceSet", "OMOP"), load("euadrReferenceSet", "EU-ADR")], ignore_index=True)
    df["drug"] = [DRUG_NAMES.get(d.lower(), d[:1].upper() + d[1:]) for d in df.source_drug]
    df["event"] = df.source_outcome.map(EVENTS)
    assert df.event.notna().all(), f"unmapped outcomes: {sorted(set(df.source_outcome[df.event.isna()]))}"
    df["test_drug"] = [reference.shares_test_drug(d) for d in df.drug]
    dropped = df[df.test_drug.notna()]
    df = df[df.test_drug.isna()]
    # Pairs in both sets agree on the answer; keep one row and name both sources.
    df = (df.groupby(["drug", "event"], as_index=False)
            .agg(positive=("positive", "first"), n_truth=("positive", "nunique"),
                 source=("source", lambda s: "+".join(sorted(set(s)))),
                 source_drug=("source_drug", "first"), source_outcome=("source_outcome", "first")))
    assert (df.n_truth == 1).all(), "a pair has conflicting answers in the two sets"
    df = df.drop(columns="n_truth").sort_values(["drug", "event"]).reset_index(drop=True)

    rng = random.Random(SEED)
    months = [(y, m) for y in range(2007, 2014) for m in range(1, 13)]
    anchors = []
    for _ in range(len(df)):
        y, m = rng.choice(months)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)  # first day of the month after the drawn cut-off month
        anchors.append(f"{y}-{m:02d}-01")
    df["anchor"] = anchors
    # Random row order, so a teacher run stopped part-way still covers drugs and events evenly.
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["drug", "event", "positive", "anchor", "source", "source_drug", "source_outcome"]
    df[cols].to_csv(OUT / "train_pairs.csv", index=False)
    (OUT / "event_terms.json").write_text(json.dumps(EVENT_TERMS, indent=1) + "\n")

    print(f"dropped {len(dropped)} rows sharing a test drug: "
          f"{', '.join(sorted(set(dropped.source_drug.str.lower())))}")
    print(f"{len(df)} training pairs ({df.positive.sum()} positive, {(1 - df.positive).sum()} negative), "
          f"{df.drug.nunique()} drugs, {df.event.nunique()} events")
    print(df.groupby(["event", "positive"]).size().unstack(fill_value=0).to_string())
    print(f"wrote {OUT / 'train_pairs.csv'} and {OUT / 'event_terms.json'}")


if __name__ == "__main__":
    main()
