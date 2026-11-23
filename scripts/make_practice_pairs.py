"""DSI-46: write finetune/practice_pairs.csv - the PRACTICE drug-event pairs used to collect
fine-tuning data. None of these drugs may be in the Harpaz test set (checked again when collecting).

Mix on purpose:
  * pairs with a known safety story (statins + muscle damage, SGLT2 inhibitors + ketoacidosis, ...)
  * pairs with no well-known link, so the model also learns to say "no evidence"
Each pair is run at two cut-off dates (end of 2010 and end of 2016): different data at each date,
and some drugs did not exist yet in 2010, so the agents also see "no reports / no label" cases.
"""
import csv
from pathlib import Path

PAIRS = [
    ("atorvastatin", "rhabdomyolysis", "RHABDOMYOLYSIS"),
    ("simvastatin", "muscle pain", "MYALGIA"),
    ("metformin", "lactic acidosis", "LACTIC ACIDOSIS"),
    ("warfarin", "bleeding", "HAEMORRHAGE"),
    ("amiodarone", "pulmonary fibrosis", "PULMONARY FIBROSIS"),
    ("levofloxacin", "tendon rupture", "TENDON RUPTURE"),
    ("moxifloxacin", "aortic aneurysm", "AORTIC ANEURYSM"),
    ("canagliflozin", "diabetic ketoacidosis", "DIABETIC KETOACIDOSIS"),
    ("dapagliflozin", "diabetic ketoacidosis", "DIABETIC KETOACIDOSIS"),
    ("empagliflozin", "diabetic ketoacidosis", "DIABETIC KETOACIDOSIS"),
    ("pioglitazone", "bladder cancer", "BLADDER CANCER"),
    ("rosiglitazone", "heart attack", "MYOCARDIAL INFARCTION"),
    ("sitagliptin", "pancreatitis", "PANCREATITIS"),
    ("exenatide", "acute pancreatitis", "PANCREATITIS ACUTE"),
    ("varenicline", "suicidal thoughts", "SUICIDAL IDEATION"),
    ("montelukast", "depression", "DEPRESSION"),
    ("finasteride", "depression", "DEPRESSION"),
    ("isotretinoin", "depression", "DEPRESSION"),
    ("lamotrigine", "aseptic meningitis", "MENINGITIS ASEPTIC"),
    ("carbamazepine", "Stevens-Johnson syndrome", "STEVENS-JOHNSON SYNDROME"),
    ("allopurinol", "Stevens-Johnson syndrome", "STEVENS-JOHNSON SYNDROME"),
    ("abacavir", "hypersensitivity", "HYPERSENSITIVITY"),
    ("celecoxib", "heart attack", "MYOCARDIAL INFARCTION"),
    ("ibuprofen", "acute kidney injury", "ACUTE KIDNEY INJURY"),
    ("citalopram", "QT prolongation", "ELECTROCARDIOGRAM QT PROLONGED"),
    ("escitalopram", "QT prolongation", "ELECTROCARDIOGRAM QT PROLONGED"),
    ("sertraline", "serotonin syndrome", "SEROTONIN SYNDROME"),
    ("denosumab", "osteonecrosis of the jaw", "OSTEONECROSIS OF JAW"),
    ("alendronate", "femur fracture", "FEMUR FRACTURE"),
    ("zoledronic acid", "osteonecrosis of the jaw", "OSTEONECROSIS OF JAW"),
    ("natalizumab", "PML", "PROGRESSIVE MULTIFOCAL LEUKOENCEPHALOPATHY"),
    ("rituximab", "PML", "PROGRESSIVE MULTIFOCAL LEUKOENCEPHALOPATHY"),
    ("infliximab", "tuberculosis", "TUBERCULOSIS"),
    ("adalimumab", "tuberculosis", "TUBERCULOSIS"),
    ("tofacitinib", "pulmonary embolism", "PULMONARY EMBOLISM"),
    ("dabigatran", "gastrointestinal bleeding", "GASTROINTESTINAL HAEMORRHAGE"),
    ("rivaroxaban", "gastrointestinal bleeding", "GASTROINTESTINAL HAEMORRHAGE"),
    ("apixaban", "bleeding", "HAEMORRHAGE"),
    ("acetaminophen", "liver toxicity", "HEPATOTOXICITY"),
    ("propylthiouracil", "liver failure", "HEPATIC FAILURE"),
    ("metoclopramide", "tardive dyskinesia", "TARDIVE DYSKINESIA"),
    ("olanzapine", "weight gain", "WEIGHT INCREASED"),
    ("quetiapine", "weight gain", "WEIGHT INCREASED"),
    ("aripiprazole", "gambling", "GAMBLING"),
    ("pramipexole", "gambling", "GAMBLING"),
    ("codeine", "respiratory depression", "RESPIRATORY DEPRESSION"),
    # no well-known link
    ("amlodipine", "hypothyroidism", "HYPOTHYROIDISM"),
    ("metformin", "hair loss", "ALOPECIA"),
    ("levothyroxine", "rhabdomyolysis", "RHABDOMYOLYSIS"),
    ("losartan", "tinnitus", "TINNITUS"),
    ("gabapentin", "pancreatitis", "PANCREATITIS"),
    ("omeprazole", "tendon rupture", "TENDON RUPTURE"),
    ("atorvastatin", "hearing loss", "DEAFNESS"),
    ("amoxicillin", "QT prolongation", "ELECTROCARDIOGRAM QT PROLONGED"),
]
DATES = ["20101231", "20161231"]

if __name__ == "__main__":
    out = Path("finetune/practice_pairs.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["drug", "event", "event_term", "as_of"])
        for drug, event, term in PAIRS:
            for d in DATES:
                w.writerow([drug, event, term, d])
    print(f"Wrote {out}: {len(PAIRS)} pairs x {len(DATES)} dates = {len(PAIRS) * len(DATES)} rows")