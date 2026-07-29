import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, ".")

from modules.drug_detection import analyze_prescription

tests = [
    "Tab. Augmentin 625 BD for 5 days",
    "Tab. Allegra 120mg OD",
    "Tab. Warfarin 20mg OD",
    "Metformin 500mg twice daily",
    "XYZ Unknown Drug 999mg BD",
    "Tab. Augmentin 675mg BD",
]

for text in tests:
    print(f"\nInput: {text}")
    result = analyze_prescription(text)
    if result["drugs_found"]:
        d = result["drugs_found"][0]
        print(f"  Drug:      {d['name_as_written']}  (source={d['detection_source']}, conf={d['confidence']})")
        print(f"  DB name:   {d['original_db_name']}")
        print(f"  Strength:  {d['strength']}")
        print(f"  Known:     {d['known_strengths_in_db']}")
        print(f"  StrValid:  {d['strength_validation']['status']} — {d['strength_validation']['message']}")
        print(f"  Frequency: {d['frequency']}")
        print(f"  Flags:     {d['flags']}")
        for ev in d["evidence"]:
            print(f"  Evidence:  {ev}")
    else:
        print("  No drugs found in this line.")
    print(f"  Overall:   {result['overall_status']} — {result['recommendation']}")
