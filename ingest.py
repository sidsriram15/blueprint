import pandas as pd
import traceback

try:
    yc = pd.read_csv("Y_Combinator_Companies_2012_2024.csv")
    yc_clean = yc[["name", "one_liner", "long_description", "industry", "status"]].copy()
    yc_clean["source"] = "yc"
    yc_clean["description"] = yc_clean["one_liner"].fillna("") + " " + yc_clean["long_description"].fillna("")
    yc_clean = yc_clean[["name", "description", "industry", "source"]].rename(columns={"industry": "category"})
    print("YC done:", len(yc_clean))

    ph = pd.concat([pd.read_csv(f) for f in ["2020.csv", "2021.csv", "2022.csv"]])
    ph_clean = ph[["ProductName", "TagLine", "Topic"]].copy()
    ph_clean["source"] = "producthunt"
    ph_clean = ph_clean.rename(columns={"ProductName": "name", "TagLine": "description", "Topic": "category"})
    print("PH done:", len(ph_clean))

    df = pd.concat([yc_clean, ph_clean], ignore_index=True)
    df = df.dropna(subset=["description"])
    df = df[df["description"].str.strip() != ""]
    print(f"Total startups: {len(df)}")
    df.to_csv("startups.csv", index=False)
    print("startups.csv saved!")

except Exception as e:
    traceback.print_exc()