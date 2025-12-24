from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd

class AprioriSkillRecommender:
    def __init__(self, csv_file):
        self.df = pd.read_csv(csv_file)

        # -------------------------------
        # Clean and preprocess data
        # -------------------------------
        cols_to_keep = ["Skills", "Category", "Sub-Category"]
        self.df = self.df[cols_to_keep].dropna(subset=["Skills"])
        self.df["Skills"] = self.df["Skills"].str.lower().str.replace('[^a-z, ]', '', regex=True)
        self.df["Skill_List"] = self.df["Skills"].apply(lambda x: [s.strip() for s in x.split(",") if s.strip() != ""])
        self.df["Skill_List"] = self.df["Skill_List"].apply(lambda x: list(set(x)))

        # One-hot encoding
        all_skills = sorted({skill for skills in self.df["Skill_List"] for skill in skills})
        oht = pd.DataFrame(0, index=self.df.index, columns=all_skills)
        for idx, skills in self.df["Skill_List"].items():
            oht.loc[idx, skills] = 1
        self.transactions = oht

        # -------------------------------
        # Run Apriori
        # -------------------------------
        self.frequent_itemsets = apriori(oht, min_support=0.02, use_colnames=True)

        # Generate association rules
        self.rules = association_rules(self.frequent_itemsets, metric="lift", min_threshold=1.0)

        # Save rules to CSV
        self.rules.to_csv("course_rules.csv", index=False)
        print("✅ Apriori rules saved to course_rules.csv")

    # -------------------------------
    # Recommend skills based on known skills
    # -------------------------------
    def recommend_skills(self, known_skills, min_confidence=0.1):
        # clean known skills
        known_skills = [s.lower().strip() for s in known_skills if s.strip() != ""]
        recommendations = set()

        for _, row in self.rules.iterrows():
            antecedents = list(row['antecedents'])
            consequents = list(row['consequents'])

            # PARTIAL MATCH (this is the key fix)
            for a in antecedents:
                for ks in known_skills:
                    if a in ks or ks in a:
                        if row['confidence'] >= min_confidence:
                            for c in consequents:
                                if c not in ks:
                                    recommendations.add(c)

        return list(recommendations)


    # -------------------------------
    # Get frequent skills
    # -------------------------------
    def get_frequent_skills(self, min_length=1, top_n=10):
        frequent = self.frequent_itemsets.copy()
        frequent["length"] = frequent["itemsets"].apply(len)
        frequent = frequent[frequent["length"] >= min_length]
        frequent = frequent.sort_values("support", ascending=False)
        return frequent.head(top_n)
