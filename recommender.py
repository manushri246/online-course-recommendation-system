import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

class CourseRecommender:
    def __init__(self, csv_file):
        try:
            chunks = pd.read_csv(csv_file, chunksize=5000, on_bad_lines='skip')
            self.df = pd.concat(chunks, ignore_index=True)
        except Exception as e:
            print(f"Error reading CSV: {e}")
            self.df = pd.DataFrame()

        for col in ["Title", "Category", "Sub-Category", "Skills", "Short Intro", "Duration", "URL"]:
            if col not in self.df.columns:
                self.df[col] = ""

        self.df["combined"] = (
            self.df["Title"].fillna("") + " " +
            self.df["Category"].fillna("") + " " +
            self.df["Sub-Category"].fillna("") + " " +
            self.df["Skills"].fillna("") + " " +
            self.df["Short Intro"].fillna("")
        )

        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(self.df["combined"])
        self.indices = pd.Series(self.df.index, index=self.df["Title"]).drop_duplicates(keep='first')

    def recommend(self, course_title, top_n=5, category=None):
        if course_title not in self.indices:
            return pd.DataFrame({"Error": ["Course not found!"]})

        # Filter by category
        if category and category != "All":
            df_filtered = self.df[self.df["Category"] == category].copy()
        else:
            df_filtered = self.df.copy()

        indices_filtered = pd.Series(df_filtered.index, index=df_filtered["Title"]).drop_duplicates(keep='first')

        if course_title not in indices_filtered:
            return pd.DataFrame({"Error": ["Course not found in this category!"]})

        idx = indices_filtered[course_title]
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]

        tfidf_filtered = self.tfidf_matrix[df_filtered.index]
        sim_scores = linear_kernel(self.tfidf_matrix[idx], tfidf_filtered).flatten()

        # Sort and exclude the course itself
        sim_indices = sim_scores.argsort()[::-1]
        sim_indices = [i for i in sim_indices if i != idx]

        # Ensure unique recommendations
        sim_indices_unique = []
        seen_titles = set()
        for i in sim_indices:
            title = df_filtered.iloc[i]["Title"]
            if title not in seen_titles:
                seen_titles.add(title)
                sim_indices_unique.append(i)
            if len(sim_indices_unique) >= top_n:
                break

        columns_to_show = ['Title', 'Category', 'Sub-Category', 'Skills', 'Short Intro', 'Duration', 'URL']
        available_cols = [col for col in columns_to_show if col in df_filtered.columns]

        return df_filtered.iloc[sim_indices_unique][available_cols].reset_index(drop=True)

