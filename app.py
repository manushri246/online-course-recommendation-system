import streamlit as st
import pandas as pd
from recommender import CourseRecommender
from apriori_analysis import AprioriSkillRecommender

st.set_page_config(page_title="Online Course Recommendation System", layout="wide")

# -------------------------------
# Load recommenders
# -------------------------------
recommender = CourseRecommender("Online_Courses.csv")
apriori_model = AprioriSkillRecommender("Online_Courses.csv")

st.title("🎓 Online Course Recommendation System")

# -------------------------------
# Category selection
# -------------------------------
categories = ["All"] + recommender.df['Category'].dropna().unique().tolist()
selected_category = st.selectbox("Select a Category", categories)

# -------------------------------
# Course selection
# -------------------------------
if selected_category == "All":
    course_titles = recommender.df["Title"].tolist()
else:
    course_titles = recommender.df[recommender.df['Category'] == selected_category]["Title"].tolist()

selected_course = st.selectbox("Select a Course", course_titles)

# -------------------------------
# Number of recommendations
# -------------------------------
num_recommendations = st.slider("Number of Recommendations", 1, 10, 5)

# -------------------------------
# Recommend button
# -------------------------------
if st.button("Recommend"):
    # TF-IDF course recommendations
    recommended_courses = recommender.recommend(selected_course, num_recommendations, selected_category)
    st.write("### 🎯 Recommended Courses:")
    if "URL" in recommended_courses.columns:
        recommended_courses["URL"] = recommended_courses["URL"].apply(
            lambda x: f"[Click Here]({x})" if pd.notna(x) and str(x).startswith("http") else ""
        )
    st.markdown(recommended_courses.to_markdown(index=False), unsafe_allow_html=True)

    # Apriori skill recommendations
    st.write("### 🔧 Recommended Skills to Learn Next:")
    course_skills = recommender.df[recommender.df["Title"] == selected_course]["Skills"].values
    if len(course_skills) > 0:
        known_skills = [s.strip().lower() for s in course_skills[0].split(",")]

        skill_recommendations = apriori_model.recommend_skills(known_skills, min_confidence=0.5)
        if skill_recommendations:
            st.write(", ".join(skill_recommendations))
        else:
            st.info("No strong skill associations found. Showing most frequent skills instead.")
            frequent = apriori_model.get_frequent_skills(min_length=1, top_n=5)
            st.write(", ".join([list(x)[0] for x in frequent['itemsets']]))

    else:
        st.write("Skills data not available for this course.")

    # Show top Apriori rules
    st.write("### 🔑 Top Rules Behind Recommendations")
    rules_df = pd.read_csv("course_rules.csv")
    st.dataframe(rules_df.sort_values("confidence", ascending=False).head(10))

    # Chart of most frequent skills
    st.write("### 📊 Most Frequent Skills Across Courses")
    frequent_skills = apriori_model.frequent_itemsets.copy()
    frequent_skills["length"] = frequent_skills["itemsets"].apply(len)
    single_skills = frequent_skills[frequent_skills["length"]==1].sort_values("support", ascending=False)
    single_skills.index = single_skills["itemsets"].apply(lambda x: list(x)[0])
    st.bar_chart(single_skills["support"])
