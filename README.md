# 🎓 Online Course Recommendation System

## 📌 Project Overview

This project is a Machine Learning–based **Online Course Recommendation System** that suggests relevant online courses and next skills to learn based on a selected course.

It combines:

* **Content-Based Filtering (TF-IDF)** for course recommendations
* **Association Rule Mining (Apriori Algorithm)** for skill recommendations
* **Streamlit** for an interactive web interface

The system is designed to help learners identify similar courses and understand what skills they should learn next based on real-world data patterns.

---

## 🚀 Features

* Select course category and course name
* Recommend similar courses using ML (TF-IDF + cosine similarity)
* Recommend next skills using Apriori association rules
* Explainable recommendations (support, confidence, lift)
* Clean and interactive Streamlit UI
* Handles sparse data with a fallback using frequent itemsets

---

## 🧠 Algorithms Used

### 1️⃣ TF-IDF (Machine Learning)

* Converts textual course data (title, category, skills, description) into numerical vectors
* Uses **cosine similarity** to find similar courses
* Prevents duplicate recommendations

### 2️⃣ Apriori Algorithm (Data Mining)

* Finds frequent skill combinations
* Generates association rules with:

  * Support
  * Confidence
  * Lift
* Recommends skills related to the selected course
* Includes fallback to frequent skills when strong rules are unavailable

---

## 📊 Dataset

* Source: **Kaggle – Online Courses Dataset**
* Format: CSV
* Columns used:

  * Title
  * Category
  * Sub-Category
  * Skills
  * Short Intro
  * Duration
  * URL

---

## 🛠 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* mlxtend (Apriori)
* Streamlit

---

## ▶ How to Run the Project

1. Clone the repository
2. Create and activate virtual environment
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
4. Run the app:

   ```bash
   python -m streamlit run app.py
   ```

---

## 📷 Screenshots

* Course recommendation output
![alt text](image.png)
* Skill recommendation output
![alt text](image-1.png)

---

## 🎯 Future Improvements

* User login and personalization
* Hybrid recommendation (collaborative + content-based)
* Model evaluation metrics
* Cloud deployment

---

## 👩‍💻 Author

**Manushri Deshpande**
TY B.Tech Info-Tech Student

---

## 📝 Note

This project was built for learning and placement preparation, focusing on practical ML and data mining concepts rather than perfect prediction accuracy.
