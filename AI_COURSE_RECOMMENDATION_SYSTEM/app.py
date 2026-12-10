
import streamlit as st
import pandas as pd
import numpy as np
import random
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="AI Course Recommendation", page_icon="🎓", layout="wide")

random.seed(42)
np.random.seed(42)


class CourseRecommender:

    def __init__(self):
        self.courses = self.load_courses()
        self.students = self.load_students()
        self.ratings = self.load_ratings()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.course_vectors = self.create_course_vectors()
        self.user_item_matrix = self.create_user_item_matrix()

    def load_courses(self):
        data = {
            "course_id": [f"C{i:03}" for i in range(1, 16)],
            "title": [
                "Python Programming Basics", "Data Science Fundamentals",
                "Machine Learning A-Z", "Deep Learning with TensorFlow",
                "Natural Language Processing", "Computer Vision with OpenCV",
                "SQL for Data Analysis", "Generative AI with Transformers",
                "Data Visualization with Python", "Statistics for Data Science",
                "Time Series Analysis", "Reinforcement Learning",
                "Big Data with Spark", "Cloud Computing for AI",
                "MLOps and Model Deployment"
            ],
            "category": [
                "Programming", "Data Science", "Machine Learning",
                "Deep Learning", "NLP", "Computer Vision",
                "Data Science", "Generative AI", "Data Science",
                "Data Science", "Data Science", "Deep Learning",
                "Big Data", "Cloud", "MLOps"
            ],
            "difficulty": [
                "Beginner", "Beginner", "Intermediate", "Advanced",
                "Intermediate", "Intermediate", "Beginner", "Advanced",
                "Intermediate", "Intermediate", "Advanced", "Advanced",
                "Intermediate", "Intermediate", "Advanced"
            ],
            "duration": [
                "4 weeks", "6 weeks", "8 weeks", "10 weeks", "6 weeks",
                "6 weeks", "4 weeks", "8 weeks", "4 weeks", "6 weeks",
                "8 weeks", "10 weeks", "8 weeks", "6 weeks", "6 weeks"
            ],
            "description": [
                "Learn Python programming from scratch.",
                "Master data science concepts and techniques.",
                "Learn machine learning algorithms.",
                "Build deep learning models using TensorFlow.",
                "Learn NLP techniques for text analysis.",
                "Master computer vision with OpenCV.",
                "Learn SQL for data analysis.",
                "Learn generative AI with transformers.",
                "Create data visualizations using Python.",
                "Learn statistics for data science.",
                "Learn time series forecasting.",
                "Learn reinforcement learning.",
                "Learn big data processing with Spark.",
                "Learn cloud computing for AI.",
                "Learn MLOps and model deployment."
            ],
            "rating": [
                4.7, 4.8, 4.9, 4.6, 4.8, 4.5, 4.7, 4.9,
                4.6, 4.7, 4.4, 4.5, 4.6, 4.3, 4.8
            ]
        }
        df = pd.DataFrame(data)
        df["combined_text"] = (
            df["title"] + " " + df["category"] + " " + df["description"]
        )
        return df

    def load_students(self):
        data = {
            "student_id": [f"S{i:03}" for i in range(1, 11)],
            "name": [
                "Alice", "Bob", "Charlie", "Diana", "Eve",
                "Frank", "Grace", "Henry", "Ivy", "Jack"
            ],
            "interests": [
                ["Python", "Machine Learning", "AI"],
                ["Data Science", "Statistics", "SQL"],
                ["Deep Learning", "NLP", "Transformers"],
                ["Computer Vision", "OpenCV", "AI"],
                ["Web Development", "Python", "Cloud"],
                ["Data Science", "Big Data", "Spark"],
                ["MLOps", "Cloud", "DevOps"],
                ["Generative AI", "NLP", "LLM"],
                ["Data Visualization", "Analytics", "Python"],
                ["Reinforcement Learning", "AI", "Gaming"]
            ],
            "skill_level": [
                "Intermediate", "Advanced", "Intermediate", "Advanced",
                "Beginner", "Intermediate", "Advanced", "Intermediate",
                "Beginner", "Advanced"
            ]
        }
        return pd.DataFrame(data)

    def load_ratings(self):
        data = []
        for student in self.students["student_id"]:
            for course in self.courses["course_id"]:
                if random.random() > 0.4:
                    data.append({
                        "student_id": student,
                        "course_id": course,
                        "rating": np.random.randint(1, 6)
                    })
        return pd.DataFrame(data)

    def create_course_vectors(self):
        return self.vectorizer.fit_transform(self.courses["combined_text"])

    def create_user_item_matrix(self):
        return self.ratings.pivot(
            index="student_id",
            columns="course_id",
            values="rating"
        ).fillna(0)

    def collaborative_filtering(self, student_id, top_n=5):
        ratings = self.user_item_matrix.loc[student_id]
        similarities = cosine_similarity(
            [ratings], self.user_item_matrix.values
        )[0]

        similar_students = np.argsort(similarities)[::-1][1:6]
        recommendations = {}

        for idx in similar_students:
            other_ratings = self.user_item_matrix.iloc[idx]
            for course, rating in other_ratings.items():
                if ratings[course] == 0 and rating > 0:
                    recommendations.setdefault(course, []).append(rating)

        result = []
        for course_id, values in recommendations.items():
            course = self.courses[
                self.courses["course_id"] == course_id
            ].iloc[0]
            result.append({
                "course_id": course_id,
                "title": course["title"],
                "category": course["category"],
                "score": np.mean(values)
            })

        return sorted(
            result, key=lambda x: x["score"], reverse=True
        )[:top_n]

    def content_based_filtering(self, student_id, top_n=5):
        student = self.students[
            self.students["student_id"] == student_id
        ].iloc[0]

        interests = " ".join(student["interests"])
        vector = self.vectorizer.transform([interests])
        similarities = cosine_similarity(
            vector, self.course_vectors
        )[0]

        enrolled = self.ratings[
            self.ratings["student_id"] == student_id
        ]["course_id"].tolist()

        result = []
        for idx in np.argsort(similarities)[::-1]:
            course = self.courses.iloc[idx]
            if course["course_id"] not in enrolled:
                result.append({
                    "course_id": course["course_id"],
                    "title": course["title"],
                    "category": course["category"],
                    "score": similarities[idx]
                })

            if len(result) == top_n:
                break

        return result

    def hybrid_recommendation(self, student_id, top_n=5):
        collab = self.collaborative_filtering(student_id, top_n * 2)
        content = self.content_based_filtering(student_id, top_n * 2)

        combined = {}

        for rec in collab:
            combined[rec["course_id"]] = {
                "score": rec["score"] * 0.6
            }

        for rec in content:
            cid = rec["course_id"]
            if cid not in combined:
                combined[cid] = {"score": 0}
            combined[cid]["score"] += rec["score"] * 0.4

        result = []
        for cid, values in combined.items():
            course = self.courses[
                self.courses["course_id"] == cid
            ].iloc[0]

            result.append({
                "Course": course["title"],
                "Category": course["category"],
                "Difficulty": course["difficulty"],
                "Duration": course["duration"],
                "Rating": course["rating"],
                "Match Score": round(values["score"], 3)
            })

        return sorted(
            result, key=lambda x: x["Match Score"], reverse=True
        )[:top_n]

    def get_trending_courses(self):
        return self.courses.nlargest(5, "rating")[
            ["title", "category", "rating"]
        ]


# Dashboard
st.title("🎓 AI Course Recommendation System")
st.write("Discover courses based on student interests and learning preferences.")

recommender = CourseRecommender()

col1, col2, col3 = st.columns(3)
col1.metric("Total Courses", len(recommender.courses))
col2.metric("Total Students", len(recommender.students))
col3.metric("Total Ratings", len(recommender.ratings))

st.divider()

st.subheader("👨‍🎓 Student Profile")

student_name = st.selectbox(
    "Select a student",
    recommender.students["name"]
)

student = recommender.students[
    recommender.students["name"] == student_name
].iloc[0]

col1, col2 = st.columns(2)
col1.write("**Student ID:** " + student["student_id"])
col2.write("**Skill Level:** " + student["skill_level"])
st.write("**Interests:** " + ", ".join(student["interests"]))

st.divider()

st.subheader("✨ Recommended Courses")

if st.button("Generate Recommendations"):
    recommendations = recommender.hybrid_recommendation(
        student["student_id"]
    )

    if recommendations:
        st.success("Recommendations generated successfully!")
        st.dataframe(
            pd.DataFrame(recommendations),
            use_container_width=True,
            hide_index=True
        )
        report = pd.DataFrame(recommendations).to_csv(index=False)

        st.download_button(
            "📥 Download Recommendation Report",
            report,
            file_name="course_recommendations.csv",
            mime="text/csv"
        )
    else:
        st.info("No recommendations available for this student.")

st.divider()

st.subheader("🏆 Trending Courses")
trending = recommender.get_trending_courses()
st.dataframe(trending, use_container_width=True, hide_index=True)

st.bar_chart(
    trending.set_index("title")["rating"]
)

st.divider()

st.subheader("📚 Complete Course Database")
st.dataframe(
    recommender.courses[
        ["course_id", "title", "category", "difficulty", "duration", "rating"]
    ],
    use_container_width=True,
    hide_index=True
)

st.caption("AI Course Recommendation System | Python, Pandas, NumPy, Scikit-learn and Streamlit")
