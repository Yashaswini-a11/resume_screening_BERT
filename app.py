import streamlit as st
import pandas as pd
import torch

from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity

import re

st.set_page_config(
    page_title="AI Resume Screening System",
    layout="wide"
)

st.title("📄 AI Resume Screening System using BERT")

@st.cache_resource
def load_model():

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased"
    )

    model = BertModel.from_pretrained(
        "bert-base-uncased"
    )

    return tokenizer, model


tokenizer, model = load_model()


def get_embedding(text):

    inputs = tokenizer(
        text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = model(**inputs)

    embedding = outputs.last_hidden_state[:, 0, :]

    return embedding.squeeze().numpy()


st.subheader("Job Description")

job_description = st.text_area(
    "Enter Job Description",
    height=200
)

uploaded_file = st.file_uploader(
    "Upload Resume Dataset",
    type=["csv", "xlsx"]
)

if st.button("Screen Resumes"):

    if uploaded_file is None:

        st.warning("Please upload a CSV file.")

    elif job_description == "":

        st.warning("Please enter a Job Description.")

    else:

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        elif uploaded_file.name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)

        if "Resume" not in df.columns:

            st.error(
                "Dataset must contain a 'Resume' column."
            )

        else:

            progress = st.progress(0)

            jd_embedding = get_embedding(
                job_description
            )

            resume_embeddings = []

            total = len(df)

            df["Resume"] = df["Resume"].apply(
                lambda x: re.sub(r"[^\x00-\x7F]+", " ", str(x))
)
            df = df.sample(100, random_state=42)

            for idx, resume in enumerate(df["Resume"]):

                resume_embeddings.append(
                    get_embedding(str(resume))
                )

                progress.progress(
                    (idx + 1) / total
                )

            scores = cosine_similarity(
                [jd_embedding],
                resume_embeddings
            )[0]

            df["Match Score"] = scores

            results = df.sort_values(
                by="Match Score",
                ascending=False
            )

            st.success(
                "Resume Screening Completed"
            )

            st.subheader(
                "Top Matching Candidates"
            )

            st.dataframe(results.head(10))

            csv = results.to_csv(
                index=False
            )

            st.download_button(
                "Download Results",
                csv,
                "screened_resumes.csv",
                "text/csv"
            )