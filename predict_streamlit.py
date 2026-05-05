import streamlit as st
import requests

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="Movie Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

url = "http://localhost:8000"

# ============================================================
# Title
# ============================================================
st.title("🎬 Movie Review Sentiment Analysis")
st.write("IMDB movie review likho — AI batayega **Positive** hai ya **Negative**!")
st.divider()

# ============================================================
# Sidebar
# ============================================================
st.sidebar.title("📊 Model Info")
st.sidebar.success("Best Model: **GRU**")
st.sidebar.metric("GRU Accuracy", "84.75%")
st.sidebar.metric("CNN Accuracy", "83.74%")
st.sidebar.metric("ANN Accuracy", "80.96%")
st.sidebar.warning("RNN & LSTM ne iss dataset pe accha perform nahi kiya")
st.sidebar.divider()
st.sidebar.info("**5 Models trained kiye:**\n- ANN\n- CNN\n- RNN\n- LSTM\n- GRU ⭐ Best")

# ============================================================
# Example Buttons — FIXED VERSION
# ============================================================
st.subheader("✍️ Apni Movie Review Likho")
st.write("**Pehle koi example try karo ya khud likho:**")

col1, col2 = st.columns(2)

with col1:
    if st.button("😊 Positive Example"):
        st.session_state["review_input"] = (
            "This movie was absolutely wonderful and fantastic. "
            "The story was brilliant and the acting was superb. "
            "I really enjoyed watching it and would definitely "
            "recommend it to everyone. Outstanding film!"
        )
        st.rerun()

with col2:
    if st.button("😠 Negative Example"):
        st.session_state["review_input"] = (
            "This was the worst movie I have ever seen. "
            "The acting was terrible, the plot made no sense, "
            "and I wasted two hours of my life watching this garbage."
        )
        st.rerun()

# ============================================================
# Text Area — key se session_state directly connect hoti hai
# ============================================================
review = st.text_area(
    label="Review yahan likho (English mein):",
    placeholder="Example: This movie was absolutely fantastic! The acting was great...",
    height=150,
    key="review_input"
)

st.divider()

# ============================================================
# Predict Button
# ============================================================
if st.button("🔍 Predict Sentiment", type="primary", use_container_width=True):

    if not review or review.strip() == "":
        st.error("❌ Pehle koi review likho!")

    else:
        with st.spinner("AI soch raha hai... 🤔"):
            try:
                data = {"review": review, "model_name": "GRU"}
                response = requests.post(url + "/predict", json=data)
                result = response.json()

                st.divider()
                st.subheader("📊 Result:")

                sentiment  = result["sentiment"]
                confidence = result["confidence"]
                raw_score  = result["raw_score"]
                words      = result["review_words"]

                if "POSITIVE" in sentiment:
                    st.success(f"## {sentiment}")
                    st.success(f"**Confidence: {confidence}**")
                else:
                    st.error(f"## {sentiment}")
                    st.error(f"**Confidence: {confidence}**")

                col1, col2, col3 = st.columns(3)
                col1.metric("Sentiment",       sentiment.split()[0])
                col2.metric("Confidence",      confidence)
                col3.metric("Words in Review", words)

                st.write("**Raw Prediction Score (0 = Negative, 1 = Positive):**")
                st.progress(raw_score)
                st.write(f"Score: `{raw_score}` — 0.5 se upar = Positive")

            except Exception as e:
                st.error("❌ API se connect nahi ho pa raha!")
                st.error(f"Error: {e}")
                st.info("💡 Check karo: `uvicorn main:app --reload` chal raha hai?")

st.divider()
st.caption("Made with ❤️ | IMDB Dataset | GRU Model | FastAPI + Streamlit")
