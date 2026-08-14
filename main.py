"""Streamlit UI for image OCR."""

from pathlib import Path

from PIL import Image
import streamlit as st

from src.ocr import extract_text_with_confidence


def save_uploaded_image(uploaded_file) -> str:
    """Persist the uploaded image to the raw data folder and return its path."""
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = raw_dir / "uploaded_image.jpg"
    with target_path.open("wb") as out_file:
        out_file.write(uploaded_file.getbuffer())
    return str(target_path)


def main():
    st.set_page_config(page_title="Image Text Recognition", page_icon="🔎", layout="centered")
    st.title("📷 Image Text Recognition")
    st.caption("Upload an image to extract text and score the OCR confidence.")

    uploaded_file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
    if uploaded_file is None:
        st.info("Upload an image to begin.")
        return

    uploaded_image = Image.open(uploaded_file)
    image_path = save_uploaded_image(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(uploaded_image, caption="Uploaded image", use_container_width=True)

    with col2:
        result = extract_text_with_confidence(image_path)
        st.subheader("OCR Result")
        st.text_area("Extracted text", result["text"] or "No text detected", height=160)
        st.metric("Confidence", f"{result['confidence']:.2f}%")

        if result["confidence"] >= 80:
            st.success("PASS: meets the 80% confidence gate.")
        else:
            st.warning("FAIL: below the 80% confidence gate - result should not be trusted.")


if __name__ == "__main__":
    main()
