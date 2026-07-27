import streamlit as st

from src.config.settings import settings
from src.ingestion.local_import import discover_local_pdfs, ingest_local_pdfs

st.title("Local Paper Ingest")
st.caption(f"Drop PDF files into: {settings.local_pdf_inbox_dir}")

pdf_files = discover_local_pdfs()
if pdf_files:
    st.write(f"{len(pdf_files)} PDF file(s) ready to ingest")
    with st.expander("Files", expanded=False):
        for pdf_path in pdf_files:
            st.write(pdf_path.name)

    if st.button(":inbox_tray: Ingest local papers", type="primary"):
        with st.spinner("Extracting and indexing local PDFs..."):
            outcomes = ingest_local_pdfs()

        ingested = [item for item in outcomes if item.status == "ingested"]
        skipped = [item for item in outcomes if item.status == "skipped"]
        failed = [item for item in outcomes if item.status == "failed"]
        if ingested:
            st.success(f"Ingested {len(ingested)} paper(s).")
        if skipped:
            st.info(f"Skipped {len(skipped)} already-ingested paper(s).")
        for item in failed:
            st.error(f"{item.path.name}: {item.message}")
else:
    st.info("No PDF files found in the local paper storage folder.")
