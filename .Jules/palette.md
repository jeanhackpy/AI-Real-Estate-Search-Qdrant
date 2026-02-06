## 2025-05-14 - Streamlit UX Optimization
**Learning:** For LLM-based applications, wrapping long-running processes in `st.status` is good, but final results should be rendered outside the status container for better visibility and copy-ability. Using `st.form` for search inputs significantly improves the "Enter-to-submit" experience which users expect.
**Action:** Always move result rendering outside of status blocks and use forms for search interfaces in Streamlit apps.
