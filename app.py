import streamlit as st
import chains
import vectordb
import agents

def poem_generator_app():
    """
    Generates Poem Generator App with Streamlit, providing user input and displaying output.
    Includes a sidebar with two sections: Poem Generator and File Ingestion for RAG.
    """

    # Sidebar configuration
    st.sidebar.title("Menu")
    section = st.sidebar.radio(
        "Choose a section:",
        ("Poem Generator RAG", "RAG File Ingestion")
    )

    # db initialization
    vectordatabase = vectordb.initialize_chroma()

    # Condition for poem generation page
    if section == "Poem Generator RAG":
      st.title("Lets generate a poem ! 👋")

      with st.form("poem_generator"):
          topic = st.text_input(
            "Enter a topic for the poem:"
          )
          submitted = st.form_submit_button("Submit")

          is_rag_enabled = st.checkbox("Check me to enable RAG")
          is_agent_enabled = st.checkbox("Check me to enable Agent")

          if submitted:
              if is_rag_enabled and is_agent_enabled:
                  response = agents.generate_poem_with_rag_agent(topic, vectordatabase)
              elif is_agent_enabled:
                  response = agents.generate_poem_with_agent(topic)
              elif is_rag_enabled:
                  response = chains.generate_poem_rag_chain(topic, vectordatabase)
              else:
                  response = chains.generate_poem_chain(topic)
             
              st.info(response)
    
    # Condition for RAG File Ingestion
    elif section == "RAG File Ingestion":
        st.title("RAG File Ingestion")

        uploaded_file = st.file_uploader("Upload a file:", type=["txt", "csv", "docx", "pdf"])

        if uploaded_file is not None:
            vectordb.store_pdf_in_chroma(uploaded_file, vectordatabase)
            st.success(f"File '{uploaded_file.name}' uploaded  and file embedding stored in vectordb successfully!")

poem_generator_app()
