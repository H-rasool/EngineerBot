# EngineerBot - AI Engineering Assistant

EngineerBot is an AI-powered engineering assistant that helps answer questions about system designs, component selection, and engineering configurations. It uses local LLMs (via Ollama), vector databases, and your engineering design notes to provide intelligent, context-aware responses.

## Features

- 🤖 **Local AI Assistant**: Powered by Ollama with Llama 3.2 model
- 📚 **Vector Database**: Uses ChromaDB to store and retrieve engineering design notes
- 💬 **Interactive Chat**: Streamlit-based web interface with conversation memory
- 📊 **Analytics Dashboard**: Track questions, answers, and clarifications
- 🔍 **Smart Retrieval**: Semantic search through your design notes
- ✨ **Spell Correction**: Automatic spell checking for user queries
- 📝 **Structured Data Extraction**: Automatically extracts information about solar systems, turbines, and batteries
- 🎙️ **Voice Mode**: Ask questions by voice and hear the answers. Speech-to-text uses faster-whisper (`base.en`, int8 on CPU) with voice-activity filtering; text-to-speech uses a Piper neural voice. Both run locally.

## Prerequisites

1. **Python 3.8+** (Python 3.13.3 is currently installed)
2. **Ollama** (version 0.13.5 or later)
   - Download from: https://ollama.ai/
   - Make sure Ollama is running before using the application

## Setup Instructions

### 1. Install Ollama Models

The application requires two Ollama models:

```bash
# Install the LLM model (for generating responses)
ollama pull llama3.2

# Install the embedding model (for vector search)
ollama pull mxbai-embed-large
```

### 2. Install Python Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

The main dependencies are:
- `langchain` - LLM orchestration framework
- `langchain-ollama` - Ollama integration for LangChain
- `langchain-chroma` - ChromaDB vector store integration
- `pandas` - Data processing
- `streamlit` - Web interface

### 3. Prepare Your Data

Ensure you have an `engineering_design_notes.csv` file in the project root with the following columns:
- `Title` - Short title for the note
- `Notes` - The actual design note content
- `Category` - Category of the note (e.g., solar, generator, inverter, etc.)
- `Date` - Date of the note (YYYY-MM-DD format)

The vector database will be automatically created on first run from this CSV file.

## Running the Application

### Web Interface (Streamlit)

```bash
streamlit run app.py
```

This will start a web server (usually at `http://localhost:8501`) where you can:
- Ask engineering questions
- View conversation history
- See analytics and metrics
- View source notes used for answers

### Voice Mode

In the sidebar, record a question with **Ask by voice**. EngineerBot transcribes it with Whisper, answers it through the same RAG pipeline, and reads the answer aloud (turn off **Read answers aloud** to mute it).

- The Whisper model (~150 MB) and the Piper voice `en_US-lessac-medium` (~60 MB, saved to `./voices`) download on first use.
- Settings (environment variables): `ENGINEERBOT_STT_MODEL` (default `base.en`), `ENGINEERBOT_STT_COMPUTE_TYPE` (default `int8`), `ENGINEERBOT_TTS_VOICE` (default `en_US-lessac-medium`).
- Tests: `pytest tests/` synthesizes a question with Piper, transcribes it back with Whisper and checks the words match; it also checks that silence produces no text.

### Command Line Interface

```bash
python main.py
```

This provides a simple CLI interface for asking questions. Type `q` to quit.

## Project Structure

```
.
├── app.py                          # Streamlit web application
├── main.py                         # CLI interface
├── vector.py                       # Vector database setup and retrieval
├── voice.py                        # Speech-to-text (faster-whisper) and text-to-speech (Piper)
├── tests/test_voice.py             # Voice round-trip tests
├── engineering_design_notes.csv    # Your engineering notes data
├── engineerbot_vector_db/          # Vector database directory (auto-created)
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## How It Works

1. **Vector Database Setup**: 
   - On first run, `vector.py` reads your CSV file and creates embeddings using `mxbai-embed-large`
   - Documents are stored in ChromaDB for fast semantic search

2. **Query Processing**:
   - User asks a question
   - The query is embedded and used to find similar notes (top 5 matches)
   - Relevant notes are passed to the LLM (Llama 3.2) along with the question
   - The LLM generates a response based on the retrieved context

3. **Features**:
   - **Conversation Memory**: Maintains context across multiple questions
   - **Spell Correction**: Automatically corrects spelling errors (if `pyenchant` is installed)
   - **Structured Extraction**: Extracts information about solar systems, turbines, and batteries
   - **Clarification Requests**: Asks for missing information when needed

## Configuration

You can modify the following in the code:

- **LLM Model**: Change `model="llama3.2"` in `app.py` and `main.py` to use a different Ollama model
- **Embedding Model**: Change `model="mxbai-embed-large"` in `vector.py` and `app.py`
- **Retrieval Count**: Change `search_kwargs={"k": 5}` to retrieve more/fewer documents
- **Vector DB Location**: Change `db_location = "./engineerbot_vector_db"` to use a different path

## Troubleshooting

### Ollama Connection Issues
- Make sure Ollama is running: `ollama list` should show your models
- Check if models are installed: `ollama list`
- If models are missing, run: `ollama pull llama3.2` and `ollama pull mxbai-embed-large`

### Vector Database Issues
- If the database seems corrupted, delete the `engineerbot_vector_db` folder and restart
- Ensure `engineering_design_notes.csv` exists and has the correct format

### Import Errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- If using a virtual environment, ensure it's activated

## Optional: Spell Checking

For spell correction features, you can optionally install `pyenchant`:

```bash
pip install pyenchant
```

Note: On Windows, you may also need to install the Enchant library separately.

## License

This project is provided as-is for engineering assistance purposes.

## Notes

- The vector database persists between runs, so you don't need to rebuild it each time
- The application uses local models, so all processing happens on your machine
- No data is sent to external services (except Ollama API calls, which are local); voice recordings are transcribed on-device
- The first run downloads the Whisper and Piper model files

