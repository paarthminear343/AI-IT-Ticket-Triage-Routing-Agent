# AI IT Ticket Triage and Routing Agent

**Developed by Paarth Minear**

---

## Introduction

- AI-powered IT support ticket triage and routing system.
- Employees submit issues through a simple web interface.
- Automatically classifies, analyzes, and routes tickets.
- Provides self-service solutions for resolvable issues.
- Routes unresolved issues to the correct IT team.
- Logs tickets and sends notifications automatically.

---

## Key Features

- Automatic ticket classification into 6 categories.
- Retrieval-Augmented Generation (RAG) using FAISS.
- Severity assessment with justification.
- Self-service resolution recommendations.
- Deterministic ticket routing.
- Google Sheets ticket logging.
- Gmail team notifications.
- Local LLM deployment with Ollama.
- Streamlit-based user interface.
- LangGraph orchestration pipeline.

---

## Approach

- Use AI only for classification and decision-making.
- Use retrieval to fetch relevant policies and procedures.
- Use deterministic logic for routing.
- Separate reasoning, actions, and user interface.
- Minimize LLM calls for efficiency.

---

## Methodology

### End-to-End Flow

```
┌─────────────────────────────────────────────────────────┐
│              Employee submits issue                     │
│              (Streamlit, single-shot form)               │
└───────────────────────┬───────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  LANGGRAPH PIPELINE                       │
│                                                            │
│  ┌─────────────┐                                          │
│  │  CLASSIFY   │  → One LLM call                          │
│  │             │  → Assigns category (6 fixed categories) │
│  └──────┬──────┘                                          │
│         │                                                 │
│         ▼                                                 │
│  ┌─────────────┐                                          │
│  │  RETRIEVE   │  → FAISS similarity search                │
│  │             │  → Filtered by category                  │
│  │             │  → Fetches:                               │
│  │             │       • Policies                          │
│  │             │       • Routing information                │
│  │             │       • Self-service steps                 │
│  └──────┬──────┘                                          │
│         │                                                 │
│         ▼                                                 │
│  ┌─────────────┐                                          │
│  │   DECIDE    │  → One LLM call                          │
│  │             │  → Determines:                            │
│  │             │       • Severity                           │
│  │             │       • Justification                      │
│  │             │       • Resolvability                      │
│  └──────┬──────┘                                          │
│         │                                                 │
│         │   If unresolved → Deterministic routing lookup  │
│         │                    (No LLM call)                 │
└─────────┼───────────────────────────────────────────────────┘
          │
          ▼
   ┌─────────────┐
   │  RESOLVED?  │
   └──┬───────┬──┘
      │       │
     Yes      No
      │       │
      ▼       ▼
┌───────────┐   ┌────────────────┐
│Self-service│   │  n8n Webhook   │
│steps shown │   └───────┬────────┘
│  in UI     │           │
└───────────┘   ┌────────┴─────────┐
                 │                  │
                 ▼                  ▼
         ┌───────────────┐  ┌──────────────────┐
         │ Google Sheets  │  │      Gmail        │
         │ (Ticket Log)   │  │(Team Notification)│
         └───────────────┘  └──────────────────┘
```

### Pipeline Stages

**1. Classification**
- Categorizes the issue.
- Uses one LLM call.

**2. Retrieval**
- Searches relevant knowledge base.
- Retrieves policy and support documents.

**3. Decision**
- Determines severity level.
- Determines whether issue is self-resolvable.

**4. Resolution or Routing**
- Shows self-service instructions if resolvable.
- Routes ticket if human intervention is required.

---

## Results

- Automated IT ticket triage process.
- Reduced manual ticket sorting.
- Faster issue resolution.
- Consistent severity assessment.
- Accurate team routing.
- Improved employee support experience.

---

## Improvements

- Add more ticket categories.
- Expand knowledge base.
- Improve retrieval quality.
- Add multi-language support.
- Improve routing intelligence.
- Add analytics dashboard.

---

## Future Prospects

- Integration with Jira and ServiceNow.
- Slack and Microsoft Teams support.
- Real-time ticket tracking.
- Priority-based escalation workflows.
- Continuous learning from ticket history.
- Advanced reporting and monitoring.

---

## How to Get Started

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd ai-it-ticket-triage-agent
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install Ollama

Download and install Ollama from:

```
https://ollama.com
```

### Step 5: Pull Required Models

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

### Step 6: Build Vector Index

```bash
python -m ingestion.build_index
```

### Step 7: Configure Environment Variables

Create a `.env` file:

```env
N8N_WEBHOOK_URL=<your-webhook-url>
```

### Step 8: Start Ollama

```bash
ollama serve
```

### Step 9: Run Application

```bash
python -m streamlit run ui/app.py
```

### Step 10: Open Application

```
http://localhost:8501
```

### Step 11: Test the System

Example prompts to try:

```
I forgot my password.

My WiFi keeps disconnecting.

The CRM system is throwing errors.

I clicked a suspicious email link.
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Orchestration | LangGraph |
| LLM framework | LangChain |
| Model runtime | Ollama |
| LLM | Llama 3.1 8B |
| Embeddings | Nomic Embed Text |
| Vector search | FAISS |
| Interface | Streamlit |
| Automation | n8n |
| Ticket log | Google Sheets |
| Notifications | Gmail |

---

## Limitations and Restrictions

- Supports only 6 predefined categories.
- Knowledge base content must be maintained manually.
- Performance depends on retrieval quality.
- Requires local Ollama models.
- Routing rules are predefined.
- n8n automation requires webhook setup.
- Not designed for conversational multi-turn support.
- Works best with organization-specific documentation.

---

## Project Structure

```
┌────────────────────┐
│   UI (Streamlit)    │
└──────────┬──────────┘
           ▼
┌────────────────────┐
│ LangGraph Pipeline  │
└──────────┬──────────┘
           ▼
┌────────────────────┐
│   Classification    │
└──────────┬──────────┘
           ▼
┌────────────────────┐
│  Retrieval (FAISS)  │
└──────────┬──────────┘
           ▼
┌────────────────────┐
│   Decision Making   │
└──────────┬──────────┘
           ▼
┌────────────────────┐
│ Resolution / Routing│
└──────────┬──────────┘
           ▼
┌────────────────────┐
│   n8n Automation    │
└──────────┬──────────┘
           ▼
┌────────────────────┐
│Google Sheets + Gmail│
└────────────────────┘
```

---

Built as an end-to-end AI-powered IT support ticket triage and routing system.
