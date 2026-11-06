# SecureDocAI Web Frontend Implementation Plan

## Scope

This plan covers only the existing research application outside
`SecureDocAI_Product/`:

- React frontend in `web/`
- Existing FastAPI integration in `api_server.py`
- Existing root-level RAG/experiment API behavior

`SecureDocAI_Product/` is explicitly out of scope. The existing Python RAG
modules, API behavior, storage, and experiment functionality remain unchanged.

## Current Frontend Baseline

The `web/` application already provides:

- React 18, TypeScript, Vite, Tailwind CSS
- React Router and Framer Motion
- Drag-and-drop document upload
- Dashboard, documents, query, experiments, comparison, and history screens
- Vite proxy from `/api` to `127.0.0.1:8000`
- API calls for status, upload, processing, querying, and experiment workflows

The implementation should evolve this frontend rather than create a second
frontend application.

## Target Experience

Create a polished localhost-only research dashboard for:

- Monitoring the active RAG pipeline
- Uploading and processing PDF, DOCX, TXT, JPG, and PNG files supported by the
  current API
- Asking questions against the indexed corpus
- Viewing answers, sources, confidence, latency, and retrieval counts
- Comparing E1-E7 experiment results
- Reviewing benchmark history and exports
- Showing clear API, Ollama, index, and processing states

The visual direction is premium dark UI with charcoal surfaces, golden
accent `#D99F24`, subtle gradients, glassmorphism, particles, and restrained
motion.

## API Contract Used by the Frontend

Use the existing routes without changing their backend implementation:

| Frontend capability | Existing route |
|---|---|
| Health | `GET /api/health` |
| Dashboard status | `GET /api/status` |
| Document list | `GET /api/documents` |
| Upload | `POST /api/upload` |
| Process corpus | `POST /api/process` |
| Query | `POST /api/query` |
| List experiments | `GET /api/experiments` |
| Change active experiment | `POST /api/set-experiment/{id}` |
| Run one experiment | `POST /api/run-experiment/{id}` |
| Run all experiments | `POST /api/run-all-experiments` |
| Benchmark history | `GET /api/benchmark-history` |
| Benchmark details | `GET /api/benchmark-history/{run_id}` |
| Export benchmark | `GET /api/export/{run_id}?format={format}` |

All API calls should be centralized in a typed frontend API client. Components
must not construct ad hoc fetch requests or duplicate response parsing.

## Recommended Frontend Structure

```text
web/
├── src/
│   ├── api/
│   │   ├── client.ts
│   │   ├── types.ts
│   │   └── endpoints.ts
│   ├── components/
│   ├── features/
│   │   ├── dashboard/
│   │   ├── documents/
│   │   ├── query/
│   │   ├── experiments/
│   │   └── history/
│   ├── layouts/
│   ├── pages/
│   ├── hooks/
│   ├── lib/
│   └── styles/
├── package.json
├── vite.config.ts
└── tailwind.config.js
```

Existing components can remain in place while feature-specific logic is
gradually moved into the corresponding feature folders.

## Phased Implementation

### Phase 1 — Frontend foundation and API typing

**Goal:** Establish a reliable frontend base without changing the backend.

Tasks:

- Create typed interfaces for status, documents, queries, sources, experiments,
  benchmark runs, and SSE events.
- Add one API client with consistent JSON parsing and error handling.
- Add shared loading, empty, offline, and API-error states.
- Add a small query/cache layer for status, documents, and experiments.
- Confirm Vite proxy and localhost-only development behavior.
- Remove duplicated request logic from existing pages.
- Add frontend environment configuration only for local API origin if needed.

Deliverable:

- Existing screens still work through the typed client.
- TypeScript build passes.
- API failures display actionable messages instead of silent failures.

### Phase 2 — Core research workflow

**Goal:** Make the primary document-to-answer workflow complete and reliable.

Tasks:

- Refine dashboard status cards and active pipeline visualization.
- Improve upload validation, progress feedback, duplicate filename handling, and
  refresh behavior.
- Improve process-all state, disabled controls, and failure recovery.
- Improve query input, submission, loading state, cancellation-like UI behavior,
  and empty-index guidance.
- Display answer, sources, confidence level, confidence percentage, latency,
  retrieved count, and final count consistently.
- Represent Ollama offline, unavailable index, and backend disconnected states.
- Use the existing API response shape as the source of truth.

Deliverable:

- A user can upload documents, process them, ask a question, and inspect the
  resulting evidence without leaving the application.

### Phase 3 — Experiments, comparison, and history

**Goal:** Complete the research-specific frontend surfaces.

Tasks:

- Build a typed experiment selector for E1-E7.
- Show experiment configuration details from `/api/experiments`.
- Support switching the active experiment.
- Support running one experiment and displaying its result.
- Implement SSE handling for all-experiment runs:
  - connection errors
  - start events
  - running events
  - result events
  - error events
  - completion events
- Add comparison tables/charts for latency, confidence, retrieval counts, and
  answer outputs.
- Add benchmark history detail and JSON/CSV/Markdown export actions.
- Ensure experiment state is clearly separated from ordinary query state.

Deliverable:

- The existing research capabilities are available in the web interface with
  resilient streaming and readable comparison views.

### Phase 4 — Visual polish, accessibility, and validation

**Goal:** Apply the final design system and verify the frontend end to end.

Tasks:

- Replace inconsistent accent colors with the golden design token
  `#D99F24`.
- Standardize charcoal surfaces, borders, typography, spacing, badges, cards,
  and buttons.
- Refine particle effects, gradients, glass surfaces, and transitions without
  harming readability or performance.
- Add responsive layouts for desktop and smaller browser windows.
- Add keyboard navigation, visible focus states, semantic labels, and adequate
  color contrast.
- Add route-level error boundaries and recoverable error views.
- Test disconnected API, offline Ollama, empty corpus, failed upload, failed
  processing, failed query, malformed SSE, and partial experiment failures.
- Run the production TypeScript/Vite build.

Deliverable:

- A polished, accessible, localhost-only research frontend ready for normal
  local use.

## Testing Strategy

### Unit and component tests

- API response parsing and error normalization
- Upload file-type validation
- Confidence and status badge rendering
- Experiment result aggregation
- SSE event reducer/state transitions
- Empty, loading, offline, and failure components

### Browser-level tests

- Dashboard loads status
- Upload and document refresh
- Process action
- Query submission and source rendering
- Experiment switching
- All-experiment stream rendering
- Benchmark history and export links

### Manual validation

Run the backend and frontend locally:

```powershell
python api_server.py
cd web
npm run build
npm run dev
```

Verify the frontend uses `127.0.0.1`/localhost only and no document, query, or
model request leaves the machine.

## Explicit Non-Goals

- No changes to `SecureDocAI_Product/`
- No changes to RAG algorithms or model configuration
- No replacement of `backend/` modules
- No migration to a new backend API
- No authentication or cloud deployment
- No online telemetry or hosted services
- No new frontend framework
