# Conversation Short-Term Memory Design

## Scope

Add durable, per-conversation short-term memory to the local RAG chat UI. The feature preserves context across Streamlit reruns and application restarts by storing a rolling summary in SQLite. It does not add the separately planned cross-conversation user profile or semantic long-term memory.

## Goals

- Let follow-up questions resolve references to the recent discussion.
- Keep exactly the latest four completed user-assistant turns as verbatim context.
- Preserve older context as a compact rolling summary.
- Update the summary only after two complete turns have moved out of the four-turn window.
- Keep the existing paper retrieval and multimodal response flow intact.

## Non-Goals

- Do not use `MemorySaver` as durable memory. It remains an in-process LangGraph checkpoint only.
- Do not create a user profile shared across conversations in this change.
- Do not embed or vector-search raw conversation messages.
- Do not alter retrieval, reranking, citation storage, or existing conversation UI behavior.

## Data Model

Add nullable fields to `Conversation`:

- `memory_summary: Text`: concise summary of messages before the recent four-turn window.
- `memory_summary_through_message_id: Integer`: ID of the final message represented by `memory_summary`.

The cursor makes summarization incremental and prevents the same messages from being summarized twice. Existing conversations begin with both fields empty and remain usable without migration-side backfill.

## Context Assembly

Immediately before `graph.invoke()`, the chat page will assemble a `conversation_context` value from SQLite:

1. Read the persisted rolling summary, if any.
2. Read the latest eight messages for the active conversation, ordered chronologically. Eight messages equal four complete user-assistant turns.
3. Format the summary and messages with explicit role labels.
4. Pass the result into graph state.

`generate_answer()` will place this conversation context before the current question and retrieved paper context. The current query remains the only retrieval query, so the feature does not change recall or reranking behavior.

For multimodal responses, the same text context is included in the text part of the content payload.

## Summary Schedule

After the assistant response has been persisted, determine which complete turns are older than the latest four complete turns.

- If fewer than two newly eligible complete turns exist after `memory_summary_through_message_id`, do nothing.
- If two or more exist, summarize all newly eligible messages together with the prior `memory_summary` and persist the replacement summary plus its final message ID.

Example: after turn 6, turns 1 and 2 are summarized. After turn 7, no update occurs. After turn 8, turns 3 and 4 are summarized.

The summary prompt must preserve decisions, topics, unresolved questions, constraints, and user preferences relevant to continued discussion. It must not invent facts and should omit citations, greetings, and routine acknowledgements.

## Failure Handling

Summary generation is best-effort. If the LLM call or SQLite update fails, the completed answer is still shown and saved. The next eligible update retries from the unchanged cursor. Context assembly falls back to the recent four turns when no summary exists.

## Components

- `src/database/models.py`: new durable conversation fields.
- `src/database/repository.py`: retrieve recent messages, read/write summary state, and identify newly eligible messages.
- `src/ui/pages/chat.py`: build context before graph invocation and trigger best-effort update after saving the response.
- `src/graph/state.py`: add `conversation_context`.
- `src/graph/nodes.py` and `src/generation/prompts.py`: include the context in text and multimodal answer prompts.
- A focused memory helper module may hold formatting, window selection, and summary prompt construction, keeping UI and repository responsibilities separate.

## Tests

- Recent-message selection returns at most eight messages in chronological order.
- No summary is generated until two complete turns have moved outside the window.
- The cursor advances only after a successful summary persistence.
- Context includes the stored summary plus the latest four turns.
- Generation prompts receive `conversation_context` for text and multimodal modes.
- A summary failure leaves the answer flow and existing summary state intact.

## Acceptance Criteria

- A question can refer to content from any of the last four turns without restating it.
- Earlier discussion remains available through a persisted rolling summary after an application restart.
- Summarization adds at most one extra LLM request for every two turns that leave the recent window.
- Existing RAG answers and citations continue to be generated when summary generation is unavailable.
