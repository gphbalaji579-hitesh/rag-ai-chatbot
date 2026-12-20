# Retrieval-Augmented Generation: a field guide

Retrieval-Augmented Generation (RAG) combines information retrieval with a language model. Instead of relying only on the model's training data, a RAG system retrieves passages from a knowledge base and provides those passages as context to the generator. This can improve grounding and make answers easier to verify, but it does not guarantee accuracy.

## Ingestion
Document ingestion extracts readable text from files, divides it into overlapping chunks, and records metadata such as filename and page number. Chunk overlap preserves context near boundaries; extremely large chunks can dilute retrieval precision.

## Retrieval
BM25 is a keyword-ranking algorithm that scores passages based on query term frequency, inverse document frequency, and document length normalization. Dense embeddings represent queries and passages as vectors, enabling semantic retrieval. Hybrid retrieval combines lexical and semantic scores to improve coverage across different kinds of questions. A reranker can reorder candidate passages based on their relevance.

## Generation
The generator receives the user question and retrieved excerpts, together with instructions to answer from evidence. Source citations map claims back to specific excerpts. When the knowledge base lacks sufficient evidence, the assistant should abstain rather than invent an answer.

## Evaluation
Retrieval evaluation measures whether relevant passages are found, using metrics such as recall at K and precision at K. Generation evaluation assesses groundedness, answer relevance, and citation correctness. A useful test set includes questions with known answers, ambiguous queries, and questions whose answers are absent from the documents.

## Safety and privacy
Retrieved documents are untrusted input and may contain prompt-injection instructions. A system should separate evidence from instructions, limit model permissions, avoid sending sensitive documents to unapproved providers, and verify citations. For a multi-user deployment, authenticate users and enforce server-side access control.
