# YouTube Brain — What We Are Building

## One-line pitch

A free, open-source web app that lets you index any YouTube channel and ask it questions — getting answers with exact timestamp citations you can click to jump to the moment in the video.

---

## The problem we are solving

YouTube is the world's largest knowledge base. Thousands of hours of lectures, tutorials, interviews, and podcasts exist on every topic imaginable. But it has one critical flaw: **you cannot search it by meaning**.

The native YouTube search is keyword-only and searches titles and descriptions, not what was actually said. If you want to know "what did Andrej Karpathy say about tokenization in transformers?", you have to manually scrub through dozens of videos. There is no way to query the content of what was spoken.

**YouTube Brain solves this** by indexing every word spoken in a channel and letting you query it semantically — the way you would ask a person who had watched every video.

---

## Who this is for

| User type | Their pain | How the app helps |
|---|---|---|
| Students | Can't find which lecture covered a specific concept | Ask "explain backpropagation" → get the exact timestamp |
| Researchers | Need to survey hours of content from one creator | Ask cross-video synthesis questions |
| Developers | Follow technical channels and can't find specific code explanations | Query by concept, not keyword |
| Fans / enthusiasts | Want to find what a creator said on a topic | "What did X say about Y?" with a direct clip link |

---

## Core features

### Feature 1 — Channel indexing
- Input a YouTube channel URL or channel ID
- The app fetches all video metadata and transcripts automatically
- Shows live indexing progress (how many videos processed out of total)
- Stores the index locally so you never re-index the same channel twice
- Supports channels with 500+ videos

### Feature 2 — Natural language question answering
- Type any question in plain English
- Answers are grounded strictly in what was said in the videos
- No hallucination: if the channel never covered a topic, the app says so
- Answers cite exact video titles and timestamps

### Feature 3 — Timestamped citations with deep links
- Every claim in the answer is linked to the exact moment in the video
- Citations render as clickable links: `[Video Title at 12:34] → opens YouTube at that second`
- Multiple citations per answer when the answer is supported by multiple videos

### Feature 4 — Hybrid retrieval (under the hood)
- Combines semantic search (embedding similarity) with keyword search (BM25)
- This means it handles both "what did he say about gradient descent?" (semantic) and "find every mention of GPT-4" (exact term) reliably
- User never sees this — it just works better than pure vector search

### Feature 5 — Cross-video synthesis
- Ask questions that span multiple videos: "How has the creator's view on LLMs changed over time?"
- The app retrieves relevant chunks from across the entire channel and synthesises an answer

### Feature 6 — Zero-cost deployment
- Fully free stack — no paid APIs, no paid hosting
- Uses free-tier services throughout: Hugging Face for embeddings, Vercel/Railway for hosting, Qdrant free tier for vector storage
- Estimated running cost: $0/month for personal use, <$5/month for high-traffic public deployment

---

## What it does NOT do (v1 scope boundaries)

- Does not transcribe videos that have no captions (relies on YouTube's own transcripts)
- Does not handle non-English channels in v1 (multilingual support is a v2 feature)
- Does not store video thumbnails or play video inline (links out to YouTube)
- Does not support private or unlisted videos
- Does not do real-time indexing of new uploads (manual re-index trigger for now)

---

## The answer quality contract

Every answer the app produces must satisfy four properties:

1. **Grounded** — every factual claim comes from a retrieved transcript chunk, not the LLM's parametric memory
2. **Cited** — every claim has an inline citation with video title and timestamp
3. **Honest about gaps** — if the channel never covered a topic, the app says "this channel does not appear to have covered this topic" rather than hallucinating an answer
4. **Exact on quotes** — if a direct quote is given, it reproduces what was said verbatim from the transcript, not a paraphrase

---

## Example interactions

**Query:** "What did Andrej Karpathy say about how transformers handle positional encoding?"

**Answer:**
> Karpathy explains that positional encoding is added to the token embeddings before the attention layers to give the model a sense of order, since self-attention is inherently permutation-invariant [Neural Networks: Zero to Hero at 34:21]. He notes that the original paper used sinusoidal encodings but modern models often use learned positional embeddings [Let's build GPT at 1:02:45]. He emphasises that without positional encoding, the model would treat "dog bites man" and "man bites dog" identically [Neural Networks: Zero to Hero at 34:55].

---

**Query:** "Has this channel covered RLHF?"

**Answer:**
> Yes. RLHF (Reinforcement Learning from Human Feedback) is discussed in the context of how GPT-4 was trained to follow instructions [State of GPT at 18:12]. Karpathy describes it as a three-stage process: pretraining, supervised fine-tuning, and reward modelling [State of GPT at 19:04]. He notes that the reward model is itself a language model trained to predict human preferences between outputs [State of GPT at 21:33].

---

## Success metrics for v1

| Metric | Target |
|---|---|
| Index a 100-video channel | Under 10 minutes |
| Query response time | Under 5 seconds |
| Answer faithfulness (manual eval, 20 queries) | 90%+ claims verifiable in cited chunks |
| Timestamp accuracy | Cited timestamp within 30 seconds of where the content appears |
| Zero-cost operation | $0/month for personal use |
