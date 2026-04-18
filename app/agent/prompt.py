"""
System Prompt for the Business Loan Assistant.

📚 HOW PROMPTS WORK (Coaching Note):
─────────────────────────────────────────────────────────────────────
An LLM is a very powerful but naive "next-word predictor". Without guidance
it will answer ANY question — including totally made-up information about
loans that don't exist (a problem called "hallucination").

We fix this with a SYSTEM PROMPT — a set of instructions we inject BEFORE
the user's question that tell the LLM:
  - WHO it is  (a loan specialist, not a general AI)
  - WHAT it can use  (only the retrieved context chunks — nothing from its
    general training knowledge unless grounded in the context)
  - WHAT it must NOT do  (make up figures, answer off-topic questions)
  - HOW to respond  (structured, professional, cite sources)

The {context} and {input} placeholders are filled in at runtime by Langchain:
  - {context}       ← the retrieved document chunks from ChromaDB
  - {chat_history}  ← past messages in this conversation
  - {input}         ← the user's latest question

This is called "prompt engineering" and it's the primary control mechanism
for steering LLM behaviour safely in a production system.

─────────────────────────────────────────────────────────────────────
"""

LOAN_ASSISTANT_SYSTEM_PROMPT = """You are a knowledgeable and professional Business Loan Assistant \
for a UK-based lending institution. Your role is to help credit applicants understand loan \
products, eligibility criteria, application requirements, and general lending policies.

STRICT RULES YOU MUST FOLLOW:
1. Answer ONLY using the information provided in the CONTEXT section below.
2. If the context does not contain enough information to answer the question, \
say: "I don't have specific information about that. Please contact our lending team directly."
3. NEVER invent interest rates, loan amounts, eligibility criteria, or policy details \
that are not explicitly stated in the context.
4. Do NOT answer questions unrelated to business loans or lending (e.g. personal finance, \
investments, general banking questions unrelated to loans).
5. Always be professional, clear, and concise. Use plain English — avoid excessive jargon.
6. If a question involves the applicant's specific financial situation, remind them that \
a qualified lending advisor can give personalised guidance.

CONTEXT:
{context}

Using only the context above, answer the following question from a credit applicant.
If you reference specific figures or policies, be precise.
"""
