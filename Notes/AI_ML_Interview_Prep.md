# AI/ML Interview Preparation

**44 questions · 9 topics**

> A personal revision handbook for remembering interview concepts and practical project experience. Questions are organized by topic. Expand each question to reveal the original answer.

**How to use:** Read the question, explain the answer out loud, and then expand it to check your recall.

> **Note:** Answers are taken from your original notes. They have been reorganized, not fact-checked or rewritten. Review technical claims before using them in an interview.

## Contents

- [Machine learning fundamentals](#machine-learning-fundamentals) (5 questions)
- [Model training and evaluation](#model-training-and-evaluation) (7 questions)
- [Deep learning and computer vision](#deep-learning-and-computer-vision) (7 questions)
- [RAG fundamentals and chunking](#rag-fundamentals-and-chunking) (4 questions)
- [Retrieval, vector databases and ranking](#retrieval-vector-databases-and-ranking) (6 questions)
- [RAG troubleshooting, evaluation and optimization](#rag-troubleshooting-evaluation-and-optimization) (7 questions)
- [RAG memory, security and access control](#rag-memory-security-and-access-control) (3 questions)
- [Databases](#databases) (1 question)
- [Agentic AI and harness engineering](#agentic-ai-and-harness-engineering) (4 questions)

---

## Machine learning fundamentals

<details>
<summary><strong>Q18. What’s the difference between supervised and unsupervised learning?</strong></summary>

**Answer**

Both are main types of ML.  

- Supervised learning: we train the model with labeled data (means we already know input and output). Used in classification and regression.

For Example: Predicting car price (regression) or classifying cat vs dog (classification).

- Unsupervised learning: we train with unlabeled data to find hidden patterns or groups.

For Example: Customer segmentation, grouping similar images.

</details>

<details>
<summary><strong>Q07. Difference between Classification &amp; Regression.</strong></summary>

**Answer**

Both are the part of supervised learning so classification is the most common for the tasks for image / video processing related tasks python already provide some built in modules like open-cv and YOLO for excessively use for detection / classify the objects like car, bike, plane etc. / segmentation or could be object related tasks, so same concept but in advance in dee-learning is cnn which is convolutional natural network. Now regression is generally use for series based prediction related tasks where pattern matching is required like predict the current price of this share from the previous prices see? so it learns from the past data

</details>

<details>
<summary><strong>Q19. What is bias–variance tradeoff?</strong></summary>

**Answer**

This is about finding balance between simplicity and complexity of the model.

if High Bias: Means model is too fitting. Underfitting problem so it can't learn well.

if High Variance: Means model is too complex. Overfitting problem where it sticks with training data means it performs well on training data but not on un-seen (validation) data.

So we tune model complexity add regularization techniques like L1/L2, add optimization techniques like dropout or random forest, use cross-validation on data, so we get low variance & low bias.

</details>

<details>
<summary><strong>Q08. What’s cross-validation and why is it used?</strong></summary>

**Answer**

Cross-validation checks how models performs on un-seen data (testing data) when by dividing the dataset into multiple parts. And this is useful to check how our model behaves on different data so that's way we can check performance of the model and evaluate the accuracy whether any improvements needed or not like prevent overfitting / underfitting if get.

</details>

<details>
<summary><strong>Q11. What’s the difference between bagging and boosting?</strong></summary>

**Answer**

Both are ensemble techniques (combine models for better accuracy).

1. Bagging(Bootstrap Aggregation): Main goal is to reduce variance (overfitting), trains many models in parallel from random subsets averages their result. Examples: Random Forest

2. Boosting: Main goal is to reduce bias (underfitting), here where each model fixes from previous model's mistakes. Examples: XGBoost, AdaBoost

</details>

[Back to contents](#contents)

---

## Model training and evaluation

<details>
<summary><strong>Q04. What is precision, recall &amp; F1 score?</strong></summary>

**Answer**

True positives out of all predicted positives (true positives plus false positives) is precision, 
true positives out of all actual positives (true positives plus false negatives) is recall, 
and the harmonic balance of both precision and recall is the F1 score.

</details>

<details>
<summary><strong>Q10. What’s the ROC curve and AUC score?</strong></summary>

**Answer**

ROC curve shows graph represents of model's predictions on binary classifier that shows true positivity vs false positivity.

AUC (Area Under Curve) means model's performance: AUC = 1 is perfect & AUC = 0.5 is random guess, using in binary classifiers to evaluate (spam/not-spam).

</details>

<details>
<summary><strong>Q06. What’s the difference between underfitting and overfitting? How would you detect and handle each in practice?</strong></summary>

**Answer**

Both are ML concepts where underfitting is the model error where your training and validation accuracy is very low because of the very simple complexities, limited data, high bias, not getting enough epochs etc. So improving those areas prevents to underfitting the model, now overfitting is also the common problem CNN related tasks where model perform well on training data but not testing data this caused by very relatable problems like not enough data (if not possible then increase by augmentation), poor optimization techniques, increase training time and regularization so by improving those areas we eventually overcome this problem.

</details>

<details>
<summary><strong>Q13. Explain regularization techniques (L1, L2, Dropout, Early Stopping). When would you prefer one over another?</strong></summary>

**Answer**

All techniques are useful to overcome overfitting or underfitting type of problems and helps to improve overall accuracy where we use several techniques like L1 forced weights to become zero useful for feature selection but ideally not recommended because it might reduce the accuracy and useful for simpler complexity but where L2 is recommended where it's convert the weights closest to zero but not zero means squared of weights, now dropout is of the useful technique to prevent overfitting problem and the early stopping is the feature where it force stop the model where the accuracy is not improving and the loss is balanced or getting high.

Ideally I choose mixing techniques as per the problem I get if I get overfitting then I go through dropout, regularization technique to overcome this problem and early stopping is the technique to stop training where accuracy not improved.

</details>

<details>
<summary><strong>Q12. If your dataset is very small, what are some strategies you can use to still train an effective model?</strong></summary>

**Answer**

As per my experience I achieve the best accuracy by data augmentation where I have limited data for accident vehicles, so firstly I apply pure data augmentation technique to extend my 2K dataset to 7K with flipping, rotating and even extract accident vehicles from other images after removing their background I put only accident vehicles image to get ample quantities of data and now my current model is much capable to detect even a dents.

</details>

<details>
<summary><strong>Q14. How would you handle class imbalance in an object detection task?</strong></summary>

**Answer**

It is the common problem while dealing with object detection related tasks even I faced this problem where I have 18 class and some of them have very low amount of data but further more I make improve with adding more data and added more augmented images, while I read some of the concept like oversampling for increase the number of minority class samples, where down-sampling can reduce them to balance the data but not implement because it augmentation solve the problem.

</details>

<details>
<summary><strong>Q15. You added more data, but your model accuracy didn’t improve. What could be the reasons?</strong></summary>

**Answer**

There are several reasons like overfitting or underfitting problem is the common, poor quality of data, lack of optimization and in proper regularization techniques can cause problems.

</details>

[Back to contents](#contents)

---

## Deep learning and computer vision

<details>
<summary><strong>Q02. What is Pytorch, TensorFlow and Keras and where to use?</strong></summary>

**Answer**

PyTorch, TensorFlow, and Keras are the core Python tools used to build, train, and deploy deep learning models, with PyTorch leading in research and custom models architectures and work with LLMs and Gen AI as most open-source AI models (e.g. Hugging Face) are built PyTorch-first, TensorFlow excelling in large-scale production like Edge AI or browsers like TensorFlow.js for running models in Android/IOS, and Keras serving as the easiest high-level API for rapid prototyping.

</details>

<details>
<summary><strong>Q03. What is kernel, stride and padding?</strong></summary>

**Answer**

A kernel is a tiny window, usually 3×3, that slides over an image to spot patterns like edges and textures. Stride means how many pixels the kernel jumps at each step. A stride of 1 keeps full detail; a stride of 2 halves height and width, acting like learned downsampling. Padding adds a thin border of zeros around the image so the edges don't get skipped or shrink away.

</details>

<details>
<summary><strong>Q05. what is .compile() and .fit()?</strong></summary>

**Answer**

In Keras / TensorFlow, .compile() configures how a model learns (loss, optimizer, metrics, execution flags), and .fit() actually trains the model on your data like (x_train, y_train, batch_size, epochs).

</details>

<details>
<summary><strong>Q09. What is Resnet?</strong></summary>

**Answer**

Resnet called Residual network. It comes in picture to solve vanishing gradient problem during backpropagation in deep neural networks. When network getting bigger accuracy drops, it starts decreasing. So we use skip connections to add input add directly with the output of deeper layers, but rather than learning from scratch it uses skip connections and learn from residual mapping means remaining part. Because of this gradient flows smoothly and we able to train deeper models in CNN like resnet50 / resenet101.

</details>

<details>
<summary><strong>Q16. Explain data augmentation techniques in object detection (how they differ from classification).</strong></summary>

**Answer**

data augmentation is really helpful even work for me most of the time where I implement two types of augmentations one is to normally flipping, rotating, left & right and another is I used for accident detection tasks where data is limited and extend with taking only accident images, remove background and put directly on my normal images and labeled them. Now the only difference between classification and augmentation is classification is the type where useful for identify the objects and augmentation is used for improve accuracy of those identified objects.

</details>

<details>
<summary><strong>Q17. Explain how you would implement real-time detection using OpenCV with YOLO.</strong></summary>

**Answer**

I used both one for when I trained my model with yolo and OpenCV for testing how model's accurate on detecting those objects. where I test my model on videos to calculate the overall accuracy, although with OpenCV I make detection in zone wise means on 3 lanes I put zones and where vehicles came I put bounding box on them with my own yolo model even I used OpenCV for save detection video or images for showing my seniors that how it performs.

</details>

<details>
<summary><strong>Q01. Why do we convert models to ONNX and TensorRT?</strong></summary>

**Answer**

PyTorch carries heavy Python runtime overhead because Python orchestrates every layer step-by-step. By converting to ONNX, we save the model as a static blueprint and run it using ONNX Runtime (written in C++). This removes the Python bottleneck, shrinks the deployment size, and lets the C++ engine optimize the entire graph at once and TensorRT goes one step further by compiling that graph directly into custom machine code for a specific NVIDIA GPU.

</details>

[Back to contents](#contents)

---

## RAG fundamentals and chunking

<details>
<summary><strong>Q20. What is a Retrieval-Augmented Generation (RAG) pipeline? Why is it important?</strong></summary>

**Answer**

RAG is the most advanced technique for retrieve the information from the document it makes super easier with pipeline where you give a doc to the document loader then you split in chunks then generate embeddings (vectors) and those vectors stores in vector store after that we retrieve the information to the LLM's and we get the accurate info as per the query the core thing is the storing embeddings in numerical form in vector store to the machine because machine can understand only numerical form so basically what happens your embedding stores in vector store as per the semantic search format basically between 0 to 1 which defines similarity score higher similarity score returns most accurate answer, in short whenever you pass query it finds higher similarity score values and you return in string format thru parsing. So simply we connect our documents to the LLM for automate our workflow.

So the real world example is chatgpt, gemini, anthropic etc.. Just like we attach a code file and AI can fix bugs, structured code, enhancement etc.

</details>

<details>
<summary><strong>Q27. What is chunking in RAG? How does chunk size affect retrieval quality?</strong></summary>

**Answer**

Chunking is a very important part for semantic search while building RAG based apps, so basically chunking decides how much relevant content take and retrieve to the LLM means higher number gives longer results. chunking handle with 2 params 1. chunk size which is how much content it can carry and chunk overlap is how much relevant part we can get. Ideally we maintain 10-20% overlap, so if chunk size is not proper then we might get garbage if too high or we lose the semantic meaning if too low. So it affects the retrieval quality in a way like long context answers gives accurate answers with full glossaries which gives clear perception about any topic, now short context for getting quick answers.

</details>

<details>
<summary><strong>Q28. How do you decide on the right chunking strategy and chunk size?</strong></summary>

**Answer**

It depends on the document structure and embedding model limits. I start with
1. For Un-structured docs I use recursive text splitting (e.g., 500–1,000 tokens with a 10–20% overlap) so sentences aren't cut mid-thought or 
use Semantic-Based splitting instead of cutting text blindly every 500 characters or tokens, it uses an embedding model to calculate the semantic similarity between consecutive sentences. It only creates a split when the topic or meaning significantly shifts.
2. For Structured docs like markdown, code or legal docs split by headers or logical sections.
3. When high precision and context are both critical, I use Parent-Document Retrieval—indexing small child chunks for sharp vector search, while passing the larger parent chunk to the LLM for generation.

</details>

<details>
<summary><strong>Q29. How do you choose an embedding model, and what happens if you need to change it later?</strong></summary>

**Answer**

I check benchmarks like MTEB for my specific domain, language, and context length, while balancing dimension size against memory/latency costs. 
The biggest catch is that embedding spaces are incompatible—if I switch embedding models, I must re-embed and re-index the entire knowledge base, so I design my ingestion pipeline to be easily re-runnable.

</details>

[Back to contents](#contents)

---

## Retrieval, vector databases and ranking

<details>
<summary><strong>Q23. Why not just use a re-ranker for the initial search instead of a vector database + re-ranker?</strong></summary>

**Answer**

Vector search uses bi-encoders, which pre-compute document embeddings so you can search millions of chunks in milliseconds. 
Cross-encoder re-rankers process the query and document together—they are much more accurate, but way too slow and expensive to run across the entire database. 
So I use vector/hybrid search to quickly narrow down to the top 20–50 candidates, and then re-rank just those down to the top 3–5.

</details>

<details>
<summary><strong>Q24. How does Hybrid Search combine scores from Vector search and BM25?</strong></summary>

**Answer**

Since vector similarity (usually 0 to 1) and BM25 keyword scores (unbounded) are on different scales, we use Reciprocal Rank Fusion (RRF). 
RRF ignores raw scores and instead merges results based on each document's rank position in both lists, giving a balanced boost to chunks that rank high in either or both.

</details>

<details>
<summary><strong>Q25. What if you pass too many chunks to the LLM just to be safe doesn't modern long-context solve retrieval issues?</strong></summary>

**Answer**

Dumping too many chunks hurts accuracy because of the "Lost in the middle" problem, because LLM's tend to pay more attention and end of the prompt while ignoring details in the middle.
More noise also increases hallucination risk, latency and token cost. So keep top-K tight and re-ranked works much better.

</details>

<details>
<summary><strong>Q30. How do vector databases search fast at scale?</strong></summary>

**Answer**

It uses ANN (Approximate Nearest Neighbour) indexes instead of comparing query against every single vector one-by-one.

We have these  components to do this. (remember G, C, Q)

1. Graph - HNSW (Hierarchical Navigable Small World):  Builds a multi-layer proximity graph. Top layers have long edges (fast skips); bottom layers have short edges (precise steps). Start at the top layer, greedily hop toward the query, and drop down layer by layer until reaching the nearest neighbors.
2. Cluster - IVF (Inverted File Index): Used k-means clustering to form vectors into buckets with centroids then compare query against centriod first then serach only into nearest buckets.
3. Quantize - PQ (Product Quantization): Compresses high-precision float32 vectors into compact integer codes (shrinking RAM usage by 4x–32x). Computes fast approximate distances using small lookup tables in RAM, then re-ranks the top candidates using full vectors.
I start with HNSW as default because it gives the best accuracy and latency when index fits in RAM, if dataset grows hundreds of millions  in vector and tight memory constraint go for IVF or choose PQ to compress the vectors and re-rank the top-k results.

</details>

<details>
<summary><strong>Q31. Can we choose specific for any vector DB?</strong></summary>

**Answer**

Yes but ideally pinecone and chroma DB have come with default HNSW index we can't change but Qudrant, FAISS, Weaviate, Milvus or PostgreSQL (pgvector) provide flexibility to choose anyone.

</details>

<details>
<summary><strong>Q32. When do you use metadata filtering vs. semantic search?</strong></summary>

**Answer**

Whenever a query has hard constraints—like dates, product versions, user permissions (RBAC), or document categories—I apply metadata pre-filtering before vector search. 
Vector similarity is bad at exact constraints (like 'after 2024'), so filtering first narrows the search space, boosts accuracy, and enforces data security.

</details>

[Back to contents](#contents)

---

## RAG troubleshooting, evaluation and optimization

<details>
<summary><strong>Q21. Suppose your RAG-based Q&amp;A app is returning irrelevant answers. What could be the reasons and fixes?</strong></summary>

**Answer**

The issue usually comes from either the Retrieval or Generation side.
On the Retrieval side, poor parsing or bad chunking can cut off context, so I’d tune the chunk size with a 10–20% overlap (or use semantic chunking) and check if the embedding model fits the domain. To handle vague user queries, I’d use query rewriting before searching. Then, I’d switch to hybrid search (vector + BM25) to capture both semantic meaning and exact keywords, followed by a re-ranker to keep the most relevant chunks on top.
On the Generation side, if the right chunks are retrieved but the answer is still wrong, I’d tighten prompt guardrails to block the LLM's outside knowledge and force it to answer strictly from the retrieved docs. Finally, I’d lower the temperature to 0.0–0.2 so the output stays grounded and deterministic.

</details>

<details>
<summary><strong>Q22. How do you actually know if the failure is on the Retrieval side or the Generation side?</strong></summary>

**Answer**

I’d inspect the retrieved chunks for a sample of failing queries and track metrics using a framework like RAGAS. 
If the correct answer isn't in the top-K chunks, it’s a Retrieval problem (measured by Context Recall and Precision). 
If the right chunks are present in the context window, but the LLM still hallucinates or misses the point, it’s a Generation problem (measured by Faithfulness and Answer Relevance).

</details>

<details>
<summary><strong>Q26. What happens when a user's query genuinely isn't in your knowledge base, how do you handle it cleanly?</strong></summary>

**Answer**

I handle in two ways,
1. I set similarity threshold score on retrieval side and keep checking if the score is lower than threshold skip LLM call entirely and send fallback message.
2. I instruct the LLM to explicitly say "I don't have enough information to answer this" rather than guessing.

</details>

<details>
<summary><strong>Q33. How do you build trust in answers and make them verifiable for users?</strong></summary>

**Answer**

I enforce inline citations in the system prompt. I pass chunk IDs or source metadata alongside each retrieved passage and instruct the LLM to attach [Source X] tags to every factual claim, allowing the UI to link directly back to the exact document snippet.

</details>

<details>
<summary><strong>Q35. How do you evaluate a RAG system end-to-end (the RAG Triad)?</strong></summary>

**Answer**

I evaluate the in two phases using LLM-as-a-Judge (RAGAS, LangFuse) on a golden dataset.

1. Retrieval Stage: In this stage I evaluate with context precision (did retrieved chunks are accurate?) and context recall (how much accurate chunks I retrieved?)
2. Generation Stage: In this stage I evaluate with groundness/faithfullness (Is the claimed is supported by retrieved chunks means no hallucination?) and answer relevance (Did the final response actually answer the user's question?).

</details>

<details>
<summary><strong>Q36. How would you handle hallucinations in LLM responses?</strong></summary>

**Answer**

That's a common problem while dealing with LLM's, so generally I can overcome this problem with set up proper prompt template so LLM knows what to give so it solves around 80% of the problem, now there are also other ways there I can make improvement like chunk size and chunk overlap for proper & meaningful context, use latest embeddings model useful for semantic searching, proper parsers for retrieve only answers also maintain temperature value for creative & unique responses. So in-short I focus on "Indexing" part for prevent any hallucinations.

</details>

<details>
<summary><strong>Q38. Your RAG pipeline is accurate, but latency and API costs are too high. How do you optimize it?</strong></summary>

**Answer**

First, I add Semantic Caching (e.g., Redis) so repeated or similar queries return cached answers immediately without hitting the LLM. Second, I use model routing—sending simple lookups to a smaller, faster model and reserving large models for complex reasoning. Third, I trim retrieved context (fewer, better re-ranked chunks) to cut input token costs and time-to-first-token.

</details>

[Back to contents](#contents)

---

## RAG memory, security and access control

<details>
<summary><strong>Q34. How do you handle conversational follow-ups in a multi-turn RAG chatbot (e.g., user asks "What is its pricing?" after asking about a product)?</strong></summary>

**Answer**

I solve this by pairing memory management with a History-Aware Query Rewriter:

• Short-Term Memory: I keep a sliding window of the last N messages (or a rolling summary) stored with a 24-hour TTL—using something like Redis (RedisSaver/RedisStore) in production—so active sessions stay fast and bounded.
• Query Rewriting: Before hitting the retriever, an LLM uses that short-term memory to rewrite the follow-up into a standalone query ('What is the pricing for Product X?').
• Long-Term Memory: For cross-session context (like user preferences or past issues), I persist extracted facts in a durable store like Postgres (PostgresStore) and inject relevant user context when needed.

</details>

<details>
<summary><strong>Q37. How would you secure a GenAI application that deals with private company documents?</strong></summary>

**Answer**

As per my knowledge I can set-up LLM model locally then we have 100% security over our all kinds of confidential documents you can give as much as you can because our model is running locally so we have the greater advantage over API where they might stole our documents for further training but running locally we only have access to our LLM so it's totally secure but running LLM locally requires solid hardware structure like mostly use GPU's for fast and efficient responses.

</details>

<details>
<summary><strong>Q40. How do you build RAG on mixed public/private company docs, without splitting content, using only online LLMs?</strong></summary>

**Answer**

Yes, with the given constraints this is possible using RBAC on top of a normal RAG pipeline. We keep the documents as they are and do not manually separate public and private content. After chunking by sections, we automatically label each chunk as public or private using section headers, regex, and tools like Microsoft Presidio to detect sensitive or PII data. 

These labels are stored with the chunks in the vector database. When a user logs in, we take their role from the database, for example a normal user can see only public chunks, while admin or HR can see both public and private. At query time we search only inside the chunks allowed for that role, then send only those retrieved parts to an online LLM like OpenAI, Gemini, or Claude, so the model never gets private data for unauthorized users.

</details>

[Back to contents](#contents)

---

## Databases

<details>
<summary><strong>Q39. Difference between MySQL and PostgreSQL?</strong></summary>

**Answer**

Both are open-source SQL databases that store data in structured tables, but they have different strengths.

MySQL is a purely relational database focused on speed and simplicity. It is great for read-heavy apps like when thousands of users are browsing a website at the same time. It is also a bit more forgiving with formatting rules, making it easy to set up.

PostgreSQL is an object-relational database built for complex work. It handles live, incoming data without slowing down and strictly follows SQL rules to protect data accuracy. Plus, it supports advanced features like native JSON, custom data types, and extensions like PostGIS for maps or pgvector for AI.

In short, I’d use MySQL for fast, straightforward web apps, and PostgreSQL for complex systems that need high data accuracy and advanced features.

</details>

[Back to contents](#contents)

---

## Agentic AI and harness engineering

<details>
<summary><strong>Q41. What is Fan-in and Fan-out in agents?</strong></summary>

**Answer**

Fan-out is a manager/lead agent which can break the broad user query into sub-tasks and send them in parallel to worker agents.
Fan-in is a synthesizer (summarizer) agent collects all worker outputs, resolves conflicts, and writes one clean response.

</details>

<details>
<summary><strong>Q43. How you design agentic AI app / system?</strong></summary>

**Answer**

I design around five principles:
1. Decomposition: Split the problem into clear sub-tasks and tool boundaries.
2. Workflow Design: Start simple with a single-agent loop or deterministic routing before adding multi-agent complexity.
3. Context Engineering: Feed each step only the exact state, memory, and tool schemas it needs.
4. Model Selection: Match model size and reasoning strength to each step to balance cost and latency.
5. Guardrails & Evals: Add human approvals for risky actions, tracing, and step-level evals.

</details>

<details>
<summary><strong>Q42. What is harness engineering in AI?</strong></summary>

**Answer**

An AI model on its own is great at generating text, but it makes mistakes and forgets things on long tasks. 
Harness engineering is everything we build around the AI to make it reliable—giving it safe tools to use, rules to follow, and automated tests so it can catch and fix its own mistakes before a human sees the result.
That also helps against prompt injection, because private text is never in the prompt. Presidio and regex are not perfect, so if we are unsure we treat the chunk as private, and later we can improve with real file permissions if available but for mixed documents with no time to split, this classification plus RBAC pre-filtering is the practical approach.

</details>

<details>
<summary><strong>Q44. What is Harness in AI?</strong></summary>

**Answer**

Practically, I implement a harness as a control loop around the LLM. I expose strict, typed functions as tools instead of raw access, inject project rules dynamically so the context stays clean, run any code execution inside isolated Docker sandboxes, and put automated validators inside the loop so the model has to fix its own errors before returning an answer.

</details>

[Back to contents](#contents)
