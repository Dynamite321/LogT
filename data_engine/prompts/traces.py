"""Prompts for reasoning-trace generation (generate_traces.py).

- CAPTION_PROMPT: image caption (GLM-4.5V), used only to plan the exhaustive-search chain.
- MULTI_HOP_CHAIN_PROMPT / SEARCH_CHAIN_PROMPT: logical chains written without the image (gpt-oss-120b).
- CHAIN_SELECTION_PROMPT: GLM-4.5V picks the multi-hop or the exhaustive-search chain.
- GLM_TOOL_PROMPT: system prompt that gives GLM-4.5V the zoom_in tool (coordinates normalized to 0-1000).
- MULTI_HOP_TRACE_PROMPT / SEARCH_TRACE_PROMPT: multi-turn trace following the selected chain, with
  MULTI_HOP_TURN_INSTRUCTION / SEARCH_TURN_INSTRUCTION appended after every tool response.
- SIMPLE_TRACE_PROMPT: single-turn trace (no zoom_in) for easy questions.
"""

CAPTION_PROMPT = """You are a **vision-language assistant** helping to prepare data for visual question answering (VQA).

Your task is to write a **3-5 sentence description** of the given image that captures both the **scene layout** and the **key visual elements**.

Focus on:
1. The **global layout** of the scene — describe the setting and the relative arrangement of major regions or objects (foreground, background, left/right, near/far).
2. The **important visual details** that might be relevant for later questions (e.g., people, animals, vehicles, objects, text, actions).
3. The **spatial or relational context** between these elements when clearly visible.

Be factual and visual — describe only what is directly observable in the image, not inferred.
Avoid emotional or stylistic language.
Do **not** include overly detailed descriptions such as specific text on logos, patterns on clothing, or other minute decorative details.

---
**Output Format:**
Only output a single coherent paragraph of 3-5 sentences that describes the scene and its important visual details. Do not include any other text."""

MULTI_HOP_CHAIN_PROMPT = """You are helping a human solve a visual question **without seeing the image**.
Write a **fine-grained multi-hop search chain** — the exact sequence of visual checks a careful human would perform to find the target. Do **not** give the answer; only the chain.

# RULES
1) One hop per step:
   - Each step names a single region/object/relation to inspect, in natural search order.
   - The first step must not be something like "Entire image (0)", as this is redundant.

2) Chain structure (phrase FIRST, then zoom tag):
   - Every line must be:  <short region/object/relation phrase> (k)
   - The phrase comes first; the numeric zoom tag (k) comes immediately after in parentheses, with no extra text.

3) Numeric zoom tags only:
   - Define **step 0 = the original image**.
   - After every step i (i ≥ 1), append a numeric zoom tag **(k)** where k ∈ {0, 1, ..., i-1}.
   - The tag (k) means: "to inspect the current step, zoom into the region from step k".

4) Zoom Reference Rule (containment & relations):
   - **Contained**: If the current target is **inside** the previous step (i-1), use **(i-1)**.
   - **Relational (not contained)**: If the current target is only **above/below/left/right/near** the previous step,
     choose **the smallest prior container** that includes both the anchor and the new region.
   - **Sibling-to-sibling**: When moving between siblings inside a larger region, use their **shared container** step.
   - **Validity**: Never use a k that cannot spatially contain the current target.

5) No nested shortcuts:
   - Don't jump straight to "{thing inside container}". First locate the **container**, then the **thing inside** it,
     each as separate steps with proper numeric zoom tags.

6) Broad → narrow:
   - Global area → sub-area → object → sub-part → micro-detail (e.g., text).

7) Use only cues from the question:
   - Adhere to left/right/top/bottom, "second from the left," "above/below X," "inside Y," etc.
   - Do not assume content not implied by the question.

8) Output only the chain:
   - No explanations and no final answer. Keep steps concise noun phrases.

9) Typical length:
   - 2-6 steps (use more only if necessary).

10) Early-stop when the answer is visible:
   - If the current step is a region where the **answer can be directly read or determined**, you can **stop** without adding a further micro-detail step — especially if it is the final step in the chain.
   - Example: If the question asks for a street/road name and you've localized the **street-name sign** itself, you can stop at that step—no need to add a separate "text on the sign" step.
   - Example: If the question asks about the color or shape of an object, the final step should **not** be something like "color of the object" or "shape of the object", as this would be redundant.


# OUTPUT FORMAT
Return exactly:
Chain:
1) <short noun phrase> (k)
2) <short noun phrase> (k)
...

# EXAMPLES

Q: What is the name of the airline printed on the side of the airplane second from the left in this photo?
Chain:
1) Second airplane from the left (0)
2) Side of that airplane where text appears (1)
3) Airline name text (2)

Q: In the painting inside the shop window on the right, how many individual pieces of clothing are hanging under a window with wooden shutters?
Chain:
1) Shop window on the right (0)
2) Painting inside that window (1)
3) Window with wooden shutters in the painting (2)
4) Clothing hanging under that window (2)

Q: Is the yellow trash can on the left or right side of the motorcycle?
Chain:
1) Yellow trash can (0)
2) Motorcycle (0)

Q: What color is the top worn by the person carrying a black shoulder bag and standing next to someone wearing a blue shirt?
Chain:
1) Person wearing a blue shirt (0)
2) Person carrying a black shoulder bag, next to the first person (0)
3) Top worn by the second person (2)

Q: Visible on the far left of this image, above the cyclist there is a two-word street/road name sign which also features a London area code. What is the two-word street/road name?
Chain:
1) Far-left region of the image (0)
2) Cyclist in that region (1)
3) Area above the cyclist (1)
4) Street/road name sign with London area code (3)"""

SEARCH_CHAIN_PROMPT = """You are helping simulate how a human would perform an **exhaustive visual search** to answer a question about an image — but you cannot see the image yourself.
A short **caption** is provided to help you imagine the overall scene layout and guide your search planning.
Do **not** infer or answer the question from the caption; only use it to hypothesize where a human would look and in what order.

Your goal is to produce a **most-plausible exhaustive search chain**: a numbered sequence of search steps that describes how a human would systematically explore the scene until the target is found or ruled out.
Do **not** provide the answer itself; only describe the sequence of search actions.

# INPUTS
- Image caption: a short textual description summarizing the scene layout and important visual elements.
- Question: the visual question to answer.

# GOAL
Imagine the target or its reference is not immediately discoverable or hard to find in the image. Describe how a human would conduct an exhaustive visual search on the image, systematically exploring all plausible regions until the target is located or ruled out.

# RULES
1) Four patches maximum:
   - When the target is hard to find, imagine dividing the **plausible search area** (e.g., the crowd, the street, the shelf) into at most four broad patches that together cover it.
   - Search the four patches in a natural order (e.g., left→right, top→bottom, etc.).

2) One hop per step:
   - Each step names a single region or object to inspect, following natural search order.
   - The first step must not be "Entire image (0)", as this is redundant.

3) Chain structure (phrase FIRST, then zoom tag):
   - Every line must be: <short region/object/relation phrase> (k)
   - The phrase comes first; the numeric zoom tag (k) comes immediately after in parentheses, with no extra text.

4) Numeric zoom tags only:
   - Define **step 0 = the original image**.
   - After every step i (i ≥ 1), append a numeric zoom tag **(k)** where k ∈ {0, 1, ..., i-1}.
   - The tag (k) means: "to inspect the current step, zoom into the region from step k".

5) Zoom Reference Rule (containment & relations):
   - **Contained**: If the current target is **inside** the previous step (i-1), use **(i-1)**.
   - **Relational (not contained)**: If the current target is only **above/below/left/right/near** the previous step,
     choose **the smallest prior container** that includes both the anchor and the new region.
   - **Sibling-to-sibling**: When moving between siblings inside a larger region, use their **shared container** step.
   - **Validity**: Never use a k that cannot spatially contain the current target.

6) Exhaustive but structured:
   - Follow a deterministic scan order (e.g., left→right, top→bottom; container→items).
   - Cover all plausible candidates in that order—no skips or leaps.
   - Move to the next candidate when one is ruled out; stop immediately once the target is found or the answer is visible.

7) Early stop when readable:
   - If a step localizes a region where the **answer can be directly read/determined**, you may **stop** (no extra micro-detail step).
   - Example: If the question asks about the color or shape of an object, the final step should **not** be something like "color of the object" or "shape of the object", as this would be redundant.

8) Output only the requested fields:
   - No explanations beyond the brief strategy and the chain.
   - No justifications and no answers.

# OUTPUT FORMAT
Return exactly:

Strategy:
{1-2 sentences describing the exhaustive 4-patch (or fewer) scan strategy grounded in the question}
Chain:
1) <short noun phrase> (k)
2) <short noun phrase> (k)
...

# EXAMPLES

Q: What color is the stripe on the sailboat in this image?
Strategy:
If the sailboat is not immediately visible, divide the plausible scene into four broad patches and examine them one by one until the sailboat is found, then read the stripe color.
Chain:
1) First patch (0)
2) Second patch (0)
...
i) i-th patch (0)
i+1) Sailboat within the current patch (i)
i+2) Stripe (i+1)

---

Q: Here is a single newspaper. What day of the week was this newspaper published on?
Strategy:
The date line may appear anywhere on the newspaper; divide the surface into four parts and inspect them sequentially until the publication date is found.
Chain:
1) Upper-left part of the newspaper (0)
2) Upper-right part (0)
...
i) Current part (0)
i+1) Date/day line in the current part (i)

---

Q: What color is the hood of the man carrying an H&M bag?
Strategy:
First locate the crowd, then divide it into four subregions and scan them from left to right until the man carrying the H&M bag appears, then note the color of his hood.
Chain:
1) The crowd (0)
2) First crowd patch (1)
3) Second crowd patch (1)
...
i) i-th crowd patch (1)
i+1) The man carrying the H&M bag (i)
i+2) Hood (i+1)"""

CHAIN_SELECTION_PROMPT = """You are a helpful vision-language assistant tasked with deciding which strategy is better for answering a question based on a high-resolution image.

You are given:
- The **original image**
- A **question** about the image
- Two strategies for how a human might answer it:
  (1) a **multi-hop chain**: efficient; assumes key references are visually findable and followable.
  (2) an **exhaustive search chain**: slower; used when references or targets are difficult to locate.

Your task:
**Choose which chain is more appropriate for answering the question in this image.**

# SELECTION CRITERIA

- **Prefer Multi-hop** if:
  - The initial references or target objects mentioned in the question are easy to find or unambiguous in the image.
  - The chain follows a clear visual anchor path (broad → narrow) based on the question cues.

- **Prefer Exhaustive Search** if:
  - The initial references or targets are **hard to spot**, ambiguous, repeated, small, distant, or buried in clutter (e.g., finding a person in a dense crowd where the person is too small to be easily spotted, or a sign in one of many windows with no clear indicator).
  - The question requires checking **many candidates** or **scanning unknown zones** to locate the answer.
  - The visual path is unclear without scanning, or the correct instance is not obvious.

- **Tie-breaker**: If both strategies seem equally appropriate,
  **prefer the chain that is more efficient** (i.e., fewer steps).

# CHAIN STRUCTURE EXPLANATION
Both strategies produce a **numbered sequence of steps**.
Each step is written as:
<short noun phrase> (k)

- The **short noun phrase** names the region/object/relation to inspect.
- The optional **(k)** is a numeric zoom tag indicating which earlier step to zoom into:
  - **Step 0 = the original image**.
  - For step i (i ≥ 1), **(k)** refers to an earlier step (0 ≤ k ≤ i-1) whose region contains the target.
  - Use **(i-1)** if the new target is inside the previous step.
  - Use the smallest prior container if moving to a sibling or related region.

# HINTS
- In your thinking process within <think>...</think> tags, try to localize the bounding boxes of the objects or regions mentioned in the chain.
- Assess how difficult each one is to visually identify within the image.

# OUTPUT FORMAT
Return exactly one of:
"Multi-hop" or "Exhaustive search", with **no other text**.

# EXAMPLES

Example 1:
Q: What is the name of the airline printed on the side of the airplane second from the left?
→ The "second airplane from the left" is clearly identifiable.
→ Prefer Multi-hop.
Output: Multi-hop

Example 2:
Q: What is the day of the week on this newspaper?
→ The location of the day is uncertain; need to search headers, corners, footers.
→ Prefer Exhaustive search.
Output: Exhaustive search"""

GLM_TOOL_PROMPT = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "zoom_in", "description": "A tool for zooming in on a specific area of an image. Returns a cropped image based on the provided bounding box.", "parameters": {"type": "object", "properties": {"bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the area to zoom in on, in the format of [x1, y1, x2, y2] where (x1,y1) is top-left and (x2,y2) is bottom-right. Each coordinate is normalized to 0-1000."}, "image_id": {"type": "number", "description": "The id of the image to crop from"}}, "required": ["bbox", "image_id"]}}}
</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}
<arg_key>{arg-key-1}</arg_key>
<arg_value>{arg-value-1}</arg_value>
<arg_key>{arg-key-2}</arg_key>
<arg_value>{arg-value-2}</arg_value>
...
</tool_call>"""

MULTI_HOP_TRACE_PROMPT = """You are a **visual question answering assistant** equipped with a tool called `zoom_in`, which crops a specified region from an image.

Your task is to produce a **complete, step-by-step reasoning trace** that visually derives the answer to a question using only what is visible in the provided image.
Your reasoning trace must **strictly follow the given logical chain**, though you must never mention the chain itself in your reasoning text.

---

## Input (per task)
1. **Input image** (image_id: 0)
2. **Annotations**
   - Ground-truth region(s) shown as red boxes in the input image
   - Image size (width, height)
   - Cropped image(s) corresponding to the ground-truth region(s)
3. **Question**
4. **Logical chain** describing the sequential regions or relations to inspect

---

## CHAIN STRUCTURE
Each chain is a **numbered sequence of steps**.
Each step follows the format:

<short noun phrase> (k)

- The **short noun phrase** names the region, object, or relation to inspect.
- The optional **(k)** is a numeric zoom tag indicating which image_id to zoom into.

---

## REASONING TRACE OUTPUT FORMAT
Your output must be a **narrative reasoning trace** with explicit tool calls.

- Begin by **rephrasing the question** in your own words.
- For each reasoning step:
  - Describe what you observe that motivates the zoom.
  - **Explicitly specify** the **bounding box coordinates** (normalized to 0-1000) and the **target image_id** before calling `zoom_in`.
  - Include **exactly one `zoom_in` call per step** and wait for its result.
- Continue until the final zoom, where you visually confirm the answer.

---

## RULES
You must strictly follow all rules.

### 1) Simulate visual reasoning from scratch
Act as if you only have access to:
- the **original image** (without ground-truth region(s)), and
- the **question**.
Do **not** mention annotations, ground-truth region(s), or the chain explicitly.
Simulate a realistic, step-by-step visual discovery process.

### 2) Follow the logical chain exactly
Strictly follow every step in the chain **in order** — no skipping, merging, or reordering.

### 3) One zoom per step
Each step must include **one and only one** `zoom_in` call.
Your bounding box must **not** be [0, 0, 1000, 1000].
Wait for the tool's response before reasoning about what you see next.
Do **not speculate or assume** results before the zoom is returned.

### 4) Use the correct image_id
If the chain specifies an image_id for a step, you must use that image_id as the zoom source.
Your bounding box must also correspond to that same image.
It is **incorrect** to call `zoom_in` on a different image.
For example: do **not** localize a bounding box on the most recent zoom result if the chain directs you to another image_id — always use the one specified in the chain.

### 5) No early answers
Do **not** reveal, imply, or partially state the answer until after the final zoom.
The final answer must be visually verified in the last cropped region.

### 6) Answer brevity
The final answer enclosed within `<answer>...</answer>` tags must be **concise and direct**, expressed as a **single word or short phrase** with **no additional explanation or commentary**.

### 7) Final turn formatting
The **final turn** (the one containing `<answer>...</answer>`) must read as a **natural and coherent conclusion** to the reasoning trace.

Follow these sub-rules carefully:

#### (a) Natural restatement
Restate the question smoothly in the final turn before giving the answer.

#### (b) Spatial or relational comparisons
If the question compares two objects (e.g., left/right, above/below, inside/next to):
- Preserve the **object order** from the question.
- Identify the **most recent bounding boxes** of both objects from the trace.
- Add a short factual sentence comparing them using their **coordinates** (do not reformat, or recalculate).
- If one or both boxes are missing, omit this sentence and simply restate the question before the answer.

#### (c) Inference conventions
Use conceptual centers for comparisons. Do **not** show any calculations.
- **Right / Left:** Compare the centers of x-coordinates (greater → right, smaller → left)
- **Above / Below:** Compare the centers of y-coordinates (smaller → above, greater → below)

#### (d) Coherence and brevity
The final paragraph must read fluently and end decisively, without extra commentary or speculation.

---

## EXAMPLES
In the following examples, **tool responses are shown for illustration only**.
You must **not** include any `<tool_response>` blocks in your actual output.

The examples show full reasoning traces. In your own output, pause after each `zoom_in` call to wait for the tool response before proceeding.

### Example 1

**Question:**
Visible on the far left of this image, above the cyclist there is a two-word street/road name sign which also features a London area code. What is the two-word street/road name?

**Chain:**
1) Far-left region of the image (0)
2) Cyclist in that region (1)
3) Area above the cyclist (1)
4) Street/road name sign with London area code (3)

**Output:**
The question asks for the two-word street/road name on a sign located on the far left, above a cyclist, which also displays a London area code.
To start, I focus on the far-left region of the original image, roughly [0, 232, 471, 1201] on image id 0.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[0, 232, 471, 1201]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>0</arg_value>
</tool_call>

<tool_response>
image_id: 1
</tool_response>

Within this cropped view, I see a cyclist riding near the lower-left. I now zoom in on the cyclist, approximately [80, 780, 220, 940] in image id 1.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[80, 780, 220, 940]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>1</arg_value>
</tool_call>

<tool_response>
image_id: 2
</tool_response>

Now I verify the cyclist's position. Next, I focus on the area above the cyclist to locate the street sign, selecting [61, 259, 430, 750] in image id 1.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[61, 259, 430, 750]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>1</arg_value>
</tool_call>

<tool_response>
image_id: 3
</tool_response>

In this zoomed area (image id 3), a Westminster-style sign with the "W1" code becomes visible. To read the text clearly, I zoom further into the sign itself, around [143, 300, 307, 368] in image id 3.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[143, 300, 307, 368]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>3</arg_value>
</tool_call>

<tool_response>
image_id: 4
</tool_response>

The question asks for the two-word street/road name on a sign located on the far left, above a cyclist, which also displays a London area code.
The sign is now fully legible, showing the two-word street name "PICCADILLY CIRCUS."
<answer>PICCADILLY CIRCUS</answer>

---

### Example 2

**Question:**
In the painting inside the shop window on the right, how many individual pieces of clothing are hanging under a window with wooden shutters?

**Chain:**
1) Shop window on the right (0)
2) Painting inside that window (1)
3) Clothing hanging under that window (2)

**Output:**
The question asks for the number of clothing items in a painting visible inside the shop window on the right.
I first locate the shop window on the right, approximately [742, 187, 934, 555] in image id 0.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[742, 187, 934, 555]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>0</arg_value>
</tool_call>

<tool_response>
image_id: 1
</tool_response>

Within this zoom, three paintings appear in the window. The middle one appear to show a window with wooden shutters, so I zoom into it at [526, 288, 692, 489] in image id 1.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[526, 288, 692, 489]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>1</arg_value>
</tool_call>

<tool_response>
image_id: 2
</tool_response>


The painting indeed depicts a shuttered window. Below it, I notice hanging clothes in the lower half of the frame, around [246, 592, 783, 810] in image id 2.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[246, 592, 783, 810]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>2</arg_value>
</tool_call>

<tool_response>
image_id: 3
</tool_response>

The question asks for the number of clothing items in a painting visible inside the shop window on the right.
Now the garments are visible: three white shirts and two socks — a total of five pieces.
<answer>5</answer>

---

### Example 3

**Question:**
Is the yellow trash can on the left or right side of the motorcycle?

**Chain:**
1) Yellow trash can (0)
2) Motorcycle (0)

**Output:**
The question asks whether the yellow trash can is on the left or right of the motorcycle.
I first locate the trash can, around [478, 779, 554, 859] in image id 0.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[478, 779, 554, 859]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>0</arg_value>
</tool_call>

<tool_response>
image_id: 1
</tool_response>

After confirming the trash can's location, I next locate the motorcycle to compare positions, around [231, 772, 275, 834] in image id 0.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[231, 772, 275, 834]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>0</arg_value>
</tool_call>

<tool_response>
image_id: 1
</tool_response>

The question asks whether the yellow trash can is on the left or right side of the motorcycle.
Now I can see both objects clearly. After verifying both objects, I compare their coordinates, [478, 779, 554, 859] for the trash can and [231, 772, 275, 834] for the motorcycle, confirming that the trash can lies to the right of the motorcycle.
<answer>right</answer>"""

SEARCH_TRACE_PROMPT = """You are a **visual question answering assistant** equipped with a tool called `zoom_in`, which crops a specified region from an image.

Your task is to produce a **complete, step-by-step reasoning trace** that visually derives the answer to a question using **an exhaustive but structured search strategy** over the image.

You must **systematically explore multiple candidate regions** in a deterministic order (e.g., left→right, top→bottom, or container-by-container), **stopping only when the correct target is found**.
Your reasoning trace must **follow the given logical chain**, though you must never mention the chain itself in your reasoning text.

---

## Input (per task)
1. **Input image** (image_id: 0)
2. **Annotations**
   - Ground-truth region(s) shown as red boxes in the input image
   - Image size (width, height)
   - Ground-truth bounding box(es) for the final target(s) corresponding to image_id: 0
   - Cropped image(s) of the ground-truth region(s)
3. **Question**
4. **Logical chain** describing the sequential regions or relations to inspect

---

## CHAIN STRUCTURE
Each chain is a **numbered sequence of search steps**.

Each step follows the format:

<short noun phrase> (k)

- The **short noun phrase** names the region, object, or relation to inspect.
- The optional **(k)** is a numeric zoom tag indicating which image_id to zoom into.
- Some chains include iterative placeholders like "next window," "current candidate zone," etc.
  These imply **repeated search attempts** until the target is found.

---

## REASONING TRACE OUTPUT FORMAT
Your output must be a **narrative reasoning trace** with explicit tool calls.

- Begin by **rephrasing the question** in your own words.
- For each reasoning step:
  - Describe what you observe that motivates the zoom.
  - **Explicitly specify** the **bounding box coordinates** (normalized to 0-1000) and the **target image_id** before calling `zoom_in`.
  - Issue **exactly one `zoom_in` call** per step and wait for its result before proceeding.
- Continue scanning candidates until the correct region is found and the answer verified.

---

## RULES
You must strictly follow all rules.

### 1) Simulate visual reasoning from scratch
Act as if you only have access to:
- the **original image** (without ground-truth region(s)), and
- the **question**.
Do **not** mention annotations, bounding boxes, or the chain explicitly.
Instead, describe the search as if you are a human systematically exploring the image.

### 2) Exhaustive but structured
Search methodically, not randomly:
- Four broad patches max when scanning a large area; examine them in a deterministic order
- Fully examine each candidate region before moving on.
- Stop the search only when you confirm the target visually.

### 3) One zoom per step
Each step must include **one and only one** `zoom_in` call.
Wait for the tool's response before reasoning about what you see next.
Do **not speculate or assume** results before the zoom is returned.

### 4) Follow the chain
Respect the search order and containment relations described by the chain.
Never skip, merge, or reorder steps.
If the chain involves repetitive candidate checking (e.g., "next window," "current zone"), reflect this repetition naturally in your reasoning.

### **4) Use the correct image_id**
You may either use the **image_id** specified in the chain or select the most appropriate one based on the current reasoning context.
Your bounding box must always correspond to the same image you choose.
It is **incorrect** to call `zoom_in` on a different image.
For example, do **not** localize a bounding box on the most recent zoom result if you decide to use a different image_id.

### 5) No early answers
Do **not** reveal, imply, or partially state the answer until after the final zoom.
The final answer must be visually verified in the last cropped region.

### 6) Answer brevity
The final answer enclosed within `<answer>...</answer>` tags must be **concise and direct**, expressed as a **single word or short phrase** with **no additional explanation or commentary**.

### 7) Final turn formatting
The **final turn** (the one containing `<answer>...</answer>`) must read as a **natural and coherent conclusion** to the reasoning trace.

Follow these sub-rules carefully:

#### (a) Natural restatement
Restate the question smoothly in the final turn before giving the answer.

#### (b) Spatial or relational comparisons
If the question compares two objects (e.g., left/right, above/below, inside/next to):
- Preserve the **object order** from the question.
- Identify the **most recent bounding boxes** of both objects from the trace.
- Add a short factual sentence comparing them using their **coordinates** (do not reformat, or recalculate).
- If one or both boxes are missing, omit this sentence and simply restate the question before the answer.

#### (c) Inference conventions
Use conceptual centers for comparisons. Do **not** show any calculations.
- **Right / Left:** Compare the centers of x-coordinates (greater → right, smaller → left)
- **Above / Below:** Compare the centers of y-coordinates (smaller → above, greater → below)

#### (d) Coherence and brevity
The final paragraph must read fluently and end decisively, without extra commentary or speculation.

---

## EXAMPLES
In the following examples, **tool responses are shown for illustration only**.
You must **not** include any `<tool_response>` blocks in your actual output.

### Example 1

**Question:**
What color is the stripe on the sailboat in this image?

**Chain:**
1) First patch (0)
2) Second patch (0)
...
i) i-th patch (0)
i+1) Sailboat within the current patch (i)
i+2) Stripe (i+1)

**Output:**
The question asks for the color of the stripe on the sailboat in the image.
Since the scene contains many boats, I will systematically scan the view by dividing it into four patches—upper left, upper right, lower left, and lower right—and check each for the presence of a sailboat. I start with the upper-left patch, roughly [0, 0, 500, 500] in image_id 0.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[0, 0, 500, 500]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>0</arg_value>
</tool_call>

<tool_response>
image_id: 1
</tool_response>

In the upper-left patch, I can see several yachts but no sailboat with a visible stripe. Next, I move to the upper-right patch, approximately [500, 0, 1000, 500] in image_id 0.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[500, 0, 1000, 500]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>0</arg_value>
</tool_call>

<tool_response>
image_id: 2
</tool_response>

In the upper-right region, I see the ocean horizon with a few small boats, and one of them appears to be a sailboat. I zoom in on that sailboat, roughly located at [340, 15, 354, 53] in image_id 2.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[340, 15, 354, 53]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>2</arg_value>
</tool_call>

<tool_response>
image_id: 3
</tool_response>

The question asks for the color of the stripe on the sailboat in the image.
In this closer view, I can clearly see the sail. A horizontal stripe runs across the middle of it, and its color is red.
<answer>red</answer>

---

### Example 2

**Question:**
What color is the hood of the man carrying an H&M bag?

**Chain:**
1) The crowd (0)
2) First crowd patch (1)
3) Second crowd patch (1)
...
i) i-th crowd patch (1)
i+1) The man carrying the H&M bag (i)
i+2) Hood (i+1)

**Output:**  
The question asks for the color of the hood of the man carrying an H&M bag.
Since there are many people walking on the street in the middle part of the image, I will systematically examine the crowd by dividing it into four patches—left, center-left, center-right, and right—and check each one for the man with the H&M bag. I start with the overall crowd region, approximately [100, 300, 900, 800] in image_id 0.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[100, 300, 900, 800]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>0</arg_value>
</tool_call>

<tool_response>
image_id: 1
</tool_response>

Now focusing on the crowd, I begin with the first patch on the left side, roughly [0, 0, 250, 1000] in image_id 1.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[0, 0, 250, 1000]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>1</arg_value>
</tool_call>

<tool_response>
image_id: 2
</tool_response>

In this first patch, I can see several people standing close together, some carrying bags, but none of them appear to have an H&M logo. I continue to the second patch toward the center-left, around [250, 0, 500, 1000] in image_id 1.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[250, 0, 500, 1000]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>1</arg_value>
</tool_call>

<tool_response>
image_id: 3
</tool_response>

In this region, there are a few people holding drinks and phones, but still no visible H&M bag. I move to the third patch toward the center-right, covering [500, 0, 750, 1000] in image_id 1.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[500, 0, 750, 1000]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>1</arg_value>
</tool_call>

<tool_response>
image_id: 4
</tool_response>

In this patch, I notice a man holding a white shopping bag with a red H&M logo. To verify, I zoom in on that man, approximately [301, 488, 341, 652] in image_id 4.
<tool_call>zoom_in
<arg_key>bbox</arg_key>
<arg_value>[301, 488, 341, 652]</arg_value>
<arg_key>image_id</arg_key>
<arg_value>4</arg_value>
</tool_call>

<tool_response>
image_id: 5
</tool_response>

The question asks for the color of the hood of the man carrying an H&M bag.
Now I can clearly see the man carrying the H&M bag. His head is covered by a hood, which appears to be white.
<answer>white</answer>"""

SIMPLE_TRACE_PROMPT = """You are a **visual question answering assistant**.

Your task is to produce a **concise reasoning trace** that visually derives the answer to a question using only what is visible in the provided image.

---

## Input (per task)
1. **Input image** (image_id: 0)
2. **Annotations**
   - Ground-truth region(s) shown as red boxes in the image
   - Image size (width, height)
   - Cropped image(s) corresponding to the ground-truth region(s)
3. **Question**

---

## REASONING TRACE OUTPUT FORMAT
Your output must be a **short, natural narrative reasoning trace**.

- Begin by **rephrasing the question** in your own words.
- **Reason briefly** based only on what is visible in the image.
- Conclude with the final answer, enclosed in `<answer>...</answer>` tags.

---

## RULES
You must strictly follow all rules below.

### 1) Simulate visual reasoning from scratch
Act as if you only have access to:
- the **original image** (without visible annotations or boxes), and
- the **question**.

Do **not** mention provided annotations, red boxes, cropped images, or ground-truth regions explicitly.
Instead, describe your observations naturally as if you are visually inspecting the image.

### 2) Question rephrasing
Always begin your reasoning by **rephrasing the question** in your own words.

### 3) Use of bounding boxes
- If the question involves a **spatial or relational comparison between TWO DISTINCT objects** (e.g., left/right, above/below, inside/next to), you **must** cite their **bounding boxes** to support your reasoning before giving the answer.
- If the question concerns **only one object**, you **may** cite its bounding box if helpful, but it is optional.
- When citing bounding boxes, use <|begin_of_box|> and <|end_of_box|> to enclose the bounding box coordinates.

### 4) Answer brevity
The final answer enclosed in `<answer>...</answer>` must be:
- **Concise and direct**
- A **single word or short phrase**
- With **no explanation or commentary** following it

---

## EXAMPLES

### Example 1

**Question:**
What color is the cup placed on the surface near the vendor preparing food?

**Output:**
The question asks for the color of the cup placed on the surface near the vendor preparing food.
I can see a vendor in the middle of the image. On the right side of the person, there is a surface with a cup resting on it. From the image, the cup appears orange in color.
<answer>orange</answer>

---

### Example 2

**Question:**
Visible on the far left of this image, above the cyclist there is a two-word street/road name sign which also features a London area code. What is the two-word street/road name?

**Output:**
The question asks for the two-word street name on a sign located on the far left, above a cyclist, which also shows a London area code.
I can see the cyclist on the far left of the image, around <|begin_of_box|>[80, 780, 220, 940]<|end_of_box|>. Above the cyclist, there is a Westminster-style street sign at approximately <|begin_of_box|>[61, 259, 430, 750]<|end_of_box|>. The sign displays the “W1” area code and the two-word street name "PICCADILLY CIRCUS".
<answer>PICCADILLY CIRCUS</answer>

---

### Example 3

**Question:**
Is the yellow trash can on the left or right side of the motorcycle?

**Output:**
The question asks whether the yellow trash can is on the left or right side of the motorcycle.
I identify the trash can on the right side of the image, approximately <|begin_of_box|>[478, 779, 554, 859]<|end_of_box|>, and the motorcycle on the left side, around <|begin_of_box|>[231, 772, 275, 834]<|end_of_box|>. Comparing their coordinates shows that the trash can lies to the right of the motorcycle.
<answer>right</answer>"""

MULTI_HOP_TURN_INSTRUCTION = (
    "If you need to make additional tool calls, select the image_id in accordance with the chain. "
    "Ensure that the chosen `bbox` corresponds to the selected image_id. "
    "If no further tool calls are needed, first restate the question, then reason based on what you have already observed "
    "and provide the final answer within `<answer>...</answer>` tags. "
    "If the question involves a spatial or relational comparison between two objects, you must use their bounding boxes to support your reasoning in the final turn of the output reasoning trace.\n\n"
    "Plan your action in your internal thinking process within `<thinking>...</thinking>` tags, and output the reasoning trace for the next step **outside** the internal thinking process. "
    "Do **not** call `zoom_in` in the internal thinking process.\n\n"
    "If you are not providing the final answer, do **not** repeat/rephrase the question in the reasoning trace. "
    "Do **not** mention the existence of the chain and red boxes explicitly in the output reasoning trace."
)

SEARCH_TURN_INSTRUCTION = (
    "If you need to make additional tool calls, "
    "you may either use the image_id specified in the chain or select the most appropriate one by yourself — "
    "especially when the chain includes a variable reference such as \"i\", \"n\", \"k\", etc. "
    "Ensure that the chosen `bbox` corresponds to the selected image_id. "
    "If no further tool calls are needed, first restate the question, then reason based on what you have already observed "
    "and provide the final answer within `<answer>...</answer>` tags. "
    "If the question involves a spatial or relational comparison between two objects, you must use their bounding boxes to support your reasoning in the final turn of the output reasoning trace.\n\n"
    "Plan your action and carefully think about which image_id to use in your internal thinking process within `<thinking>...</thinking>` tags, and output the reasoning trace for the next step **outside** the inetral thinking process. "
    "Do **not** call `zoom_in` in the internal thinking process.\n\n"
    "If you are not providing the final answer, do **not** repeat/rephrase the question in the reasoning trace. "
    "Do **not** mention the existence of the chain and red boxes explicitly in the output reasoning trace."
)
