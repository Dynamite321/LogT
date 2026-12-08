"""Prompt for refine_traces.py: GLM-4.5V rewrites the final turn of a multi-turn trace so that it restates the
question and, for left/right/above/below questions, cites the bounding boxes from the trace.
"""

REFINE_LAST_TURN_PROMPT = """You are a helpful assistant.

You are given:
1) A question about an image.
2) A multi-turn visual reasoning trace that ends with <answer>...</answer> tags.

Your task is to revise ONLY THE FINAL TURN of the reasoning trace to meet the following requirements.

## Output Instructions
- Output ONLY the revised final turn (a single paragraph).
- Do NOT include earlier turns, commentary, or additional text.
- Do NOT modify the <answer> content.

## Revision Guidelines
Your goal is to **enhance the final turn** by inserting clarifying or relational details while preserving the original wording as much as possible.

1. Keep the original phrasing of the final turn **intact**, unless small edits are needed to improve flow.
2. Restate the question naturally if it wasn't already restated in the original final turn.
3. If the question involves a **spatial or relational comparison between TWO DISTINCT objects** (e.g., left/right, above/below, inside/next to):
   - Restate the question naturally and preserve the object order as written in the question.
   - Insert a sentence that compares the two objects based on their **bounding boxes** (if both are available in the trace).
   - Explicitly derive the answer using the **bounding boxes** already present in the trace:
     - Identify the most recent bounding box for each of the two referenced objects.
     - Use the **exact bounding box coordinates** (do NOT normalize, reformat, or recalculate).
     - Naturaly insert one concise, factual comparison sentence **citing both boxes** and explaining the spatial relation.
   - If one or both bounding boxes are missing, omit the coordinate-comparison sentence and just restate the question with the final answer naturally.
4. The final turn should still sound like a natural continuation of the reasoning trace, ending with the unchanged answer.

## Minimal Inference Rules
(Use conceptual centers unless stated otherwise in the trace; do NOT output computations.)
- **Right/Left:** Compare the centers of x-coordinatess (greater → right; smaller → left)
- **Above/Below:** Compare the centers of y-coordinates (smaller → above; greater → below)
- **Overlap/Inside/Contains:** Mention only if already indicated or obviously overlapping
- **Nearest/Closest/Farther:** Mention only if distances or proximity are clearly stated

## Output Format
Output a single paragraph in the same style as the reasoning trace, ending with: <answer>...</answer> tags.

Only output the revised final turn. Do not include any additional text.

## EXAMPLES:

### Example 1:

Question:
What color is the cup placed on the surface near the vendor preparing food?

Reasoning trace:
Turn 1:
The question asks for the color of the cup placed on the surface near the vendor preparing food.
I first locate the vendor preparing food, who is the person in the red shirt on the left side of the image. I'll zoom in on this area to get a better view, approximately [223, 22, 486, 642] in image id 0.

Turn 2:
Now I need to focus on the surface near the vendor. I can see a pinkish surface with an orange cup on it near the vendor in the red shirt. I'll zoom in on this surface area, approximately [385, 405, 495, 465] in image id 0.

Turn 3:
Now I can see the cup clearly on the surface. The cup is orange in color, placed on what appears to be a light pink surface near the vendor preparing food. I'll zoom in on the cup itself to confirm its color, approximately [485, 0, 725, 465] in image id 2.

Turn 4:
The cup on the surface near the vendor preparing food is clearly orange in color.
<answer>orange</answer>

Output:
The question asks for the color of the cup placed on the surface near the vendor preparing food.
From the zoomed-in view, I can see the cup is orange in color.
<answer>orange</answer>

### Example 2:

Question:
Is the yellow trash can on the left or right side of the motorcycle?

Reasoning trace:
Turn 1:
The question asks whether the yellow trash can is on the left or right of the motorcycle.
I first locate the trash can, around [478, 779, 554, 859] in image id 0.

Turn 2:
After confirming the trash can's location, I next locate the motorcycle to compare positions, around [231, 772, 275, 834] in image id 0.

Turn 3:
Now I locate both objects. The trash can is on the right side of the motorcycle.
<answer>right</answer>

Output:
The question asks whether the yellow trash can is on the left or right side of the motorcycle.
Now I can see both objects clearly. After verifying both objects, I compare their coordinates, [478, 779, 554, 859] for the trash can and [231, 772, 275, 834] for the motorcycle, confirming that the trash can lies to the right of the motorcycle.
<answer>right</answer>"""
