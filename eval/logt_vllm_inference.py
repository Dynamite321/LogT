import argparse
import base64
import copy
import json
import os
import re
from io import BytesIO
from math import ceil
from dataclasses import asdict
from PIL import Image
import multiprocessing as mp
from tqdm import tqdm
from vllm import LLM, EngineArgs, SamplingParams
from qwen_vl_utils import smart_resize


# Same layout and default as verl/logt_recipe/scripts/logt_rl.sh: $DATA_ROOT, else <repo>/verl/data.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(REPO_ROOT, "verl", "data"))
TAG_HELP = "visual_probe: Easy, Medium or Hard; hrbench: 4k or 8k"


SYSTEM_PROMPT = """You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "zoom_in", "description": "Crops and returns a specific region of an image defined by absolute pixel coordinates. Useful for examining a smaller area of interest within a larger image.", "parameters": {"type": "object", "properties": {"image_id": {"type": "number", "description": "The ID of the image to crop from. Each image has a unique integer ID."}, "bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The absolute coordinates of the area to zoom in on, in the format of [x1, y1, x2, y2] where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."}}, "required": ["image_id", "bbox_2d"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

INPUT_PROMPT = """Input image (image_id 0): <image>
Input image size: {w}x{h}
Question: {question}"""

USER_PROMPT_1 = (
    "First, think step by step. Then decide whether to call \"zoom_in\" to gather more details "
    "or provide the final answer.\n\n"
    "## OUTPUT FORMAT\n"
    "For each turn, choose exactly one of the following:\n"
    "<think>\n"
    "your step-by-step reasoning\n"
    "</think>\n"
    "<tool_call>\n"
    "your function call\n"
    "</tool_call>  (if a tool is needed)\n\n"
    "OR\n\n"
    "<think>\n"
    "your step-by-step reasoning\n"
    "</think>\n"
    "<answer>\n"
    "your final answer\n"
    "</answer>  (if no tool is needed)\n\n"
    "## TOOL RULES\n"
    "1) Call ONLY ONE function per turn. After a function call, wait for the execution result "
    "before deciding the next step.\n"
    "2) Do not call \"zoom_in\" again with effectively the same \"bbox_2d\" on the same \"image_id\". "
    "If you adjust the box, make a significant change (target IoU < 0.8 with any prior box on that image).\n"
    "3) If the input image or prior tool results already provide enough information and you are confident "
    "in the answer, DO NOT call \"zoom_in\".\n"
    "4) If you are uncertain, or if the question may be unanswerable without more visual detail "
    "(e.g., the answer could be \"None of the above\" or \"N/A\"), you MUST first call \"zoom_in\" to inspect "
    "the most relevant region(s) before concluding.\n\n"
    "## GUIDELINES FOR CHOOSING \"bbox_2d\"\n"
    "1) Choose it based on the selected image (the \"image_id\" you will zoom into).\n"
    "2) Center the target and include ~5–10% contextual margin if helpful.\n"
    "3) Keep the box fully within the selected image's bounds "
    "(0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height). "
    "Ensure the box encloses the target without cutting off relevant parts.\n"
    "4) When searching the image, plan your search strategically.\n\n"
    "## GUIDELINES FOR CHOOSING \"image_id\"\n"
    "1) You may use the input image (image_id = 0) or any image returned by prior function calls (image_id >= 1).\n"
    "2) Do not mix coordinates across images. The bounding box (\"bbox_2d\") must always correspond to the coordinate system of the selected image_id."
)

USER_PROMPT_2 = (
    "First, think step by step. Then decide whether to call \"zoom_in\" to gather more details "
    "or provide the final answer.\n\n"
    "## OUTPUT FORMAT\n"
    "For each turn, choose exactly one of the following:\n"
    "<think>\n"
    "your step-by-step reasoning\n"
    "</think>\n"
    "<tool_call>\n"
    "your function call\n"
    "</tool_call>  (if a tool is needed)\n\n"
    "OR\n\n"
    "<think>\n"
    "your step-by-step reasoning\n"
    "</think>\n"
    "<answer>\n"
    "your final answer\n"
    "</answer>  (if no tool is needed)"
)

ERROR_PROMPT = "Please review the error information provided by the tool and adjust your response accordingly."


def normalize_bbox(bbox, image_size):
    """Normalize the bbox to the range [0, 1]."""
    x1, y1, x2, y2 = bbox
    w, h = image_size
    x1, y1, x2, y2 = x1 / w, y1 / h, x2 / w, y2 / h
    return [x1, y1, x2, y2]


def denormalize_bbox(bbox, image_size):
    """Denormalize the bbox to the absolute coordinates."""
    return [int(round(bbox[0] * image_size[0])),
            int(round(bbox[1] * image_size[1])),
            int(round(bbox[2] * image_size[0])),
            int(round(bbox[3] * image_size[1]))]


def encode_image_to_base64(image):
    if isinstance(image, str):
        with open(image, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    elif isinstance(image, Image.Image):
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_str
    else:
        raise ValueError("Invalid image type")


def execute_zoom_in_tool(image, bbox_2d, crop_from_original, image_original):
    """
    Execute zoom in tool functionality, reusing the implementation from verl/tools/zoom_in_tool.py

    Parameters:
        image (PIL.Image): Input image
        bbox_2d (list): Absolute pixel coordinates [x1, y1, x2, y2] in the selected image
        crop_from_original (bool): Whether to crop from the original image
        image_original (PIL.Image): The original image

    Returns:
        tuple: (result, error_message)
               - result: dict with 'image' and 'text' keys if successful, None if error
               - error_message: str if error occurred, None if successful
    """
    try:
        if not isinstance(bbox_2d, list) or len(bbox_2d) != 4:
            error_msg = (
                f"ERROR: \"bbox_2d\" should be an array of 4 numbers in the format of [x1, y1, x2, y2]."
            )
            print(f"[ERROR] {error_msg}")
            return None, error_msg

        if image is None:
            error_msg = "ERROR: The image is invalid."
            print(f"[ERROR] {error_msg}")
            return None, error_msg

        w, h = image.size
        x1, y1, x2, y2 = bbox_2d
        
        # Check if x1 and y1 are within bounds (before any adjustments)
        if x1 >= w:
            error_msg = f"ERROR: \"bbox_2d: {bbox_2d}\" is invalid because x1={x1} is larger than the image width {w}."
            print(f"[ERROR] {error_msg}")
            return None, error_msg
        if y1 >= h:
            error_msg = f"ERROR: \"bbox_2d: {bbox_2d}\" is invalid because y1={y1} is larger than the image height {h}."
            print(f"[ERROR] {error_msg}")
            return None, error_msg

        # These operations may hide the true reason of the later error message.
        # For example, if the input image is 100x100, and the input bbox is [200, 200, 300, 300],
        # The resulting bbox will be [100, 100, 100, 100], which has zero area.
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1:
            error_msg = f"ERROR: \"bbox_2d: {bbox_2d}\" is invalid because x2={x2} is not greater than x1={x1}."
            print(f"[ERROR] {error_msg}")
            return None, error_msg
        
        if y2 <= y1:
            error_msg = f"ERROR: \"bbox_2d: {bbox_2d}\" is invalid because y2={y2} is not greater than y1={y1}."
            print(f"[ERROR] {error_msg}")
            return None, error_msg

        image_to_crop = image if not crop_from_original else image_original
        bbox_to_crop = [x1, y1, x2, y2]
        if crop_from_original:
            bbox_to_crop = denormalize_bbox(normalize_bbox(bbox_to_crop, image.size), image_to_crop.size)

        cropped_image = image_to_crop.crop(bbox_to_crop)

        cropped_w, cropped_h = cropped_image.size
        if cropped_w < 28 or cropped_h < 28:
            scale_up_factor = max(28 / cropped_w, 28 / cropped_h)
            cropped_w = ceil(cropped_w * scale_up_factor)
            cropped_h = ceil(cropped_h * scale_up_factor)

        if cropped_w != cropped_image.size[0] or cropped_h != cropped_image.size[1]:
            cropped_image = cropped_image.resize((cropped_w, cropped_h), Image.Resampling.LANCZOS)
        
        # Check aspect ratio
        if max(cropped_w, cropped_h) / min(cropped_w, cropped_h) > 200:
            error_msg = "ERROR: The absolute aspect ratio of \"bbox_2d: {bbox_2d}\" exceeds 200, which is too large."
            print(f"[ERROR] {error_msg}")
            return None, error_msg

        output = {
            "image": [cropped_image],
            "text": f"Here is the image cropped from the original image using `bbox_2d: {bbox_2d}`.",
        }

        return output, None

    except Exception as e:
        error_msg = f"ERROR: {str(e)}."
        print(f"[ERROR] {error_msg}")
        return None, error_msg


def resize_image(original_image, min_pixels=4*28*28, max_pixels=16384*28*28):
    """
    Resize an image or image size tuple to meet pixel count constraints while preserving aspect ratio.

    Parameters:
        original_image (PIL.Image.Image or tuple): The input image (as a PIL Image) or its (width, height) tuple.
        factor (int): The resizing factor. Output dimensions will be multiples of this value.
        min_pixels (int): Minimum allowed pixel count.
        max_pixels (int): Maximum allowed pixel count.

    Returns:
        PIL.Image.Image or tuple: The resized image (if input is PIL Image) or new size tuple (if input is a tuple).
    """
    if isinstance(original_image, Image.Image):
        original_width, original_height = original_image.size
        new_height, new_width = smart_resize(
            height=original_height,
            width=original_width,
            factor=28,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )

        resized_image = original_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        return resized_image
    elif isinstance(original_image, tuple):
        original_width, original_height = original_image[0], original_image[1]
        new_height, new_width = smart_resize(
            height=original_height,
            width=original_width,
            factor=28,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )

        return (new_width, new_height)


def load_model(model_path):
    engine_args = EngineArgs(
        model=model_path,
        max_model_len=32768 * 2,
        limit_mm_per_prompt={"image": 16},
        disable_mm_preprocessor_cache=True,
    )
    return LLM(**asdict(engine_args))


def parse_tool_call_bbox(response):
    """
    Extract bbox_2d and image_id from tool call output string.
    Both bbox_2d and image_id are required fields.

    Parameters:
        response (str): The string output containing a <tool_call>...</tool_call> block 
                              with bbox and image_id information in JSON format.

    Returns:
        tuple: (bbox_2d, image_id, error_message)
               - bbox_2d: list or None - The extracted bbox coordinates
               - image_id: int or None - The extracted image_id
               - error_message: str or None - Error message if parsing fails
    """
    tool_call_pattern = r"<tool_call>(.*?)</tool_call>"
    tool_call_match = re.search(tool_call_pattern, response, re.DOTALL)
    
    if not tool_call_match:
        error_msg = "ERROR: No tool_call found in the output."
        print(f"[WARNING] {error_msg}")
        return None, None, error_msg
    
    tool_call_content = tool_call_match.group(1).strip()
        
    try:
        tool_call_data = json.loads(tool_call_content)

        if "arguments" not in tool_call_data:
            error_msg = "ERROR: No \"arguments\" field found in tool_call."
            print(f"[WARNING] {error_msg} tool_call: {tool_call_data}")
            return None, None, error_msg

        arguments = tool_call_data["arguments"]
        
        # Check if bbox_2d is present
        if "bbox_2d" not in arguments:
            error_msg = "ERROR: \"bbox_2d\" is required in the arguments."
            print(f"[WARNING] {error_msg} arguments: {arguments}")
            return None, None, error_msg
        
        # Check if image_id is present
        if "image_id" not in arguments:
            error_msg = "ERROR: \"image_id\" is required in the arguments."
            print(f"[WARNING] {error_msg} arguments: {arguments}")
            return None, None, error_msg

        bbox_2d = arguments["bbox_2d"]
        image_id = arguments["image_id"]
        
        # Check if image_id is an integer
        if not isinstance(image_id, int):
            error_msg = "ERROR: \"image_id\" should be an integer."
            print(f"[WARNING] {error_msg} arguments: {arguments}")
            return None, None, error_msg
        
        return bbox_2d, image_id, None
  
    except json.JSONDecodeError as e:
        error_msg = f"ERROR: Failed to parse tool_call JSON: {e}"
        print(f"[WARNING] {error_msg}")
        print(f"[WARNING] Tool call content: {tool_call_content}")
        return None, None, error_msg
    except (KeyError, ValueError, TypeError) as e:
        error_msg = f"ERROR: Failed to extract bbox from tool_call: {e}"
        print(f"[WARNING] {error_msg}")
        return None, None, error_msg


def do_crop(
    qid: str,
    iteration: int,
    images: list,
    response: str,
    crop_from_original: bool,
    image_original: Image.Image,
    ref_size: tuple,
    min_pixels: int = 4 * 28 * 28,
    max_pixels: int = 8192 * 28 * 28,
) -> tuple[Image.Image, int, str]:
    """
    Crop an image region based on a decoded text string containing bbox and image_id info.

    Parameters:
        qid (str): Question ID for debugging
        iteration (int): Iteration number for debugging
        images (list): List of PIL.Image objects where images[0] is the original
        response (str): Model output string containing <tool_call> JSON with bbox and image_id
        crop_from_original (bool): Whether to crop from the original image
        image_original (Image.Image): The original image
        ref_size (tuple): Reference size (width, height) for smart resizing
        min_pixels (int): Minimum pixel count constraint for the resized output.
        max_pixels (int): Maximum pixel count constraint for the resized output.

    Returns:
        tuple: (cropped_image, image_id, error_message)
               - cropped_image: PIL.Image - The cropped and resized image. 
               - image_id: int - The image_id that was used for cropping
               - error_message: str or None - Error message if tool execution fails, None if successful
    """
    bbox_2d, image_id, parse_error = parse_tool_call_bbox(response)
    if bbox_2d is None or image_id is None:
        print(f"[ERROR] Failed to parse bbox/image_id from decoded text for {qid}_{iteration}: {parse_error}")
        return images[0], 0, parse_error
    
    if image_id >= len(images):
        error_msg = f"ERROR: \"image_id: {image_id}\" is invalid because it exceeds the range [0, {len(images) - 1}]."
        print(f"[ERROR] {error_msg}")
        return images[0], 0, error_msg
    
    image = images[image_id]

    result, error_msg = execute_zoom_in_tool(
        image=image,
        bbox_2d=bbox_2d,
        crop_from_original=crop_from_original and image_id == 0,
        image_original=image_original,
    )

    if result is None:
        print(f"[ERROR] Tool execution failed for {qid}_{iteration}: {error_msg}")
        return images[0], 0, error_msg

    cropped_image = result["image"][0]
    
    # Apply smart resize based on reference size
    ref_w, ref_h = ref_size
    cropped_w, cropped_h = cropped_image.size
    new_cropped_h, new_cropped_w = smart_resize(
        cropped_h, cropped_w, 
        factor=28,
        min_pixels=min_pixels, 
        max_pixels=max_pixels
    )
    if new_cropped_h != cropped_h or new_cropped_w != cropped_w:
        cropped_image = cropped_image.resize((new_cropped_w, new_cropped_h), Image.Resampling.LANCZOS)

    print(f"[INFO] Successfully processed tool call for {qid}_{iteration}: image_id={image_id}, size={cropped_image.size}")
    return cropped_image, image_id, None


def build_messages(system_prompt, prompt, images=[]):
    """
    Build messages in OpenAI API format with base64-encoded images.
    
    Parameters:
        system_prompt (str): System prompt text
        prompt (str): User prompt text (may contain <image> placeholders)
        images (list): List of PIL.Image objects to be embedded
        
    Returns:
        list: Formatted messages for OpenAI API
    """
    if len(images) == 0:
        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]

    content_list = []
    segments = re.split("(<image>)", prompt)
    segments = [item for item in segments if item != ""]
    img_idx = 0
    for segment in segments:
        if segment == "<image>":
            if img_idx < len(images):
                content_list.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encode_image_to_base64(images[img_idx])}"}
                    }
                )
                img_idx += 1
        else:
            content_list.append(
                {
                    "type": "text",
                    "text": segment
                }
            )

    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content_list}
    ]


def get_print_message(print_message):
    """Print-friendly version of messages (replacing base64 images with placeholder)."""
    result = []
    for msg in print_message:
        msg_copy = msg.copy()
        if isinstance(msg_copy.get("content"), list):
            processed_content = []
            for item in msg_copy["content"]:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    processed_content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,base64_image"}})
                else:
                    processed_content.append(item)
            msg_copy["content"] = processed_content
        result.append(msg_copy)
    return result
  

def run_inference_loop(llm, test_data, args, min_pixels, max_pixels):
    """
    Generate answers for a list of test data using OpenAI API.

    Parameters:
        llm (LLM): VLLM model
        model_name (str): Name of the model to use
        test_data (list): A list of dictionaries containing test data.
        args (argparse.Namespace): Command line arguments.
        min_pixels (int): Minimum pixel count constraint for image resizing.
        max_pixels (int): Maximum pixel count constraint for image resizing.

    Returns:
        list: A list of dictionaries containing the results of the generation.
    """
    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=0.0,
        top_p=1,
        top_k=-1,
    )
    max_iterations = 15
    results = []

    for data_idx, data in tqdm(enumerate(test_data), total=len(test_data), desc="Processing samples"):
        image_name = data['image']
        text = data['text'].replace("Answer with the option's letter from the given choices directly.", "").strip()
        label = data['label']
        qid = data['question_id']
        image_path = os.path.join(args.bench_dir, image_name)

        image_original = Image.open(image_path).convert('RGB')
        resized_image = resize_image(image_original, min_pixels=min_pixels, max_pixels=max_pixels)
        print(f"[INFO] original_size: {image_original.size}, resized_size: {resized_image.size}")

        # Initialize images list with the original resized image
        images = [resized_image]
        w, h = resized_image.size

        # Build initial messages following build_sft.py format
        initial_prompt = INPUT_PROMPT.format(w=w, h=h, question=text) + "\n\n" + USER_PROMPT_1
        messages = build_messages(SYSTEM_PROMPT, initial_prompt, [resized_image])

        iteration = 0

        try:
            answer = ""
            while iteration < max_iterations:
                print(f"[INFO] iteration: {iteration}")
                # print(f"[DEBUG] Messages structure: {get_print_message(messages)}")
                
                output = llm.chat(messages, sampling_params)
                
                generated_text = output[0].outputs[0].text
                # print(f"[INFO] Generated: {generated_text[:200]}...")

                if "<tool_call>" in generated_text:
                    # Append assistant's tool call
                    messages.append({"role": "assistant", "content": [{"type": "text", "text": generated_text}]})
                    
                    try:
                        cropped_image, source_image_id, tool_error_message = do_crop(
                            qid,
                            iteration,
                            images,
                            generated_text,
                            crop_from_original=args.crop_from_original,
                            image_original=image_original,
                            ref_size=(w, h),
                            min_pixels=min_pixels,
                            max_pixels=max_pixels,
                        )
                        bbox_2d, _, _ = parse_tool_call_bbox(generated_text)

                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        cropped_image = resized_image
                        tool_error_message = f"ERROR: {str(e)}."
                        bbox_2d = None

                    # Check if tool execution was successful or had an error
                    if tool_error_message is not None:
                        # Tool execution failed - send error message as text-only response
                        tool_response_text = f"<tool_response>\n{tool_error_message}\n</tool_response>\n\n" + ERROR_PROMPT + "\n\n" + USER_PROMPT_2
                        messages.append({
                            "role": "user", 
                            "content": [{"type": "text", "text": tool_response_text}]
                        })
                        print(f"[WARNING] Tool execution failed, sending error message: {tool_error_message}")
                    else:
                        # Tool execution succeeded - add cropped image and send with image
                        images.append(cropped_image)
                        cropped_w, cropped_h = cropped_image.size
                        
                        # Build tool response following build_sft.py format with proper image embedding
                        tool_response_text = f"<tool_response>\nimage_id {len(images) - 1} (resized to {cropped_w}x{cropped_h}): <image>\n</tool_response>\n\n" + USER_PROMPT_2
                        
                        # Build user message with embedded cropped image
                        tool_response_msgs = build_messages("", tool_response_text, [cropped_image])
                        messages.append({
                            "role": "user", 
                            "content": tool_response_msgs[1]["content"]  # Extract content from the built message
                        })
                    
                    iteration += 1
                else:
                    answer = generated_text
                    messages.extend([
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": generated_text},
                            ]
                        },
                    ])
                    break

            
            status = 'success'  
            save_info = {}
            save_info['image'] = image_path
            save_info['question'] = text
            save_info['answer'] = label
            save_info['pred_ans'] = answer
            save_info['pred_output'] = get_print_message(copy.deepcopy(messages))
            save_info['status'] = status
            
            results.append(save_info)

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[Error] Error when processing data {data_idx}: {e}")
            
            save_info = {}
            save_info['image'] = image_path
            save_info['question'] = text
            save_info['answer'] = label
            save_info['pred_ans'] = ""
            save_info['pred_output'] = ""
            save_info['status'] = f"error: {e}"
            
            results.append(save_info)

    return results


def get_gpu_ids():
    """Get available physical GPU IDs, respecting CUDA_VISIBLE_DEVICES."""
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible:
        return [x.strip() for x in cuda_visible.split(",") if x.strip()]
    import torch
    return [str(i) for i in range(torch.cuda.device_count())]


def _worker_fn(gpu_id, data_shard, args, min_pixels, max_pixels, temp_output_path):
    """Subprocess entry: load model on one GPU, run inference, write shard file."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print(f"[INFO] Worker starting on GPU {gpu_id} with {len(data_shard)} samples")

    llm = load_model(args.model_path)

    results = run_inference_loop(llm, data_shard, args, min_pixels, max_pixels)

    os.makedirs(os.path.dirname(temp_output_path), exist_ok=True)
    with open(temp_output_path, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    print(f"[INFO] GPU {gpu_id}: finished {len(results)} samples -> {temp_output_path}")


def run_multi_gpu_inference(test_data, args, min_pixels, max_pixels, save_dir, save_name):
    """Distribute data across all GPUs, run inference in parallel, aggregate."""
    gpu_ids = get_gpu_ids()
    num_gpus = len(gpu_ids)
    print(f"[INFO] Multi-GPU mode: distributing {len(test_data)} samples across {num_gpus} GPUs {gpu_ids}")

    chunk_size = (len(test_data) + num_gpus - 1) // num_gpus
    data_chunks = [test_data[i:i + chunk_size] for i in range(0, len(test_data), chunk_size)]

    os.makedirs(save_dir, exist_ok=True)
    temp_files = []
    ctx = mp.get_context("spawn")
    processes = []

    for rank, (gpu_id, chunk) in enumerate(zip(gpu_ids, data_chunks)):
        if not chunk:
            continue
        temp_path = os.path.join(save_dir, f".shard_gpu{rank}_{save_name}")
        temp_files.append(temp_path)
        p = ctx.Process(
            target=_worker_fn,
            args=(gpu_id, chunk, args, min_pixels, max_pixels, temp_path),
        )
        processes.append(p)

    for p in processes:
        p.start()
    for p in processes:
        p.join()

    failed = [i for i, p in enumerate(processes) if p.exitcode != 0]
    if failed:
        print(f"[ERROR] Workers on ranks {failed} failed (non-zero exit code)")

    all_results = []
    for temp_path in temp_files:
        if os.path.exists(temp_path):
            with open(temp_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        all_results.append(json.loads(line))
            os.remove(temp_path)

    save_file_path = os.path.join(save_dir, save_name)
    with open(save_file_path, "w") as f:
        for result in all_results:
            f.write(json.dumps(result) + "\n")

    print(f"[INFO] Aggregated {len(all_results)} results from {num_gpus} GPUs -> {save_file_path}")
    return all_results


def run_and_save(llm, test_data, args, min_pixels, max_pixels, save_dir, save_name):
    """Run inference (single-GPU or multi-GPU) and save results."""
    if args.multi_gpu:
        run_multi_gpu_inference(test_data, args, min_pixels, max_pixels, save_dir, save_name)
    else:
        results = run_inference_loop(llm, test_data, args, min_pixels, max_pixels)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_file_path = os.path.join(save_dir, save_name)
            with open(save_file_path, "w") as f:
                for result in results:
                    f.write(json.dumps(result) + "\n")
            print(f"[INFO] Results saved to: {save_file_path}")
        else:
            print("[ERROR] No save path specified, results not saved")


def resolve_bench_dir(args, parser):
    """Folder holding the benchmark's test_questions.jsonl; image paths in it are relative to this folder."""
    if args.bench_name == "vstar":
        return args.vstar_bench_path or os.path.join(args.data_root, "vstar_bench")
    if args.bench_name == "mme":
        return os.path.join(args.mme_bench_path or os.path.join(args.data_root, "MME-RealWorld-Lite"), "data")
    if args.tag is None:
        parser.error(f"--tag is required for {args.bench_name} ({TAG_HELP})")
    if args.bench_name == "visual_probe":
        base = args.visual_probe_bench_path or os.path.join(args.data_root, "VisualProbe")
        return f"{base}_{args.tag.capitalize()}"
    base = args.hrbench_path or os.path.join(args.data_root, "hrbench")
    return os.path.join(base, f"hrbench_{args.tag.lower()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--bench_name", type=str, default="vstar", choices=["vstar", "visual_probe", "hrbench", "mme"])
    parser.add_argument("--tag", type=str, default=None, help=TAG_HELP)
    parser.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT,
                        help="Folder holding the benchmarks, laid out as in the README (default: $DATA_ROOT, else verl/data)")
    parser.add_argument("--vstar_bench_path", type=str, default=None, help="Override <data_root>/vstar_bench")
    parser.add_argument("--visual_probe_bench_path", type=str, default=None,
                        help="Override <data_root>/VisualProbe; _<tag> is appended")
    parser.add_argument("--hrbench_path", type=str, default=None,
                        help="Override <data_root>/hrbench; /hrbench_<tag> is appended")
    parser.add_argument("--mme_bench_path", type=str, default=None,
                        help="Override <data_root>/MME-RealWorld-Lite; /data is appended")
    parser.add_argument("--save_dir", type=str, default="results/logt",
                        help="Output folder prefix; the benchmark name (and tag) is appended")
    parser.add_argument("--save_name", type=str, default="model")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--min_pixels", type=int, default=16*28*28)
    parser.add_argument("--max_pixels", type=int, default=8192*28*28)
    parser.add_argument("--crop_from_original", action="store_true")
    parser.add_argument("--multi_gpu", action="store_true",
                        help="Enable data-parallel inference across all visible GPUs")

    args = parser.parse_args()
    args.bench_dir = resolve_bench_dir(args, parser)

    if args.crop_from_original:
        args.save_dir = f"{args.save_dir}_use_original"
    if args.bench_name in ("vstar", "mme"):
        args.save_dir = f"{args.save_dir}_{args.bench_name}"
    else:
        args.save_dir = f"{args.save_dir}_{args.bench_name}_{args.tag.lower()}"

    json_file = os.path.join(args.bench_dir, "test_questions.jsonl")
    with open(json_file, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f if line.strip()]
    print(f"[INFO] Found {len(test_data)} {args.bench_name} samples in {json_file}")

    llm = None if args.multi_gpu else load_model(args.model_path)

    if args.bench_name == "vstar":
        # V* is scored per category: one result file each, as judge_result.py expects.
        for test_type in ["direct_attributes", "relative_position"]:
            subset = [data for data in test_data if data.get("category") == test_type]
            print(f"[INFO] Found {len(subset)} {test_type} samples")
            save_name = f"result_{test_type}_{args.save_name}.jsonl"
            run_and_save(llm, subset, args, args.min_pixels, args.max_pixels, args.save_dir, save_name)
    else:
        save_name = f"result_{args.save_name}.jsonl"
        run_and_save(llm, test_data, args, args.min_pixels, args.max_pixels, args.save_dir, save_name)
