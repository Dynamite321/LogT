import logging
import os
from math import ceil
from PIL import Image
from typing import Any, Optional
from uuid import uuid4
from qwen_vl_utils import smart_resize

from verl.utils.rollout_trace import rollout_trace_op
from verl.tools.utils.zoom_in_utils import normalize_bbox, denormalize_bbox, IoS, IoU

from .base_tool import BaseTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ZoomInTool(BaseTool):
    """A tool for zooming in on a specific area of an image.

    - `to_openai_function_tool_schema`: return the tool schema in OpenAI format.
    - `create`: create a tool instance for a trajectory.
    - `execute`: execute the tool.
    - `calc_reward`: calculate the reward respect to tool state.
    - `release`: release the tool instance.
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        """
        _tool_schema = OpenAIFunctionToolSchema.model_validate({
            "type": "function",
            "function": {
                "name": "zoom_in",
                "description": "A tool for zooming in on a specific area of an image. Returns a cropped image based on the provided bounding box coordinates.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bbox_2d": {
                            "type": "array",
                            "items": {
                                "type": "number"
                            },
                            "minItems": 4,
                            "maxItems": 4,
                            "description": "The bounding box of the area to zoom in on, in the format of [x1, y1, x2, y2] where (x1,y1) is top-left and (x2,y2) is bottom-right",
                        },
                    },
                    "required": ["bbox_2d"],
                },
            }
        })
        """
        super().__init__(config, tool_schema)
        self._instance_dict = {}
        self.image_dir = config.get("image_dir", "")
        self.crop_from_original = config.get("crop_from_original", True)
        self.ios_threshold = config.get("ios_threshold", 0.5)
        self.metric_names = config.get("metric_names", ["ios", "iou", "best_ios", "best_iou"])
        log_msg = f"Init ZoomInTool with config: {config}"
        logger.info(log_msg)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self,
        instance_id: Optional[str] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        gt_bbox: Optional[list[list[float]]] = None,
        gt_union_bbox: Optional[list[float]] = None,
        **kwargs
    ) -> str:
        """
        min_pixels and max_pixels are used to resize the cropped image.
        gt_bbox and gt_union_bbox are used to calculate the IoS/IoU.
        If there are multiple target objects, gt_bbox can be a list of bboxes.
        They are already normalized to the range [0, 1].
        """
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {
            "executions": {},
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "gt_bbox": gt_bbox,
            "gt_union_bbox": gt_union_bbox,
        }
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        error_metrics = {
            "ios": 0.0,
            "iou": 0.0,
            "best_ios": 0.0,
            "best_iou": 0.0,
        }

        tool_call_history = kwargs.get("tool_call_history", [])

        try:
            bbox_2d = None
            image_data = kwargs.get("image_data", None)
            assert image_data is not None and len(image_data) > 0, "There is no image provided."

            assert "bbox_2d" in parameters, "\"bbox_2d\" is required in the arguments."
            bbox_2d = parameters.get("bbox_2d", None)
            assert isinstance(bbox_2d, list) and len(bbox_2d) == 4, "\"bbox_2d\" should be an array of 4 numbers in the format of [x1, y1, x2, y2]."

            assert "image_id" in parameters, "\"image_id\" is required in the arguments."
            image_id = parameters.get("image_id", None)
            assert isinstance(image_id, int), "\"image_id\" should be an integer."
            assert image_id < len(image_data), f"\"image_id: {image_id}\" is invalid because it exceeds the range [0, {len(image_data) - 1}]."

            # Currently, we always zoom in on the first(input) image.
            image = image_data[image_id]
            assert image is not None and image.size is not None, "The image is invalid."
            w, h = image.size

            x1, y1, x2, y2 = bbox_2d
            assert x1 < w, f"\"bbox_2d: {bbox_2d}\" is invalid because x1={x1} is larger than the image width {w}."
            assert y1 < h, f"\"bbox_2d: {bbox_2d}\" is invalid because y1={y1} is larger than the image height {h}."

            # It seems that these operations hide the true reason of the later error message.
            # For example, if the input image is 100x100, and the input bbox is [200, 200, 300, 300],
            # The resulting bbox will be [100, 100, 100, 100], which has zero area.
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            assert x2 > x1, f"\"bbox_2d: {bbox_2d}\" is invalid because x2={x2} is not greater than x1={x1}."
            assert y2 > y1, f"\"bbox_2d: {bbox_2d}\" is invalid because y2={y2} is not greater than y1={y1}."

            # assign a unique execution key for each execution to avoid race conditions
            execution_key = f"{instance_id}_{str(uuid4())}"

            instance_data = self._instance_dict[instance_id]
            normalized_bbox = normalize_bbox([x1, y1, x2, y2], image.size)

            # Compute normalized_bbox_in_original (relative to image_id 0)
            # This is needed to correctly compute IoU/IoS with ground truth
            if image_id == 0:
                # Current bbox is already relative to the original image
                normalized_bbox_in_original = normalized_bbox
            else:
                # Current bbox is relative to a cropped image (image_id > 0)
                if len(tool_call_history) >= image_id:
                    parent_record = tool_call_history[image_id - 1]
                    parent_bbox_in_original = parent_record["normalized_bbox_in_original"]

                    px1, py1, px2, py2 = parent_bbox_in_original
                    cx1, cy1, cx2, cy2 = normalized_bbox

                    width_parent = px2 - px1
                    height_parent = py2 - py1

                    normalized_bbox_in_original = [
                        px1 + cx1 * width_parent,
                        py1 + cy1 * height_parent,
                        px1 + cx2 * width_parent,
                        py1 + cy2 * height_parent,
                    ]
                else:
                    # Fallback if history is incomplete
                    logger.warning(f"Cannot find parent tool call for image_id {image_id}, using current normalized_bbox")
                    normalized_bbox_in_original = normalized_bbox

            execution_data = {
                "bbox": [x1, y1, x2, y2],
                "ios": 0.0,
                "iou": 0.0,
                "best_ios": 0.0,
                "best_iou": 0.0,
            }

            if instance_data["gt_bbox"] and instance_data["gt_union_bbox"]:
                execution_data["ios"] = IoS(normalized_bbox_in_original, instance_data["gt_union_bbox"])
                execution_data["iou"] = IoU(normalized_bbox_in_original, instance_data["gt_union_bbox"])

                all_gt_bboxes = instance_data["gt_bbox"] + [instance_data["gt_union_bbox"]]
                ios_scores = [IoS(normalized_bbox_in_original, gt_bbox) for gt_bbox in all_gt_bboxes]
                iou_scores = [IoU(normalized_bbox_in_original, gt_bbox) for gt_bbox in all_gt_bboxes]

                execution_data["best_ios"] = max(ios_scores)
                execution_data["best_iou"] = max(iou_scores)

            instance_data["executions"][execution_key] = execution_data

            metrics = {
                "ios": execution_data["ios"],
                "iou": execution_data["iou"],
                "best_ios": execution_data["best_ios"],
                "best_iou": execution_data["best_iou"],
            }

            # Record this tool call in the history
            tool_call_record = {
                "image_id": image_id,
                "normalized_bbox_in_original": normalized_bbox_in_original,
            }
            tool_call_history.append(tool_call_record)

            if self.crop_from_original and image_id == 0:
                original_image_path = kwargs.get("image_path", None)
                assert original_image_path is not None, "There is no image path provided."

                image_to_crop = Image.open(original_image_path)
                assert image_to_crop is not None and image_to_crop.size is not None, "The image is invalid."
                bbox_to_crop = denormalize_bbox(normalized_bbox, image_to_crop.size)
            else:
                image_to_crop = image
                bbox_to_crop = [x1, y1, x2, y2]

            cropped_image = image_to_crop.crop(bbox_to_crop)

            cropped_w, cropped_h = cropped_image.size
            if cropped_w < 28 or cropped_h < 28:
                scale_up_factor = max(28 / cropped_w, 28 / cropped_h)
                cropped_w = ceil(cropped_w * scale_up_factor)
                cropped_h = ceil(cropped_h * scale_up_factor)

            min_pixels = 112 * 112 if instance_data["min_pixels"] is None else instance_data["min_pixels"]
            max_pixels = 2048 * 28 * 28 if instance_data["max_pixels"] is None else instance_data["max_pixels"]
            cropped_h, cropped_w = smart_resize(
                cropped_h,
                cropped_w,
                factor=28,
                min_pixels=min_pixels,
                max_pixels=max_pixels
            )
            
            if cropped_w != cropped_image.size[0] or cropped_h != cropped_image.size[1]:
                cropped_image = cropped_image.resize((cropped_w, cropped_h))
                # logger.warning(f"Resize cropped image to {cropped_image.size}.")
            
            assert max(cropped_w, cropped_h) / min(cropped_w, cropped_h) <= 200, "The absolute aspect ratio of \"bbox_2d: {bbox_2d}\" exceeds 200, which is too large."

            if self.image_dir:
                try:
                    os.makedirs(self.image_dir, exist_ok=True)
                    image_path = os.path.join(self.image_dir, f"{execution_key}.png")
                    cropped_image.save(image_path)
                    logger.info(f"Saved cropped image to {image_path}")
                    image.save(os.path.join(self.image_dir, f"{execution_key}_original.png"))
                except Exception as e:
                    logger.warning(f"Failed to save image: {str(e)}")

            output_text = f"image_id {len(image_data)} (resized to {cropped_w}x{cropped_h}): "
            output = ToolResponse(
                text=output_text,
                image=[cropped_image],
            )

            return output, 0.0, metrics
        except Exception as e:
            error_msg = f"ERROR: {str(e)}"
            logger.error(error_msg + f" \"bbox_2d: {bbox_2d}\".")
            return ToolResponse(text=error_msg), 0.0, error_metrics

    async def calc_reward(self, instance_id: str, strict: bool = False, **kwargs) -> float:
        if instance_id not in self._instance_dict:
            return 0.0

        instance_data = self._instance_dict[instance_id]
        executions = instance_data["executions"]

        if not executions:
            return 0.0

        if strict:
            ios = max(exec_data["ios"] for exec_data in executions.values())
        else:
            ios = max(exec_data["best_ios"] for exec_data in executions.values())

        if ios >= self.ios_threshold:
            return 1.0
        else:
            return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
