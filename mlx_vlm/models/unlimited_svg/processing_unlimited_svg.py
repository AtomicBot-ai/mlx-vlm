from ..base import install_auto_processor_patch
from ..deepseekocr.processing_deepseekocr import DeepseekOCRProcessor


class UnlimitedSVGProcessor(DeepseekOCRProcessor):
    """DeepSeek-OCR preprocessing with Unlimited-SVG's uncropped global view."""

    base_size = 2048
    image_size = 2048
    cropping = False


install_auto_processor_patch("unlimited_svg", UnlimitedSVGProcessor)
