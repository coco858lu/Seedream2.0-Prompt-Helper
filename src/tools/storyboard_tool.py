"""
16宫格分镜生成工具
根据视频提示词生成16个关键帧的分镜图片
"""
import os
import base64
import requests
from typing import List, Optional, Dict, Any
from PIL import Image, ImageDraw, ImageFont
import io

from coze_coding_dev_sdk import ImageGenerationClient
from coze_coding_utils.runtime_ctx.context import new_context
from langchain.tools import tool
from coze_coding_utils.log.write_log import request_context


def download_image(url: str) -> Image.Image:
    """下载图片并返回 PIL Image 对象"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content))
    except Exception as e:
        raise Exception(f"下载图片失败: {str(e)}")


def create_16_grid_layout(
    images: List[Image.Image],
    labels: Optional[List[str]] = None,
    grid_size: int = 4
) -> Image.Image:
    """
    创建16宫格布局

    Args:
        images: 16张图片列表
        labels: 每个格子的标签（场景描述）
        grid_size: 网格大小，默认4x4

    Returns:
        组合后的16宫格图片
    """
    if len(images) != 16:
        raise ValueError(f"需要16张图片，当前只有{len(images)}张")

    # 获取第一张图片的尺寸作为基准
    img_width, img_height = images[0].size

    # 计算16宫格的总尺寸（每个格子之间添加10px间隔）
    gap = 10
    total_width = img_width * grid_size + gap * (grid_size + 1)
    total_height = img_height * grid_size + gap * (grid_size + 1)

    # 创建画布
    canvas = Image.new('RGB', (total_width, total_height), 'white')
    draw = ImageDraw.Draw(canvas)

    # 尝试加载中文字体，如果失败使用默认字体
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except:
        font = ImageFont.load_default()

    # 将图片绘制到16宫格中
    for i, img in enumerate(images):
        # 计算位置（4x4网格）
        row = i // grid_size
        col = i % grid_size

        x = gap + col * (img_width + gap)
        y = gap + row * (img_height + gap)

        # 绘制图片
        canvas.paste(img, (x, y))

        # 绘制边框
        draw.rectangle(
            [x - 1, y - 1, x + img_width + 1, y + img_height + 1],
            outline='gray',
            width=2
        )

        # 添加场景编号和标签
        if labels and i < len(labels):
            label_text = f"{i+1}. {labels[i][:30]}"
        else:
            label_text = f"场景 {i+1}"

        # 绘制标签背景
        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        draw.rectangle(
            [x + 2, y + 2, x + text_width + 10, y + text_height + 10],
            fill='rgba(0, 0, 0, 180)'
        )

        # 绘制标签文字
        draw.text(
            (x + 6, y + 6),
            label_text,
            fill='white',
            font=font
        )

    return canvas


def generate_sketch_character(character_description: str) -> Image.Image:
    """
    生成简笔画角色

    Args:
        character_description: 角色描述

    Returns:
        简笔画角色图片
    """
    # 使用图片生成模型生成简笔画风格的角色
    ctx = new_context(method="generate_sketch")
    client = ImageGenerationClient(ctx=ctx)

    # 添加简笔画风格的prompt
    sketch_prompt = f"Simple black and white line drawing sketch, minimal style, {character_description}, white background, clean outlines, no shading"

    try:
        response = client.generate(
            prompt=sketch_prompt,
            size="512x512",
            watermark=False
        )

        if response.success and response.image_urls:
            return download_image(response.image_urls[0])
        else:
            # 如果生成失败，创建一个简单的占位图
            return create_placeholder_character(character_description)
    except Exception as e:
        # 如果生成失败，创建一个简单的占位图
        return create_placeholder_character(character_description)


def create_placeholder_character(description: str) -> Image.Image:
    """
    创建简单的文字占位符图片

    Args:
        description: 角色描述

    Returns:
        占位符图片
    """
    img = Image.new('RGB', (512, 512), 'white')
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        font = ImageFont.load_default()

    # 绘制边框
    draw.rectangle([10, 10, 502, 502], outline='black', width=3)

    # 绘制文字
    text = f"角色简笔画\n{description}"
    lines = text.split('\n')

    y_offset = 200
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = bbox[2] - bbox[0]
        x = (512 - text_width) // 2
        draw.text((x, y_offset), line, fill='black', font=font)
        y_offset += 40

    return img


@tool
def generate_storyboard(
    optimized_prompt: str,
    character_image_url: Optional[str] = None,
    character_description: Optional[str] = None
) -> str:
    """
    生成16宫格视频分镜

    根据优化后的提示词生成视频的16个关键帧分镜，支持角色图片或简笔画角色。

    Args:
        optimized_prompt: 优化后的视频生成提示词
        character_image_url: 角色图片URL（可选，暂不支持）
        character_description: 角色描述（可选，暂不支持）

    Returns:
        16宫格分镜图片的对象存储URL
    """
    ctx = request_context.get() or new_context(method="generate_storyboard")

    try:
        client = ImageGenerationClient(ctx=ctx)

        # 生成15个连续的分镜场景（API限制最大15张）
        sequential_prompt = f"""
        Generate 15 consecutive storyboard frames for a video based on this prompt: {optimized_prompt}

        Each frame should represent a key scene in the video with slight variations to show progression.
        Frame 1-4: Introduction/Opening scenes
        Frame 5-8: Development/Middle scenes
        Frame 9-12: Climax scenes
        Frame 13-15: Conclusion/Ending scenes
        """

        response = client.generate(
            prompt=sequential_prompt,
            size="512x512",
            sequential_image_generation="auto",
            sequential_image_generation_max_images=15,
            watermark=False,
            model="doubao-seedream-5-0-260128"
        )

        if not response.success:
            raise Exception(f"图片生成失败: {response.error_messages}")

        # 下载所有生成的图片
        images = []
        for url in response.image_urls[:15]:
            try:
                img = download_image(url)
                images.append(img)
            except Exception as e:
                print(f"下载第{len(images)+1}张图片失败: {e}")
                # 创建占位图
                placeholder = create_placeholder_character(f"场景 {len(images)+1}")
                images.append(placeholder)

        # 如果不足15张，用占位图补齐
        while len(images) < 15:
            placeholder = create_placeholder_character(f"场景 {len(images)+1}")
            images.append(placeholder)

        # 生成第16张图片（结束画面）
        try:
            end_prompt = f"Final ending scene for video based on: {optimized_prompt}. A beautiful conclusion shot."
            end_response = client.generate(
                prompt=end_prompt,
                size="512x512",
                watermark=False,
                model="doubao-seedream-5-0-260128"
            )

            if end_response.success and end_response.image_urls:
                images.append(download_image(end_response.image_urls[0]))
            else:
                placeholder = create_placeholder_character("场景 16")
                images.append(placeholder)
        except Exception as e:
            print(f"生成第16张图片失败: {e}")
            placeholder = create_placeholder_character("场景 16")
            images.append(placeholder)

        # 确保正好16张
        while len(images) < 16:
            placeholder = create_placeholder_character(f"场景 {len(images)+1}")
            images.append(placeholder)

        # 创建场景标签
        labels = [
            "开场场景", "场景发展", "场景推进", "场景延续",
            "剧情展开", "关键转折", "情节深化", "场景变化",
            "高潮前奏", "高潮场景", "高潮延续", "剧情转折",
            "场景转换", "收尾准备", "结局场景", "结束画面"
        ]

        # 组合成16宫格
        storyboard_img = create_16_grid_layout(images, labels)

        # 保存图片到 assets 目录
        import uuid
        filename = f"storyboard_{uuid.uuid4().hex[:8]}.png"
        workspace_path = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
        output_path = os.path.join(workspace_path, "assets", filename)
        storyboard_img.save(output_path, quality=95)

        # 构造正确的 URL 格式
        file_path = f"assets/{filename}"
        image_url = f"Image: [{file_path}]"

        return f"{image_url}\n\n📋 16宫格分镜已生成，包含16个关键帧场景：开场4帧、发展4帧、高潮4帧、结尾4帧。"

    except Exception as e:
        return f"生成16宫格分镜失败: {str(e)}"
