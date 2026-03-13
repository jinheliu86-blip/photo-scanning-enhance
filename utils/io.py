import cv2
import os


def load_image(image_path: str):
    """
    读取图片并返回 OpenCV 图像对象（numpy.ndarray）。

    参数:
        image_path (str): 图片文件路径

    返回:
        image: 读取成功时返回图像对象

    异常:
        FileNotFoundError: 文件不存在
        ValueError: 文件存在但不是有效图片，或读取失败
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"文件不存在: {image_path}")

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"图片读取失败，可能文件不是有效图片: {image_path}")

    return image


def save_image(output_path: str, image):
    """
    保存图片到指定路径。

    参数:
        output_path (str): 输出图片路径
        image: OpenCV 图像对象
    """
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    success = cv2.imwrite(output_path, image)
    if not success:
        raise ValueError(f"图片保存失败: {output_path}")