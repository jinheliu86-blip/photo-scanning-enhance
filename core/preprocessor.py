import cv2


def denoise_image(image, h: int = 8):
    """
    对彩色图片进行去噪处理。
    """
    denoised_image = cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h,
        h,
        7,
        21
    )
    return denoised_image