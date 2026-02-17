from PIL import Image
from PIL.ExifTags import TAGS

def check_metadata(image_path):
    try:
        img = Image.open(image_path)
        exif = img._getexif()
        if exif:
            return 20  # real
        else:
            return 80  # suspicious
    except:
        return 70
