"""Optional pixel-shuffle image encryption helper for Kaggle preview compliance."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin

from core.registry import DEFAULT_ENCRYPTION_KEY


class PreviewEncryptor:
    def __init__(self, password: str = DEFAULT_ENCRYPTION_KEY) -> None:
        self.password = password
        self.tag_list = ("parameters", "UserComment")

    @staticmethod
    def _slice_hex(text: str, offset: int, length: int = 8) -> str:
        offset = offset % len(text)
        return (text * 2)[offset : offset + length]

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _shuffle(self, arr: np.ndarray, key: str) -> np.ndarray:
        n = len(arr)
        digest = self._sha256(key)
        for i in range(n):
            d = n - i - 1
            t = int(self._slice_hex(digest, i, length=8), 16) % (n - i)
            arr[d], arr[t] = arr[t], arr[d]
        return arr

    def _encrypt_tags(self, metadata: dict[str, Any]) -> dict[str, Any]:
        out = dict(metadata)
        pw = self.password
        for key in self.tag_list:
            if key in metadata:
                val = str(metadata[key])
                xored = "".join(chr(ord(ch) ^ ord(pw[i % len(pw)])) for i, ch in enumerate(val))
                encoded = base64.b64encode(xored.encode("utf-8")).decode("utf-8")
                out[key] = f"ENC:{encoded}"
        return out

    def _encrypt_pixels(self, img: Image.Image, key: str) -> np.ndarray:
        w, h = img.width, img.height
        x = self._shuffle(np.arange(w), key)
        y = self._shuffle(np.arange(h), self._sha256(key))
        arr = np.array(img)
        if arr.ndim != 3:
            return arr
        arr = arr[y]
        arr = np.transpose(arr, axes=(1, 0, 2))
        arr = arr[x]
        arr = np.transpose(arr, axes=(1, 0, 2))
        return arr

    def save(self, source: Any, output_path: Path) -> None:
        img: Image.Image = Image.open(source)
        info: dict[str, Any] = {
            k: v for k, v in (img.info or {}).items() if isinstance(k, str)
        }
        if img.format != "PNG" or img.mode != "RGBA":
            rgba = Image.new("RGBA", img.size)
            rgba.paste(img)
            img.close()
            img = rgba

        if info.get("Encrypt") == "pixel_shuffle_3":
            img.save(output_path, format="PNG")
            img.close()
            return

        pnginfo = PngImagePlugin.PngInfo()
        for k, v in self._encrypt_tags(info).items():
            if v:
                pnginfo.add_text(k, str(v))

        pw_sha = self._sha256(self.password)
        encrypted = Image.fromarray(self._encrypt_pixels(img, pw_sha))
        pnginfo.add_text("Encrypt", "pixel_shuffle_3")
        pnginfo.add_text("EncryptPwdSha", self._sha256(f"{pw_sha}Encrypt"))
        encrypted.save(output_path, format="PNG", pnginfo=pnginfo)
        encrypted.close()
        img.close()


def encrypt_image_to_path(image_stream: Any, output_path: Path) -> None:
    PreviewEncryptor().save(image_stream, output_path)
